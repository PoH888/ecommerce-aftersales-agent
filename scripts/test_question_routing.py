"""意图分流、证据答复及会话生命周期的离线回归，不访问模型或数据库。"""

from app.agent import runtime as r
import asyncio
import json
from pathlib import Path
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import httpx
import pytest
from pydantic import SecretStr
from app.agent import consultation_turn as consult
from app.agent.conversation_store import InMemoryConversationStore, ConversationNotFoundError
from app.agent.execution_budget import TurnBudget, TurnLimitError
from app.agent.model_client import ModelResponseError, ModelRetryableError
from app.agent.tracing import TurnTrace
from app.services.consultation_search import ConsultationChunk
from app.services.policy_search import PolicyChunk
from app.services.proposal import create_proposal

now=datetime.now(UTC)
question="方案有效多久？"
chunk=ConsultationChunk(
    policy_clause_id="test_flow_1",policy_version=None,title="有效期",
    business_type="RETURN",content="方案自生成起15分钟内有效。",
    source_title="测试流程说明",source_location="rules[0]",
    document_type="WORKFLOW_RULE",document_version=1)
policy=PolicyChunk(
    policy_clause_id="test_policy_1",policy_version=1,title="测试政策",
    business_type="RETURN",content="测试原文",source_title="测试资料",source_location="clauses[0]")
settings=SimpleNamespace(
    model_name="mock",model_api_key=SecretStr("mock-placeholder"),
    model_base_url="https://example.invalid/v1",max_model_calls=6,max_tool_calls=8,max_turn_seconds=60)
def support():
    return {"question":question,"has_sufficient_evidence":True,"answer":"资料说明方案自生成起15分钟内有效。",
            "citations":[{"clause_id":chunk.policy_clause_id,"quote":chunk.content}]}
def route(kind="CONSULTATION",action="NONE",reply=None,scope="RETURN",action_text=None):
    return {"route":kind,"action":action,"reply":reply,
            "business_type":scope,"action_text":action_text}
def tool_body(name,args):
    return {"model":"mock","choices":[{"finish_reason":"tool_calls","message":{
        "role":"assistant","content":None,"tool_calls":[{"id":name+"_1","type":"function",
        "function":{"name":name,"arguments":json.dumps(args,ensure_ascii=False)}}]}}],
        "usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}
class _Scenario:
    """使用真实模型协议和运行时，隔离外部服务的场景夹具。"""
    def __init__(self,decision=None,raw=question,mode="",models=6):
        """构造独立会话、待确认方案和本轮执行预算。"""
        self.decision=route() if decision is None else decision
        self.raw=raw;self.mode=mode;self.now=now;self.uid="u"
        self.store=InMemoryConversationStore()
        self.c=self.store.create(current_user_id="u")
        self.c.intent="RETURN";self.c.reason="买错了"
        self.c.candidate_orders=[{"order_id":"old_order"}]
        self.c.proposal=create_proposal(
            user_id="u",conversation_id=self.c.conversation_id,order_id="old_order",
            business_type="RETURN",reason="买错了",eligibility_reason="测试条件满足",
            facts={},data_version="mock-v1",rule_version=1,policy=policy,now=now)
        self.old=self.c.proposal
        self.c.messages=[{"role":"user","content":"买错了，我想退货。"},
                         {"role":"assistant","content":"已有方案等待确认。"}]
        self.trace=TurnTrace.start("mock","test")
        self.budget=TurnBudget(models,8,asyncio.get_running_loop().time()+20)
        self.requests=[];self.searches=[];self.applied=0;self.reads=0;self.read_model_requests=0
        self.points=[support()];self.route_entered=None;self.release_route=None
    async def handler(self,request):
        """按请求阶段返回模拟HTTP响应，不连接外部模型。"""
        payload=json.loads(request.content)
        self.requests.append(payload)
        names=[x["function"]["name"] for x in payload["tools"]]
        if names==["route_question"]:
            assert self.c.status=="RUNNING"
            if self.route_entered is not None:
                self.route_entered.set()
                await self.release_route.wait()
            if self.mode=="route_503":
                return httpx.Response(503,json={"error":"mock"})
            return httpx.Response(200,json=tool_body("route_question",self.decision))
        if names==["assess_evidence"]:
            if self.decision["action"]=="UPDATE_APPLICATION":
                assert self.c.proposal.status=="INVALIDATED"
            points=self.points
            if self.mode=="bad_citation":
                points=[{**support(),"citations":[{"clause_id":"absent","quote":chunk.content}]}]
            return httpx.Response(200,json=tool_body("assess_evidence",{"points":points}))
        if names==[r.AFTERSALES_TOOL_NAME]:
            return httpx.Response(200,json=tool_body(r.AFTERSALES_TOOL_NAME,{}))
        assert "search_policy" not in names and r.AFTERSALES_TOOL_NAME not in names
        self.read_model_requests+=1
        if self.read_model_requests==1:
            return httpx.Response(200,json=tool_body("get_order",{"order_id":"old_order"}))
        return httpx.Response(200,json={"model":"mock","choices":[{
            "finish_reason":"stop","message":{"role":"assistant","content":"这是实际订单查询结果。"}}]})
    async def search(self,name,args,**kwargs):
        """记录原文查询并提供带真实结构的测试资料。"""
        assert name=="search_policy"
        self.searches.append(dict(args))
        if self.mode in {"empty","search_fault"}:
            code="NO_POLICY_MATCH" if self.mode=="empty" else "POLICY_SEARCH_FAILED"
            return {"ok":False,"error":{"code":code,"message":"测试检索错误"}}
        item=replace(chunk,business_type=args["business_type"])
        return {"ok":True,"data":{"matches":[asdict(item)]}}
    async def read(self,*args,**kwargs):
        """返回只读订单查询结果。"""
        self.reads+=1
        return {"ok":True,"data":{"order":{"id":"old_order","status":"COMPLETED"}}}
    async def apply(self,args,*,conversation,**kwargs):
        """模拟业务服务追问，不替代真实资格或提交服务验收。"""
        self.applied+=1
        conversation.intent="RETURN";conversation.missing_fields[:]=["order_id"]
        return None,{"ok":True,"data":{"reply":"请提供订单号。"}}
    async def run(self):
        """使用同一预算执行真实内存会话入口。"""
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as client:
            self.client=client
            with (
                patch.object(TurnBudget,"create",return_value=self.budget) as create,
                patch.object(consult,"execute_tool",new=AsyncMock(side_effect=self.search)),
                patch.object(r,"execute_tool",new=AsyncMock(side_effect=self.read)),
                patch.object(r,"handle_aftersales_input",new=self.apply),
            ):
                try:
                    return await r.run_conversation_turn(
                        client,settings,self.raw,store=self.store,conversation_id=self.c.conversation_id,
                        current_user_id=self.uid,demo_data=None,trace=self.trace,now=self.now)
                finally:
                    self.create_count=create.call_count
async def _expect_error(case,error):
    """验证系统错误向外传播，不被改成普通资料不足。"""
    try:
        await case.run()
    except error:
        return
    raise AssertionError("expected "+error.__name__)



def test_out_of_scope_preserves_pending():
    """验证分流场景：out_of_scope_preserves_pending。"""
    async def run():
        h=_Scenario(route("OUT_OF_SCOPE",reply="仅提供售后服务。"),raw="明天天气如何？")
        assert await h.run()=="仅提供售后服务。"
        assert h.c.proposal is h.old and h.c.status=="WAITING_FOR_CONFIRMATION"
        assert h.budget.model_calls_used==1 and h.budget.tool_calls_used==0
        assert len(h.c.messages)==4 and h.create_count==1

    asyncio.run(run())


def test_general_consultation_uses_raw_query():
    """验证分流场景：general_consultation_uses_raw_query。"""
    async def run():
        h=_Scenario(route(scope=None))
        answer=await h.run()
        assert "15分钟" in answer and "版本1" in answer
        assert h.c.proposal is h.old and h.c.intent=="RETURN"
        assert [x["query"] for x in h.searches]==[question,question]
        assert h.budget.model_calls_used==2 and h.budget.tool_calls_used==2
        assert [x.call_number for x in h.trace.model_calls]==[1,2]
        assert [x.call_number for x in h.trace.tool_calls]==[1,2]
        assert len(h.c.messages)==4 and h.c.messages[-1]["content"]==answer and h.create_count==1
        evidence=json.loads(h.requests[1]["messages"][1]["content"])
        assert len(evidence["clauses"])==1

    asyncio.run(run())


def test_partial_evidence_marks_unsupported_question():
    """验证分流场景：partial_evidence_marks_unsupported_question。"""
    async def run():
        h=_Scenario(raw=question+"退款多久到账？")
        h.points=[support(),{"question":"退款多久到账？","has_sufficient_evidence":False,"answer":None,"citations":[]}]
        answer=await h.run()
        assert "15分钟" in answer and "无法确定" in answer and h.c.proposal is h.old

    asyncio.run(run())


def test_empty_retrieval_skips_evidence_model():
    """验证分流场景：empty_retrieval_skips_evidence_model。"""
    async def run():
        h=_Scenario(mode="empty")
        answer=await h.run()
        assert "暂时无法给出确定结论" in answer
        assert len(h.requests)==1 and h.budget.model_calls_used==1 and h.applied==0
        assert h.c.proposal is h.old

    asyncio.run(run())


def test_mixed_update_preserves_combined_history():
    """验证分流场景：mixed_update_preserves_combined_history。"""
    async def run():
        mixed=route("MIXED",action="UPDATE_APPLICATION",action_text="帮我退货")
        h=_Scenario(mixed,raw=question+"帮我退货。")
        answer=await h.run()
        assert "15分钟" in answer and answer.endswith("请提供订单号。")
        assert h.applied==1 and h.c.proposal.status=="INVALIDATED"
        assert h.c.status=="WAITING_FOR_INPUT"
        assert h.budget.model_calls_used==3 and h.budget.tool_calls_used==2 and h.create_count==1
        assert len(h.c.messages)==4 and h.c.messages[-2]["content"]==h.raw
        assert h.c.messages[-1]["content"]==answer

    asyncio.run(run())


@pytest.mark.parametrize(("action_text", "action_point"), [
    ("请给 order_a_001 发起退货申请，壶身握着太重。", "order_a_001 发起退货申请，壶身握着太重"),
    ("发起退货申请", "请给 order_a_001 发起退货申请，壶身握着太重。"),
])
def test_mixed_evidence_excludes_the_application_statement(action_text, action_point):
    async def run():
        decision = route("MIXED", action="UPDATE_APPLICATION", action_text=action_text)
        case = _Scenario(decision, raw=question + "请给 order_a_001 发起退货申请，壶身握着太重。")
        case.points = [support(), {"question": action_point, "has_sufficient_evidence": False}]

        answer = await case.run()

        assert case.trace.evidence_status == "FULL" and case.applied == 1
        assert "15分钟" in answer and "无法确定" not in answer

    asyncio.run(run())


def test_mixed_evidence_preserves_a_question_that_overlaps_the_action():
    async def run():
        unsupported = "提交退货申请后多久能撤回？"
        decision = route("MIXED", action="UPDATE_APPLICATION", action_text="提交退货申请")
        case = _Scenario(decision, raw=question + unsupported + "请给这单提交退货申请。")
        case.points = [support(), {"question": unsupported, "has_sufficient_evidence": False}]

        answer = await case.run()

        assert case.trace.evidence_status == "PARTIAL" and case.applied == 1
        assert unsupported in answer and "无法确定" in answer

    asyncio.run(run())


def test_no_support_allows_unconditional_business():
    """验证分流场景：no_support_allows_unconditional_business。"""
    async def run():
        mixed=route("MIXED",action="UPDATE_APPLICATION",action_text="帮我退货")
        h=_Scenario(mixed,raw=question+"帮我退货。",mode="empty")
        answer=await h.run()
        assert "暂时无法给出确定结论" in answer and "请提供订单号" in answer
        assert h.applied==1 and h.budget.model_calls_used==2

    asyncio.run(run())


def test_conditional_consultation_preserves_application():
    """验证分流场景：conditional_consultation_preserves_application。"""
    async def run():
        h=_Scenario(raw="如果运费免费就帮我退货")
        h.points=[{"question":h.raw,"has_sufficient_evidence":False,"answer":None,"citations":[]}]
        await h.run()
        assert h.c.proposal is h.old and h.applied==0

    asyncio.run(run())


@pytest.mark.parametrize(("action", "action_text", "message"), [
    ("UPDATE_APPLICATION", "帮我退货", "如果快递确认丢了，就帮我退货。"),
    ("CANCEL_APPLICATION", "取消申请", "如果还没送达，就取消申请。"),
])
def test_routing_cannot_drop_conditions_on_application_changes(action, action_text, message):
    async def run():
        decision = route("BUSINESS_ACTION", action=action, action_text=action_text)
        case = _Scenario(decision, raw=message)
        await case.run()

        assert case.trace.question_route == "CLARIFY" and case.trace.business_action == "NONE"
        assert case.trace.tool_calls == [] and case.applied == 0
        assert case.c.proposal is case.old and case.c.status == "WAITING_FOR_CONFIRMATION"

    asyncio.run(run())


def test_read_only_preserves_pending():
    """验证分流场景：read_only_preserves_pending。"""
    async def run():
        h=_Scenario(route("BUSINESS_ACTION",action="READ_ONLY_QUERY",action_text="查询old_order订单"),
               raw="查询old_order订单")
        answer=await h.run()
        assert "实际订单查询结果" in answer and h.reads==1
        assert not h.searches and h.c.proposal is h.old and h.c.reason=="买错了"
        assert h.budget.model_calls_used==3 and h.budget.tool_calls_used==1

    asyncio.run(run())


def test_cancel_clears_only_current_application():
    """验证分流场景：cancel_clears_only_current_application。"""
    async def run():
        h=_Scenario(route("BUSINESS_ACTION",action="CANCEL_APPLICATION",action_text="取消当前申请"),
               raw="麻烦取消当前申请")
        assert await h.run()=="已取消当前售后申请。"
        assert h.c.proposal.status=="INVALIDATED" and h.c.intent is None and h.c.status=="IDLE"
        assert h.budget.model_calls_used==1 and h.budget.tool_calls_used==0

    asyncio.run(run())


def test_chat_confirmation_only_views_original_expiry():
    """验证分流场景：chat_confirmation_only_views_original_expiry。"""
    async def run():
        for elapsed,status in [(0,"WAITING_FOR_CONFIRMATION"),(15,"IDLE")]:
            h=_Scenario(route("BUSINESS_ACTION",action="VIEW_PROPOSAL",action_text="确认这个方案"),
                   raw="好的，确认这个方案")
            h.now=now+timedelta(minutes=elapsed)
            answer=await h.run()
            assert h.c.proposal is h.old and h.c.proposal.expires_at==now+timedelta(minutes=15)
            assert h.c.status==status and len(h.requests)==1
            assert ("正在等待确认" in answer) == (elapsed==0)

    asyncio.run(run())


def test_clarification_preserves_pending():
    """验证分流场景：clarification_preserves_pending。"""
    async def run():
        h=_Scenario(route("CLARIFY",reply="请说明要咨询还是办理。"),raw="那个怎么办")
        assert await h.run()=="请说明要咨询还是办理。"
        assert h.c.proposal is h.old and not h.searches and h.applied==0

    asyncio.run(run())


def test_system_faults_propagate():
    """验证分流场景：system_faults_propagate。"""
    async def run():
        for mode,error in [("route_503",ModelRetryableError),
                           ("search_fault",consult.ConsultationSearchError),
                           ("bad_citation",ModelResponseError)]:
            h=_Scenario(mode=mode)
            await _expect_error(h,error)
            assert h.c.status=="FAILED" and h.c.proposal is h.old and h.applied==0
            assert h.budget.model_calls_used==(2 if mode=="bad_citation" else 1)
            if mode in {"route_503","bad_citation"}:
                assert h.trace.model_calls[-1].status=="FAILED"

    asyncio.run(run())


def test_invalid_input_and_ownership_before_model():
    """验证分流场景：invalid_input_and_ownership_before_model。"""
    async def run():
        for kind in ["owner","blank","busy","naive"]:
            h=_Scenario()
            if kind=="owner":h.uid="other"
            elif kind=="blank":h.raw=" "
            elif kind=="busy":h.c.status="RUNNING"
            else:h.now=now.replace(tzinfo=None)
            expected=ConversationNotFoundError if kind=="owner" else (
                r.ConversationBusyError if kind=="busy" else ValueError)
            await _expect_error(h,expected)
            assert not h.requests and h.c.proposal is h.old and h.create_count==0

    asyncio.run(run())


def test_busy_guard_includes_classification():
    """验证分流场景：busy_guard_includes_classification。"""
    async def run():
        h=_Scenario(route("OUT_OF_SCOPE",reply="仅提供售后服务。"),raw="天气如何")
        h.route_entered=asyncio.Event();h.release_route=asyncio.Event()
        task=asyncio.create_task(h.run())
        await h.route_entered.wait()
        try:
            await r.run_conversation_turn(h.client,settings,"另一条消息",
                store=h.store,conversation_id=h.c.conversation_id,current_user_id="u",
                demo_data=None,now=now)
            raise AssertionError("concurrent turn admitted")
        except r.ConversationBusyError:pass
        assert h.c.status=="RUNNING"
        h.release_route.set()
        await task
        assert len(h.requests)==1 and h.create_count==1

    asyncio.run(run())


def test_shared_model_budget_is_not_reset():
    """验证分流场景：shared_model_budget_is_not_reset。"""
    async def run():
        mixed=route("MIXED",action="UPDATE_APPLICATION",action_text="帮我退货")
        h=_Scenario(mixed,raw=question+"帮我退货。",models=2)
        await _expect_error(h,TurnLimitError)
        assert h.budget.model_calls_used==2 and h.applied==0
        assert h.c.proposal.status=="INVALIDATED" and h.c.status=="FAILED"
        assert h.create_count==1

    asyncio.run(run())


@pytest.mark.parametrize("action,show_summary", [
    ("NONE", False), ("READ_ONLY_QUERY", False), ("VIEW_PROPOSAL", True),
    ("UPDATE_APPLICATION", True),
])
def test_cli_keeps_answer_visible_with_pending_proposal(monkeypatch, capsys, action, show_summary):
    """已有方案时仍展示本轮答复，查看或更新时再展示方案摘要。"""
    from scripts import run_agent

    async def prepare():
        return _Scenario()

    case = asyncio.run(prepare())
    case.c.status = "WAITING_FOR_CONFIRMATION"

    async def run_once(*args, trace, **kwargs):
        trace.business_action = action
        return "这是本轮咨询或业务答复。"

    monkeypatch.setattr(run_agent, "_run_once", run_once)
    monkeypatch.setattr(run_agent, "save_turn_trace", lambda trace: Path("mock-trace.json"))
    code = asyncio.run(run_agent._run_logged_turn(
        settings, question, None, session_factory=None, store=case.store,
        conversation_id=case.c.conversation_id, current_user_id="u",
    ))
    output = capsys.readouterr().out
    assert code == 0 and "这是本轮咨询或业务答复。" in output
    assert (case.old.proposal_id in output) == show_summary


def test_cli_reports_search_fault_as_failure(monkeypatch, capsys):
    """检索基础设施故障保留失败状态，不能当成正常的无答案答复。"""
    from scripts import run_agent

    async def prepare():
        return _Scenario()

    case = asyncio.run(prepare())
    traces = []

    async def run_once(*args, **kwargs):
        raise consult.ConsultationSearchError("POLICY_SEARCH_FAILED", "政策检索暂不可用。")

    def save(trace):
        traces.append(trace)
        return Path("mock-trace.json")

    monkeypatch.setattr(run_agent, "_run_once", run_once)
    monkeypatch.setattr(run_agent, "save_turn_trace", save)
    code = asyncio.run(run_agent._run_logged_turn(
        settings, question, None, session_factory=None, store=case.store,
        conversation_id=case.c.conversation_id, current_user_id="u",
    ))
    output = capsys.readouterr()
    assert code == 1 and "政策检索暂不可用" in output.err
    assert traces[0].status == "FAILED"
    assert traces[0].error_type == "ConsultationSearchError"



@pytest.mark.parametrize("decision", [
    route("CONSULTATION", action="UPDATE_APPLICATION", action_text="方案有效多久"),
    route("BUSINESS_ACTION", action="VIEW_PROPOSAL", action_text="不属于本轮的动作"),
    {**route(), "route": "UNKNOWN"},
])
def test_invalid_routing_output_stops_before_business(decision):
    """分类输出校验失败时保留原方案，不猜测动作或执行任何业务。"""
    async def run():
        case = _Scenario(decision)
        await _expect_error(case, ModelResponseError)
        assert case.c.proposal is case.old and case.applied == 0
        assert case.budget.model_calls_used == 2 and case.budget.tool_calls_used == 0
        assert len(case.c.messages) == 2
        assert case.trace.model_calls[-1].status == "FAILED"

    asyncio.run(run())


@pytest.mark.parametrize("name", ["search_policy", "collect_aftersales_input", "submit_ticket"])
def test_read_only_model_cannot_execute_unoffered_tools(name):
    """在程序执行层拦截未开放工具，保护证据判断与正式办理边界。"""
    async def run():
        case = _Scenario(
            route("BUSINESS_ACTION", action="READ_ONLY_QUERY", action_text="查询订单"),
            raw="查询订单",
        )
        normal_handler = case.handler

        async def handler(request):
            names = [tool["function"]["name"] for tool in json.loads(request.content)["tools"]]
            if names == ["route_question"]:
                return await normal_handler(request)
            return httpx.Response(200, json=tool_body(name, {}))

        case.handler = handler
        await _expect_error(case, ModelResponseError)
        assert case.c.proposal is case.old and case.applied == 0 and case.reads == 0
        assert case.budget.tool_calls_used == 0

    asyncio.run(run())


def test_persistent_registration_uses_shared_deadline():
    """数据库登记同样受整轮时限约束，超时不能进入模型或作废方案。"""
    from app.agent import persistent_turn

    async def run():
        case = _Scenario()
        case.budget.deadline = asyncio.get_running_loop().time() + 0.01

        async def blocked_registration(*args, **kwargs):
            await asyncio.sleep(1)

        async with httpx.AsyncClient(transport=httpx.MockTransport(case.handler)) as client:
            with (
                patch.object(TurnBudget, "create", return_value=case.budget),
                patch.object(persistent_turn, "ensure_application_conversation", blocked_registration),
            ):
                with pytest.raises(TurnLimitError):
                    await persistent_turn.run_persistent_conversation_turn(
                        client, settings, question, session_factory=object(),
                        store=case.store, conversation_id=case.c.conversation_id,
                        current_user_id="u", demo_data=object(), trace=case.trace, now=now,
                    )
        assert not case.requests and case.budget.model_calls_used == 0
        assert case.c.proposal is case.old

    asyncio.run(run())



def test_classifier_repairs_protocol_once_within_original_budget():
    """一次无效分类后可重新取得合法结果，失败尝试也计入同一预算。"""
    async def run():
        case = _Scenario(route("OUT_OF_SCOPE", reply="仅提供售后服务。"), raw="天气如何？")
        normal = case.handler
        attempts = 0

        async def handler(request):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(200, json=tool_body("route_question", {"route": "UNKNOWN"}))
            return await normal(request)

        case.handler = handler
        assert await case.run() == "仅提供售后服务。"
        assert case.budget.model_calls_used == 2 and case.budget.tool_calls_used == 0
        assert [event.status for event in case.trace.model_calls] == ["FAILED", "SUCCEEDED"]
        assert case.c.proposal is case.old

    asyncio.run(run())


def test_insufficient_evidence_cannot_carry_a_general_answer():
    """证据不足时拒绝用有引用的通用解释冒充有支持的回答。"""
    from app.agent.evidence_assessment import AnswerPoint, EvidenceCitation
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AnswerPoint(
            question="运费是否免费", has_sufficient_evidence=False,
            answer="无法确认，但一般可以申请。",
            citations=[EvidenceCitation(clause_id="test", quote="一般办理规则")],
        )
