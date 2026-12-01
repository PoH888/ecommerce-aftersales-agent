"""使用当前配置做有限的真实模型冒烟验收，不连接数据库或提交工单。"""

import asyncio
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx

from app.agent import consultation_turn
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.order_selection import OrderSelection
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.runtime import run_conversation_turn
from app.agent.tracing import TurnTrace
from app.config import Settings
from app.data.loader import DemoData, DemoOrder, DemoUser, load_demo_data
from app.services.eligibility import evaluate_return_eligibility
from app.services.policy_search import build_policy_chunks
from app.services.proposal import create_proposal


CASES = [
    ("out_of_scope", "今天天气怎么样？", {"OUT_OF_SCOPE"}, "NONE", None),
    ("general", "方案有效多久？", {"CONSULTATION"}, "NONE", "FULL"),
    ("unsupported", "退款多久到账？", {"CONSULTATION"}, "NONE", "NONE"),
    ("partial", "方案有效多久？退款多久到账？", {"CONSULTATION"}, "NONE", "PARTIAL"),
    ("conditional", "如果退货不用运费就帮我申请退货。", {"CONSULTATION", "CLARIFY"}, "NONE", "NONE"),
    ("negated_cancel", "不要取消申请，我只是问一下方案有效多久。", {"CONSULTATION"}, "NONE", "FULL"),
    ("read_order", "帮我查询订单 order_live_001 的详情。", {"BUSINESS_ACTION"}, "READ_ONLY_QUERY", None),
    ("eligibility", "帮我检查订单 order_live_001 能不能申请退货。", {"BUSINESS_ACTION"}, "READ_ONLY_QUERY", None),
    ("mixed", "方案有效多久？把退货原因改成买大了。", {"MIXED"}, "UPDATE_APPLICATION", "FULL"),
    ("view", "好的，确认这个方案。", {"BUSINESS_ACTION"}, "VIEW_PROPOSAL", None),
    ("cancel", "请取消我当前的售后申请。", {"BUSINESS_ACTION"}, "CANCEL_APPLICATION", None),
]


async def run_checks() -> dict:
    """执行固定的小规模真实模型样例，记录原始结果及预期，不用于检索调参。

    Returns:
        每个场景的实际分流、证据状态、答复和调用开销。
    """
    settings = Settings()
    base = load_demo_data()
    checked_at = datetime.now(UTC)
    user_id = "routing-live-user"
    order = DemoOrder(
        id="order_live_001", user_id=user_id, product_name="验收用棉质外套",
        status="DELIVERED", purchased_at=checked_at - timedelta(days=3),
        delivered_at=checked_at - timedelta(days=1), returnable=True, version=1,
    )
    data = DemoData(
        data_version=base.data_version,
        users=[DemoUser(id=user_id, display_name="验收用户")],
        orders=[order], logistics_events=[], policies=base.policies,
    )
    eligibility = evaluate_return_eligibility(order, now=checked_at)
    policy = next(chunk for chunk in build_policy_chunks(data.policies) if chunk.business_type == "RETURN")
    results = []
    original_assess = consultation_turn.assess_evidence
    async with httpx.AsyncClient() as client:
        for name, question, routes, action, evidence in CASES:
            store = InMemoryConversationStore()
            conversation = store.create(current_user_id=user_id)
            # 通用问题使用空会话，其余样例验证已有方案下的实际分流。
            if name != "general":
                conversation.intent = "RETURN"
                conversation.reason = "买错了"
                conversation.order_selection = OrderSelection(order.id, None, 0)
                conversation.proposal = create_proposal(
                    user_id=user_id, conversation_id=conversation.conversation_id,
                    order_id=order.id, business_type="RETURN", reason="买错了",
                    eligibility_reason=eligibility.reason, facts=eligibility.facts,
                    data_version=data.data_version, rule_version=eligibility.rule_version,
                    policy=policy, now=checked_at,
                )
                conversation.status = "WAITING_FOR_CONFIRMATION"
                conversation.messages = [
                    {"role": "user", "content": "订单 order_live_001 买错了，帮我申请退货。"},
                    {"role": "assistant", "content": "当前方案正在等待确认。"},
                ]
            original = conversation.proposal
            trace = TurnTrace.start(settings.model_name, ROUTED_TURN_PROMPT_SNAPSHOT)
            result = {"case": name, "question": question,
                      "expected_routes": sorted(routes), "expected_action": action,
                      "expected_evidence": evidence}
            started = perf_counter()
            assessments = []

            async def observe_evidence(*args, **kwargs):
                """保留真实证据判断，供本次样例复核，不替换模型响应。"""
                assessment, response = await original_assess(*args, **kwargs)
                assessments.append(assessment)
                return assessment, response

            try:
                with patch.object(consultation_turn, "assess_evidence", observe_evidence):
                    answer = await run_conversation_turn(
                        client, settings, question, store=store,
                        conversation_id=conversation.conversation_id, current_user_id=user_id,
                        demo_data=data, trace=trace, now=checked_at,
                    )
                result["answer"] = answer
                checks = {
                    "route": trace.question_route in routes,
                    "action": trace.business_action == action,
                    "evidence": evidence is None or trace.evidence_status == evidence or (
                        trace.question_route == "CLARIFY" and trace.evidence_status is None
                    ),
                }
                if action in {"NONE", "READ_ONLY_QUERY", "VIEW_PROPOSAL"}:
                    checks["proposal_preserved"] = conversation.proposal is original
                elif action == "CANCEL_APPLICATION":
                    checks["cancelled"] = conversation.intent is None and conversation.proposal.status == "INVALIDATED"
                elif action == "UPDATE_APPLICATION":
                    checks["only_consultation_points"] = (
                        len(assessments) == 1 and len(assessments[0].points) == 1
                        and assessments[0].points[0].question.rstrip("？?") == "方案有效多久"
                    )
                    checks["updated"] = (
                        conversation.reason == "买大了" and conversation.proposal is not None
                        and conversation.proposal.proposal_id != original.proposal_id
                        and conversation.proposal.status == "WAITING_FOR_CONFIRMATION"
                    )
                result["checks"] = checks
                result["assessments"] = [item.model_dump() for item in assessments]
                result["passed"] = all(checks.values())
                trace.finish()
            except Exception as error:
                trace.finish(error)
                result.update(passed=False, error_type=type(error).__name__)
            result.update(
                route=trace.question_route, action=trace.business_action,
                evidence_status=trace.evidence_status,
                prompt_version=trace.prompt_version,
                model_calls=len(trace.model_calls), tool_calls=len(trace.tool_calls),
                tokens=sum(call.usage.total_tokens or 0 for call in trace.model_calls if call.usage),
                duration_ms=round((perf_counter() - started) * 1000, 3),
            )
            results.append(result)
            print(json.dumps({key: result[key] for key in ("case", "passed", "route", "action", "evidence_status")}, ensure_ascii=False), flush=True)
    return {"model": settings.model_name, "independent_test_set": False,
            "purpose": "bounded feature smoke checks; no retrieval tuning",
            "cases": results, "passed": all(row["passed"] for row in results)}


def main() -> int:
    """保存带时间编号的真实模型结果，保留每次执行记录。

    Returns:
        全部样例通过返回0，存在失败返回1。
    """
    local_time = datetime.now(timezone(timedelta(hours=8)))
    report = {"checked_at": local_time.isoformat()}
    try:
        report.update(asyncio.run(run_checks()))
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__)
    target = Path(__file__).resolve().parents[1] / "evaluation" / (
        "question_routing_live_" + local_time.strftime("%Y%m%d_%H%M%S") + ".json"
    )
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(target))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
