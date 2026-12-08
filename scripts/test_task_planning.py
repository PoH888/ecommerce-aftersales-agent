import asyncio
import json
from copy import copy
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from app.agent import persistent_turn, runtime
from app.agent.conversation_storage import conversation_from_record, conversation_to_record
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.execution_budget import TurnLimitError
from app.agent.model_client import ModelResponseError
from app.agent.order_selection import OrderSelection
from app.agent.tracing import TurnTrace
from app.data.loader import load_demo_data


SETTINGS = SimpleNamespace(
    model_name="mock", model_base_url="https://example.invalid/v1",
    model_api_key=SecretStr("test"), max_model_calls=6, max_tool_calls=8,
    max_turn_seconds=10,
)
CONDITIONAL = "如果 order_a_001 符合退货资格，就帮我生成退货方案，原因是买错了"
COMPOUND = "查一下蓝牙耳机订单和它的物流"
LOGISTICS_DELAY = "我的物流四天没更新了。"


def plan(*steps, replan=False):
    return {"goal": "核实订单信息", "steps": list(steps), "replan_after": replan}


def route(text):
    return {"route": "BUSINESS_ACTION", "action": "PLAN_TASK", "action_text": text}


class Scenario:
    def __init__(self, user_id="user_a"):
        self.store = InMemoryConversationStore()
        self.conversation = self.store.create(current_user_id=user_id)
        self.data = load_demo_data()

    async def turn(
        self, text, responses, *, now="2026-11-04T12:00:00+08:00", persistent=False, settings=SETTINGS,
    ):
        queue = iter(responses)
        self.trace = TurnTrace.start("mock", "test")
        self.requests = []

        async def handler(request):
            payload = json.loads(request.content)
            tool = payload["tools"][0]["function"]["name"]
            arguments = next(queue)
            if tool == "plan_task":
                assert payload["max_tokens"] == 768
            self.requests.append((tool, payload))
            return httpx.Response(200, json={
                "model": "mock",
                "choices": [{"finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": f"call_{len(self.requests)}", "type": "function",
                        "function": {"name": tool, "arguments": json.dumps(arguments)},
                    }],
                }}],
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            entry = persistent_turn.run_persistent_conversation_turn if persistent else runtime.run_conversation_turn
            storage = {"session_factory": None, "client_message_id": uuid4()} if persistent else {}
            return await entry(
                client, settings, text, store=self.store,
                conversation_id=self.conversation.conversation_id,
                current_user_id=self.conversation.user_id, demo_data=self.data, trace=self.trace,
                now=datetime.fromisoformat(now), **storage,
            )


@pytest.mark.parametrize(("now", "created"), [
    ("2026-11-04T12:00:00+08:00", True),
    ("2026-11-11T12:00:00+08:00", False),
])
def test_same_goal_branches_on_real_eligibility(now, created):
    async def run():
        case = Scenario()
        await case.turn(CONDITIONAL, [plan({
            "id": "eligibility", "tool": "check_eligibility", "business_type": "RETURN",
        })], now=now)
        assert (case.conversation.proposal is not None) is created
        assert case.conversation.status == ("WAITING_FOR_CONFIRMATION" if created else "IDLE")
        assert [event.tool_name for event in case.trace.tool_calls] == (
            ["check_eligibility", "collect_aftersales_input"] if created else ["check_eligibility"]
        )
    asyncio.run(run())


def test_candidate_resume_and_cancel():
    async def run():
        case = Scenario()
        reply = await case.turn(COMPOUND, [route(COMPOUND), plan({
            "id": "find", "tool": "find_orders", "product_name": "蓝牙耳机",
        })])
        assert "请回复序号或完整订单号" in reply and "继续任务" not in reply
        assert case.conversation.status == "WAITING_FOR_INPUT"
        record = conversation_to_record(case.conversation, current_turn_id=None)
        restored = conversation_from_record(record)
        assert restored.pending_task == case.conversation.pending_task
        case.conversation.pending_task = restored.pending_task

        await case.turn("第二个", [plan({"id": "order", "tool": "get_order"})])
        assert case.conversation.pending_task is None
        assert case.trace.tool_calls[0].tool_name == "get_order"
        assert "order_a_002" in case.conversation.messages[-1]["content"]

        await case.turn(COMPOUND, [route(COMPOUND), plan()])
        await case.turn("算了。", [])
        assert case.conversation.pending_task is None
        assert case.trace.tool_calls == []

    asyncio.run(run())


@pytest.mark.parametrize(("reply", "now", "eligible"), [
    ("order_a_004", "2026-11-04T12:00:01+08:00", True),
    ("订单 order_a_004", "2026-11-04T12:00:01+08:00", True),
    ("我的订单号是 order_a_004", "2026-11-04T12:00:00+08:00", False),
])
def test_logistics_report_checks_actual_eligibility_after_order_reply(reply, now, eligible):
    async def run():
        case = Scenario()
        answer = await case.turn(LOGISTICS_DELAY, [])
        assert answer == "我先帮你查物流。请把订单号发给我。"
        assert case.conversation.status == "WAITING_FOR_INPUT" and not case.trace.tool_calls

        answer = await case.turn(reply, [], now=now)
        assert "order_a_004" in answer and "快件已到达上海转运中心" in answer
        assert case.conversation.pending_task is None and not case.requests
        tools = [event.tool_name for event in case.trace.tool_calls]
        proposal = case.conversation.proposal
        if eligible:
            assert tools == ["get_logistics", "check_eligibility", "collect_aftersales_input"]
            assert case.conversation.status == "WAITING_FOR_CONFIRMATION"
            assert proposal.business_type == "LOGISTICS_EXCEPTION" and proposal.order_id == "order_a_004"
            assert proposal.reason == "物流四天没更新了"
        else:
            assert tools == ["get_logistics", "check_eligibility"]
            assert case.conversation.status == "IDLE" and proposal is None
            assert "未超过 72 小时" in answer

    asyncio.run(run())


@pytest.mark.parametrize(("text", "tools", "detail", "has_proposal"), [
    ("我的order_a_004物流四天没更新了", ["get_logistics", "check_eligibility", "collect_aftersales_input"],
     "快件已到达上海转运中心", True),
    ("我的order_a_004物流四天没更新了？", ["get_logistics"], "快件已到达上海转运中心", False),
    ("订单 order_a_004", ["get_order"], "双肩背包，当前已发货", False),
])
def test_fresh_conversation_resolves_order_already_given(text, tools, detail, has_proposal):
    async def run():
        case = Scenario()
        answer = await case.turn(text, [], now="2026-11-04T12:00:01+08:00")
        assert detail in answer
        assert [event.tool_name for event in case.trace.tool_calls] == tools
        assert case.conversation.pending_task is None
        assert (case.conversation.proposal is not None) is has_proposal

    asyncio.run(run())


def test_logistics_report_preserves_existing_proposal():
    async def run():
        case = Scenario()
        now = "2026-11-04T12:00:01+08:00"
        await case.turn(CONDITIONAL, [plan({
            "id": "eligibility", "tool": "check_eligibility", "business_type": "RETURN",
        })], now=now)
        original = case.conversation.proposal
        assert original is not None and original.business_type == "RETURN"

        await case.turn(LOGISTICS_DELAY, [], now=now)
        answer = await case.turn("order_a_004", [], now=now)
        assert "快件已到达上海转运中心" in answer
        assert [event.tool_name for event in case.trace.tool_calls] == ["get_logistics"]
        assert case.conversation.proposal is original

    asyncio.run(run())


def test_order_id_inside_delay_reason_is_not_a_selection():
    async def run():
        case = Scenario()
        answer = await case.turn("我的包裹一直卡在order_a_004转运中心。", [])
        assert "请把订单号发给我" in answer
        assert not case.trace.tool_calls and case.conversation.proposal is None

    asyncio.run(run())


@pytest.mark.parametrize(("user_id", "unavailable", "own_order", "other_order"), [
    ("user_b", "order_b_002", "order_b_001", "order_a_004"),
    ("user_a", "order_b_001", "order_a_004", "order_b_001"),
])
def test_unavailable_order_offers_only_owned_candidates(user_id, unavailable, own_order, other_order):
    async def run():
        case = Scenario(user_id)
        await case.turn(LOGISTICS_DELAY, [])
        answer = await case.turn(unavailable, [])
        assert "当前账号下无法查询" in answer
        assert own_order in answer and other_order not in answer
        assert [event.tool_name for event in case.trace.tool_calls] == ["get_logistics", "find_orders"]
        assert case.trace.aftersales_status == "ORDER_UNAVAILABLE"

        answer = await case.turn("第99个", [])
        assert own_order in answer and case.conversation.status == "WAITING_FOR_INPUT"
        assert not case.trace.tool_calls

        answer = await case.turn(own_order, [])
        assert "最新物流" in answer and own_order in answer
        assert case.conversation.pending_task is None

    asyncio.run(run())


def test_delay_report_as_requested_reason_keeps_existing_application_flow():
    async def run():
        case = Scenario()
        case.conversation.intent = "LOGISTICS_EXCEPTION"
        case.conversation.order_selection = OrderSelection("order_a_004", None, 0)
        case.conversation.missing_fields = ["reason"]
        await case.turn(LOGISTICS_DELAY, [
            {"route": "BUSINESS_ACTION", "action": "UPDATE_APPLICATION", "action_text": LOGISTICS_DELAY},
            {"reason": "物流四天没更新了"},
        ], now="2026-11-05T13:00:00+08:00")
        assert case.conversation.proposal is not None
        assert case.conversation.proposal.reason == "物流四天没更新了"
        assert [event.tool_name for event in case.trace.tool_calls] == ["collect_aftersales_input"]

    asyncio.run(run())


def test_ready_reads_run_together_before_dependent_step(monkeypatch):
    async def run():
        case = Scenario()
        goal = "同时查 order_a_001 的订单、物流和退货资格"
        entered = asyncio.Event()
        finished = set()
        original = runtime.execute_tool

        async def observe(name, arguments, **kwargs):
            if name == "get_order":
                await asyncio.wait_for(entered.wait(), timeout=1)
            elif name == "get_logistics":
                entered.set()
            else:
                assert finished == {"get_order", "get_logistics"}
            result = await original(name, arguments, **kwargs)
            finished.add(name)
            return result

        monkeypatch.setattr(runtime, "execute_tool", observe)
        await case.turn(goal, [route(goal), plan(
            {"id": "order", "tool": "get_order"},
            {"id": "logistics", "tool": "get_logistics"},
            {"id": "eligibility", "tool": "check_eligibility", "business_type": "RETURN",
             "depends_on": ["order", "logistics"]},
        )])
        assert finished == {"get_order", "get_logistics", "check_eligibility"}

    asyncio.run(run())


def test_tool_retry_is_bounded_and_replan_changes_step(monkeypatch):
    async def run():
        case = Scenario()
        goal = "查 order_a_001 的物流，没查到就给我订单详情"
        original = runtime.execute_tool

        async def failed_logistics(name, arguments, **kwargs):
            if name == "get_logistics":
                return {"ok": False, "error": {"code": "DATA_UNAVAILABLE", "message": "物流资料暂不可用。"}}
            return await original(name, arguments, **kwargs)

        monkeypatch.setattr(runtime, "execute_tool", failed_logistics)
        reply = await case.turn(goal, [
            route(goal), plan({"id": "logistics", "tool": "get_logistics"}),
            plan({"id": "order", "tool": "get_order"}),
        ])
        assert [item.tool_name for item in case.trace.tool_calls] == [
            "get_logistics", "get_logistics", "get_order",
        ]
        assert "物流资料暂不可用" in reply and "order_a_001" in reply
        message = json.loads(case.requests[-1][1]["messages"][-1]["content"])
        assert message["observations"][0]["error_code"] == "DATA_UNAVAILABLE"

    asyncio.run(run())


@pytest.mark.parametrize("steps", [
    [{"id": "write", "tool": "submit_ticket"}],
    [{"id": "order", "tool": "get_order", "depends_on": ["order"]}],
])
def test_invalid_plan_never_executes_tools(steps):
    async def run():
        case = Scenario()
        with pytest.raises(ModelResponseError):
            await case.turn(CONDITIONAL, [plan(*steps)] * 3)
        assert len(case.trace.model_calls) == 3
        assert case.trace.tool_calls == []
        assert case.conversation.proposal is None

    asyncio.run(run())


def test_other_user_order_cannot_create_proposal():
    async def run():
        case = Scenario()
        text = CONDITIONAL.replace("order_a_001", "order_b_001")
        await case.turn(text, [plan({
            "id": "eligibility", "tool": "check_eligibility", "business_type": "RETURN",
        })])
        assert case.conversation.proposal is None
        assert case.trace.tool_calls[0].error_code == "ORDER_UNAVAILABLE"

    asyncio.run(run())


def test_new_goal_replaces_the_pending_goal():
    async def run():
        case = Scenario()
        await case.turn(COMPOUND, [route(COMPOUND), plan()])
        assert case.conversation.pending_task is not None

        goal = "查 order_a_004 的订单和物流"
        await case.turn(goal, [route(goal), plan(
            {"id": "order", "tool": "get_order"}, {"id": "logistics", "tool": "get_logistics"},
        )])
        assert case.conversation.pending_task is None
        assert "order_a_004" in case.conversation.messages[-1]["content"]

        await case.turn("order_a_001", [])
        assert [event.tool_name for event in case.trace.tool_calls] == ["get_order"]
        assert "order_a_001" in case.conversation.messages[-1]["content"]

    asyncio.run(run())


def test_successful_observation_can_end_a_contingent_plan():
    async def run():
        case = Scenario()
        goal = "先查 order_a_001 的物流，查不到再查订单详情"
        await case.turn(goal, [
            route(goal), plan({"id": "logistics", "tool": "get_logistics"}, replan=True), plan(),
        ])
        assert [item.tool_name for item in case.trace.tool_calls] == ["get_logistics"]
        message = json.loads(case.requests[-1][1]["messages"][-1]["content"])
        assert message["observations"][0]["status"] == "SUCCEEDED"

    asyncio.run(run())


def test_condition_cannot_be_treated_as_an_unconditional_application():
    async def run():
        case = Scenario()
        text = "如果 order_a_001 的快递丢了就帮我申请退货"
        await case.turn(text, [{"route": "BUSINESS_ACTION", "action": "UPDATE_APPLICATION",
                                "action_text": "帮我申请退货"}])
        assert case.trace.question_route == "CLARIFY"
        assert case.trace.tool_calls == []
        assert case.conversation.proposal is None

    asyncio.run(run())


def test_application_uses_same_tool_budget_as_planning():
    async def run():
        case = Scenario()
        settings = SimpleNamespace(**(vars(SETTINGS) | {"max_tool_calls": 1}))
        with pytest.raises(TurnLimitError):
            await case.turn(CONDITIONAL, [plan({
                "id": "eligibility", "tool": "check_eligibility", "business_type": "RETURN",
            })], settings=settings)
        assert [item.tool_name for item in case.trace.tool_calls] == ["check_eligibility"]
        assert case.conversation.proposal is None

    asyncio.run(run())


@pytest.mark.parametrize(("now", "created"), [
    ("2026-11-04T12:00:00+08:00", True),
    ("2026-11-11T12:00:00+08:00", False),
])
def test_persistent_entry_changes_application_only_after_gate(monkeypatch, now, created):
    async def run():
        case = Scenario()
        snapshot = copy(case.conversation)
        begin_change = AsyncMock(return_value=True)
        finish_turn = AsyncMock(return_value=True)
        save = AsyncMock(side_effect=lambda *args, **kwargs: kwargs["proposal"])
        active = AsyncMock(side_effect=lambda *args, **kwargs: save.call_args.kwargs["proposal"])
        monkeypatch.setattr(persistent_turn, "begin_conversation_turn", AsyncMock(return_value=snapshot))
        monkeypatch.setattr(persistent_turn, "load_conversation", AsyncMock(return_value=snapshot))
        monkeypatch.setattr(persistent_turn, "begin_application_change", begin_change)
        monkeypatch.setattr(persistent_turn, "finish_conversation_turn", finish_turn)
        monkeypatch.setattr(persistent_turn, "save_proposal", save)
        monkeypatch.setattr(persistent_turn, "get_active_proposal", active)

        await case.turn(CONDITIONAL, [plan({
            "id": "eligibility", "tool": "check_eligibility", "business_type": "RETURN",
        })], now=now, persistent=True)

        assert begin_change.await_count == save.await_count == int(created)
        assert finish_turn.await_count == 1
        assert (case.conversation.proposal is not None) is created

    asyncio.run(run())
