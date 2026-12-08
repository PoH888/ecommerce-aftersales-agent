import asyncio
import json
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest

from app.agent.aftersales_turn import handle_aftersales_input
from app.agent.conversation_storage import conversation_from_record, conversation_to_record
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.model_client import ModelResponseError
from app.agent.runtime import run_conversation_turn
from app.agent.tracing import TurnTrace
from app.config import Settings
from app.data.loader import load_demo_data


NOW = datetime.fromisoformat("2026-11-05T12:00:00+08:00")


@pytest.fixture
def data():
    return load_demo_data()


def _apply(conversation, data, text, **arguments):
    return asyncio.run(handle_aftersales_input(
        arguments, conversation=conversation, user_message=text, demo_data=data, now=NOW,
    ))


@pytest.mark.parametrize(("text", "product_name", "reason", "expected_ids"), [
    ("我要把薯片退了，一点也不好吃", None, "一点也不好吃", {"order_a_003"}),
    ("我要把蓝牙耳机退了，不好用", "蓝牙耳机退了", "不好用", {"order_a_001", "order_a_002"}),
    ("中性笔写起来断墨，我想退。", None, "写起来断墨", set()),
    ("薯片和蓝牙耳机里有一样我想退。", None, None, set()),
])
def test_product_lookup_recovers_only_a_grounded_clue(data, text, product_name, reason, expected_ids):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    proposal, _ = _apply(conversation, data, text, intent="RETURN", product_name=product_name, reason=reason)
    batch = conversation.displayed_order_batch
    assert ({order.order_id for order in batch.orders} if batch else set()) == expected_ids
    assert conversation.reason == reason
    assert proposal is None and conversation.selected_order_id is None


@pytest.mark.parametrize("selected_order", [False, True])
def test_product_lookup_explains_no_match_for_an_explicit_product(data, selected_order):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    if selected_order:
        _apply(conversation, data, "我要退 order_a_003，原因是不好吃。", intent="RETURN", order_id="order_a_003")
    _, result = _apply(conversation, data, "我要退键盘。", intent="RETURN", product_name="键盘")
    assert "没有找到与这个商品名匹配的订单" in result["data"]["reply"]
    assert conversation.missing_fields == ["selected_order_id"]
    assert conversation.selected_order_id is None and conversation.reason is None


@pytest.mark.parametrize("product_name", ["耳机", None])
def test_switch_return_product_after_ineligible_order(data, product_name):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    _apply(conversation, data, "把薯片退了，不好吃", intent="RETURN", product_name="薯片", reason="不好吃")
    _, rejected = _apply(conversation, data, "选择 order_a_003")
    assert "order_a_003 不符合退货资格" in rejected["data"]["reply"]

    for message in ("把耳机退了", "我说的是退耳机"):
        proposal, result = _apply(conversation, data, message, intent="RETURN", product_name=product_name)
        assert proposal is None and "选择一笔订单" in result["data"]["reply"]
        assert conversation.selected_order_id is None and conversation.reason is None
        batch = conversation.displayed_order_batch
        assert batch is not None and [order.order_id for order in batch.orders] == ["order_a_001", "order_a_002"]

    proposal, result = _apply(conversation, data, "第二个")
    assert proposal is None and "退货原因" in result["data"]["reply"]
    assert conversation.selected_order_id == "order_a_002"

    proposal, _ = _apply(conversation, data, "佩戴不舒服", reason="佩戴不舒服")
    assert proposal.order_id == "order_a_002" and proposal.reason == "佩戴不舒服"


def test_switch_return_product_clears_reason_before_order_selection(data):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    _apply(conversation, data, "把薯片退了，不好吃", intent="RETURN", product_name="薯片", reason="不好吃")
    _apply(conversation, data, "退耳机", intent="RETURN", product_name="耳机")
    assert conversation.reason is None

    _apply(conversation, data, "退耳机，戴着太紧", intent="RETURN", product_name="耳机", reason="戴着太紧")
    _apply(conversation, data, "我说的是退耳机", intent="RETURN", product_name="耳机")
    assert conversation.reason == "戴着太紧"

    proposal, _ = _apply(conversation, data, "选择 order_a_001")
    assert proposal.order_id == "order_a_001" and proposal.reason == "戴着太紧"

    proposal, _ = _apply(conversation, data, "把耳机退了", intent="RETURN", product_name="耳机")
    assert proposal.order_id == "order_a_001" and proposal.reason == "戴着太紧"

    reason = "颜色和我的双肩背包不搭"
    proposal, _ = _apply(conversation, data, reason, reason=reason)
    assert proposal.order_id == "order_a_001" and proposal.reason == reason


def test_repeated_product_name_is_an_order_reply_without_model(data):
    settings = Settings(_env_file=None, model_name="test", model_base_url="https://example.invalid/v1", model_api_key="mock-placeholder")
    store = InMemoryConversationStore()
    conversation = store.create(current_user_id="user_a")
    _apply(conversation, data, "我想退货，不好用。", intent="RETURN", reason="不好用")
    assert conversation.displayed_order_batch is None

    def no_model_request(request):
        pytest.fail("候选订单对应的完整商品名称可直接作为追问的答案")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(no_model_request)) as client:
            for message, expected_orders, expected_reason in (
                (" 蓝牙耳机。 ", {"order_a_001", "order_a_002"}, "不好用"),
                ("蓝牙耳机", {"order_a_001", "order_a_002"}, "不好用"),
                ("薯片", {"order_a_003"}, None),
            ):
                trace = TurnTrace.start("test", "test")
                reply = await run_conversation_turn(
                    client, settings, message, store=store, conversation_id=conversation.conversation_id,
                    current_user_id="user_a", demo_data=data, trace=trace, now=NOW,
                )
                assert trace.business_action == "UPDATE_APPLICATION" and not trace.model_calls
                assert "选择一笔订单" in reply
                assert {order.order_id for order in conversation.displayed_order_batch.orders} == expected_orders
                assert conversation.reason == expected_reason and conversation.selected_order_id is None

    asyncio.run(run())


@pytest.mark.parametrize(("missing_fields", "expected_status"), [
    ([], "INTERRUPTED"),
    (["selected_order_id"], "WAITING_FOR_INPUT"),
])
def test_restore_legacy_plan_wait_preserves_aftersales_wait(missing_fields, expected_status):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    conversation.status = "WAITING_FOR_INPUT"
    conversation.missing_fields = missing_fields
    conversation.messages = [{"role": "user", "content": "查一下蓝牙耳机订单和物流"}]
    record = conversation_to_record(conversation, current_turn_id=None)
    record.context["pending_task"] = {"goal": conversation.messages[0]["content"], "batch": None}

    restored = conversation_from_record(record)

    assert restored.status == expected_status
    assert restored.missing_fields == missing_fields and restored.messages == conversation.messages
    assert record.status == "WAITING_FOR_INPUT"


@pytest.mark.parametrize(("order_id", "business_type", "empty_tracking", "status"), [
    ("order_a_003", "RETURN", False, "INELIGIBLE"),
    ("order_a_004", "LOGISTICS_EXCEPTION", True, "UNDETERMINED"),
])
def test_known_facts_take_priority_over_a_missing_reason(data, order_id, business_type, empty_tracking, status):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    if empty_tracking:
        data = data.model_copy(update={"logistics_events": []})
    proposal, result = _apply(conversation, data, f"麻烦处理 {order_id} 的申请。", order_id=order_id, intent=business_type)
    assert proposal is None
    assert result["data"]["eligibility"]["status"] == status
    assert not conversation.missing_fields


def test_history_lookup_precedes_new_eligibility_and_reason(monkeypatch, data):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    ticket = {"order_id": "order_a_001", "business_type": "RETURN", "ticket_id": "ticket_fixture_41", "reason": "旧原因"}
    lookup = AsyncMock(return_value={"ok": True, "data": {"found": True, "ticket": ticket}})
    monkeypatch.setattr("app.agent.tools.find_existing_ticket", lookup)
    proposal, result = asyncio.run(handle_aftersales_input(
        {"intent": "RETURN", "order_id": "order_a_001"}, conversation=conversation,
        user_message="请帮我再办理 order_a_001 的退货。", demo_data=data,
        now=NOW + timedelta(days=45), session_factory=object(),
    ))
    lookup.assert_awaited_once()
    assert proposal is None and result["data"]["existing_ticket"] == ticket
    assert ticket["ticket_id"] in result["data"]["reply"]


def test_unknown_new_target_cannot_reuse_a_previous_order(data):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    proposal, _ = _apply(conversation, data, "想退 order_a_001，原因是机身压耳。", intent="RETURN", order_id="order_a_001")
    assert proposal is not None
    proposal, result = _apply(conversation, data, "我要改到 order_b_001。", intent="RETURN")
    assert proposal is None and result["data"]["order_lookup_error"] == "ORDER_UNAVAILABLE"
    assert conversation.selected_order_id is None and conversation.reason is None


def test_two_explicit_targets_require_selection_even_if_model_picks_one(data):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    proposal, result = _apply(
        conversation, data, "order_a_001 和 order_a_002，我准备退货。", intent="RETURN", order_id="order_a_001",
    )
    assert proposal is None and "多笔订单" in result["data"]["reply"]
    assert conversation.selected_order_id is None


def test_explicit_order_outside_a_candidate_batch_drops_the_previous_reason(data):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    other = next(order for order in data.orders if order.id == "order_a_001").model_copy(
        update={"id": "order_a_006", "product_name": "杯子"},
    )
    data = data.model_copy(update={"orders": [*data.orders, other]})
    _apply(conversation, data, "我想退蓝牙耳机，按键太紧。", intent="RETURN", product_name="蓝牙耳机", reason="按键太紧")
    assert conversation.displayed_order_batch is not None
    proposal, result = _apply(conversation, data, "改用订单 order_a_006 继续申请退货。", intent="RETURN", order_id="order_a_006")
    assert proposal is None and "退货原因" in result["data"]["reply"]
    assert conversation.selected_order_id == "order_a_006" and conversation.reason is None


def test_reason_edit_without_a_replacement_does_not_regenerate_old_content(data):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    original, _ = _apply(conversation, data, "退 order_a_001，原因是机身压耳。", intent="RETURN", order_id="order_a_001")
    assert original is not None
    conversation.proposal = original.invalidate()
    new, result = _apply(conversation, data, "我想修改退货原因。", reason_change_requested=True)
    assert new is None and "退货原因" in result["data"]["reply"]
    assert conversation.reason is None and conversation.missing_fields == ["reason"]


@pytest.mark.parametrize(("text", "expected"), [
    ("包裹迟迟没有进展，想申请处理 order_a_004。", "包裹迟迟没有进展"),
    ("运单一直停在区域分拣，想办订单 order_a_004 的物流异常。", "一直停在区域分拣"),
    ("如果运单一直停在区域分拣，我想了解怎么办。", None),
    ("包裹一直没有进展吗？", None),
])
def test_logistics_reason_recovery_across_wording(data, text, expected):
    conversation = InMemoryConversationStore().create(current_user_id="user_a")
    _apply(conversation, data, "选择 order_a_004", intent="LOGISTICS_EXCEPTION")
    proposal, _ = _apply(conversation, data, text)
    assert conversation.reason == expected
    assert (proposal is not None) == (expected is not None)


@pytest.mark.parametrize(("message", "available"), [
    ("麻烦查看 order_b_001 的售后进度。", False),
    ("麻烦查看 order_a_001 的售后进度。", True),
    ("帮我区分 order_a_001 和 order_b_001。", True),
])
def test_protocol_failure_only_recovers_a_verified_order_refusal(data, message, available):
    settings = Settings(_env_file=None, model_name="test", model_base_url="https://example.invalid/v1", model_api_key="mock-placeholder")
    store = InMemoryConversationStore()
    conversation = store.create(current_user_id="user_a")
    trace = TurnTrace.start("test", "test")

    def respond(request):
        assert [tool["function"]["name"] for tool in json.loads(request.content)["tools"]] == ["route_question"]
        return httpx.Response(200, json={"model": "test", "choices": [{
            "finish_reason": "stop", "message": {"role": "assistant", "content": "格式不符"},
        }]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await run_conversation_turn(
                client, settings, message, store=store, conversation_id=conversation.conversation_id,
                current_user_id="user_a", demo_data=data, trace=trace, now=NOW,
            )

    if available:
        with pytest.raises(ModelResponseError):
            asyncio.run(run())
        assert trace.aftersales_status is None
    else:
        reply = asyncio.run(run())
        assert "订单不可查询" in reply and "中性笔" not in reply
        assert trace.aftersales_status == "ORDER_UNAVAILABLE" and trace.business_action == "NONE"
    assert [attempt.status for attempt in trace.model_calls] == ["FAILED", "FAILED"]
    assert not trace.tool_calls and conversation.proposal is None


def test_exact_chat_confirmation_only_views_the_existing_proposal(data):
    settings = Settings(_env_file=None, model_name="test", model_base_url="https://example.invalid/v1", model_api_key="mock-placeholder")
    store = InMemoryConversationStore()
    conversation = store.create(current_user_id="user_a")
    proposal, _ = _apply(conversation, data, "退 order_a_001，原因是压耳。", intent="RETURN", order_id="order_a_001")
    conversation.proposal = proposal
    trace = TurnTrace.start("test", "test")

    def no_model_request(request):
        pytest.fail("已有申请的明确聊天确认不应调用模型")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(no_model_request)) as client:
            return await run_conversation_turn(
                client, settings, "确认方案。", store=store, conversation_id=conversation.conversation_id,
                current_user_id="user_a", demo_data=data, trace=trace, now=NOW,
            )

    assert "等待确认" in asyncio.run(run())
    assert conversation.proposal is proposal and conversation.status == "WAITING_FOR_CONFIRMATION"
    assert trace.business_action == "VIEW_PROPOSAL" and not trace.model_calls
