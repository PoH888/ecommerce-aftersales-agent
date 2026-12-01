"""在已核对身份的测试库验证分流、方案保留和混合请求，不调用外部模型。"""

import asyncio
from argparse import ArgumentParser
import json
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import func, select, text

from app.agent import consultation_turn, persistent_turn
from app.agent.conversation import ConversationState
from app.agent.conversation_storage import conversation_to_record
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.execution_budget import TurnBudget, TurnLimitError
from app.agent.model_client import ModelResponseError, ModelRetryableError
from app.agent.order_selection import OrderSelection
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.runtime import ConversationBusyError
from app.agent.tracing import TurnTrace
from app.config import DatabaseSettings, Settings
from app.data.loader import load_demo_data
from app.db import create_db_engine, create_session_factory
from app.db_models import ConversationRecord, ExecutionRecord, ProposalRecord, TicketRecord
from scripts.check_submit_service import _prepare_case
from scripts.storage_test_support import cleanup_test_records


def _model_reply(name: str, arguments: dict) -> httpx.Response:
    """生成符合现有客户端协议的函数调用响应。"""
    return httpx.Response(200, json={
        "model": "offline-storage-check",
        "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": name + "_1", "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments, ensure_ascii=False),
            }}],
        }}],
    })


async def _check_case(factory, user_id: str, source_data, mode: str, business_type="RETURN") -> dict:
    """验证一个独立场景，使用真实数据库与原有业务服务。

    Args:
        factory: 已核对身份的测试库会话工厂。
        user_id: 本批测试专用用户编号。
        source_data: 当前项目的演示资料，供既有夹具复用政策。
        mode: 待验证的业务场景。
        business_type: 退货或物流异常申请类型。

    Returns:
        场景名称、调用次数、耗时及通过状态。

    Raises:
        AssertionError: 实际状态不符合预期。
    """
    old, data, checked_at = await _prepare_case(
        factory, current_user_id=user_id, business_type=business_type, source_data=source_data,
    )
    conversation = ConversationState(
        conversation_id=old.conversation_id, user_id=user_id,
        status="WAITING_FOR_CONFIRMATION", intent=business_type, reason=old.reason,
        order_selection=OrderSelection(old.order_id, None, 0), proposal=old,
    )
    # 测试夹具补齐 T23 的恢复上下文，让新入口从数据库读取真实的选单来源
    snapshot = conversation_to_record(conversation, current_turn_id=None)
    async with factory.begin() as session:
        row = await session.get(ConversationRecord, old.conversation_id)
        row.messages = snapshot.messages
        row.context = snapshot.context
    memory = InMemoryConversationStore()
    memory._conversations[old.conversation_id] = conversation
    question = "退货规则是什么？" if business_type == "RETURN" else "物流异常规则是什么？"
    reason = "买大了" if business_type == "RETURN" else "包裹一直没动"
    route, action, reply, action_text = "CONSULTATION", "NONE", None, None
    if mode in {"mixed", "empty_mixed", "save_failure", "finish_failure",
                "stale_after_save", "cancelled_evidence", "budget", "busy"}:
        route, action, action_text = "MIXED", "UPDATE_APPLICATION", f"把原因改成{reason}"
    elif mode == "out_of_scope":
        route, reply, question = "OUT_OF_SCOPE", "仅提供售后服务。", "今天天气怎么样"
    elif mode == "clarify":
        route, reply = "CLARIFY", "请说明要咨询还是办理。"
    elif mode == "view":
        route, action, action_text = "BUSINESS_ACTION", "VIEW_PROPOSAL", "确认这个方案"
        question = action_text
    elif mode == "cancel":
        route, action, action_text = "MIXED", "CANCEL_APPLICATION", "取消当前申请"
    if action_text is not None and route == "MIXED":
        question += action_text
    if mode == "partial":
        question += "退款多久到账？"
    if mode == "expired":
        checked_at += timedelta(minutes=15)
    if mode == "basis_changed":
        data.orders[0] = data.orders[0].model_copy(update={"version": data.orders[0].version + 1})
    async with factory.begin() as session:
        row = await session.get(ConversationRecord, old.conversation_id)
        initial_turn = row.current_turn_id
        if mode == "busy":
            row.status = "RUNNING"

    stages, queries = [], []
    evidence = {
        **asdict(old.policy), "document_type": "APPLICATION_POLICY",
        "document_version": old.policy.policy_version,
    }

    async def model(request):
        payload = json.loads(request.content)
        names = [tool["function"]["name"] for tool in payload["tools"]]
        stages.append(names[0])
        if names == ["route_question"]:
            if mode == "route_fault":
                return httpx.Response(503, json={"error": "offline failure"})
            return _model_reply("route_question", {
                "route": route, "action": action, "business_type": business_type,
                "action_text": action_text, "reply": reply,
            })
        if names == ["assess_evidence"]:
            if mode == "cancelled_evidence":
                raise asyncio.CancelledError()
            if action == "UPDATE_APPLICATION":
                assert conversation.proposal.status == "INVALIDATED"
                async with factory() as session:
                    assert (await session.get(ProposalRecord, old.proposal_id)).status == "INVALIDATED"
            points = [{
                "question": question.split("？")[0] + "？",
                "has_sufficient_evidence": True, "answer": old.policy.content,
                "citations": [{"clause_id": old.policy.policy_clause_id, "quote": old.policy.content}],
            }]
            if mode == "partial":
                points.append({"question": "退款多久到账？", "has_sufficient_evidence": False, "answer": None, "citations": []})
            if mode == "bad_citation":
                points[0]["citations"][0]["clause_id"] = "not-retrieved"
            return _model_reply("assess_evidence", {"points": points})
        assert names == ["collect_aftersales_input"]
        return _model_reply("collect_aftersales_input", {"intent": business_type, "reason": reason})

    async def search(name, arguments, **kwargs):
        assert name == "search_policy"
        assert arguments["query"] == question
        queries.append(arguments)
        if mode in {"empty", "empty_mixed", "search_fault"}:
            code = "POLICY_SEARCH_FAILED" if mode == "search_fault" else "NO_POLICY_MATCH"
            return {"ok": False, "error": {"code": code, "message": "离线检索结果"}}
        return {"ok": True, "data": {"matches": [evidence]}}

    real_save = persistent_turn.save_proposal
    real_finish = persistent_turn.finish_conversation_turn

    async def save(*args, **kwargs):
        if mode == "save_failure":
            raise RuntimeError("injected save failure")
        result = await real_save(*args, **kwargs)
        if mode == "stale_after_save":
            data.orders[0] = data.orders[0].model_copy(update={"version": data.orders[0].version + 1})
        return result

    async def finish(*args, **kwargs):
        if mode == "finish_failure" and kwargs["trace"].status != "FAILED":
            raise RuntimeError("injected finish failure")
        return await real_finish(*args, **kwargs)

    settings = Settings(
        _env_file=None, model_name="offline-storage-check",
        model_base_url="https://example.invalid/v1", model_api_key="placeholder",
        max_model_calls=2 if mode == "budget" else 6,
    )
    trace = TurnTrace.start(settings.model_name, ROUTED_TURN_PROMPT_SNAPSHOT)
    expected_error = {
        "route_fault": ModelRetryableError, "search_fault": consultation_turn.ConsultationSearchError,
        "bad_citation": ModelResponseError, "save_failure": RuntimeError,
        "finish_failure": RuntimeError, "cancelled_evidence": asyncio.CancelledError,
        "budget": TurnLimitError, "busy": ConversationBusyError,
    }.get(mode)
    error = None
    started = perf_counter()
    async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
        with ExitStack() as stack:
            stack.enter_context(patch.object(consultation_turn, "execute_tool", search))
            stack.enter_context(patch.object(persistent_turn, "save_proposal", save))
            stack.enter_context(patch.object(persistent_turn, "finish_conversation_turn", finish))
            try:
                answer = await persistent_turn.run_persistent_conversation_turn(
                    client, settings, question, session_factory=factory,
                    store=memory, conversation_id=old.conversation_id, current_user_id=user_id,
                    demo_data=data, trace=trace, now=checked_at,
                )
            except BaseException as caught:
                if expected_error is None or not isinstance(caught, expected_error):
                    raise
                error = caught
    assert (error is not None) == (expected_error is not None)
    if expected_error is None:
        assert conversation.messages[-1]["content"] == answer
        assert sum(item.get("role") == "user" for item in conversation.messages) == 1
        if route == "MIXED":
            assert old.policy.content in answer or mode == "empty_mixed"
        if mode == "partial":
            assert trace.evidence_status == "PARTIAL" and "无法确定" in answer
        if mode == "stale_after_save":
            assert answer.endswith("当前方案已失效，请重新发起申请。")
    assert [event.call_number for event in trace.model_calls] == list(range(1, len(trace.model_calls) + 1))
    assert [event.call_number for event in trace.tool_calls] == list(range(1, len(trace.tool_calls) + 1))
    if mode == "empty":
        assert stages == ["route_question"] and trace.evidence_status == "NONE"
    if mode == "budget":
        assert len(trace.model_calls) == 2 and "collect_aftersales_input" not in stages

    changed = action == "UPDATE_APPLICATION" and mode != "busy"
    expected_old = "INVALIDATED" if changed or mode in {"cancel", "expired", "basis_changed"} else "WAITING_FOR_CONFIRMATION"
    expected_db = (
        "RUNNING" if mode == "busy" else "FAILED" if expected_error is not None
        else "IDLE" if mode in {"cancel", "expired", "basis_changed", "stale_after_save"}
        else "WAITING_FOR_CONFIRMATION"
    )
    async with factory() as session:
        stored_old = await session.get(ProposalRecord, old.proposal_id)
        stored_conversation = await session.get(ConversationRecord, old.conversation_id)
        assert stored_old.status == expected_old, (mode, stored_old.status)
        assert stored_old.expires_at == old.expires_at
        assert stored_conversation.status == expected_db, (mode, stored_conversation.status)
        assert stored_conversation.current_turn_id == (
            initial_turn if mode == "busy" else trace.turn_id
        )
        if mode != "busy":
            execution = await session.get(ExecutionRecord, trace.turn_id)
            assert execution.status == ("FAILED" if expected_error is not None else "SUCCEEDED")
            assert execution.summary == trace.model_dump(mode="json")
        waiting = list(await session.scalars(select(ProposalRecord).where(
            ProposalRecord.conversation_id == old.conversation_id,
            ProposalRecord.status == "WAITING_FOR_CONFIRMATION",
        )))
        assert len(waiting) == (
            1 if expected_old == "WAITING_FOR_CONFIRMATION"
            or expected_db == "WAITING_FOR_CONFIRMATION" else 0
        )
        assert (await session.scalar(select(func.count()).select_from(TicketRecord).where(
            TicketRecord.user_id == user_id))) == 0
        assert (await session.scalar(select(func.count()).select_from(ExecutionRecord).where(
            ExecutionRecord.user_id == user_id, ExecutionRecord.phase == "SUBMIT"))) == 0
    return {
        "case": mode + ":" + business_type, "passed": True,
        "model_calls": len(trace.model_calls), "tool_calls": len(trace.tool_calls),
        "duration_ms": round((perf_counter() - started) * 1000, 3),
    }


async def _check_live_path(factory, user_id: str, source_data) -> dict:
    """验证真实模型、检索、资格服务和测试库保存组成的完整混合请求。

    Args:
        factory: 已核对身份的测试库会话工厂。
        user_id: 本次测试专用用户编号。
        source_data: 提供当前政策的演示资料快照。

    Returns:
        实际分流、证据状态、调用开销及保存结果。
    """
    old, data, checked_at = await _prepare_case(
        factory, current_user_id=user_id, business_type="RETURN", source_data=source_data,
    )
    conversation = ConversationState(
        conversation_id=old.conversation_id, user_id=user_id,
        status="WAITING_FOR_CONFIRMATION", intent="RETURN", reason=old.reason,
        order_selection=OrderSelection(old.order_id, None, 0), proposal=old,
    )
    snapshot = conversation_to_record(conversation, current_turn_id=None)
    async with factory.begin() as session:
        row = await session.get(ConversationRecord, old.conversation_id)
        row.messages = snapshot.messages
        row.context = snapshot.context
    memory = InMemoryConversationStore()
    memory._conversations[old.conversation_id] = conversation
    settings = Settings()
    trace = TurnTrace.start(settings.model_name, ROUTED_TURN_PROMPT_SNAPSHOT)
    question = "方案有效多久？把申请原因改成买大了。"
    started = perf_counter()
    async with httpx.AsyncClient() as client:
        answer = await persistent_turn.run_persistent_conversation_turn(
            client, settings, question, session_factory=factory, store=memory,
            conversation_id=old.conversation_id, current_user_id=user_id,
            demo_data=data, trace=trace, now=checked_at,
        )
    new = conversation.proposal
    assert trace.question_route == "MIXED" and trace.business_action == "UPDATE_APPLICATION"
    assert trace.evidence_status == "FULL"
    assert new is not None and new.proposal_id != old.proposal_id and new.reason == "买大了"
    assert conversation.messages[-1]["content"] == answer
    assert conversation.messages[-2]["content"] == question
    async with factory() as session:
        assert (await session.get(ProposalRecord, old.proposal_id)).status == "INVALIDATED"
        saved = await session.get(ProposalRecord, new.proposal_id)
        assert saved.status == "WAITING_FOR_CONFIRMATION" and saved.reason == "买大了"
        assert (await session.get(ConversationRecord, old.conversation_id)).status == "WAITING_FOR_CONFIRMATION"
        assert (await session.scalar(select(func.count()).select_from(TicketRecord).where(
            TicketRecord.user_id == user_id))) == 0
    return {
        "case": "live_mixed_full_path", "passed": True, "model": settings.model_name,
        "question": question, "answer": answer, "prompt_version": trace.prompt_version,
        "model_calls": len(trace.model_calls), "tool_calls": len(trace.tool_calls),
        "duration_ms": round((perf_counter() - started) * 1000, 3),
        "proposal_saved": True, "ticket_created": False,
    }


async def run_checks(*, live: bool = False) -> list[dict]:
    """核对测试库身份，执行独立场景，并只清理本批测试用户的数据。

    Args:
        live: True表示额外连接现有模型服务，仅验证一条完整混合请求。

    Returns:
        全部通过场景的结果列表。

    Raises:
        PermissionError: 实际数据库或角色不属于测试环境。
        AssertionError: 任一业务验收不通过。
    """
    run_id = uuid4()
    user_id = f"t18-test-{run_id.hex}"
    engine = create_db_engine(DatabaseSettings(), target="test")
    factory = create_session_factory(engine)
    verified = False
    results = []
    try:
        async with factory() as session:
            identity = await session.execute(text("SELECT current_database(), current_user"))
            if tuple(identity.one()) != ("aftersales_test", "aftersales_test"):
                raise PermissionError("只允许在已核对身份的测试库验收。")
            verified = True
        source = load_demo_data()
        if live:
            return [await _check_live_path(factory, user_id, source)]
        for mode in (
            "out_of_scope", "clarify", "consult", "partial", "empty", "view",
            "cancel", "mixed", "empty_mixed", "expired", "basis_changed",
            "route_fault", "search_fault", "bad_citation", "save_failure",
            "finish_failure", "stale_after_save", "cancelled_evidence", "budget", "busy",
        ):
            results.append(await _check_case(factory, user_id, source, mode))
        results.append(await _check_case(factory, user_id, source, "mixed", "LOGISTICS_EXCEPTION"))
    finally:
        try:
            if verified:
                async with factory.begin() as session:
                    await cleanup_test_records(session, run_id=run_id)
        finally:
            await engine.dispose()
    return results


def main() -> int:
    """运行真实存储验收并保存不含凭证的报告。

    Returns:
        全部通过返回0，否则返回1。
    """
    parser = ArgumentParser(description="验证意图分流与方案持久化，仅连接测试库。")
    parser.add_argument("--live", action="store_true", help="使用现有真实模型验证一条完整混合请求")
    args = parser.parse_args()
    report = {"checked_at": datetime.now(UTC).isoformat(), "external_model": args.live}
    try:
        report["cases"] = asyncio.run(run_checks(live=args.live))
        report["passed"] = True
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__)
        if isinstance(error, AssertionError):
            report["assertion"] = str(error)
    filename = "question_routing_storage_live_20261202.json" if args.live else "question_routing_storage_20261202.json"
    target = Path(__file__).resolve().parents[1] / "evaluation" / filename
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
