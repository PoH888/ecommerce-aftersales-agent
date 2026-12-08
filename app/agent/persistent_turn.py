import asyncio
from collections.abc import Coroutine
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, TypeVar
from uuid import UUID

import httpx
from opentelemetry.trace import Span, format_trace_id
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.aftersales_turn import handle_aftersales_follow_up, handle_aftersales_input
from app.agent.consultation_turn import answer_consultation
from app.agent.conversation import ConversationState, ConversationStatus
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.execution_budget import TurnBudget, TurnLimitError
from app.agent.model_client import ModelTimeoutError
from app.agent.order_selection import OrderCandidateChoice
from app.agent.planning import is_task_follow_up
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.question_routing import classify_question_for_turn
from app.agent.runtime import ConversationBusyError, _await_tool_result, run_agent_turn
from app.agent.telemetry import mark_span_error, proposal_trace_ref, start_agent_span
from app.agent.tracing import TurnTrace
from app.config import Settings
from app.data.loader import DemoData
from app.services.conversation_service import load_conversation
from app.services.conversation_turn_service import (
    begin_conversation_turn,
    finish_conversation_turn,
)
from app.services.proposal_service import (
    begin_application_change,
    cancel_application,
    ensure_application_conversation,
    get_active_proposal,
    save_proposal,
)


# 保留写事务结果的实际类型，调用方可分别处理会话快照和布尔结果
_TransactionResult = TypeVar("_TransactionResult")


async def _await_transaction(
    operation: Coroutine[Any, Any, _TransactionResult],
) -> tuple[_TransactionResult, asyncio.CancelledError | None]:
    """等待写事务给出确定结果，再交回期间收到的取消请求。

    Args:
        operation: 本轮需要确认提交或回滚结果的数据库操作。

    Returns:
        操作结果和可选取消异常，调用方先同步处理归属与已提交变更，再传播取消。

    Raises:
        Exception: 数据库操作自身失败时原样传回。
    """
    # 取消不能丢弃可能已提交的结果，否则无法判断该保留成功还是进行失败收尾
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task), None
    except asyncio.CancelledError as error:
        return await task, error


def _copy_conversation_content(
    target: ConversationState,
    source: ConversationState,
) -> None:
    """将已确认的会话内容复制到本地缓存。

    Args:
        target: 终端持有的原会话对象，供下一轮读取。
        source: 数据库恢复或本轮完成后的独立快照。
    """
    # 同步申请字段和不可变的选单、方案对象，保留会话身份和外层管理的运行状态
    target.intent = source.intent
    target.reason = source.reason
    target.order_selection = source.order_selection
    target.displayed_order_batch = source.displayed_order_batch
    target.proposal = source.proposal
    target.pending_task = source.pending_task

    # 深复制嵌套列表，同时保留原列表引用，避免未完成副本连带修改真实会话
    target.messages[:] = deepcopy(source.messages)
    target.candidate_orders[:] = deepcopy(source.candidate_orders)
    target.missing_fields[:] = source.missing_fields


async def run_persistent_conversation_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str | None,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
    demo_data: DemoData,
    trace: TurnTrace | None = None,
    now: datetime | None = None,
    client_message_id: UUID | None = None,
    candidate_choice: OrderCandidateChoice | None = None,
) -> str:
    """执行一轮 Agent，统一持久化消息、处理状态和执行摘要。

    Args:
        client: 本轮模型请求使用的 HTTP 客户端。
        settings: 模型配置和整轮调用预算。
        user_message: 用户本轮原文。候选按钮使用服务端生成的选单文本。
        session_factory: 为每次业务操作创建独立数据库事务的工厂。
        store: 当前终端或网页请求的会话缓存，数据库决定实际处理归属。
        conversation_id: 本轮所属会话编号。
        current_user_id: 程序确认的业务用户编号。
        demo_data: 当前已校验的资料，恢复旧方案和继续处理前均用于复核。
        trace: 可选执行记录，省略时由本入口创建并完成记录。
        now: 带时区的业务检查时间，None 表示使用当前 UTC 时间。
        client_message_id: 网页消息 UUID，用于在数据库中识别重试。
        candidate_choice: 网页明确选择的候选批次与订单。

    Returns:
        本轮已持久化的答复，缓存中的会话同步到本轮最终状态。

    Raises:
        ConversationNotFoundError: 找不到当前用户可访问的会话。
        ConversationBusyError: 当前会话已在处理，本次未启动模型。
        DuplicateClientMessageError: 原消息已经登记，重试可读取原轮次。
        CandidateSelectionUnavailableError: 页面提交的候选已不可选。
        ValueError: 输入、时间、快照或轮次状态不符合要求。
        SQLAlchemyError: 数据库存取或提交失败。
        ModelRequestError: 模型请求失败。
        ModelResponseError: 模型响应不合法。
        ConsultationSearchError: 咨询检索失败。
        TurnLimitError: 模型次数或时间预算用尽。
        CancelledError: 任务被取消，已登记轮次会尝试保存失败状态。
    """
    # 检查本地会话属于谁；无权访问时不创建任何数据库记录
    conversation = store.get(conversation_id, current_user_id=current_user_id)
    # 网页重试要在数据库内先查重。终端保留本地忙碌检查。
    if client_message_id is None and conversation.status == "RUNNING":
        raise ConversationBusyError("该会话正在处理，请稍后再试。")
    if candidate_choice is not None:
        # 候选按钮已经明确表达要选的订单，统一生成可追溯的历史消息。
        user_message = f"选择 {candidate_choice.order_id}"
    if user_message is None or not user_message.strip():
        raise ValueError("用户问题不能为空。")
    if now is not None and now.utcoffset() is None:
        raise ValueError("业务时间必须带时区。")
    if demo_data is None:
        raise ValueError("持久化处理需要有效的售后资料。")

    # 网页请求必须使用已经创建的会话，只有终端旧入口需要首次入库快照。
    initial_state = None
    if client_message_id is None:
        initial_state = replace(
            conversation,
            messages=deepcopy(conversation.messages),
            candidate_orders=deepcopy(conversation.candidate_orders),
            missing_fields=conversation.missing_fields.copy(),
        )
    previous_status = conversation.status
    trace = trace if trace is not None else TurnTrace.start(
        settings.model_name, ROUTED_TURN_PROMPT_SNAPSHOT,
    )
    budget = TurnBudget.create(settings)
    # 只有取得数据库轮次的请求才允许失败收尾；申请修改失败时还需作废方案
    owns_turn = False
    application_changed = False
    turn_completed = False
    span_stack = ExitStack()
    turn_span: Span | None = None
    conversation.status = "RUNNING"

    try:
        # 支持原有内存创建调用首次入库；已有会话只核对归属，不覆盖数据库上下文
        if initial_state is not None:
            await _await_tool_result(
                ensure_application_conversation(
                    session_factory,
                    current_user_id=current_user_id,
                    conversation_id=conversation_id,
                    conversation_state=initial_state,
                ),
                deadline=budget.deadline,
            )
        # 所有路线在分类前统一登记，分类失败和纯咨询也有明确的执行记录
        registration_started = perf_counter()
        started, cancellation = await _await_transaction(
            begin_conversation_turn(
                session_factory,
                conversation_id=conversation_id,
                current_user_id=current_user_id,
                trace=trace,
                client_message_id=client_message_id,
                candidate_choice=candidate_choice,
                demo_data=demo_data,
            ),
        )
        if started is None:
            if cancellation is not None:
                raise cancellation
            raise ConversationBusyError("该会话正在处理，请稍后再试。")
        owns_turn = True
        turn_span = span_stack.enter_context(start_agent_span("agent.turn"))
        turn_span.set_attribute("agent.run_id", trace.turn_id)
        turn_span.set_attribute("langfuse.observation.metadata.run_id", trace.turn_id)
        turn_span.add_event("turn.registered", {
            "agent.execution_status": "RUNNING",
            "db.duration_ms": (perf_counter() - registration_started) * 1000,
        })

        span_context = turn_span.get_span_context()
        if span_context.is_valid and turn_span.is_recording():
            trace.trace_id = format_trace_id(span_context.trace_id)
        previous_status = started.status
        _copy_conversation_content(conversation, started)
        if cancellation is not None:
            raise cancellation

        # 使用当前资料重新核查历史方案，不把内存旧对象直接当作提交资格
        with start_agent_span("db.conversation.load"):
            restored = await _await_tool_result(
                load_conversation(
                    session_factory,
                    conversation_id=conversation_id,
                    current_user_id=current_user_id,
                    demo_data=demo_data,
                    now=now,
                ),
                deadline=budget.deadline,
            )
        _copy_conversation_content(conversation, restored)
        draft = replace(
            conversation,
            status="RUNNING",
            messages=deepcopy(conversation.messages),
            candidate_orders=deepcopy(conversation.candidate_orders),
            missing_fields=conversation.missing_fields.copy(),
        )
        if draft.pending_task is not None and (
            candidate_choice is not None or not is_task_follow_up(user_message, draft.pending_task)
        ):
            conversation.pending_task = None
            draft.pending_task = None

        # 页面候选选择是明确的业务操作，直接进入售后处理，避免模型重新猜意图。
        decision = None
        if candidate_choice is None:
            with start_agent_span("agent.route"):
                decision = await classify_question_for_turn(
                    client, settings, user_message,
                    conversation=draft, budget=budget, trace=trace, demo_data=demo_data,
                )
        action = decision.action if decision is not None else "UPDATE_APPLICATION"

        async def begin_change() -> None:
            nonlocal application_changed
            # 复用已登记轮次；旧方案作废先提交，后续处理失败也不能恢复其资格
            budget.check_deadline()
            with start_agent_span("db.application.change") as db_span:
                accepted, cancellation = await _await_transaction(
                    begin_application_change(
                        session_factory,
                        current_user_id=current_user_id,
                        conversation_id=conversation_id,
                        turn_id=trace.turn_id,
                        turn_registered=True,
                    ),
                )
                db_span.set_attribute("db.accepted", accepted)
            if not accepted:
                raise ValueError("本轮已结束或被替换，不能修改申请。")
            application_changed = True
            conversation.invalidate_proposal()
            draft.invalidate_proposal()
            if cancellation is not None:
                raise cancellation

        if action == "UPDATE_APPLICATION":
            await begin_change()

        answer = decision.reply if decision is not None else None
        if decision is not None and decision.needs_retrieval:
            with start_agent_span("agent.consultation"):
                _, answer = await answer_consultation(
                    client, settings, user_message,
                    decision=decision, current_user_id=current_user_id,
                    demo_data=demo_data, budget=budget, trace=trace,
                )

        if action == "CANCEL_APPLICATION":
            budget.check_deadline()
            with start_agent_span("db.application.cancel") as db_span:
                accepted, cancellation = await _await_transaction(
                    cancel_application(
                        session_factory,
                        current_user_id=current_user_id,
                        conversation_id=conversation_id,
                        expected_turn_id=trace.turn_id,
                    ),
                )
                db_span.set_attribute("db.accepted", accepted)
            if not accepted:
                raise ValueError("本轮已结束或被替换，不能取消申请。")
            # 取消已提交，立即同步失败时使用的真实会话，后续异常不能复原旧申请
            handle_aftersales_follow_up(conversation, "取消申请", now=now)
            conversation.candidate_orders.clear()
            conversation.status = "RUNNING"
            if cancellation is not None:
                raise cancellation

        consultation_reply = answer
        if candidate_choice is not None:
            # 复用同一套订单归属、资格与政策检查，直接处理按钮指定的订单。
            draft.proposal, result = await _await_tool_result(
                handle_aftersales_input(
                    {"order_id": candidate_choice.order_id},
                    conversation=draft, user_message=user_message,
                    demo_data=demo_data, session_factory=session_factory, now=now,
                ),
                deadline=budget.deadline,
            )
            trace.record_aftersales_result(result)
            answer = result["data"]["reply"] if result["ok"] else result["error"]["message"]
            draft.messages.extend([
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": answer},
            ])
        elif action != "NONE":
            business_reply = await run_agent_turn(
                client, settings, user_message,
                current_user_id=current_user_id, demo_data=demo_data,
                session_factory=session_factory, trace=trace,
                conversation=draft, now=now, budget=budget,
                business_action=action,
                before_application_change=begin_change,
            )
            answer = (
                f"{consultation_reply}\n\n{business_reply}"
                if consultation_reply is not None else business_reply
            )
            draft.messages[-1]["content"] = answer
            if action == "CANCEL_APPLICATION":
                draft.candidate_orders.clear()
        else:
            if answer is None:
                raise RuntimeError("当前分流结果缺少应有答复。")
            draft.messages.extend([
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": answer},
            ])
        budget.check_deadline()

        # 只有明确修改申请生成的新方案才保存，咨询不能重复保存或作废原方案
        proposal = draft.proposal
        if (
            application_changed
            and proposal is not None
            and proposal.status == "WAITING_FOR_CONFIRMATION"
        ):
            with start_agent_span("db.proposal.save") as db_span:
                draft.proposal = await _await_tool_result(
                    save_proposal(
                        session_factory,
                        current_user_id=current_user_id,
                        expected_turn_id=trace.turn_id,
                        proposal=proposal,
                        conversation_state=draft,
                        now=now,
                    ),
                    deadline=budget.deadline,
                )
                db_span.set_attribute("db.saved", True)
            # 方案和恢复快照已一起入库，再按当前依据核查实际可展示的内容
            active_proposal = await _await_tool_result(
                get_active_proposal(
                    session_factory,
                    current_user_id=current_user_id,
                    proposal_id=proposal.proposal_id,
                    expected_conversation_id=conversation_id,
                    demo_data=demo_data,
                    now=now,
                ),
                deadline=budget.deadline,
            )
            if active_proposal is None:
                draft.invalidate_proposal()
                business_reply = "当前方案已失效，请重新发起申请。"
                answer = (
                    f"{consultation_reply}\n\n{business_reply}"
                    if consultation_reply is not None else business_reply
                )
                draft.messages[-1]["content"] = answer
            else:
                draft.proposal = active_proposal

        # 会话状态描述下一步等待什么；执行状态描述本轮是否正常完成
        checked_at = datetime.now(UTC) if now is None else now
        end_status: ConversationStatus
        if draft.proposal is not None and draft.proposal.is_active(now=checked_at):
            end_status = "WAITING_FOR_CONFIRMATION"
        elif draft.missing_fields or draft.pending_task is not None:
            end_status = "WAITING_FOR_INPUT"
        else:
            end_status = "IDLE"
        draft.status = end_status
        budget.check_deadline()

        # 先完成执行副本，数据库提交成功后再同步真实 trace，保存失败仍能正确记为失败
        completed_trace = trace.model_copy(deep=True)
        completed_trace.finish()
        # 直接等待轮末事务结束，避免模型预算在提交中途取消而无法确认保存结果
        with start_agent_span("db.turn.finish") as db_span:
            finished, cancellation = await _await_transaction(
                finish_conversation_turn(
                    session_factory,
                    conversation=draft,
                    current_user_id=current_user_id,
                    trace=completed_trace,
                ),
            )
            db_span.set_attribute("db.saved", finished)
        if not finished:
            raise ValueError("本轮已结束或被替换，不能更新处理结果。")
        owns_turn = False
        turn_completed = True
        trace.status = completed_trace.status
        trace.finished_at = completed_trace.finished_at
        trace.duration_ms = completed_trace.duration_ms
        trace.error_type = completed_trace.error_type
        _copy_conversation_content(conversation, draft)
        conversation.status = end_status
        turn_span.set_attribute("agent.execution_status", trace.status)
        turn_span.set_attribute("agent.conversation_status", end_status)
        if end_status == "WAITING_FOR_CONFIRMATION" and draft.proposal is not None:
            turn_span.set_attribute(
                "langfuse.observation.metadata.proposal_ref",
                proposal_trace_ref(draft.proposal.proposal_id),
            )
            turn_span.add_event("proposal.waiting_for_confirmation")
        if cancellation is not None:
            raise cancellation

    except BaseException as error:
        # 完成事务已提交时保留成功历史，取消只影响本次响应交付，不再改写执行结果
        if turn_completed:
            raise
        trace.finish(error)
        if turn_span is not None:
            mark_span_error(turn_span, error)
            turn_span.set_attribute("agent.execution_status", trace.status)
            turn_span.set_attribute("agent.conversation_status", "FAILED")
            is_timeout = isinstance(error, (TimeoutError, ModelTimeoutError)) or (
                isinstance(error, TurnLimitError)
                and (
                    isinstance(error.__cause__, TimeoutError)
                    or asyncio.get_running_loop().time() >= budget.deadline
                )
            )
            turn_span.set_attribute("agent.timeout", is_timeout)
        if owns_turn:
            # 只保存完整历史和已提交的业务变更，不把未完成的模型副本写回
            conversation.status = "FAILED"
            try:
                with start_agent_span("db.turn.fail") as db_span:
                    saved = await finish_conversation_turn(
                        session_factory,
                        conversation=conversation,
                        current_user_id=current_user_id,
                        trace=trace,
                        invalidate_proposals=application_changed,
                    )
                    db_span.set_attribute("db.saved", saved)
            except Exception as finish_error:
                # 收尾失败时保留原异常，数据库遗留状态由下次启动恢复
                error.add_note(f"数据库收尾失败（{type(finish_error).__name__}）。")
        else:
            # 未取得本轮处理权时保留进入前的状态，不能覆盖其他请求的处理结果
            conversation.status = previous_status
        raise
    finally:
        if turn_span is not None:
            turn_span.set_attribute("agent.model_attempts", len(trace.model_calls))
            if trace.question_route is not None:
                turn_span.set_attribute("agent.question_route", trace.question_route)
            if trace.business_action is not None:
                turn_span.set_attribute("agent.business_action", trace.business_action)
            if trace.aftersales_status is not None:
                turn_span.set_attribute("agent.aftersales_status", trace.aftersales_status)
        span_stack.close()

    # 数据库确认提交后才发布最终上下文与答复，后续轮次可以继续使用
    return answer
