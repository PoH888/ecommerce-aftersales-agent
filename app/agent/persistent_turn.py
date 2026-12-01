from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.aftersales_turn import handle_aftersales_follow_up
from app.agent.consultation_turn import answer_consultation
from app.agent.execution_budget import TurnBudget
from app.agent.question_routing import classify_question_for_turn
from app.agent.conversation import ConversationState, ConversationStatus
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.runtime import ConversationBusyError, _await_tool_result, run_agent_turn
from app.agent.tracing import TurnTrace
from app.config import Settings
from app.data.loader import DemoData
from app.services.proposal_service import (
    begin_application_change,
    cancel_application,
    ensure_application_conversation,
    finish_application_turn,
    get_active_proposal,
    save_proposal,
)


def _copy_conversation_content(
    target: ConversationState,
    source: ConversationState,
) -> None:
    """将已完成的申请内容写回真实会话。

    Args:
        target: 存储中供后续轮次和终端读取的原会话对象。
        source: 本轮处理使用的临时副本，提供已经完成的申请内容。
    """
    # 同步申请类型、原因和订单选择，供下一轮继续处理
    target.intent = source.intent
    target.reason = source.reason
    target.order_selection = source.order_selection

    # 同步用户实际使用的候选批次和方案快照
    target.displayed_order_batch = source.displayed_order_batch
    target.proposal = source.proposal

    # 用切片更新列表，保留原列表对象，避免其他调用方持有过期引用
    target.messages[:] = source.messages
    target.candidate_orders[:] = source.candidate_orders
    target.missing_fields[:] = source.missing_fields

    # 会话编号、用户归属和运行状态由外层入口管理


async def run_persistent_conversation_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
    demo_data: DemoData,
    trace: TurnTrace | None = None,
    now: datetime | None = None,
) -> str:
    """执行一轮 Agent，并将方案流程接入数据库。

    Args:
        client: 本轮模型请求使用的 HTTP 客户端。
        settings: 模型配置和本轮调用预算。
        user_message: 用户本轮原文，用于直接操作或模型信息提取。
        session_factory: 为各次业务操作创建独立数据库事务的工厂。
        store: 保存当前进程会话上下文的内存存储。
        conversation_id: 本轮所属的会话编号。
        current_user_id: 程序确认的当前用户编号。
        demo_data: 本次运行使用的已校验资料快照，处理期间保持内容不变。
        trace: 可选执行记录，其 turn_id 同时作为数据库轮次编号。
        now: 带时区的业务时间。None 表示各检查处使用当前 UTC 时间。

    Returns:
        本轮可展示的答复。成功保存的新方案会从数据库重新读取，
        并通过真实会话的 proposal 字段交给终端展示。

    Raises:
        ConversationNotFoundError: 内存中找不到当前用户的会话。
        ConversationBusyError: 内存或数据库中的会话正在处理。
        LookupError: 数据库中找不到当前用户有权访问的会话。
        ValueError: 问题为空白、时间缺少时区、资料不可用，
            或本轮已经结束或被替换。
        TypeError: 工具消息或已保存方案无法正确转换。
        SQLAlchemyError: 数据库操作失败。
        ModelRequestError: 模型请求失败。
        ModelResponseError: 模型返回的数据不合法。
        ConsultationSearchError: 咨询检索发生来源、版本或服务故障。
        TurnLimitError: 本轮次数或时间预算用尽。
        CancelledError: 本轮任务被取消。
    """
    # 先检查会话归属，避免为其他用户的内存会话创建数据库记录
    conversation = store.get(
        conversation_id,
        current_user_id=current_user_id,
    )

    # 检查当前进程是否已有一轮正在处理，忙碌时保留原状态
    if conversation.status == "RUNNING":
        raise ConversationBusyError("该会话正在处理，请稍后再试。")

    # 在作废旧方案前检查输入，空白消息不能改变已有申请
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")

    # 检查业务时间是否带时区，避免使用本机时区猜测有效期
    if now is not None and now.utcoffset() is None:
        raise ValueError("业务时间必须带时区。")

    # 持久化入口需要当前资料来重新核对已保存方案，缺失时停止处理
    if demo_data is None:
        raise ValueError("持久化处理需要有效的售后资料。")

    # 保存进入前的状态，数据库拒绝忙碌请求时用于恢复本地状态
    previous_status = conversation.status

    # 本轮先修改副本，列表分别复制，避免保存失败时写入未完成的答复或候选
    draft = replace(
        conversation,
        status="RUNNING",
        messages=conversation.messages.copy(),
        candidate_orders=conversation.candidate_orders.copy(),
        missing_fields=conversation.missing_fields.copy(),
    )

    # 有执行记录时沿用其编号，否则为本轮生成独立编号
    turn_id = trace.turn_id if trace is not None else uuid4().hex

    budget = TurnBudget.create(settings)

    # 标记本轮是否接管数据库会话，只有接管成功后才允许失败收尾
    owns_turn = False
    # 标记数据库轮次是否已完成，用于保留已保存方案的查询入口
    turn_completed = False
    # 标记本轮是否保存了新方案，只有新方案需要在轮末重新读取
    proposal_saved = False

    # 在第一次 await 前占用本地会话，防止同一进程重复启动本轮
    conversation.status = "RUNNING"
    try:
        # 首次处理时登记会话，已有记录则保留原内容并核对归属
        await _await_tool_result(
            ensure_application_conversation(
                session_factory,
                current_user_id=current_user_id,
                conversation_id=conversation_id,
            ),
            deadline=budget.deadline,
        )
        decision = await classify_question_for_turn(
            client, settings, user_message,
            conversation=draft, budget=budget, trace=trace,
        )

        if decision.action == "UPDATE_APPLICATION":
            # 只有明确修改才接管数据库轮次。作废先提交，后续咨询失败也不能确认旧方案。
            accepted = await _await_tool_result(
                begin_application_change(
                    session_factory,
                    current_user_id=current_user_id,
                    conversation_id=conversation_id,
                    turn_id=turn_id,
                ),
                deadline=budget.deadline,
            )
            if not accepted:
                raise ConversationBusyError("该会话正在处理，请稍后再试。")
            owns_turn = True
            conversation.invalidate_proposal()
            draft.invalidate_proposal()

        answer = decision.reply
        if decision.needs_retrieval:
            _, answer = await answer_consultation(
                client, settings, user_message,
                decision=decision, current_user_id=current_user_id,
                demo_data=demo_data, budget=budget, trace=trace,
            )

        if decision.action == "CANCEL_APPLICATION":
            accepted = await _await_tool_result(
                cancel_application(
                    session_factory,
                    current_user_id=current_user_id,
                    conversation_id=conversation_id,
                ),
                deadline=budget.deadline,
            )
            if not accepted:
                raise ConversationBusyError("该会话正在处理，请稍后再试。")
            # 取消已提交，立即同步真实会话；后续失败也不能继续使用原申请。
            handle_aftersales_follow_up(conversation, "取消申请", now=now)
        elif not owns_turn and draft.proposal is not None:
            proposal = draft.proposal
            active_proposal = await _await_tool_result(
                get_active_proposal(
                    session_factory,
                    current_user_id=current_user_id,
                    proposal_id=proposal.proposal_id,
                    demo_data=demo_data,
                    now=now,
                ),
                deadline=budget.deadline,
            )
            draft.proposal = (
                active_proposal if active_proposal is not None else proposal.invalidate()
            )
            conversation.proposal = draft.proposal

        consultation_reply = answer
        if decision.action != "NONE":
            business_reply = await run_agent_turn(
                client, settings, user_message,
                current_user_id=current_user_id, demo_data=demo_data,
                session_factory=session_factory, trace=trace,
                conversation=draft, now=now, budget=budget,
                business_action=decision.action,
            )
            answer = (
                f"{consultation_reply}\n\n{business_reply}"
                if consultation_reply is not None else business_reply
            )
            draft.messages[-1]["content"] = answer
        else:
            if answer is None:
                raise RuntimeError("当前分流结果缺少应有答复。")
            draft.messages.extend([
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": answer},
            ])
        budget.check_deadline()

        # 本轮生成待确认方案时，先保存；保存失败则不把副本写回真实会话
        proposal = draft.proposal
        if (
            owns_turn
            and proposal is not None
            and proposal.status == "WAITING_FOR_CONFIRMATION"
        ):
            draft.proposal = await _await_tool_result(
                save_proposal(
                    session_factory,
                    current_user_id=current_user_id,
                    expected_turn_id=turn_id,
                    proposal=proposal,
                    now=now,
                ),
                deadline=budget.deadline,
            )
            proposal_saved = True

        # 根据本轮内容确定结束状态，保留现有等待补充和等待确认的含义
        checked_at = datetime.now(UTC) if now is None else now
        proposal = draft.proposal
        end_status: ConversationStatus
        if proposal is not None and proposal.is_active(now=checked_at):
            end_status = "WAITING_FOR_CONFIRMATION"
        elif draft.missing_fields:
            end_status = "WAITING_FOR_INPUT"
        else:
            end_status = "IDLE"

        # 只有本轮接管的处理才能更新数据库轮末状态
        # 轮次已经变化时拒绝返回本轮结果，避免迟到结果覆盖新申请
        if owns_turn:
            finished = await _await_tool_result(
                finish_application_turn(
                    session_factory,
                    current_user_id=current_user_id,
                    conversation_id=conversation_id,
                    expected_turn_id=turn_id,
                    status=end_status,
                ),
                deadline=budget.deadline,
            )
            if not finished:
                raise ValueError("本轮已结束或被替换，不能更新处理结果。")

            owns_turn = False
            turn_completed = True

        # 新方案保存并收尾后，再从数据库读取当前有效内容，供终端展示
        if proposal_saved and draft.proposal is not None:
            active_proposal = await _await_tool_result(
                get_active_proposal(
                    session_factory,
                    current_user_id=current_user_id,
                    proposal_id=draft.proposal.proposal_id,
                    demo_data=demo_data,
                    now=now,
                ),
                deadline=budget.deadline,
            )
            if active_proposal is None:
                draft.invalidate_proposal()
                end_status = "IDLE"
                business_reply = "当前方案已失效，请重新发起申请。"
                answer = (
                    f"{consultation_reply}\n\n{business_reply}"
                    if consultation_reply is not None else business_reply
                )
                draft.messages[-1]["content"] = answer
            else:
                draft.proposal = active_proposal
                end_status = "WAITING_FOR_CONFIRMATION"

    except BaseException as error:
        # 数据库因忙碌而拒绝操作时，恢复进入前的本地状态
        # 本轮尚未接管会话，不应把其他正在处理的轮次标记为失败
        if (
            isinstance(error, ConversationBusyError)
            and not owns_turn
            and not turn_completed
        ):
            conversation.status = previous_status
            raise

        try:
            # 已接管但尚未完成的轮次失败时，保存失败状态并作废待确认方案
            if owns_turn:
                await finish_application_turn(
                    session_factory,
                    current_user_id=current_user_id,
                    conversation_id=conversation_id,
                    expected_turn_id=turn_id,
                    status="FAILED",
                )
        except Exception as finish_error:
            # 收尾也失败时保留原异常，只补充安全的异常类名，便于排查
            error.add_note(
                f"数据库收尾失败（{type(finish_error).__name__}）。"
            )
        finally:
            # 方案已经保存且轮次已完成时，保留新方案编号，方便再次查看
            # 尚未完成的副本不写回，避免保留用户未看到的候选或答复
            if turn_completed:
                _copy_conversation_content(conversation, draft)
            conversation.status = "FAILED"
        raise

    # 本轮处理完成后统一写回内容，最后释放本地处理中状态
    _copy_conversation_content(conversation, draft)
    conversation.status = end_status
    return answer
