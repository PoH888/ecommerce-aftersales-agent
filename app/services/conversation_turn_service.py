from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.conversation import ConversationState
from app.agent.conversation_storage import (
    conversation_from_record,
    conversation_to_record,
)
from app.agent.conversation_store import ConversationNotFoundError
from app.agent.order_selection import OrderCandidateChoice
from app.agent.tracing import TurnTrace
from app.data.loader import DemoData
from app.db_models import ExecutionRecord
from app.storage import AfterSalesStore


# 限定正常收尾可保存的会话状态；处理中和重启中断由其他步骤负责
_END_STATUSES = {
    "IDLE",
    "WAITING_FOR_INPUT",
    "WAITING_FOR_CONFIRMATION",
    "FAILED",
}


class DuplicateClientMessageError(RuntimeError):
    """表示本条消息已登记，重试可从原轮次恢复状态。

    Attributes:
        turn_id: 首次登记的轮次编号。
        execution_status: 查询时原轮次已保存的状态。
    """

    def __init__(self, *, turn_id: str, execution_status: str) -> None:
        """记录页面处理重试所需的信息。

        Args:
            turn_id: 原轮次编号，供结果查询使用。
            execution_status: 原轮次数据库状态。
        """
        super().__init__("该消息已有执行记录。")
        self.turn_id = turn_id
        self.execution_status = execution_status


class CandidateSelectionUnavailableError(ValueError):
    """表示候选已经变化，或所选订单不属于当前批次及账号。"""


async def begin_conversation_turn(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    conversation_id: str,
    current_user_id: str,
    trace: TurnTrace,
    client_message_id: UUID | None = None,
    candidate_choice: OrderCandidateChoice | None = None,
    demo_data: DemoData | None = None,
) -> ConversationState | None:
    """登记新轮次，并返回开始处理前的会话快照。

    Args:
        session_factory: 为本次登记提供独立数据库事务的工厂。
        conversation_id: 要处理的会话编号，用于定位并锁住会话。
        current_user_id: 程序确认的业务用户编号，用于限制访问范围。
        trace: 尚未结束的执行记录，提供轮次编号、开始时间和初始摘要。
        client_message_id: 浏览器给本条消息分配的 UUID，重试沿用原值。
        candidate_choice: 候选按钮携带的批次和订单，普通消息不提供。
        demo_data: 选单时使用的演示资料，用于重新核对订单归属。

    Returns:
        登记成功时返回处理前的会话快照，数据库已标记为 RUNNING。
        会话正在处理时返回 None，调用方应停止启动本轮处理。

    Raises:
        ConversationNotFoundError: 会话不存在或不属于当前用户。
        DuplicateClientMessageError: 本条消息已有轮次，可按异常携带的状态恢复。
        CandidateSelectionUnavailableError: 候选批次或订单已不可选。
        ValueError: 用户或轮次编号为空、执行记录已结束、开始时间无时区，
            或复用了会话当前的轮次编号。
        ValidationError: 已保存的会话上下文不合法。
        SQLAlchemyError: 登记或提交失败，会话和执行记录的修改一起回滚。
    """
    # 检查本轮编号是否有内容；空白编号无法识别迟到结果，拒绝登记
    if not trace.turn_id.strip():
        raise ValueError("登记处理时必须提供本轮编号。")

    # 检查执行记录是否仍未结束；已有结束信息时拒绝把它当作新轮次
    if (
        trace.status != "RUNNING"
        or trace.finished_at is not None
        or trace.duration_ms is not None
    ):
        raise ValueError("只能登记尚未结束的执行记录。")

    # 检查开始时间是否带时区；缺少时区时拒绝写入，避免时间含义不明确
    if trace.started_at.utcoffset() is None:
        raise ValueError("轮次开始时间必须带时区。")

    # 统一 UUID 的存储格式。终端轮次没有浏览器消息标识。
    message_key = client_message_id.hex if client_message_id is not None else None

    # 在等待数据库前固定初始执行快照，避免后续修改 trace 时改变待存内容
    execution = ExecutionRecord(
        # 沿用执行记录的轮次编号，供开始、收尾和日志相互关联
        execution_id=trace.turn_id,
        # 绑定所属会话和可信用户，供数据库核对归属
        conversation_id=conversation_id,
        user_id=current_user_id,
        # 标记普通 Agent 轮次，具体方案编号由方案服务管理
        phase="AGENT_TURN",
        proposal_id=None,
        # 登记处理中及开始时间，尚未结束时不填写结束时间
        status="RUNNING",
        started_at=trace.started_at,
        finished_at=None,
        # 保存模型、提示词版本及已有调用摘要，供中断后排查
        summary=trace.model_dump(mode="json"),
        client_message_id=message_key,
    )

    # 会话占用和执行登记在同一事务完成，任何一步失败都一起撤销
    async with session_factory.begin() as session:
        # 绑定本次事务和可信用户，后续操作只处理该用户的记录
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 锁住当前用户的会话，让同时到达的开始请求按顺序检查状态
        record = await store.lock_conversation(conversation_id)
        if record is None:
            raise ConversationNotFoundError("找不到可访问的会话。")

        # 先查重再判断忙碌，重试即使遇到本轮正在运行也能得到原轮次。
        if message_key is not None:
            previous = await store.get_client_message_execution(
                conversation_id=conversation_id,
                client_message_id=message_key,
            )
            if previous is not None:
                raise DuplicateClientMessageError(
                    turn_id=previous.execution_id,
                    execution_status=previous.status,
                )

        # 检查会话是否已有轮次在处理；忙碌时返回 None，不登记新的执行记录
        if record.status == "RUNNING":
            return None

        # 检查是否复用了当前轮次编号；重复时拒绝开始，避免混淆新旧结果
        if record.current_turn_id == execution.execution_id:
            raise ValueError("新一轮必须使用新的轮次编号。")

        # 在持有会话锁时还原上下文，保证返回的是本轮开始前的数据库快照
        conversation = conversation_from_record(record)

        # 在占用轮次前检查候选是否仍是该会话正在等待的批次。
        # 旧页面或他人的订单不应产生一条执行记录。
        if candidate_choice is not None:
            batch = conversation.displayed_order_batch
            if (
                conversation.status != "WAITING_FOR_INPUT"
                or conversation.missing_fields != ["selected_order_id"]
                or batch is None
                or batch.batch_id != candidate_choice.batch_id
                or not any(order.order_id == candidate_choice.order_id for order in batch.orders)
                or demo_data is None
                or not any(
                    order.id == candidate_choice.order_id and order.user_id == current_user_id
                    for order in demo_data.orders
                )
            ):
                raise CandidateSelectionUnavailableError("候选已变化或订单不可选，请刷新会话。")

        # 登记本轮编号并占用会话，后续收尾必须同时核对这两个字段
        record.current_turn_id = execution.execution_id
        record.status = "RUNNING"

        # 插入本轮执行记录；编号重复或写入失败时，由事务回滚会话占用
        await store.insert(execution)

    # 事务提交后返回处理前的上下文，供入口开始本轮业务处理
    return conversation


async def finish_conversation_turn(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    conversation: ConversationState,
    current_user_id: str,
    trace: TurnTrace,
    invalidate_proposals: bool = False,
) -> bool:
    """核对轮次后，一起保存会话结果和最终执行摘要。

    Args:
        session_factory: 为本次收尾提供独立数据库事务的工厂。
        conversation: 本轮最终会话快照，只包含已经完成的消息和业务上下文。
        current_user_id: 程序确认的业务用户编号，用于核对快照归属。
        trace: 已调用 finish 的执行记录，提供结束状态、时间和调用摘要。
        invalidate_proposals: 明确修改申请后处理失败时传 True，一起作废待确认方案。

    Returns:
        True 表示会话结果和执行摘要已经一起提交。
        False 表示本轮已经结束或被替换，本次没有修改记录。

    Raises:
        PermissionError: 会话快照不属于当前用户。
        ConversationNotFoundError: 会话不存在或不属于当前用户。
        ValueError: 会话结束状态不合法、执行记录尚未结束、时间无时区，
            会话与执行的失败状态不一致、正常收尾请求作废方案，
            或找不到匹配的处理中执行记录。
        SQLAlchemyError: 保存或提交失败，会话和执行摘要一起回滚。
    """
    # 检查待保存快照属于谁；与可信用户不符时拒绝写入
    if conversation.user_id != current_user_id:
        raise PermissionError("只能保存当前用户的会话。")

    # 检查会话是否已有明确结束状态；仍在处理或标记中断时拒绝普通收尾
    if conversation.status not in _END_STATUSES:
        raise ValueError("会话结束状态必须是空闲、等待补充、等待确认或失败。")

    # 检查执行记录是否已经完成；缺少结束状态、时间或耗时时拒绝保存
    if (
        trace.status not in {"SUCCEEDED", "FAILED"}
        or trace.finished_at is None
        or trace.duration_ms is None
    ):
        raise ValueError("请先结束本轮执行记录。")

    # 检查会话和执行是否都表示失败；两者不一致时拒绝保存，避免展示矛盾结果
    if (conversation.status == "FAILED") != (trace.status == "FAILED"):
        raise ValueError("会话与执行记录的失败状态必须一致。")

    # 检查作废操作是否用于失败收尾；正常结束时不允许附带作废旧方案
    if invalidate_proposals and trace.status != "FAILED":
        raise ValueError("只有失败收尾可以同时作废待确认方案。")

    # 检查执行时间是否带时区；缺少时区时拒绝写入
    if (
        trace.started_at.utcoffset() is None
        or trace.finished_at.utcoffset() is None
    ):
        raise ValueError("轮次开始和结束时间必须带时区。")

    # 在等待数据库前复制会话结果，避免后续修改内存时改变待存内容
    snapshot = conversation_to_record(
        conversation,
        current_turn_id=trace.turn_id,
    )

    # 固定执行编号、最终状态、结束时间和 JSON 摘要，供本次事务使用
    turn_id = trace.turn_id
    execution_status = trace.status
    finished_at = trace.finished_at
    summary = trace.model_dump(mode="json")

    # 会话结果和执行摘要共用一个事务，提交成功后才允许调用方确认保存完成
    async with session_factory.begin() as session:
        # 绑定可信用户，后续查询继续检查用户归属
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 先锁住会话，与开始登记保持相同顺序，防止检查后又被其他轮次修改
        record = await store.lock_conversation(snapshot.conversation_id)
        if record is None:
            raise ConversationNotFoundError("找不到可访问的会话。")

        # 检查数据库是否仍由本轮处理；轮次变化或已经收尾时保留现有结果
        if record.current_turn_id != turn_id or record.status != "RUNNING":
            return False

        # 查找本用户的执行记录，确认它属于当前会话且仍在处理
        execution = await store.get_execution(turn_id)
        if (
            execution is None
            or execution.conversation_id != snapshot.conversation_id
            or execution.phase != "AGENT_TURN"
            or execution.status != "RUNNING"
        ):
            raise ValueError("找不到与本轮匹配的处理中执行记录。")

        # 明确修改申请后失败时，一起作废待确认方案；已提交记录不匹配更新条件
        if invalidate_proposals:
            await store.invalidate_waiting_proposals(snapshot.conversation_id)

        # 保存本轮最终进度、申请信息和选中订单，供下一轮继续处理
        record.status = snapshot.status
        record.intent = snapshot.intent
        record.reason = snapshot.reason
        record.selected_order_id = snapshot.selected_order_id

        # 整体替换消息和上下文，让数据库保存完整快照，并保留当前轮次编号
        record.messages = snapshot.messages
        record.context = snapshot.context

        # 保存执行的最终状态、结束时间和调用摘要，与会话结果一起提交
        execution.status = execution_status
        execution.finished_at = finished_at
        execution.summary = summary

    # 事务已提交，会话结果和执行摘要均已保存
    return True
