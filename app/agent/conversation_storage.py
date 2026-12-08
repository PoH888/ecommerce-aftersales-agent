from copy import deepcopy
from typing import Any

from pydantic import TypeAdapter

from app.agent.conversation import (
    AfterSalesIntent,
    ConversationState,
    ConversationStatus,
    PendingTask,
)
from app.agent.order_selection import OrderCandidateBatch, OrderSelection
from app.db_models import ConversationRecord


# 检查恢复记录中的状态和申请类型；遇到未知值时抛出校验异常
_STATUS_ADAPTER = TypeAdapter(ConversationStatus)
_INTENT_ADAPTER = TypeAdapter(AfterSalesIntent | None)

# 转换订单选择和展示批次，保留选单来源及候选顺序
_ORDER_SELECTION_ADAPTER = TypeAdapter(OrderSelection | None)
_ORDER_BATCH_ADAPTER = TypeAdapter(OrderCandidateBatch | None)
_PENDING_TASK_ADAPTER = TypeAdapter(PendingTask | None)

# 检查消息、候选订单和待补字段的结构；结构错误时停止恢复
_DICT_LIST_ADAPTER = TypeAdapter(list[dict[str, Any]])
_STRING_LIST_ADAPTER = TypeAdapter(list[str])


def conversation_to_record(
    conversation: ConversationState,
    *,
    current_turn_id: str | None,
) -> ConversationRecord:
    """把内存会话转换为尚未入库的会话记录。

    Args:
        conversation: 要保存的内存会话，提供当前上下文和已完成轮次的消息。
        current_turn_id: 当前登记的轮次编号，供后续识别迟到结果。
            尚未登记轮次时传 None，本函数不生成轮次编号。

    Returns:
        尚未写入数据库的会话记录，嵌套数据与原会话相互独立。

    Raises:
        PydanticSerializationError: 订单选择或展示批次无法转换为 JSON 数据。
    """
    # 把已选订单及来源转换成 JSON 字典；尚未选单时保留 None
    order_selection = _ORDER_SELECTION_ADAPTER.dump_python(
        conversation.order_selection,
        mode="json",
    )

    # 把展示批次转换成 JSON 字典；候选元组转成列表，顺序保持不变
    displayed_order_batch = _ORDER_BATCH_ADAPTER.dump_python(
        conversation.displayed_order_batch,
        mode="json",
    )

    # 只保留方案编号供后续查询；完整方案及提交资格需要另查并复核
    proposal_id = (
        conversation.proposal.proposal_id
        if conversation.proposal is not None
        else None
    )

    # 汇总下一轮需要的追问上下文，稍后整体复制为独立快照
    context = {
        # 保留候选订单的原顺序，供恢复后继续展示
        "candidate_orders": conversation.candidate_orders,
        # 保留仍缺少的字段名，供恢复后继续追问
        "missing_fields": conversation.missing_fields,
        # 保留已选订单和选择来源，供后续核查选单过程
        "order_selection": order_selection,
        # 保留用户实际看到的批次，供后续解析回复序号
        "displayed_order_batch": displayed_order_batch,
        # 保留最近方案的查询线索，不把编号当作提交资格
        "proposal_id": proposal_id,
    }
    if conversation.pending_task is not None:
        context["pending_task"] = _PENDING_TASK_ADAPTER.dump_python(
            conversation.pending_task, mode="json",
        )

    return ConversationRecord(
        # 沿用会话编号和用户归属，供存取时定位并限制访问
        conversation_id=conversation.conversation_id,
        user_id=conversation.user_id,
        # 保存处理进度和轮次，供后续收尾及拒绝迟到结果
        status=conversation.status,
        current_turn_id=current_turn_id,
        # 保存申请类型和原因，供下一轮继续处理申请
        intent=conversation.intent,
        reason=conversation.reason,
        # 单独保存选中订单号，恢复时与选择来源核对一致
        selected_order_id=conversation.selected_order_id,
        # 深复制消息和上下文，避免后续修改内存时连带改变快照
        messages=deepcopy(conversation.messages),
        context=deepcopy(context),
    )


def conversation_from_record(record: ConversationRecord) -> ConversationState:
    """把数据库记录恢复为可继续处理的内存会话。

    Args:
        record: 调用方已经核对用户归属的会话记录。

    Returns:
        恢复消息和追问上下文的会话。proposal 为 None，
        历史方案需要另行读取并复核，不能直接恢复提交资格。

    Raises:
        ValidationError: 状态、申请类型或上下文字段结构不合法。
        ValueError: 选中订单号与选择来源中的订单号不一致。
    """
    # 复制存储的上下文，避免恢复后的修改影响数据库记录对象
    context = deepcopy(record.context)

    # 检查订单选择的字段类型并恢复对象；旧空上下文按尚未选单处理
    order_selection = _ORDER_SELECTION_ADAPTER.validate_python(
        context.get("order_selection"),
    )

    # 从选择来源提取订单号；尚未选单时用 None 对照数据库字段
    selected_order_id = (
        order_selection.order_id if order_selection is not None else None
    )

    # 检查同一记录中的两份订单号是否一致；不一致时停止恢复，避免用错订单
    if record.selected_order_id != selected_order_id:
        raise ValueError("会话中的选中订单号与选择来源不一致。")

    # 校验后恢复上下文；任一字段不合法时直接抛出异常，由调用方处理失败
    return ConversationState(
        # 保留原会话身份和用户归属，后续轮次继续使用同一编号
        conversation_id=record.conversation_id,
        user_id=record.user_id,
        # 只恢复已保存的状态和类型，不在转换过程中启动业务处理
        status=_STATUS_ADAPTER.validate_python(record.status),
        intent=_INTENT_ADAPTER.validate_python(record.intent),
        # 恢复用户描述和已核对一致的订单选择，供后续重新检查
        reason=record.reason,
        order_selection=order_selection,
        # 深复制消息，保留原顺序，避免修改恢复会话时影响存储快照
        messages=_DICT_LIST_ADAPTER.validate_python(
            deepcopy(record.messages),
        ),
        # 缺少候选或待补字段时使用空列表，兼容此前保存的空上下文
        candidate_orders=_DICT_LIST_ADAPTER.validate_python(
            context.get("candidate_orders", []),
        ),
        missing_fields=_STRING_LIST_ADAPTER.validate_python(
            context.get("missing_fields", []),
        ),
        # 恢复用户看到的批次；缺少批次时保留 None，不猜测序号含义
        displayed_order_batch=_ORDER_BATCH_ADAPTER.validate_python(
            context.get("displayed_order_batch"),
        ),
        # 不恢复旧方案对象，后续必须从方案表读取并重新核查
        proposal=None,
        pending_task=_PENDING_TASK_ADAPTER.validate_python(context.get("pending_task")),
    )
