from app.agent.conversation import AfterSalesIntent, ConversationState
from app.agent.order_selection import (
    OrderCandidateBatch,
    OrderSelection,
    format_order_selection_prompt,
)


def apply_request_update(
    conversation: ConversationState,
    *,
    intent: AfterSalesIntent | None = None,
    reason: str | None = None,
    order_selection: OrderSelection | None = None,
    order_change_requested: bool = False,
    reason_change_requested: bool = False,
) -> bool:
    """合并本轮申请信息，并清除因改口而失效的旧信息。

    Args:
        conversation: 当前售后会话，接收更新后的申请信息。
        intent: 本轮识别出的售后类型。没有新类型时为 None。
        reason: 本轮用户给出的退货原因或物流描述。没有新描述时为 None。
        order_selection: 本轮通过核对的订单选择。尚未核实时为 None。
        order_change_requested: 用户是否明确要求换订单，用于处理新订单尚未核实的情况。
        reason_change_requested: 用户是否明确要求更换原原因。

    Returns:
        申请类型、订单编号或原因有变化时返回 True，否则返回 False。
    """
    # 保存更新前的申请内容，供本轮结束时判断哪些业务信息发生了变化
    previous_order_id = conversation.selected_order_id
    previous_request = (conversation.intent, previous_order_id, conversation.reason)

    # 检查申请类型是否变化。已经确认过类型时，换类型需要清除旧原因
    if intent is not None and intent != conversation.intent:
        if conversation.intent is not None:
            conversation.reason = None
        conversation.intent = intent

    # 检查本轮是否核实了订单。首次选单保留已有原因，换到另一笔时清除旧原因
    if order_selection is not None:
        changed_order = previous_order_id is not None and previous_order_id != order_selection.order_id
        outside_displayed_batch = (
            previous_order_id is None and conversation.displayed_order_batch is not None
            and order_selection.source_batch != conversation.displayed_order_batch
        )
        if changed_order or outside_displayed_batch:
            conversation.reason = None
        conversation.order_selection = order_selection
    elif order_change_requested:
        # 用户要求换单但新订单尚未核实。清除旧选择和原因，等待补充
        conversation.order_selection = None
        conversation.reason = None

    # 明确要改原因时，提取不到新内容也不能沿用已撤回的旧描述。
    if reason_change_requested:
        conversation.reason = None
    if reason is not None:
        new_reason = reason.strip()
        if new_reason:
            conversation.reason = new_reason

    # 比较申请内容。只更新选择来源时，原申请内容没有变化
    return previous_request != (
        conversation.intent,
        conversation.selected_order_id,
        conversation.reason,
    )


def build_next_question(
    conversation: ConversationState,
    *,
    candidate_batch: OrderCandidateBatch | None = None,
) -> str | None:
    """记录当前最需要补充的字段，并生成一条追问。

    Args:
        conversation: 已合并本轮申请信息的会话。
        candidate_batch: 当前可展示的候选订单批次。没有候选时为 None。

    Returns:
        当前缺项对应的追问。申请信息齐全时返回 None。
    """
    # 先检查申请类型。类型缺失时先问业务方向，后续才能决定需要哪种描述
    if conversation.intent is None:
        conversation.missing_fields[:] = ["intent"]
        return "请问你想申请退货，还是处理物流长时间未更新？"

    # 检查是否已有确认的订单。有候选时请用户选择，否则询问订单线索
    if conversation.selected_order_id is None:
        conversation.missing_fields[:] = ["selected_order_id"]
        if candidate_batch is not None:
            return format_order_selection_prompt(candidate_batch)
        return "请提供完整订单号，或告诉我商品名称。"

    # 检查当前申请的描述是否为空。缺失时根据申请类型询问具体内容
    reason = conversation.reason
    if reason is None or not reason.strip():
        conversation.missing_fields[:] = ["reason"]
        if conversation.intent == "RETURN":
            return "请告诉我这笔订单的退货原因。"
        return "请具体描述这笔订单的物流问题。"

    # 三项信息都已齐全，清除上一轮的缺项记录
    conversation.missing_fields.clear()
    return None
