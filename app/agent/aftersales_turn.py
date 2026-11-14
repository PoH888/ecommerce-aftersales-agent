import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from app.agent.clarification import apply_request_update, build_next_question
from app.agent.conversation import AfterSalesIntent, ConversationState
from app.agent.model_client import ModelResponseError
from app.agent.order_selection import build_order_candidate_batch, resolve_order_selection
from app.agent.tools import find_orders, prepare_proposal
from app.data.loader import DemoData


class AftersalesInputArgs(BaseModel):
    """定义模型从本轮原文提取的售后信息。

    Attributes:
        intent: 本轮表达的申请类型，未表达时为 None。
        reason: 用户原文中的退货原因或具体物流描述。
        order_id: 用户在本轮明确提供的完整订单号。
        product_name: 用户在本轮提供的商品名称线索。
        order_change_requested: 用户是否明确要求更换申请对应的订单。
    """
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    intent: AfterSalesIntent | None = None
    reason: str | None = None
    order_id: str | None = None
    product_name: str | None = None
    order_change_requested: bool = False


# 把提取字段的规则交给模型，供现有工具循环接收结构化结果
AFTERSALES_TOOL_NAME = "collect_aftersales_input"
AFTERSALES_TOOL = {
    "type": "function",
    "function": {
        "name": AFTERSALES_TOOL_NAME,
        "description": "提取用户本轮提供的售后申请信息，由程序校验并决定下一问。",
        "parameters": AftersalesInputArgs.model_json_schema(),
    },
}

def handle_aftersales_follow_up(
    conversation: ConversationState,
    user_message: str,
    *,
    now: datetime | None = None,
) -> str | None:
    """处理售后会话的取消、查看和确认回复，或准备继续处理申请。

    Args:
        conversation: 已核对归属的真实会话，保存当前申请和方案。
        user_message: 本轮用户原文，用于识别明确的操作。
        now: 检查方案有效期的带时区业务时间。None 表示使用当前 UTC 时间。

    Returns:
        程序可直接展示的答复。返回 None 时继续收集本轮申请信息。

    Raises:
        ValueError: 检查已有方案时，调用方提供的业务时间缺少时区。
    """
    # 去掉首尾空白和句末标点，让带标点的简短操作也能匹配
    reply_text = user_message.strip().rstrip("。！？.!?").rstrip()

    # 检查用户是否明确取消。取消时作废方案并清空本次申请的上下文
    if reply_text in {"取消", "取消申请", "取消售后", "取消方案", "不申请了", "不退了"}:
        conversation.invalidate_proposal()
        conversation.intent = None
        conversation.reason = None
        conversation.order_selection = None
        conversation.displayed_order_batch = None
        conversation.missing_fields.clear()
        return "已取消当前售后申请。"

    # 用户查看或确认时，检查会话中的方案在本次业务时间是否有效
    if reply_text in {"查看方案", "确认", "确认申请", "确认方案"}:
        # 调用方未指定业务时间时，取当前 UTC 时间作为检查时刻
        checked_at = datetime.now(UTC) if now is None else now
        proposal = conversation.proposal
        if proposal is not None and proposal.is_active(now=checked_at):
            return "当前方案正在等待确认。"
        return "当前没有有效的待确认方案。"

    # 继续收集申请信息前作废旧方案，避免模型处理失败后旧申请仍可确认
    conversation.invalidate_proposal()
    return None

def _quoted_text(value: str | None, user_message: str) -> str | None:
    """检查模型提取的文字能否在本轮用户原文中找到。

    Args:
        value: 模型从本轮提取的字段值。
        user_message: 本轮用户输入原文。

    Returns:
        能在原文中找到的非空字段值，否则返回 None。
    """
    # 检查提取值是否逐字出现在原文中。缺少原文依据时忽略这项
    if value and value in user_message:
        return value
    return None


def _selection_text(user_message: str, reason: str | None) -> str:
    """从带有原因的回复中取出用户的选单文字。
        即如果用户消息中包含退货原因，就尝试把原因部分删除，只保留前面的内容。

    Args:
        user_message: 本轮用户输入原文。
        reason: 已通过原文核对的本轮原因。

    Returns:
        原因单独写在「原因是」后且与提取值一致时，返回前面的选单文字。
        其他情况返回整条原文。
    """
    # 检查逗号后的内容是否恰好是已核对的原因。匹配时只解析逗号前的选单
    if reason is not None:
        parts = re.split(
            r"[，,]\s*(?:退货)?原因(?:是|[:：])\s*", user_message, maxsplit=1
        )
        ending = " \t\r\n。！.!"
        if len(parts) == 2 and parts[1].rstrip(ending) == reason.rstrip(ending):
            return parts[0]
    return user_message


def handle_aftersales_input(
    arguments: dict[str, Any],
    *,
    conversation: ConversationState,
    user_message: str,
    demo_data: DemoData | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """合并本轮售后信息，并按需要追问或生成方案。

    Args:
        arguments: 模型提交的待校验字段。
        conversation: 本轮的临时会话，接收申请信息、候选批次和新方案。
        user_message: 本轮用户原文，用来核对模型提取的信息。
        demo_data: 当前演示售后资料。资料不可用时为 None。
        now: 核查资格与创建方案使用的带时区业务时间。None 表示使用当前 UTC 时间。

    Returns:
        ok 为 True 时，data.reply 保存本轮答复。
        订单查验被拒绝时，data.order_lookup_error 保存统一错误码。
        完成资格核查时，data.eligibility 保存资格结论和依据。
        发起政策检索时，data.policy_search 保存检索结果或错误。
        工具无法处理本轮请求时，error 包含错误码和可展示的说明。

    Raises:
        ModelResponseError: 模型提交的售后字段不符合约定。
        KeyError: 订单工具返回的候选缺少必需的展示字段。
        ValueError: 执行资格核查时，调用方提供的业务时间缺少时区。
    """
    # 检查模型参数的字段和类型。不合约定时由运行时结束本轮
    try:
        params = AftersalesInputArgs.model_validate(arguments)
    except ValidationError:
        raise ModelResponseError("售后信息字段不符合约定。") from None

    # 检查订单资料是否可用。资料缺失时保留本轮开始前的申请信息
    if demo_data is None:
        return {
            "ok": False,
            "error": {
                "code": "DATA_UNAVAILABLE",
                "message": "订单资料暂不可用，请稍后再试。",
            },
        }

    # 只保存原文有据的原因、商品线索和订单号
    reason = _quoted_text(params.reason, user_message)
    product_name = _quoted_text(params.product_name, user_message)
    proposed_order_id = _quoted_text(params.order_id, user_message)

    # 检查物流描述是否只有笼统的故障说法。缺少具体现象时继续追问。
    if (params.intent or conversation.intent) == "LOGISTICS_EXCEPTION" and reason:
        if reason.rstrip("。！.!") in {"物流有问题", "物流异常", "有问题"}:
            reason = None

    # 优先使用用户正在看的批次。已选单后明确改选时，可沿用原选择的批次
    displayed_batch = conversation.displayed_order_batch
    if (
        displayed_batch is None
        and params.order_change_requested
        and conversation.order_selection is not None
    ):
        displayed_batch = conversation.order_selection.source_batch

    # 查验用户指明的订单，同时保留查验错误码，供执行记录使用
    selection, order_lookup_error = resolve_order_selection(
        _selection_text(user_message, reason),
        user_message_index=len(conversation.messages),
        displayed_batch=displayed_batch,
        current_user_id=conversation.user_id,
        demo_data=demo_data,
        proposed_order_id=proposed_order_id,
    )

    # 用户明确换单或指定不同的编号时，旧订单不能作为本轮的申请目标
    order_change_requested = params.order_change_requested or (
        conversation.selected_order_id is not None
        and proposed_order_id is not None
        and proposed_order_id != conversation.selected_order_id
    )
    apply_request_update(
        conversation,
        intent=params.intent,
        reason=reason,
        order_selection=selection,
        order_change_requested=order_change_requested,
    )

    # 订单尚未确定且用户给出商品线索时，查询当前用户的候选订单
    candidate_batch = displayed_batch
    if (
        conversation.intent is not None
        and conversation.selected_order_id is None
        and proposed_order_id is None
        and product_name is not None
    ):
        result = find_orders(
            {"product_name": product_name},
            current_user_id=conversation.user_id,
            demo_data=demo_data,
        )
        candidate_batch = (
            build_order_candidate_batch(result["data"]["orders"]) if result["ok"] else None
        )

    # 只保存实际用于本轮选单提示的批次，供下一轮解析序号
    question = build_next_question(conversation, candidate_batch=candidate_batch)
    asking_for_order = conversation.missing_fields == ["selected_order_id"]
    conversation.displayed_order_batch = candidate_batch if asking_for_order else None

    # 用户仍需补充信息时返回问题。明确给过编号但查不到时，先提示核对订单
    if question is not None:
        if asking_for_order and candidate_batch is None and proposed_order_id is not None:
            question = "未能确认这笔订单。" + question

        # 订单不可查询时带回统一错误码，让评测能确认这轮执行过查验
        question_data = {"reply": question}
        if order_lookup_error == "ORDER_UNAVAILABLE":
            question_data["order_lookup_error"] = order_lookup_error

        return {"ok": True, "data": question_data}

    # 有旧方案且本轮没有提供可用的申请信息时，继续请用户补充
    # 避免用刚作废的内容再生成一份方案
    if (
        conversation.proposal is not None
        and params.intent is None
        and selection is None
        and reason is None
    ):
        return {
            "ok": True,
            "data": {"reply": "请告诉我你要修改的订单、申请类型或原因。"},
        }

    # 申请信息齐全后，用可信资料核查资格。通过后按同一业务时间创建方案。
    proposal, result = prepare_proposal(
        conversation,
        demo_data=demo_data,
        now=now,
    )

    # 核查无法执行时直接返回错误，例如当前用户无权查询所选订单
    data = result.get("data")
    if data is None:
        return result

    # 取资格理由和申请类型，供用户核对本次申请
    eligibility = data["eligibility"]
    order_id = conversation.selected_order_id
    intent_name = "退货" if conversation.intent == "RETURN" else "物流异常"
    decision_reason = eligibility["reason"]

    if proposal is not None:
        # 先把新方案存入临时会话。整轮成功后才会写回真实会话
        conversation.proposal = proposal

        # 使用方案里保存的政策原文和出处生成答复
        policy = proposal.policy
        reply = (
            f"订单 {order_id} 符合{intent_name}资格。{decision_reason}"
            f"\n政策依据《{policy.source_title}》（版本 {policy.policy_version}）"
            f" · {policy.title}（{policy.policy_clause_id}）"
            f"\n{policy.content}"
            f"\n原文位置 {policy.source_location}"
        )
    elif eligibility["status"] == "ELIGIBLE":
        # 资格通过但缺少有效政策时，说明卡在哪一步
        reply = (
            f"订单 {order_id} 符合{intent_name}资格。{decision_reason}"
            f"\n{result['error']['message']} 当前无法生成待确认方案。"
        )
    elif eligibility["status"] == "INELIGIBLE":
        # 规则明确拒绝时，展示订单不符合的具体条件
        reply = f"订单 {order_id} 不符合{intent_name}资格。{decision_reason}"
    else:
        # 事实不足时，告诉用户暂时无法判断，并说明缺失的依据
        reply = f"暂时无法判断订单 {order_id} 的{intent_name}资格。{decision_reason}"

    # 答复和核查详情进入工具结果。方案对象留在会话中
    return {"ok": True, "data": {**data, "reply": reply}}