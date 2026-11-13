import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from app.agent.clarification import apply_request_update, build_next_question
from app.agent.conversation import AfterSalesIntent, ConversationState
from app.agent.model_client import ModelResponseError
from app.agent.order_selection import build_order_candidate_batch, resolve_order_selection
from app.agent.tools import check_eligibility, find_orders, search_policy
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
) -> dict[str, Any]:
    """合并本轮售后信息，并按需要追问或核查资格。

    Args:
        arguments: 模型提交的待校验字段。
        conversation: 本轮的临时会话，接收申请信息和已展示的候选批次。
        user_message: 本轮用户原文，用来核对模型提取的信息。
        demo_data: 当前演示订单资料。资料不可用时为 None。

    Returns:
        dict[str, Any]: ok 为 True 时，data.reply 保存本轮答复。
            完成资格核查时，data.eligibility 保存资格结论和依据。
            发起政策检索时，data.policy_search 保存检索结果或错误。
            资料不可用或资格工具返回错误时，error 包含错误码和可展示的说明。

    Raises:
        ModelResponseError: 模型提交的售后字段不符合约定。
        KeyError: 订单工具返回的候选缺少必需的展示字段。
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

    # 用用户原文核对订单，并记录原文稍后写入历史的位置
    selection = resolve_order_selection(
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

    # 用户给了编号但没能确认订单时，先说明结果，再请用户补充订单线索
    if question is not None:
        if asking_for_order and candidate_batch is None and proposed_order_id is not None:
            question = "未能确认这笔订单。" + question
        return {"ok": True, "data": {"reply": question}}

    # 申请信息已齐全，使用会话中确认过的订单号和售后类型核查资格
    order_id = conversation.selected_order_id
    eligibility_result = check_eligibility(
        {"order_id": order_id, "business_type": conversation.intent},
        current_user_id=conversation.user_id,
        demo_data=demo_data,
    )

    # 核查工具拒绝请求时，把错误原样交给运行时展示
    if not eligibility_result["ok"]:
        return eligibility_result

    # 取资格结论和规则理由，供本轮答复使用
    eligibility = eligibility_result["data"]
    status = eligibility["status"]
    decision_reason = eligibility["reason"]
    intent_name = "退货" if conversation.intent == "RETURN" else "物流异常"

    # 保留本轮资格结论，供展示和后续业务核查
    data: dict[str, Any] = {"eligibility": eligibility}

    # 订单符合资格时查询政策。用已确认的业务类型生成查询，避免把选单回复当成问题
    if status == "ELIGIBLE":
        reply = f"订单 {order_id} 符合{intent_name}资格。{decision_reason}"
        policy_query = (
            "退货申请条件"
            if conversation.intent == "RETURN"
            else "物流长时间未更新申请条件"
        )
        policy_result = search_policy(
            {"business_type": conversation.intent, "query": policy_query},
            current_user_id=conversation.user_id,
            demo_data=demo_data,
        )
        data["policy_search"] = policy_result

        # 命中时引用排序第一的条款。展示原文和出处，供用户核对
        if policy_result["ok"]:
            match = policy_result["data"]["matches"][0]
            reply += (
                f"\n政策依据《{match['source_title']}》（版本 {match['policy_version']}）"
                f" · {match['title']}（{match['policy_clause_id']}）"
                f"\n{match['content']}"
                f"\n原文位置 {match['source_location']}"
            )
        else:
            # 检索失败时保留资格结论，说明缺少政策依据，结束本轮
            message = policy_result["error"]["message"]
            reply += f"\n{message} 当前无法生成待确认方案。"
    elif status == "INELIGIBLE":
        reply = f"订单 {order_id} 不符合{intent_name}资格。{decision_reason}"
    else:
        reply = f"暂时无法判断订单 {order_id} 的{intent_name}资格。{decision_reason}"

    # 将用户看到的答复和程序使用的核查结果一起返回
    data["reply"] = reply
    return {"ok": True, "data": data}