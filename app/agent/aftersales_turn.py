import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.clarification import apply_request_update, build_next_question
from app.agent.conversation import AfterSalesIntent, ConversationState
from app.agent.model_client import ModelResponseError
from app.agent.order_selection import (
    build_order_candidate_batch,
    is_order_number_reply,
    mentioned_order_ids,
    order_id_from_reply,
    resolve_order_selection,
)
from app.agent.telemetry import start_agent_span
from app.agent.tools import find_orders, prepare_proposal
from app.data.loader import DemoData
from app.services.proposal import Proposal


class AftersalesInputArgs(BaseModel):
    """定义模型从本轮原文提取的售后信息。

    Attributes:
        intent: 本轮表达的申请类型，未表达时为 None。
        reason: 用户原文中的退货原因或具体物流描述。
        order_id: 用户在本轮明确提供的完整订单号。
        product_name: 用户在本轮提供的商品名称线索。
        order_change_requested: 用户是否明确要求更换申请对应的订单。
        reason_change_requested: 用户是否明确要求更换当前申请原因。
    """
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    intent: AfterSalesIntent | None = None
    reason: str | None = None
    order_id: str | None = None
    product_name: str | None = None
    order_change_requested: bool = False
    reason_change_requested: bool = False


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

def classify_aftersales_follow_up(
    user_message: str,
) -> Literal["CANCEL", "VIEW", "CHANGE"]:
    """识别已有售后申请收到的后续操作。

    Args:
        user_message: 用户本轮原文，用于识别明确的取消或查看操作。

    Returns:
        CANCEL 表示取消当前申请。
        VIEW 表示查看方案，聊天中的确认也只执行查看。
        CHANGE 表示交给现有模型与工具继续收集或修改申请。
    """
    # 为识别带空格或句末标点的简短操作，清理首尾空白和末尾标点
    reply_text = user_message.strip().rstrip("。！？.!?").rstrip()

    # 检查用户是否明确表达取消，命中时由取消入口处理
    if reply_text in {"取消", "取消申请", "取消售后", "取消方案", "不申请了", "不退了"}:
        return "CANCEL"

    # 检查用户是否查看或在聊天中确认，命中时只读取当前方案
    if reply_text in {"查看方案", "确认", "确认申请", "确认方案"}:
        return "VIEW"

    # 其他消息继续交给现有流程处理，由程序校验提取的信息
    return "CHANGE"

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
    operation = classify_aftersales_follow_up(user_message)

    # 检查用户是否明确取消。取消时作废方案并清空本次申请的上下文
    if operation == "CANCEL":
        conversation.invalidate_proposal()
        conversation.intent = None
        conversation.reason = None
        conversation.order_selection = None
        conversation.displayed_order_batch = None
        conversation.missing_fields.clear()
        return "已取消当前售后申请。"

    # 用户查看或确认时，检查会话中的方案在本次业务时间是否有效
    if operation == "VIEW":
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


def _owned_product_names(current_user_id: str, demo_data: DemoData) -> set[str]:
    return {
        order.product_name.casefold()
        for order in demo_data.orders
        if order.user_id == current_user_id
    }


def product_name_from_order_reply(
    user_message: str,
    *,
    conversation: ConversationState,
    demo_data: DemoData | None,
) -> str | None:
    """在等待选单时，识别仅回复已购商品名称的消息。"""
    if (
        demo_data is None
        or conversation.intent is None
        or conversation.selected_order_id is not None
        or "selected_order_id" not in conversation.missing_fields
    ):
        return None

    names = _owned_product_names(conversation.user_id, demo_data)
    reply = user_message.strip()
    if reply.casefold() not in names:
        reply = reply.rstrip("。！？.!?").rstrip()
    name = reply.casefold()
    if name not in names or is_order_number_reply(reply) or mentioned_order_ids(reply):
        return None

    return reply


_RETURN_PRODUCT_REQUEST = re.compile(
    r"(?:我说的是\s*)?(?:把\s*(?P<before>.+?)\s*退(?:货|了|掉)?|(?:我?[想要]|改)?退(?!货)\s*(?P<after>.+))"
)


def _resolve_product_name(
    product_name: str | None,
    user_message: str,
    *,
    intent: AfterSalesIntent,
    conversation: ConversationState,
    demo_data: DemoData,
) -> str | None:
    names = _owned_product_names(conversation.user_id, demo_data)
    if product_name is None and intent == "RETURN":
        # 模型漏掉商品关键词时，从明确的退货短句补取当前账号买过的商品。
        request = user_message.strip().rstrip("。！.!").rstrip()
        match = _RETURN_PRODUCT_REQUEST.fullmatch(request)
        if match is not None:
            keyword = (match.group("before") or match.group("after")).strip()
            if keyword and any(keyword.casefold() in name for name in names):
                return keyword

    if product_name is not None and any(product_name.casefold() in name for name in names):
        return product_name

    # 已有办理目标时，原因里偶然提到的其他商品不足以触发换单。
    if product_name is None and (
        conversation.selected_order_id is not None or conversation.displayed_order_batch is not None
    ):
        return None

    # 提取值夹带动作时只在该片段内找商品，避免换成原话中其他位置提到的商品。
    clue = (product_name or user_message).casefold()
    matches = {name for name in names if name in clue}
    if len(matches) == 1:
        return matches.pop()
    return product_name


def _changes_product(
    product_name: str, conversation: ConversationState, demo_data: DemoData,
) -> bool:
    """用查单的关键词匹配规则判断本轮商品是否偏离当前目标。"""
    keyword = product_name.casefold()
    order_id = conversation.selected_order_id
    if order_id is not None:
        return not any(
            order.id == order_id and order.user_id == conversation.user_id
            and keyword in order.product_name.casefold()
            for order in demo_data.orders
        )
    batch = conversation.displayed_order_batch
    return batch is not None and not any(keyword in order.product_name.casefold() for order in batch.orders)


# 补取未更新或停在某个节点的原话，实际资格仍由物流记录决定。
_LOGISTICS_DELAY_PATTERN = re.compile(
    r"(?:物流|快递|包裹|运单)(?:信息|状态|轨迹|进度|记录)?(?:已经|已)?"
    r"(?:很久|好久|长时间|一直|迟迟|好几天|几天|[0-9一二两三四五六七八九十]+个?(?:小时|天|周))"
    r"(?:都|还)?(?:没有|没|未|不)(?:再)?(?:更新|变化|变动|动静|动|进展|刷新)(?:了)?$"
)
_LOGISTICS_STOP_PATTERN = re.compile(
    r"(?:一直|持续|仍|还)(?:卡|停留|停|滞留)在"
    r"(?:[\w ·-]{0,18})(?:揽收|分拣|中转|转运|运输|发货|驿站|配送)[\w ·-]{0,18}$"
)
_REASON_LABEL = re.compile(r"^(?:退货|申请|售后|物流异常)?原因\s*(?:是|为|[:：])\s*(.+)$")
_HYPOTHETICAL_OR_QUOTED = ("如果", "假如", "假设", "要是", '"', "'", "“", "”", "「", "」", "『", "』")


def logistics_delay_reason(user_message: str) -> str | None:
    """提取独立停滞反馈里的物流原话，带申请动作或条件的请求继续正常分流。"""
    text = user_message.strip().rstrip("。！？.!?").rstrip()
    match = _LOGISTICS_DELAY_PATTERN.search(text) or _LOGISTICS_STOP_PATTERN.search(text)
    if match is None:
        return None
    prefix = text[:match.start()].strip().rstrip("，,：:").strip()
    prefix = prefix.removeprefix("我的").strip().removesuffix("的").strip()
    if prefix in {"", "物流", "快递", "包裹", "运单", "这单", "我这单", "这笔订单", "我这笔订单"} or (
        order_id_from_reply(prefix, None) is not None
    ):
        return match.group()
    return None


def _reason_clauses(user_message: str) -> list[str]:
    if any(marker in user_message for marker in _HYPOTHETICAL_OR_QUOTED):
        return []
    return [part.strip() for part in re.split(r"[，,。！!；;\r\n]", user_message)]


def _labeled_reason(reason: str | None, user_message: str) -> str | None:
    # 只有一个明确原因标签时才补全，避免把旧原因和更正内容合起来。
    descriptions = [
        match.group(1).strip() for clause in _reason_clauses(user_message)
        if "？" not in clause and "?" not in clause and (match := _REASON_LABEL.fullmatch(clause))
    ]
    if len(descriptions) == 1 and descriptions[0] and (reason is None or reason in descriptions[0]):
        return descriptions[0]
    return reason


def _resolve_logistics_reason(
    reason: str | None,
    user_message: str,
) -> str | None:
    """选择可保存为申请原因的物流描述。

    Args:
        reason: 模型提取且已通过原文校验的片段。缺失时为 None。
        user_message: 用户本轮原文，用于补取模型漏掉的物流描述。

    Returns:
        可用于申请的原文片段。仍需用户补充时返回 None。
    """
    # 检查模型提供的片段。已有具体描述时，直接沿用这段原话
    if reason is not None and reason.rstrip("。！？.!?").rstrip() not in {
        "物流",
        "快递",
        "物流有问题",
        "快递有问题",
        "物流异常",
        "快递异常",
        "有问题",
    }:
        return reason

    # 按标点和换行拆分原文，让具体描述可以与后面的申请请求分开
    for clause in _reason_clauses(user_message):
        # 检查本句是否在提问或明确否定。遇到这类分句时继续查下一句
        if any(marker in clause for marker in ("？", "?", "不是", "并非")):
            continue

        # 查找位于分句末尾的未更新描述。命中时截取原话，供申请使用。
        match = _LOGISTICS_DELAY_PATTERN.search(clause) or _LOGISTICS_STOP_PATTERN.search(clause)
        if match is not None:
            return match.group()

    # 原文中也没有可识别的描述时，由后续流程追问。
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

async def handle_aftersales_input(
    arguments: dict[str, Any],
    *,
    conversation: ConversationState,
    user_message: str,
    demo_data: DemoData | None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    now: datetime | None = None,
) -> tuple[Proposal | None, dict[str, Any]]:
    """合并本轮售后信息，返回新方案和工具处理结果。

    Args:
        arguments: 模型提交的待校验字段。
        conversation: 本轮临时会话，接收申请信息和候选批次。
        user_message: 本轮用户原文，用于核对模型提取的信息。
        demo_data: 当前演示售后资料。资料不可用时为 None。
        session_factory: 持久化流程使用的数据库会话工厂。
            None 表示沿用早期纯内存处理。
        now: 核查资格和创建方案使用的带时区业务时间。None 表示使用当前 UTC 时间。

    Returns:
        二元组 (proposal, result)。proposal 是本轮生成的待确认方案，
        需要追问或无法生成时为 None。
        result 的 ok 为 True 时，data.reply 保存本轮答复。data 可包含
        order_lookup_error、eligibility 和 policy_search，供日志和评测核对。
        ok 为 False 时，error 保存错误码和可展示的说明。
        查到已有工单时，proposal 为 None，data.existing_ticket 保存原工单。

    Raises:
        ModelResponseError: 模型提交的售后字段不符合约定。
        KeyError: 订单工具返回的候选缺少必需的展示字段。
        RuntimeError: 方案服务的生成状态与返回的方案对象不一致。
        ValueError: 执行资格核查时，调用方提供的业务时间缺少时区。
    """
    # 检查模型参数的字段和类型。不合约定时由运行时结束本轮
    try:
        params = AftersalesInputArgs.model_validate(arguments)
    except ValidationError:
        raise ModelResponseError("售后信息字段不符合约定。") from None

    # 检查本轮能否读取订单资料。资料缺失时，返回空方案和错误说明
    if demo_data is None:
        return None, {
            "ok": False,
            "error": {
                "code": "DATA_UNAVAILABLE",
                "message": "订单资料暂不可用，请稍后再试。",
            },
        }

    # 只保存原文有据的原因、商品线索和订单号
    reason = _labeled_reason(_quoted_text(params.reason, user_message), user_message)
    product_name = _quoted_text(params.product_name, user_message)
    proposed_order_id = _quoted_text(params.order_id, user_message)

    # 检查本轮或会话里的申请类型。办理物流异常时，补取缺失的具体描述。
    intent = params.intent or conversation.intent
    if intent == "LOGISTICS_EXCEPTION":
        reason = _resolve_logistics_reason(reason, user_message)

    # 优先使用用户正在看的批次。已选单后明确改选时，可沿用原选择的批次
    displayed_batch = conversation.displayed_order_batch
    if (
        displayed_batch is None
        and params.order_change_requested
        and conversation.order_selection is not None
    ):
        displayed_batch = conversation.order_selection.source_batch

    # 查验用户指明的订单，同时保留查验错误码，供执行记录使用
    selection_text = _selection_text(user_message, reason)
    mentioned_ids = mentioned_order_ids(selection_text)
    selection, order_lookup_error = resolve_order_selection(
        selection_text,
        user_message_index=len(conversation.messages),
        displayed_batch=displayed_batch,
        current_user_id=conversation.user_id,
        demo_data=demo_data,
        proposed_order_id=proposed_order_id,
    )

    if intent is not None and selection is None and not mentioned_ids:
        product_name = _resolve_product_name(
            product_name, selection_text, intent=intent, conversation=conversation, demo_data=demo_data,
        )
    else:
        product_name = None

    # 换商品时先清除已选订单和旧原因，让查单使用本轮目标。
    order_change_requested = (
        params.order_change_requested
        or bool(mentioned_ids - {conversation.selected_order_id})
        or (product_name is not None and _changes_product(product_name, conversation, demo_data))
    )
    apply_request_update(
        conversation,
        intent=params.intent,
        reason=reason,
        order_selection=selection,
        order_change_requested=order_change_requested,
        reason_change_requested=params.reason_change_requested,
    )

    # 订单尚未确定且用户给出商品线索时，查询当前用户的候选订单
    candidate_batch = None if mentioned_ids else displayed_batch
    product_lookup_error = None
    if product_name is not None and conversation.selected_order_id is None:
        with start_agent_span("tool.find_orders") as span:
            result = find_orders(
                {"product_name": product_name},
                current_user_id=conversation.user_id,
                demo_data=demo_data,
            )
            span.set_attribute("langfuse.observation.type", "tool")
            span.set_attribute("agent.product_name_length", len(product_name))
            if result["ok"]:
                span.set_attribute("agent.order_count", len(result["data"]["orders"]))
            else:
                product_lookup_error = result["error"]["code"]
                span.set_attribute("agent.tool.error_code", product_lookup_error)
        candidate_batch = (
            build_order_candidate_batch(result["data"]["orders"]) if result["ok"] else None
        )

    if conversation.intent is None or conversation.selected_order_id is None:
        question = build_next_question(conversation, candidate_batch=candidate_batch)
        asking_for_order = conversation.missing_fields == ["selected_order_id"]
        # 只保留本轮确实展示的候选，防止后续序号引用到旧批次。
        conversation.displayed_order_batch = candidate_batch if asking_for_order else None
        if asking_for_order and order_lookup_error == "AMBIGUOUS_ORDER":
            question = "本轮提到了多笔订单。请明确指定要办理的一笔。"
        elif asking_for_order and mentioned_ids:
            question = "未能确认这笔订单。" + question
        elif asking_for_order and product_lookup_error == "NO_MATCH":
            question = "没有找到与这个商品名匹配的订单。请核对商品名，或提供完整订单号。"

        # 订单不可查询时带回统一错误码，让评测能确认这轮执行过查验
        question_data = {"reply": question}
        if order_lookup_error == "ORDER_UNAVAILABLE":
            question_data["order_lookup_error"] = order_lookup_error

        # 申请字段尚未齐全时，返回空方案和需要用户回答的问题
        return None, {"ok": True, "data": question_data}

    conversation.displayed_order_batch = None
    conversation.missing_fields.clear()

    # 有旧方案且本轮没有提供可用的申请信息时，继续请用户补充
    # 避免用刚作废的内容再生成一份方案
    if (
        conversation.proposal is not None
        and params.intent is None
        and selection is None
        and reason is None
        and not params.reason_change_requested
    ):
        # 用户还没说明要改什么。请用户补充后再生成新方案
        return None, {
            "ok": True,
            "data": {"reply": "请告诉我你要修改的订单、申请类型或原因。"},
        }

    # 为在生成方案前检查已有结果，等待方案准备流程完成
    # proposal 保存新方案，result 保存已有工单、生成结果或失败原因
    with start_agent_span("aftersales.prepare_proposal") as span:
        proposal, result = await prepare_proposal(
            conversation,
            demo_data=demo_data,
            session_factory=session_factory,
            now=now,
        )
        span.set_attribute("agent.proposal_prepared", proposal is not None)
        span.set_attribute("agent.operation_ok", result["ok"])
        if not result["ok"]:
            span.set_attribute("agent.tool.error_code", result["error"]["code"])
    if not result["ok"] and result["error"]["code"] == "INCOMPLETE_APPLICATION":
        # 原工单、资格、政策都已核对，只有新方案的原因仍需补充。
        return None, {"ok": True, "data": {"reply": build_next_question(conversation)}}

    # 为区分已有工单与新方案，先读取本次处理返回的业务数据
    # data 可能包含 existing_ticket，也可能包含资格和政策详情
    data = result.get("data")

    if (
        result["ok"]
        and data is not None
        and data.get("existing_ticket") is not None
    ):
        # 检查已有工单与新方案是否同时出现。两种结果应当互斥
        # 同时出现时抛出异常，避免展示相互矛盾的申请结果
        if proposal is not None:
            raise RuntimeError("已有工单时不能同时生成新方案。")

        # 为展示历史成功结果，取出原工单及其售后类型
        # ticket 保存原编号和原始内容，不使用本轮的新原因覆盖它
        ticket = data["existing_ticket"]
        intent_name = "退货" if ticket["business_type"] == "RETURN" else "物流异常"

        # 为避免继续展示待确认入口，清空当前会话中的方案
        conversation.proposal = None

        # 为让用户明确本次返回的是原结果，展示原编号和提交状态
        # reply 保存本轮实际展示给用户的答复
        reply = (
            f"订单 {ticket['order_id']} 已有{intent_name}工单，已返回原工单。"
            f"\n工单编号：{ticket['ticket_id']}"
            "\n提交状态：申请已提交。"
        )
        return None, {
            "ok": True,
            "data": {
                **data,
                "reply": reply,
            },
        }

    # 没有已有工单结果时，继续核对新方案与生成状态是否一致
    if result["ok"] != (proposal is not None):
        raise RuntimeError("方案生成结果与方案对象不一致。")

    # 核查无法执行且没有业务详情时，返回原始错误。
    if data is None:
        return None, result

    # 取得订单、申请类型和资格理由，用于说明本次处理结果
    eligibility = data["eligibility"]
    order_id = conversation.selected_order_id
    intent_name = "退货" if conversation.intent == "RETURN" else "物流异常"
    decision_reason = eligibility["reason"]

    if proposal is not None:
        # 方案已经生成时，用方案里保存的政策原文和出处组织答复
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

    # 分别返回方案对象和可编码的工具结果。工具结果包含答复和核查依据。
    return proposal, {"ok": True, "data": {**data, "reply": reply}}
