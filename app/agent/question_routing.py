import json
import re
from time import perf_counter
from typing import Any, Literal, Self

import httpx
from opentelemetry.trace import get_current_span
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from app.agent.aftersales_turn import (
    classify_aftersales_follow_up,
    product_name_from_order_reply,
)
from app.agent.conversation import AfterSalesIntent, ConversationState
from app.agent.execution_budget import TurnBudget
from app.agent.order_selection import mentioned_order_ids
from app.agent.planning import direct_order_lookup, is_planning_command
from app.agent.tools import get_order
from app.agent.tracing import ModelCallTrace, TurnTrace
from app.agent.model_client import (
    ModelResponse,
    ModelResponseError,
    request_model_async,
)
from app.agent.prompts import QUESTION_ROUTING_SYSTEM_PROMPT
from app.config import Settings
from app.data.loader import DemoData


RouteKind = Literal[
    "OUT_OF_SCOPE", "CONSULTATION", "BUSINESS_ACTION", "MIXED", "CLARIFY"
]
# [与售后无关, 售后政策咨询, 业务操作, 同时包含咨询和业务操作, 意图不明确，需要追问]
ActionKind = Literal[
    "NONE", "READ_ONLY_QUERY", "UPDATE_APPLICATION",
    "CANCEL_APPLICATION", "VIEW_PROPOSAL", "PLAN_TASK",
]
# [无业务动作, 只读业务查询, 新建或修改申请, 取消申请, 查看处理方案, 规划任务]


class RoutingDecision(BaseModel):
    """保存本轮意图分流结果，不执行任何业务操作。

    Attributes:
        route: 本轮属于无关问题、咨询、业务操作、混合请求或待澄清。
        action: 需要交给现有业务流程处理的动作，无动作时为NONE。
        business_type: 咨询检索适用的业务类型；不能直接覆盖会话申请类型。
        action_text: 用户明确提出业务动作的原文片段，无动作时为None。
        reply: 无关问题的简短答复或澄清问题，其他路线不在此生成答案。
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True
    )

    route: RouteKind
    action: ActionKind = "NONE"
    business_type: AfterSalesIntent | None = None
    action_text: str | None = Field(default=None, min_length=1)
    reply: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        """校验路线、业务动作及直接答复是否一致。

        Returns:
            通过一致性校验的当前对象。

        Raises:
            ValueError: 路线与动作、动作原文或直接答复相互矛盾。
        """
        if self.action == "PLAN_TASK" and self.route != "BUSINESS_ACTION":
            raise ValueError("规划任务须归入业务操作路线。")
        needs_action = self.route in {"BUSINESS_ACTION", "MIXED"}

        # 拒绝“纯咨询却要求修改申请”的矛盾结果，避免调度层误执行。
        if needs_action:
            if self.action == "NONE" or self.action_text is None:
                raise ValueError("业务操作路线必须提供动作及其原文。")
        elif self.action != "NONE" or self.action_text is not None:
            raise ValueError("非业务操作路线不能携带业务动作。")

        needs_reply = self.route in {"OUT_OF_SCOPE", "CLARIFY"}
        if needs_reply != (self.reply is not None):
            # 咨询答案须在检索和证据检查后生成，不能从分类阶段直接返回。
            raise ValueError("仅无关问题或澄清路线必须提供直接答复。")

        return self

    @property
    def needs_retrieval(self) -> bool:
        """判断本轮是否需要进入知识检索。

        Returns:
            咨询或混合请求返回True，其他路线返回False。
        """
        return self.route in {"CONSULTATION", "MIXED"}

    @property
    def changes_application(self) -> bool:
        """判断所识别动作是否涉及申请内容变更或取消。

        Returns:
            新建或修改申请、取消申请返回True；查询和查看返回False。
        """
        return self.action in {"UPDATE_APPLICATION", "CANCEL_APPLICATION"}


ROUTING_TOOL_NAME = "route_question"
ROUTING_TOOL = {
    "type": "function",
    "function": {
        "name": ROUTING_TOOL_NAME,
        "description": "返回本轮问题的处理路线，不执行业务操作。",
        "parameters": RoutingDecision.model_json_schema(),
    },
}


def _build_routing_messages(
    user_message: str,
    conversation: ConversationState | None,
) -> list[dict[str, Any]]:
    """组装意图识别使用的原话和只读会话上下文。

    Args:
        user_message: 用户本轮原文，不改写。
        conversation: 已由调用方核对归属的会话，独立单轮可传None。

    Returns:
        包含分类规则和输入资料的模型消息列表。

    Raises:
        ValueError: 用户消息为空或只有空白字符。
    """
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")

    context: dict[str, Any] = {}
    if conversation is not None:
        recent_messages = [
            {"role": item["role"], "content": item["content"]}
            for item in conversation.messages
            if item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
            and not item.get("tool_calls")
        ][-6:]

        proposal = conversation.proposal
        context = {
            "business_type": conversation.intent,
            "missing_fields": conversation.missing_fields.copy(),
            "has_selected_order": conversation.selected_order_id is not None,
            "has_displayed_order_batch": (
                conversation.displayed_order_batch is not None
            ),
            "candidate_order_count": len(conversation.candidate_orders),
            # 保存状态不等于当前有效，真正使用方案时仍须走原有复核
            "proposal_status": proposal.status if proposal is not None else None,
            "recent_messages": recent_messages,
        }

    return [
        {"role": "system", "content": QUESTION_ROUTING_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "current_message": user_message,
                    "conversation_context": context,
                },
                ensure_ascii=False,
            ),
        },
    ]

async def classify_question(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    conversation: ConversationState | None = None,
    deadline: float,
) -> tuple[RoutingDecision, ModelResponse]:
    """请求一次意图识别，并校验结构及动作原文。

    Args:
        client: 由调用方管理的异步HTTP客户端。
        settings: 现有模型服务配置。
        user_message: 用户本轮原文。
        conversation: 已核对归属的会话，仅用于读取上下文。
        deadline: 外层计算的整轮截止点，使用事件循环时钟。

    Returns:
        二元组(decision, response)。decision用于后续分流，
        response保留模型版本及Token用量，供外层记录执行过程。

    Raises:
        ValueError: 用户消息为空。
        ModelRequestError: 模型请求失败或超时。
        ModelResponseError: 结构化结果无效，或动作片段缺少原文依据。
    """
    messages = _build_routing_messages(user_message, conversation)
    response = await request_model_async(
        client,
        settings,
        messages,
        [ROUTING_TOOL],
        deadline=deadline,
        tool_choice="required",
    )

    if (
        len(response.tool_calls) != 1
        or response.tool_calls[0].name != ROUTING_TOOL_NAME
    ):
        raise ModelResponseError("意图识别必须返回一次route_question调用。")

    try:
        decision = RoutingDecision.model_validate(
            response.tool_calls[0].arguments
        )
    except ValidationError as error:
        raise ModelResponseError("意图识别结果的字段或组合无效。") from error

    # 动作只能引用本轮原话，不能使用模型补写或历史中的旧指令
    if (
        decision.action_text is not None
        and decision.action_text not in user_message
    ):
        raise ModelResponseError("业务动作片段必须来自本轮用户原文。")

    return decision, response


def _refuse_unavailable_order(
    user_message: str,
    *,
    conversation: ConversationState,
    demo_data: DemoData | None,
    trace: TurnTrace | None,
) -> RoutingDecision | None:
    mentioned = mentioned_order_ids(user_message)
    if demo_data is None or len(mentioned) != 1:
        return None
    result = get_order({"order_id": mentioned.pop()}, current_user_id=conversation.user_id, demo_data=demo_data)
    if result["ok"] or result["error"]["code"] != "ORDER_UNAVAILABLE":
        return None
    if trace is not None:
        trace.record_aftersales_result(result)
    return RoutingDecision(route="CLARIFY", reply=result["error"]["message"])


async def classify_question_for_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    conversation: ConversationState,
    budget: TurnBudget,
    trace: TurnTrace | None = None,
    demo_data: DemoData | None = None,
) -> RoutingDecision:
    """在整轮预算内识别意图，并记录本次模型请求。

    Args:
        client: 由调用方管理的异步HTTP客户端。
        settings: 现有模型服务配置。
        user_message: 用户本轮完整原文。
        conversation: 外层已核对归属并占用的会话，仅供读取上下文。
        budget: 分类、咨询及业务流程共用的整轮预算。
        trace: 本轮执行记录；None表示不记录模型事件。
        demo_data: 用于按当前账号核验明确订单的可信快照。

    Returns:
        已通过结构及动作原文校验的分流结果，不修改会话。
        仅对无效分类输出最多重试一次，每次均消耗共享模型预算。

    Raises:
        ValueError: 用户消息为空白。
        TurnLimitError: 整轮超时或模型次数不足。
        ModelRequestError: 分类模型请求失败或超时。
        ModelResponseError: 分流结果或业务动作原文无效。
        CancelledError: 调用方取消任务。
    """
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")

    budget.check_deadline()
    lookup = direct_order_lookup(user_message)
    awaiting_logistics_reason = (
        conversation.intent == "LOGISTICS_EXCEPTION"
        and "reason" in conversation.missing_fields
        and not (mentioned_order_ids(user_message) - {conversation.selected_order_id})
    )
    has_application = (
        conversation.intent is not None
        or conversation.proposal is not None
        or bool(conversation.missing_fields)
    )
    if (
        is_planning_command(user_message, conversation.pending_task)
        or (lookup == "get_logistics" and not awaiting_logistics_reason)
        or (lookup == "get_order" and not has_application)
    ):
        if trace is not None:
            trace.question_route = "BUSINESS_ACTION"
            trace.business_action = "PLAN_TASK"
        return RoutingDecision(
            route="BUSINESS_ACTION", action="PLAN_TASK", action_text=user_message,
        )
    if conversation.intent is not None or conversation.proposal is not None:
        operation = classify_aftersales_follow_up(user_message)
        if operation in {"CANCEL", "VIEW"}:
            # 已有业务上下文中的完整命令按页面约定执行，避免确认被误分成修改。
            action = "CANCEL_APPLICATION" if operation == "CANCEL" else "VIEW_PROPOSAL"
            if trace is not None:
                trace.question_route = "BUSINESS_ACTION"
                trace.business_action = action
            return RoutingDecision(route="BUSINESS_ACTION", action=action, action_text=user_message)

    if product_name_from_order_reply(user_message, conversation=conversation, demo_data=demo_data) is not None:
        if trace is not None:
            trace.question_route = "BUSINESS_ACTION"
            trace.business_action = "UPDATE_APPLICATION"
        return RoutingDecision(
            route="BUSINESS_ACTION", action="UPDATE_APPLICATION", action_text=user_message,
        )

    for attempt in range(2):
        model_call_number = budget.take_model_call()
        started_clock = perf_counter()
        try:
            decision, response = await classify_question(
                client,
                settings,
                user_message,
                conversation=conversation,
                deadline=budget.deadline,
            )
        except BaseException as error:
            if trace is not None:
                trace.model_calls.append(
                    ModelCallTrace(
                        call_number=model_call_number,
                        status="FAILED",
                        duration_ms=round(
                            (perf_counter() - started_clock) * 1000, 3
                        ),
                        error_type=type(error).__name__,
                    )
                )
            if not isinstance(error, ModelResponseError):
                raise
            budget.check_deadline()
            if attempt == 0 and budget.remaining_model_calls > 0:
                get_current_span().add_event("model.retry", {"error.type": type(error).__name__})
                continue
            # 无法识别动作时，只能依据可信归属明确拒绝，不能继续办理或读取详情。
            decision = _refuse_unavailable_order(
                user_message, conversation=conversation, demo_data=demo_data, trace=trace,
            )
            if decision is None:
                raise
        else:
            if trace is not None:
                trace.model_calls.append(
                    ModelCallTrace(
                        call_number=model_call_number,
                        status="SUCCEEDED",
                        duration_ms=round((perf_counter() - started_clock) * 1000, 3),
                        model=response.model,
                        model_version=response.model_version,
                        tool_call_count=len(response.tool_calls),
                        usage=response.usage.model_copy() if response.usage is not None else None,
                    )
                )
            if decision.route == "BUSINESS_ACTION" and decision.action == "READ_ONLY_QUERY":
                decision = _refuse_unavailable_order(
                    decision.action_text, conversation=conversation, demo_data=demo_data, trace=trace,
                ) or decision

        budget.check_deadline()
        if decision.changes_application and re.search(
            r"如果|假如|假设|要是|倘若|只有|只要|一旦|(?:^|[\s，。！？,.])若",
            user_message,
        ):
            decision = RoutingDecision(
                route="CLARIFY",
                reply="请说明要核对的条件和订单。符合资格后可生成待确认方案。",
            )
        if trace is not None:
            trace.question_route = decision.route
            trace.business_action = decision.action
        return decision

    raise ModelResponseError("意图识别未获得合法结果。")
