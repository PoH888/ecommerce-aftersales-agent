import json
from asyncio import timeout_at
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

import httpx

from opentelemetry.trace import get_current_span
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.model_client import (
    ModelResponse,
    ModelResponseError,
    ModelRetryableError,
    ToolCall,
    build_assistant_tool_message,
    build_tool_result_message,
    request_model_async,
)
from app.agent.prompts import ORDER_QUERY_SYSTEM_PROMPT, ROUTED_BUSINESS_SYSTEM_PROMPT
from app.agent.tools import execute_tool, get_tool_definitions
from app.config import Settings
from app.data.loader import DemoData
from app.agent.tracing import (
    ModelCallTrace,
    ToolCallTrace,
    TurnTrace,
    summarize_tool_arguments,
)
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.aftersales_turn import (
    AFTERSALES_TOOL,
    AFTERSALES_TOOL_NAME,
    handle_aftersales_follow_up,
    handle_aftersales_input,
    product_name_from_order_reply,
)
from app.agent.conversation import ConversationState
from app.agent.execution_budget import TurnBudget, TurnLimitError
from app.agent.question_routing import ActionKind, classify_question_for_turn
from app.agent.consultation_turn import answer_consultation
from app.agent.planning import is_task_follow_up, run_task_plan


def _prepare_model_input(
    user_message: str,
    *,
    history: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """组装模型本轮需要的规则、历史消息和当前问题。

    Args:
        user_message: 用户在本轮输入的原始问题。
        history: 已完整结束的轮次消息，按发送顺序排列。

    Returns:
        二元组 (messages, tools)。messages 是本轮使用的新消息列表，
        tools 保存提供给模型的已注册工具定义。

    Raises:
        ValueError: 用户问题为空或只包含空白字符。
    """
    # 检查本轮用户问题是否有正文
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")

    # 规则在前，用户问题在后。后续的模型回复和工具结果追加到这份列表
    messages: list[dict[str, Any]] = [
        {
            "role": "system", # 提供订单查询、追问和失败说明的规则
            "content": ORDER_QUERY_SYSTEM_PROMPT,
        }
    ]

    # 传入历史时按原顺序加入，保留工具调用和结果的配对
    if history is not None:
        messages.extend(history)

    # 把当前输入放在末尾，作为模型本轮要处理的问题
    messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    # 从注册表生成工具清单，使模型收到的定义与执行入口对应
    tools = get_tool_definitions()

    # 按模型客户端需要的顺序返回消息和工具清单
    return messages, tools


class RepeatedInvalidToolCallError(TurnLimitError):
    """表示模型再次提交本轮已失败的同一普通工具调用。"""

class ConversationBusyError(RuntimeError):
    """表示同一会话已有一轮正在执行。"""


@dataclass
class _TurnState:
    """保存一轮执行消息，并引用整轮共用的预算。

    Attributes:
        messages: 本轮发送给模型的消息，工具结果追加到这里。
        budget: 与意图识别、证据判断共用的预算对象。
        remaining_tool_calls: 从共享预算读取的剩余业务工具次数。
        deadline: 从共享预算读取的整轮截止点。
        latest_candidate_orders: 本轮最近一次完成筛选的候选结果。
        has_query_result: 本轮是否已有普通工具成功返回结果。
        failed_query_calls: 本轮已失败的普通工具请求及错误说明。
    """

    messages: list[dict[str, Any]]
    budget: TurnBudget
    latest_candidate_orders: list[dict[str, Any]] | None = None
    has_query_result: bool = False
    failed_query_calls: dict[tuple[str, str], str] = field(default_factory=dict)
    tool_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def remaining_tool_calls(self) -> int:
        """读取共享预算中的剩余业务工具次数。

        Returns:
            本轮还可执行的业务工具次数。
        """
        return self.budget.remaining_tool_calls

    @property
    def deadline(self) -> float:
        """读取共享的整轮截止点。

        Returns:
            使用事件循环时钟表示的截止点。
        """
        return self.budget.deadline

    def check_deadline(self) -> None:
        """使用共享预算检查整轮时限。

        Raises:
            TurnLimitError: 整轮截止点已经到达。
        """
        self.budget.check_deadline()


async def _await_tool_result(
    operation: Awaitable[Any],
    *,
    deadline: float,
) -> Any:
    """在本轮统一截止点内等待工具处理完成。

    Args:
        operation: 尚待完成的工具处理，可以返回字典或方案结果二元组。
        deadline: 使用事件循环时钟表示的本轮截止点，不是日期时间。

    Returns:
        工具处理完成后的原始结果，保持其业务结构。

    Raises:
        TurnLimitError: 本轮截止点触发，等待被取消。
        TimeoutError: 工具自身发生其他超时，继续交给上层处理。
        CancelledError: 本轮任务被外部取消。
    """
    # 为让普通查询和售后生成遵守同一时限，共用一个等待入口
    tool_timeout = timeout_at(deadline)
    try:
        async with tool_timeout:
            return await operation
    except TimeoutError as error:
        # 检查是否由本轮截止点触发，触发时转换为已有的预算错误
        # 其他超时保留原异常，避免错误归因
        if tool_timeout.expired():
            raise TurnLimitError("本轮处理时间已用尽。") from error
        raise

async def _execute_tool_batch(
    response: ModelResponse,
    state: _TurnState,
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    model_call_number: int | None = None,
    trace: TurnTrace | None = None,
    aftersales_draft: ConversationState | None = None,
    user_message: str = "",
    now: datetime | None = None,
    offload_reads: bool = False,
) -> str | None:
    """顺序执行本批工具、回填结果，并按需采集工具事件。

    工具执行或结果回填发生异常时，记录失败后交给外层处理。
    已扣的次数、此前的工具结果和执行事件保留。
    
    Args:
        response: 含工具调用的模型回复。
        state: 本轮共享的消息、工具状态及执行预算。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。
        session_factory: 工单查询使用的数据库会话工厂。
            None 表示本次未接入数据库。
        model_call_number: 提出本批工具调用的模型请求序号，用于关联执行记录。
        trace: 本轮执行记录，传入时追加工具处理事件。
        aftersales_draft: 本轮使用的临时售后会话，普通查单时为 None。
        user_message: 本轮用户原文，供售后工具核对订单和描述。
        now: 调用方指定的带时区业务时间。None 表示由业务函数读取当前时间。
        offload_reads: 规划执行器传入时允许同步查询与独立步骤重叠。

    Returns:
        售后工具生成的本轮答复。
        普通工具全部失败时，返回本批的错误说明，供本轮结束时展示。
        本轮已有普通工具成功返回结果时，返回 None。

    Raises:
        TurnLimitError: 本批请求数超过剩余工具次数，或本轮截止时间已到。
        RepeatedInvalidToolCallError: 再次收到本轮已失败的同一普通工具调用。
        ModelResponseError: 本批含有空白或重复的调用标识。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 回复没有工具调用、工具参数或结果无法编码为合法 JSON，
            或执行资格规则时收到缺少时区的业务时间。
    """
    # 检查本批请求数是否超过本轮余量
    if len(response.tool_calls) > state.remaining_tool_calls:
        raise TurnLimitError("本批工具调用超过本轮剩余次数。")

    # 记录本批已经检查过的调用 ID，用于识别重复标识
    seen_call_ids: set[str] = set()
    for call in response.tool_calls:
        # 检查每条请求的调用 ID
        if not call.call_id.strip() or call.call_id in seen_call_ids:
            raise ModelResponseError("本批工具调用标识为空白或重复。")
        seen_call_ids.add(call.call_id)

    # 写入整批请求前检查截止点。时间用尽时结束本轮
    state.check_deadline()
    state.messages.append(build_assistant_tool_message(response))    

    # 保存售后工具生成的答复，供运行时结束本轮
    aftersales_reply: str | None = None

    # 保存本批普通工具的错误说明，供轮末回答使用
    query_error_messages: list[str] = []

    for call in response.tool_calls:
        # 检查本轮是否还有时间处理下一条请求。时间用尽时结束本轮
        state.check_deadline()

        execution_arguments = call.arguments
        if (
            call.name == "search_policy" and user_message.strip()
            and isinstance(call.arguments.get("query"), str)
            and call.arguments["query"].strip()
        ):
            # 取消查询改写后由程序绑定原文，不能只依赖模型遵守提示词。
            # 缺失/无效参数仍交由工具拒绝，不用原文掩盖参数错误。
            execution_arguments = {**call.arguments, "query": user_message}

        # 用工具名和排序后的 JSON 参数识别请求。字段顺序变化时仍能匹配
        arguments_key = json.dumps(
            execution_arguments,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        call_key = (call.name, arguments_key)

        # 检查同一请求在本轮是否已经失败。再次提交时带上原错误并结束本轮
        previous_error_message = state.failed_query_calls.get(call_key)
        if previous_error_message is not None:
            raise RepeatedInvalidToolCallError(
                f"本轮因重复的无效工具调用而停止。{previous_error_message}"
            )

        # 参数比较和摘要也占用时间，完成后再检查并占用实际执行额度
        arguments_summary = (
            summarize_tool_arguments(call.name, execution_arguments)
            if trace is not None else {}
        )
        tool_call_number = state.budget.take_tool_call()

        tool_event: ToolCallTrace | None = None
        if trace is not None:
            tool_event = ToolCallTrace(
                call_number=tool_call_number,
                model_call_number=model_call_number,
                call_id=call.call_id,
                tool_name=call.name,
                arguments_summary=arguments_summary,
            )
            trace.tool_calls.append(tool_event)

        # 保存本次工具处理的计时起点，供收尾时计算耗时
        started_clock = perf_counter()

        # 保存当前处理阶段，供异常事件指出失败位置
        stage: Literal["EXECUTE", "RESULT_MESSAGE"] = "EXECUTE"
        try:
            if aftersales_draft is not None and call.name == AFTERSALES_TOOL_NAME:
                # 为让生成前查重也受本轮时限约束，通过统一入口等待
                proposal, result = await _await_tool_result(
                    handle_aftersales_input(
                        call.arguments,
                        conversation=aftersales_draft,
                        user_message=user_message,
                        demo_data=demo_data,
                        session_factory=session_factory,
                        now=now,
                    ),
                    deadline=state.deadline,
                )

                # 根据工具处理状态，取出给用户的答复或失败说明。
                aftersales_reply = (
                    result["data"]["reply"] if result["ok"] else result["error"]["message"]
                )

                # 检查工具处理是否成功、是否生成新方案。两项都满足时暂存方案。
                if result["ok"] and proposal is not None:
                    aftersales_draft.proposal = proposal

                # 有执行记录时，从工具结果读取核查状态，供评测区分追问、拒绝和资格结论
                if trace is not None:
                    trace.record_aftersales_result(result)
            else:
                # 为保持普通工具的时限规则，使用同一个等待入口。
                result = await _await_tool_result(
                    execute_tool(
                        call.name,
                        execution_arguments,
                        current_user_id=current_user_id,
                        demo_data=demo_data,
                        now=now,
                        session_factory=session_factory,
                        **({"offload_sync": True} if offload_reads else {}),
                    ),
                    deadline=state.deadline,
                )
                if trace is not None and call.name in {"get_order", "get_logistics", "check_eligibility"}:
                    trace.record_aftersales_result(result, eligibility_tool=call.name == "check_eligibility")

                # 检查普通工具的返回状态。成功时标记本轮已有查询结果
                if result["ok"]:
                    state.has_query_result = True
                else:
                    # 保存给用户的错误说明，同时记下这组失败的参数。
                    error_message = result["error"]["message"]
                    query_error_messages.append(error_message)
                    state.failed_query_calls[call_key] = error_message

            # 转换并回填工具结果，转换失败时将失败位置标为结果消息阶段
            stage = "RESULT_MESSAGE"
            state.messages.append(
                build_tool_result_message(call.call_id, result)
            )
            state.tool_results[call.call_id] = result

            # 只在候选筛选完成时更新列表。参数或资料有问题时，沿用此前的候选结果
            if call.name == "find_orders":
                if result["ok"]:
                    state.latest_candidate_orders = result["data"]["orders"]
                elif result["error"]["code"] == "NO_MATCH":
                    state.latest_candidate_orders = []

        except BaseException as error:
            # 检查本次是否有事件对象，有时保存失败状态、阶段和异常类型
            if tool_event is not None:
                tool_event.status = "FAILED"
                tool_event.error_stage = stage
                tool_event.error_type = type(error).__name__

            # 记录后原样抛出异常，由外层结束本轮
            raise
        else:
            # 检查工具正常返回的 ok 字段，分别记录成功或业务错误
            if tool_event is not None:
                if result["ok"]:
                    tool_event.status = "SUCCEEDED"
                else:
                    tool_event.status = "BUSINESS_ERROR"
                    tool_event.error_code = result["error"]["code"]
        finally:
            # 本次处理结束时填写毫秒耗时，覆盖正常返回和抛异常两条路径
            if tool_event is not None:
                tool_event.duration_ms = round(
                    (perf_counter() - started_clock) * 1000,
                    3,
                )

        # 本次工具的状态和耗时记录完成后，检查是否还有时间继续
        state.check_deadline()

    # 本轮只有普通工具错误时，按执行顺序合并本批提示，相同说明只保留一次
    if query_error_messages and not state.has_query_result:
        return "\n".join(dict.fromkeys(query_error_messages))

    return aftersales_reply


def _apply_aftersales_draft(conversation: ConversationState, draft: ConversationState) -> None:
    """在售后工具成功返回后同步申请字段，保留会话的身份和历史。"""
    conversation.intent = draft.intent
    conversation.reason = draft.reason
    conversation.order_selection = draft.order_selection
    conversation.proposal = draft.proposal
    conversation.displayed_order_batch = draft.displayed_order_batch
    conversation.missing_fields[:] = draft.missing_fields


async def _finish_aftersales_turn(
    response: ModelResponse,
    state: _TurnState,
    *,
    conversation: ConversationState,
    user_message: str,
    demo_data: DemoData | None,
    session_factory: async_sessionmaker[AsyncSession] | None,
    trace: TurnTrace | None,
    now: datetime | None,
    model_call_number: int | None = None,
) -> str:
    # 在同一份草稿中执行模型提取结果和直接核实的线索，避免失败时写回部分信息。
    draft = replace(conversation, missing_fields=conversation.missing_fields.copy())
    answer = await _execute_tool_batch(
        response,
        state,
        current_user_id=conversation.user_id,
        demo_data=demo_data,
        session_factory=session_factory,
        model_call_number=model_call_number,
        trace=trace,
        aftersales_draft=draft,
        user_message=user_message,
        now=now,
    )
    state.check_deadline()
    if answer is None:
        raise ModelResponseError("售后信息处理没有生成答复。")

    _apply_aftersales_draft(conversation, draft)
    conversation.messages.extend([
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": answer},
    ])
    return answer


async def _run_planned_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    conversation: ConversationState,
    demo_data: DemoData | None,
    session_factory: async_sessionmaker[AsyncSession] | None,
    budget: TurnBudget,
    trace: TurnTrace | None,
    now: datetime | None,
    before_application_change: Callable[[], Awaitable[None]] | None,
) -> str:
    """按共享预算执行只读计划，条件满足时复用售后工具和事务入口。"""
    async def execute(
        name: str, arguments: dict[str, str], model_call: int | None
    ) -> dict[str, Any]:
        call = ToolCall(call_id=uuid4().hex, name=name, arguments=arguments)
        state = _TurnState(messages=[], budget=budget)
        try:
            await _execute_tool_batch(
                ModelResponse(model=settings.model_name, tool_calls=[call]), state,
                current_user_id=conversation.user_id, demo_data=demo_data,
                session_factory=session_factory, model_call_number=model_call,
                trace=trace, now=now, offload_reads=True,
            )
        except TimeoutError:
            return {"ok": False, "error": {
                "code": "TOOL_TIMEOUT", "message": "查询超时，请稍后重试。",
            }}
        return state.tool_results[call.call_id]

    budget.check_deadline()
    proposal = conversation.proposal
    # 保护用户仍在补充或确认的申请，物流反馈在这时仅返回查询结果。
    allow_logistics_proposal = not conversation.missing_fields and (
        proposal is None or not proposal.is_active(now=datetime.now(UTC) if now is None else now)
    )
    outcome = await run_task_plan(
        client, settings, user_message, pending=conversation.pending_task,
        message_index=len(conversation.messages), budget=budget, trace=trace,
        execute=execute, allow_logistics_proposal=allow_logistics_proposal,
    )
    reply = outcome.reply
    application = outcome.application
    draft = None
    if application is not None:
        # 此处才进入既有申请事务，条件不成立的查询不作废原方案。
        budget.check_deadline()
        if budget.remaining_tool_calls < 1:
            raise TurnLimitError("本轮没有剩余工具次数生成方案。")
        if before_application_change is not None:
            await before_application_change()
        conversation.invalidate_proposal()
        draft = replace(
            conversation, intent=application.intent, reason=application.reason,
            order_selection=application.selection, proposal=None,
            displayed_order_batch=None, missing_fields=[],
        )
        state = _TurnState(messages=[], budget=budget)
        response = ModelResponse(model=settings.model_name, tool_calls=[ToolCall(
            call_id=uuid4().hex, name=AFTERSALES_TOOL_NAME,
            arguments={"intent": application.intent},
        )])
        answer = await _execute_tool_batch(
            response, state, current_user_id=conversation.user_id, demo_data=demo_data,
            session_factory=session_factory, trace=trace, aftersales_draft=draft,
            user_message=user_message, now=now,
        )
        if answer is None:
            raise ModelResponseError("售后信息处理没有生成答复。")
        reply = f"{reply}\n{answer}" if reply else answer

    budget.check_deadline()
    if draft is not None:
        _apply_aftersales_draft(conversation, draft)
    conversation.pending_task = outcome.pending
    conversation.messages.extend([
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": reply},
    ])
    return reply


async def run_agent_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    trace: TurnTrace | None = None,
    history: list[dict[str, Any]] | None = None,
    candidate_orders: list[dict[str, Any]] | None = None,
    conversation: ConversationState | None = None,
    now: datetime | None = None,
    budget: TurnBudget | None = None,
    business_action: ActionKind | None = None,
    before_application_change: Callable[[], Awaitable[None]] | None = None,
) -> str:
    """处理一次用户输入，并按需采集模型请求事件。
    
    Args:
        client: 由调用方管理的异步 HTTP 客户端。
        settings: 模型服务配置及本轮的次数和时长限制。
        user_message: 用户在本轮输入的原始问题。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。
        session_factory: 工单查询使用的数据库会话工厂。
            None 表示本次未接入数据库。
        trace: 本轮执行记录，传入时追加模型请求与工具处理的结果摘要。
        history: 会话消息列表，正常完成后追加本轮消息。None 表示独立单轮。
        candidate_orders: 会话候选列表，正常完成时接收本轮最后一次候选查询的结果。
        conversation: 当前会话，提供历史和候选，并接收售后申请及方案更新。
        now: 调用方指定的带时区业务时间。None 表示由业务函数读取当前时间。
        budget: 整轮共用的预算。None表示兼容独立调用，在此创建一次。
        business_action: 分流阶段确定的业务动作；NONE不能进入本函数。
            None表示保留原调用方式，咨询和无关问题由外层直接处理。
        before_application_change: 持久化入口提供的事务回调，仅在条件计划开始办理时执行。

    Returns:
        本轮给用户的答复或追问。

    Raises:
        TurnLimitError: 本轮次数或时间用尽，或模型重复提交了已失败的工具调用。
        ModelRequestError: 模型请求超时、认证失败或发生其他请求错误。
        ModelResponseError: 模型回复格式、工具调用标识或请求的工具不合法。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 用户问题为空白、会话归属与当前用户不同、
            业务时间缺少时区、业务动作不支持或缺少必要会话，
            或工具参数或结果无法编码为合法 JSON。
        RuntimeError: 已识别的取消或查看操作没有生成预期答复。
    """
    # 检查调用方提供的业务时间是否带时区。缺少时区时，在更新申请或请求模型前结束本轮
    if now is not None and now.utcoffset() is None:
        raise ValueError("业务时间必须带时区。")

    # 外层已处理过分类或咨询时，必须继续使用同一份预算
    budget = budget if budget is not None else TurnBudget.create(settings)

    # 有会话时使用已核对的历史和候选。
    aftersales_only = False
    if conversation is not None:
        if conversation.user_id != current_user_id:
            raise ValueError("会话所属用户与当前用户不一致。")
        history = conversation.messages
        candidate_orders = conversation.candidate_orders
        aftersales_only = (
            conversation.intent is not None or bool(conversation.missing_fields)
        )

    if business_action == "PLAN_TASK":
        if conversation is None or not user_message.strip():
            raise ValueError("规划任务需要当前会话和用户消息。")
        return await _run_planned_turn(
            client, settings, user_message, conversation=conversation,
            demo_data=demo_data, session_factory=session_factory, budget=budget,
            trace=trace, now=now, before_application_change=before_application_change,
        )

    messages, tools = _prepare_model_input(user_message, history=history)
    budget.check_deadline()

    if business_action is not None:
        if conversation is None:
            raise ValueError("按已识别动作执行业务时必须提供会话。")
        messages[0] = {
            **messages[0],
            "content": messages[0]["content"] + "\n" + ROUTED_BUSINESS_SYSTEM_PROMPT,
        }

        if business_action == "READ_ONLY_QUERY":
            # 查询仍记录历史，但不能覆盖当前申请正在使用的候选上下文。
            if aftersales_only or conversation.proposal is not None:
                candidate_orders = None
            aftersales_only = False
            read_only_names = {
                "find_orders", "get_order", "get_logistics",
                "check_eligibility", "find_existing_ticket",
            }
            tools = [
                tool for tool in tools
                if tool["function"]["name"] in read_only_names
            ]
        elif business_action == "UPDATE_APPLICATION":
            # 用户明确修改后，后续模型请求即使失败也不能继续确认旧方案。
            conversation.invalidate_proposal()
            aftersales_only = True
            tools = [AFTERSALES_TOOL]
        elif business_action in {"CANCEL_APPLICATION", "VIEW_PROPOSAL"}:
            # 复用原服务处理已识别动作，避免再次用短句匹配长句或混合请求。
            operation_text = (
                "取消申请"
                if business_action == "CANCEL_APPLICATION" else "查看方案"
            )
            reply = handle_aftersales_follow_up(
                conversation, operation_text, now=now
            )
            if reply is None:
                raise RuntimeError("直接业务操作没有生成答复。")
            conversation.messages.extend(
                [messages[-1], {"role": "assistant", "content": reply}]
            )
            return reply
        else:
            raise ValueError("当前路线没有可执行的业务动作。")

    elif conversation is not None:
        # 兼容尚未迁移的调用入口，继续保留原来的处理方式。
        if aftersales_only or conversation.proposal is not None:
            reply = handle_aftersales_follow_up(
                conversation, user_message, now=now
            )
            if reply is not None:
                conversation.messages.extend(
                    [messages[-1], {"role": "assistant", "content": reply}]
                )
                return reply
        tools = (
            [AFTERSALES_TOOL] if aftersales_only else [*tools, AFTERSALES_TOOL]
        )

    allowed_tool_names = (
        {tool["function"]["name"] for tool in tools}
        if business_action is not None else None
    )

    # 记录本轮用户消息的下标，写回时从这里截取新消息
    turn_start_index = len(messages) - 1
    state = _TurnState(
        messages=messages,
        budget=budget,
    )

    if aftersales_only and conversation is not None:
        product_reply = product_name_from_order_reply(
            user_message, conversation=conversation, demo_data=demo_data,
        )
        if product_reply is not None:
            response = ModelResponse(model=settings.model_name, tool_calls=[ToolCall(
                call_id=uuid4().hex,
                name=AFTERSALES_TOOL_NAME,
                arguments={"product_name": product_reply},
            )])
            return await _finish_aftersales_turn(
                response, state, conversation=conversation, user_message=user_message,
                demo_data=demo_data, session_factory=session_factory, trace=trace, now=now,
            )

    # 保存最近一批查询的错误说明。模型结束时用它回答只有失败结果的查询。
    query_error_reply: str | None = None

    # 标记本轮是否已用过唯一一次重试机会。
    model_retry_used = False

    # 每次迭代发起一次模型请求。重试也使用下一个调用序号。

    while state.budget.remaining_model_calls > 0:
        model_call_number = state.budget.take_model_call()

        # 保存本次模型客户端调用的计时起点，供事件计算耗时
        started_clock = perf_counter()
        try:
            response = await request_model_async(
                client,
                settings,
                state.messages,
                tools,
                deadline=state.deadline,
                tool_choice="required" if aftersales_only else "auto",
            )
        except BaseException as error:
            # 检查调用方是否提供记录对象，有记录对象时追加失败事件
            if trace is not None:
                trace.model_calls.append(
                    ModelCallTrace(
                        call_number=model_call_number,
                        status="FAILED",
                        duration_ms=round(
                            (perf_counter() - started_clock) * 1000,
                            3,
                        ),
                        error_type=type(error).__name__,
                    )
                )

            # 检查本次故障类型。认证失败、响应格式错误和取消都交给调用方
            if not isinstance(error, ModelRetryableError):
                raise

            # 检查整轮剩余时间。总时限已到时，由截止检查结束本轮
            state.check_deadline()

            # 检查重试机会和模型总次数。任一用尽时，抛出本次请求的错误
            if model_retry_used or state.budget.remaining_model_calls == 0:
                raise

            # 消耗重试机会，用同一份消息进入下一次模型请求
            model_retry_used = True
            get_current_span().add_event("model.retry", {"error.type": type(error).__name__})
            continue

        # 检查调用方是否提供记录对象，有记录对象时追加成功响应摘要
        if trace is not None:
            trace.model_calls.append(
                ModelCallTrace(
                    call_number=model_call_number,
                    status="SUCCEEDED",
                    duration_ms=round(
                        (perf_counter() - started_clock) * 1000,
                        3,
                    ),
                    model=response.model,
                    model_version=response.model_version,
                    tool_call_count=len(response.tool_calls),
                    # 复制用量快照，避免后续修改响应对象时改写历史记录
                    usage=(
                        response.usage.model_copy()
                        if response.usage is not None
                        else None
                    ),
                )
            )

        # 检查收到回复时是否仍在预算内，到点时结束本轮
        state.check_deadline()

        if allowed_tool_names is not None and any(
            call.name not in allowed_tool_names for call in response.tool_calls
        ):
            raise ModelResponseError("模型请求了本轮业务动作未开放的工具。")

        # 售后工具直接产生本轮答复。执行前确认模型只提交了这一个调用
        if conversation is not None and (
            aftersales_only
            or any(call.name == AFTERSALES_TOOL_NAME for call in response.tool_calls)
        ):
            if (
                len(response.tool_calls) != 1
                or response.tool_calls[0].name != AFTERSALES_TOOL_NAME
            ):
                # 模型已选择售后，但这一批无法单独执行。收窄工具清单，让模型从原消息重新提取。
                if not aftersales_only and state.budget.remaining_model_calls > 0:
                    aftersales_only = True
                    tools = [AFTERSALES_TOOL]
                    continue
                raise ModelResponseError("本轮需要一次独立的售后信息提取。")

            return await _finish_aftersales_turn(
                response, state, conversation=conversation, user_message=user_message,
                demo_data=demo_data, session_factory=session_factory, trace=trace, now=now,
                model_call_number=model_call_number,
            )

        # 模型结束调用时，选择用户实际看到的答复。
        if not response.tool_calls:
            # 本轮只有查询错误时，用工具的真实说明回答。
            answer = query_error_reply if query_error_reply is not None else response.text

            # 写入实际展示的答复，供下轮读取。
            if history is not None:
                state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )
                history.extend(state.messages[turn_start_index:])

            # 检查本轮是否有候选结果可写回。空列表也要写回，用于清除旧候选。
            if (
                candidate_orders is not None
                and state.latest_candidate_orders is not None
            ):
                candidate_orders[:] = state.latest_candidate_orders

            return answer

        # 检查是否还有一次模型请求机会。预算耗尽时结束循环。
        if state.budget.remaining_model_calls == 0:
            break

        # 执行本批工具，同时保存最后一批错误说明。
        # 后续查询修正成功时，返回的 None 会清除该说明。
        query_error_reply = await _execute_tool_batch(
            response,
            state,
            current_user_id=current_user_id,
            demo_data=demo_data,
            session_factory=session_factory,
            model_call_number=model_call_number,
            trace=trace,
            now=now,
        )

    # 最后一次模型请求仍要求调用工具时，向调用方报告模型次数耗尽
    raise TurnLimitError("本轮模型调用次数已用尽。")

async def run_conversation_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
    demo_data: DemoData | None,
    trace: TurnTrace | None = None,
    now: datetime | None = None,
) -> str:
    """核对会话归属，并独占该会话执行一轮 Agent。

    Args:
        client: 由调用方管理的异步 HTTP 客户端。
        settings: 模型服务配置及本轮执行预算。
        user_message: 用户本轮输入的原文。
        store: 当前进程中多轮共用的会话存储。
        conversation_id: 本轮要继续的会话编号。
        current_user_id: 程序确认的用户编号，用于核对会话归属。
        demo_data: 订单工具使用的演示资料快照。None 表示资料不可用。
        trace: 可选的本轮执行记录，用于收集模型和工具事件。
        now: 调用方指定的带时区业务时间，供资格判断和轮末方案检查使用。
            None 表示在各业务判断处读取当前 UTC 时间。

    Returns:
        本轮生成的答复或追问正文。

    Raises:
        ConversationNotFoundError: 会话编号未知或归属与当前用户不符。
        ConversationBusyError: 同一会话已有一轮正在执行。
        TurnLimitError: 本轮次数或时间用尽，或模型重复提交了已失败的工具调用。
        ModelRequestError: 模型请求失败。
        ConsultationSearchError: 咨询检索发生来源、版本或服务故障。
        RuntimeError: 分流结果缺少应有答复。
        ModelResponseError: 模型回复格式或工具调用标识不合法。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 用户问题为空白、业务时间缺少时区，
            或工具参数或结果无法编码为合法 JSON。
        CancelledError: 本轮任务被取消。
    """
    conversation = store.get(
        conversation_id,
        current_user_id=current_user_id,
    )
    if conversation.status == "RUNNING":
        raise ConversationBusyError("该会话正在处理，请稍后再试。")
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")
    if now is not None and now.utcoffset() is None:
        raise ValueError("业务时间必须带时区。")

    budget = TurnBudget.create(settings)
    # 分类也属于本轮处理，必须在首次await前占用会话。
    conversation.status = "RUNNING"
    try:
        if conversation.pending_task is not None and not is_task_follow_up(
            user_message, conversation.pending_task,
        ):
            conversation.pending_task = None
        decision = await classify_question_for_turn(
            client,
            settings,
            user_message,
            conversation=conversation,
            budget=budget,
            trace=trace,
            demo_data=demo_data,
        )

        # 明确修改后，即使后续咨询或模型请求失败，也不能继续确认旧方案。
        if decision.action == "UPDATE_APPLICATION":
            conversation.invalidate_proposal()

        answer = decision.reply
        if decision.needs_retrieval:
            _, answer = await answer_consultation(
                client,
                settings,
                user_message,
                decision=decision,
                current_user_id=current_user_id,
                demo_data=demo_data,
                budget=budget,
                trace=trace,
            )

        if decision.action != "NONE":
            consultation_reply = answer
            answer = await run_agent_turn(
                client,
                settings,
                user_message,
                current_user_id=current_user_id,
                demo_data=demo_data,
                trace=trace,
                conversation=conversation,
                now=now,
                budget=budget,
                business_action=decision.action,
            )
            if consultation_reply is not None:
                answer = f"{consultation_reply}\n\n{answer}"
                # 业务运行时已写入本轮历史，改为实际展示的合并答复。
                conversation.messages[-1]["content"] = answer
        else:
            if answer is None:
                raise RuntimeError("当前分流结果缺少应有答复。")
            conversation.messages.extend(
                [
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": answer},
                ]
            )
    except BaseException:
        conversation.status = "FAILED"
        raise

    checked_at = datetime.now(UTC) if now is None else now
    proposal = conversation.proposal
    if proposal is not None and proposal.is_active(now=checked_at):
        conversation.status = "WAITING_FOR_CONFIRMATION"
    elif conversation.missing_fields or conversation.pending_task is not None:
        conversation.status = "WAITING_FOR_INPUT"
    else:
        conversation.status = "IDLE"
    return answer
