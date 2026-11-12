from asyncio import get_running_loop
from dataclasses import dataclass
from typing import Any, Literal
from time import perf_counter

import httpx

from app.agent.model_client import (
    ModelResponse,
    ModelResponseError,
    build_assistant_tool_message,
    build_tool_result_message,
    request_model_async,
)
from app.agent.prompts import ORDER_QUERY_SYSTEM_PROMPT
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

class TurnLimitError(RuntimeError):
    """表示本轮剩余的次数或时间不足以继续执行。"""

class ConversationBusyError(RuntimeError):
    """表示同一会话已有一轮正在执行。"""

@dataclass
class _TurnState:
    """保存一轮 Agent 执行期间的消息、候选结果和执行预算。
    Attributes:
        messages: 本轮发送给模型的消息列表，工具结果追加到这里。
        remaining_tool_calls: 本轮剩余的工具调用次数。
        deadline: 用事件循环时钟表示的本轮截止点。
        latest_candidate_orders: 本轮最后一次候选查询的结果。None 表示未查候选，
            空列表表示查过但没有可用候选。
    """
    messages: list[dict[str, Any]]
    remaining_tool_calls: int  
    deadline: float
    latest_candidate_orders: list[dict[str, Any]] | None = None

    def check_deadline(self) -> None:
        """检查本轮是否已经到达截止时间。

        Raises:
            TurnLimitError: 本轮截止时间已到。
        """
        # 用与模型请求相同的时钟检查截止点，到点时结束本轮
        if get_running_loop().time() >= self.deadline:
            raise TurnLimitError("本轮处理时间已用尽。")

def _execute_tool_batch(
    response: ModelResponse,
    state: _TurnState,
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    model_call_number: int | None = None,
    trace: TurnTrace | None = None,
) -> None:
    """顺序执行本批工具、回填结果，并按需采集工具事件。

    工具执行或结果回填发生异常时，记录失败后交给外层处理。
    已扣的次数、此前的工具结果和执行事件保留。
    
    Args:
        response: 含工具调用的模型回复。
        state: 本轮共享的对话消息和剩余工具次数。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。
        trace: 本轮执行记录，传入时追加工具处理事件。

    Raises:
        TurnLimitError: 本批请求数超过剩余工具次数，或本轮截止时间已到。
        ModelResponseError: 本批含有空白或重复的调用标识。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 回复没有工具调用，或工具参数或结果无法编码为合法 JSON。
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

    for call in response.tool_calls:
        # 每次工具尝试前检查时间。到点时停止，保留此前已写入的结果。
        state.check_deadline()

        # 保存当前工具对应的事件对象，供执行后更新状态和耗时
        tool_event: ToolCallTrace | None = None
        if trace is not None:
            tool_event = ToolCallTrace(
                call_number=len(trace.tool_calls) + 1,
                model_call_number=model_call_number,
                call_id=call.call_id,
                tool_name=call.name,
                arguments_summary=summarize_tool_arguments(
                    call.name,
                    call.arguments,
                ),
            )

            # 摘要准备也占用总时限，确认仍有时间后记录本次执行尝试
            state.check_deadline()
            trace.tool_calls.append(tool_event)

        # 每次尝试前先扣一次，工具拒绝请求或抛出异常也计入其中
        state.remaining_tool_calls -= 1

        # 保存本次工具处理的计时起点，供收尾时计算耗时
        started_clock = perf_counter()

        # 保存当前处理阶段，供异常事件指出失败位置
        stage: Literal["EXECUTE", "RESULT_MESSAGE"] = "EXECUTE"
        try:
            # 执行入口检查工具名，查询函数校验参数。身份和资料由程序单独传入
            result = execute_tool(
                call.name,
                call.arguments,
                current_user_id=current_user_id,
                demo_data=demo_data,
            )

            # 转换并回填工具结果，转换失败时将失败位置标为结果消息阶段
            stage = "RESULT_MESSAGE"
            state.messages.append(
                build_tool_result_message(call.call_id, result)
            )

            # 检查当前工具是否负责查候选。成功时保留原顺序，业务错误时暂存空列表
            if call.name == "find_orders":
                state.latest_candidate_orders = (
                    result["data"]["orders"] if result["ok"] else []
                )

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

async def run_agent_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    trace: TurnTrace | None = None,
    history: list[dict[str, Any]] | None = None,
    candidate_orders: list[dict[str, Any]] | None = None
) -> str:
    """处理一次用户输入，并按需采集模型请求事件。
    
    Args:
        client: 由调用方管理的异步 HTTP 客户端。
        settings: 模型服务配置及本轮的次数和时长限制。
        user_message: 用户在本轮输入的原始问题。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。
        trace: 本轮执行记录，传入时追加模型请求与工具处理的结果摘要。
        history: 会话消息列表，正常完成后追加本轮消息。None 表示独立单轮。
        candidate_orders: 会话候选列表，正常完成时接收本轮最后一次候选查询的结果。

    Returns:
        模型给用户的答复正文或追问。

    Raises:
        TurnLimitError: 剩余次数或时间不足以继续执行。
        ModelRequestError: 模型请求超时、认证失败或发生其他请求错误。
        ModelResponseError: 模型回复格式或工具调用标识不合法。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 用户问题为空白，或工具参数或结果无法编码为合法 JSON。
    """
    # 从本轮开始计算唯一截止点
    deadline = get_running_loop().time() + settings.max_turn_seconds

    # 按当前会话的历史准备模型输入，本轮工具结果追加到新列表
    messages, tools = _prepare_model_input(user_message, history=history)

    # 记录本轮用户消息的下标，写回时从这里截取新消息
    turn_start_index = len(messages) - 1
    state = _TurnState(
        messages=messages,
        remaining_tool_calls=settings.max_tool_calls,
        deadline=deadline,
    )

    # 每次迭代最多发出一次模型请求，请求抛出异常时结束本轮
    for model_call_number in range(1, settings.max_model_calls + 1):
        # 检查本轮是否还有时间，到点时停止发出新请求
        state.check_deadline()

        # 保存本次模型客户端调用的计时起点，供事件计算耗时
        started_clock = perf_counter()
        try:
            response = await request_model_async(
                client,
                settings,
                state.messages,
                tools,
                deadline=state.deadline,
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

            # 记录完成后原样抛出异常，由调用方决定如何结束和展示本轮结果
            raise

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

        # 检查模型是否还要调用工具。没有工具调用时，本轮答复已生成
        if not response.tool_calls:
            # 传入会话列表时，补上最终答复，再写回本轮完整消息
            if history is not None:
                state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.text
                    }
                )
                history.extend(state.messages[turn_start_index:])

            # 本轮查过候选且入口提供了会话列表时，替换原列表内容
            if (
                candidate_orders is not None
                and state.latest_candidate_orders is not None
            ):
                candidate_orders[:] = state.latest_candidate_orders

            return response.text

        # 检查是否还有下一次模型请求机会,没有余量时停止这一批工具调用
        if model_call_number == settings.max_model_calls:
            break

        # 执行本批工具并回填结果，同时关联提出调用的模型请求序号
        _execute_tool_batch(
            response,
            state,
            current_user_id=current_user_id,
            demo_data=demo_data,
            model_call_number=model_call_number,
            trace=trace,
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

    Returns:
        本轮生成的答复或追问正文。

    Raises:
        ConversationNotFoundError: 会话编号未知或归属与当前用户不符。
        ConversationBusyError: 同一会话已有一轮正在执行。
        TurnLimitError: 本轮次数或时间预算已用尽。
        ModelRequestError: 模型请求失败。
        ModelResponseError: 模型回复格式或工具调用标识不合法。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 用户问题为空白，或工具参数或结果无法编码为合法 JSON。
        CancelledError: 本轮任务被取消。
    """
    # 检查目标会话是否属于当前用户
    conversation = store.get(
        conversation_id,
        current_user_id=current_user_id,
    )

    # 检查该会话是否已有一轮在执行。忙碌时拒绝新请求，保留正在执行的状态
    if conversation.status == "RUNNING":
        raise ConversationBusyError("该会话正在处理，请稍后再试。")

    # 在第一次 await 前标记会话正在处理，让后续请求能看到占用状态
    conversation.status = "RUNNING"
    try:
        # 使用已核对的用户编号执行本轮，供订单工具检查订单归属
        answer = await run_agent_turn(
            client,
            settings,
            user_message,
            current_user_id=conversation.user_id,
            demo_data=demo_data,
            trace=trace,
            history=conversation.messages,
            candidate_orders=conversation.candidate_orders,
        )
    except BaseException:
        # 执行异常或任务取消时标记失败，再把原异常交给调用方
        conversation.status = "FAILED"
        raise

    # 正常答复后恢复空闲状态，把答复交给入口展示
    conversation.status = "IDLE"
    return answer
