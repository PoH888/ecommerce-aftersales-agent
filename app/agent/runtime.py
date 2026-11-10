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


def _prepare_model_input(
    user_message: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """准备一轮订单查询所需的起始消息和工具清单。

    Args:
        user_message: 用户在本轮输入的原始问题。

    Returns:
        二元组 (messages, tools)。messages 保存按发送顺序排列的起始消息，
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
        },
        {
            "role": "user", # 保存用户问题原文，供模型提取订单线索
            "content": user_message,
        },
    ]

    # 从注册表生成工具清单，使模型收到的定义与执行入口对应
    tools = get_tool_definitions()

    # 按模型客户端需要的顺序返回消息和工具清单
    return messages, tools

class TurnLimitError(RuntimeError):
    """表示本轮剩余的次数或时间不足以继续执行。"""

@dataclass
class _TurnState:
    """保存一轮执行期间共享的消息、工具次数和截止时间。"""
    messages: list[dict[str, Any]]    # 本轮对话消息，供下一次模型请求使用
    remaining_tool_calls: int         # 本轮还允许尝试的工具次数
    deadline: float                   # 以事件循环时钟表示的本轮截止点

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
) -> str:
    """处理一次用户输入，并按需采集模型请求事件。
    
    Args:
        client: 由调用方管理的异步 HTTP 客户端。
        settings: 模型服务配置及本轮的次数和时长限制。
        user_message: 用户在本轮输入的原始问题。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。
        trace: 本轮执行记录，传入时追加模型请求与工具处理的结果摘要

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

    # 准备起始消息和工具定义。本轮后续请求都使用同一个消息列表
    messages, tools = _prepare_model_input(user_message)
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

        # 没有工具调用时，将正文交给用户，本轮到此结束。
        if not response.tool_calls:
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