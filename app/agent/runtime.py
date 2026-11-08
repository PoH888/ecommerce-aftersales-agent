from asyncio import get_running_loop
from dataclasses import dataclass
from typing import Any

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
    deadline: float                    # 以事件循环时钟表示的本轮截止点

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
) -> None:
    """按顺序处理模型一次回复提出的工具调用，并更新本轮状态。

    工具执行中的意外异常交由外层处理。已扣的次数和已写入的结果保留在状态中。
    
    Args:
        response: 含工具调用的模型回复。
        state: 本轮共享的对话消息和剩余工具次数。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。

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

        # 每次尝试前先扣一次，工具拒绝请求或抛出异常也计入其中
        state.remaining_tool_calls -= 1

        # 执行入口检查工具名，查询函数校验参数。身份和资料由程序单独传入
        result = execute_tool(
            call.name,
            call.arguments,
            current_user_id=current_user_id,
            demo_data=demo_data,
        )

        # 按原 ID 回填完整结果
        state.messages.append(build_tool_result_message(call.call_id, result))


async def run_agent_turn(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    current_user_id: str,
    demo_data: DemoData | None,
) -> str:
    """处理一次用户输入，返回可展示的答复或追问。
    
    Args:
        client: 由调用方管理的异步 HTTP 客户端。
        settings: 模型服务配置及本轮的次数和时长限制。
        user_message: 用户在本轮输入的原始问题。
        current_user_id: 程序提供的用户编号，用于核对订单归属。
        demo_data: 本轮使用的演示资料快照。None 表示资料不可用。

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
        response = await request_model_async(
            client,
            settings,
            state.messages,
            tools,
            deadline=state.deadline,
        )

        # 检查收到回复时是否仍在预算内，到点时结束本轮
        state.check_deadline()

        # 没有工具调用时，将正文交给用户，本轮到此结束。
        if not response.tool_calls:
            return response.text

        # 检查是否还有下一次模型请求机会,没有余量时停止这一批工具调用
        if model_call_number == settings.max_model_calls:
            break

        # 执行本批工具并按 ID 回填，下一次模型请求会带上这些结果
        _execute_tool_batch(
            response,
            state,
            current_user_id=current_user_id,
            demo_data=demo_data,
        )

    # 最后一次模型请求仍要求调用工具时，向调用方报告模型次数耗尽
    raise TurnLimitError("本轮模型调用次数已用尽。")