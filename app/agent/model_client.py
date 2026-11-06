import json
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings


class ToolCall(BaseModel):
    """保存模型提出的一次工具调用请求。"""
    model_config = ConfigDict(strict=True, extra="forbid")

    # 调用标识
    call_id: str = Field(min_length=1)
    # 工具名
    name: str = Field(min_length=1)
    # 解析后的参数字典
    arguments: dict[str, Any]

class ModelUsage(BaseModel):
    """保存一次模型请求的 Token 用量。"""
    model_config = ConfigDict(strict=True, extra="forbid")

    # 输入消耗
    input_tokens: int | None = Field(default=None, ge=0)
    # 输出消耗
    output_tokens: int | None = Field(default=None, ge=0)
    # 保留服务返回的总量
    total_tokens: int | None = Field(default=None, ge=0)

class ModelResponse(BaseModel):
    """汇总一次模型调用成功后交给 Agent 的结果。"""
    model_config = ConfigDict(strict=True, extra="forbid")

    # 响应中的模型标识
    model: str = Field(min_length=1)
    # 仅服务明确返回固定版本时才填写；无法取得时保留 None
    model_version: str | None = Field(default=None, min_length=1)
    # 模型正文及原有格式；仅工具调用时允许没有正文
    text: str = ""
    # 按模型返回顺序保存调用；未提出调用时，为当前对象创建空列表
    tool_calls: list[ToolCall] = Field(default_factory=list)
    # 保存本次请求的用量对象
    usage: ModelUsage | None = None

class ModelResponseError(ValueError):
    """表示模型响应无法转换为项目要求的结构。调用方通过此异常识别响应解析失败，并决定如何向用户报告"""


def parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    """将模型返回的工具参数文本转为参数字典。让后续客户端能够明确区分“响应解析失败”和超时、认证失败
    
    Args:
        raw_arguments: 模型返回的参数原值，正常情况下为 JSON 字符串。
    
    Returns:
        dict[str, Any]: 参数名到参数值的映射，供后续构造 ToolCall 使用。
    
    Raises:
        ModelResponseError: 参数不是字符串、JSON 解析失败，或者解析结果不是字典。
    """
    # 检查模型返回的参数类型
    if not isinstance(raw_arguments, str):
        raise ModelResponseError("工具参数必须是 JSON 字符串。")
    
    # 参数文本转化为 Python 数据
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ModelResponseError("工具参数 JSON 解析失败。") from exc
    
    # 检查解析结果
    if not isinstance(arguments, dict):
        raise ModelResponseError("工具参数的 JSON 顶层必须是对象。")

    # 返回后用于构造 ToolCall.arguments
    return arguments

def parse_tool_call(raw_call: Any) -> ToolCall:
    """将 DeepSeek 返回的一条工具调用转换为项目内部的 ToolCall
    
    Args:
        raw_call: 模型响应中 message.tool_calls 列表的一项。
    
    Returns:
        ToolCall: 包含原始调用标识、工具名和已解析参数的调用记录。
    
    Raises:
        ModelResponseError: 调用结构无效、参数解析失败，或标识和名称校验失败。
    """
    # 检查单条工具调用的外层结构
    if not isinstance(raw_call, dict):
        raise ModelResponseError("工具调用必须是对象。")
    # 检查模型请求的调用类型，只有 function 调用才能按下方结构解析。
    if raw_call.get("type") != "function":
        raise ModelResponseError("工具调用类型必须是 function。")

    # 取出保存工具名和参数结构的 function 对象
    function_data = raw_call.get("function")
    if not isinstance(function_data, dict):
        raise ModelResponseError("工具调用缺少有效的 function 对象。")

    # 将工具参数文本转换成字典。解析失败时沿用参数解析函数抛出的响应错误
    arguments = parse_tool_arguments(function_data.get("arguments"))

    # 检查调用标识和工具名。
    try:
        return ToolCall(
            call_id=raw_call.get("id"),
            name=function_data.get("name"),
            arguments=arguments,
        )
    except ValidationError as exc:
        raise ModelResponseError("工具调用的标识或名称无效。") from exc

def parse_model_response(raw_response: Any) -> ModelResponse:
    """将 DeepSeek 的非流式响应转换为项目统一的模型结果。

    Args:
        raw_response: HTTP 响应经 JSON 解码后得到的 Python 值。

    Returns:
        ModelResponse: 包含正文、工具调用、模型标识和用量的结果。

    Raises:
        ModelResponseError: 响应结构无效、模型未正常结束或结果校验失败。
    """
    # 检查响应外层
    if not isinstance(raw_response, dict):
        raise ModelResponseError("模型响应必须是对象。")
    
    # choices 保存模型生成的候选的回复
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ModelResponseError("模型响应必须包含一条候选回复。")
    
    # 取出本次要使用的候选
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ModelResponseError("模型候选回复必须是对象。")

    # 检查生成的结束原因，截断或中断的内容不能作为成功结果
    finish_reason = choice.get("finish_reason")
    if finish_reason not in ("stop", "tool_calls"):
        raise ModelResponseError("模型生成未正常完成。")

    # message 保存模型正文和工具请求
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ModelResponseError("模型响应缺少有效的 message 对象。")

    # 取出回复正文，无正文时使用空字符串
    text = message.get("content")
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise ModelResponseError("模型回复正文必须是文本。")

    # 取出待转换的工具调用，缺失时使用空列表
    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls is None:
        raw_tool_calls = []
    if not isinstance(raw_tool_calls, list):
        raise ModelResponseError("模型的工具调用必须是列表。")

    # 核对结束原因与调用列表，仅声明工具调用时才应出现调用项
    if bool(raw_tool_calls) != (finish_reason == "tool_calls"):
        raise ModelResponseError("模型结束原因与工具调用列表不一致。")

    # 回复至少要提供有效正文或工具调用
    if not text.strip() and not raw_tool_calls:
        raise ModelResponseError("模型未返回可用正文或工具调用。")

    # 按返回顺序转换每条工具调用
    tool_calls = [parse_tool_call(raw_call) for raw_call in raw_tool_calls]

    # 读取本次请求的 Token 用量
    raw_usage = raw_response.get("usage")
    if raw_usage is not None and not isinstance(raw_usage, dict):
        raise ModelResponseError("模型用量必须是对象。")

    try:
        # 未取得用量时保留 None。取得后映射为项目使用的三个计数字段
        usage = None
        if raw_usage is not None:
            usage = ModelUsage(
                input_tokens=raw_usage.get("prompt_tokens"),
                output_tokens=raw_usage.get("completion_tokens"),
                total_tokens=raw_usage.get("total_tokens"),
            )

        # 保留服务返回的模型标识，将已转换的数据统一交给 Agent
        return ModelResponse(
            model=raw_response.get("model"),
            text=text,
            tool_calls=tool_calls,
            usage=usage,
        )
    except ValidationError as exc:
        raise ModelResponseError("模型标识或用量字段无效。") from exc


class ModelRequestError(RuntimeError):
    """表示模型请求在网络传输或 HTTP 状态检查阶段失败。"""

class ModelTimeoutError(ModelRequestError):
    """表示请求模型服务时，网络操作超过等待限制。"""

class ModelAuthenticationError(ModelRequestError):
    """表示模型服务拒绝了本次请求使用的访问凭证。"""

def request_model(
        client: httpx.Client,
        settings: Settings,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *, # 后面的参数必须按名字传
        tool_choice: Literal["auto", "required"] = "auto",
) -> ModelResponse:
    """向 DeepSeek 发送一次非流式请求，并转换返回结果。
    
    Args:
        client: 由调用方管理的 HTTP 客户端，用于发送和复用连接。
        settings: 模型服务地址、模型名、访问凭证和超时配置。
        messages: 按顺序发送给模型的对话消息。
        tools: 本次提供给模型的工具定义。
        tool_choice: 有工具时使用的选择方式。auto 由模型决定，required 要求发起调用。
    
    Returns:
        ModelResponse: 包含正文、工具调用和用量的统一结果。

    Raises:
        ModelTimeoutError: 请求期间的网络操作超时。
        ModelAuthenticationError: 模型服务返回 HTTP 401。
        ModelRequestError: 发生其他网络错误，或服务器返回其他非成功状态。
        ModelResponseError: 响应无法解码为 JSON，或响应结构无效
    """
    # 将服务根地址和接口路径拼接成请求地址
    url = f"{str(settings.model_base_url).rstrip('/')}/chat/completions"

    # 取出访问凭证放入认证头，供模型服务验证本次请求
    headers = {"Authorization": f"Bearer {settings.model_api_key.get_secret_value()}"}

    # 指定模型和对话。使用完整 JSON 回复，并允许验收时要求模型调用工具
    payload: dict[str, Any] = {
        "model": settings.model_name,
        "messages": messages,
        "stream": False,
        "thinking": {"type": "disabled"},
    }

    # 本次有可用工具时，将工具定义和选择方式一起发送给模型
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice

    # 发送一次模型请求。收到响应后继续检查状态码
    try:
        response = client.post(
            url,
            headers=headers,
            json=payload,
            timeout=settings.max_turn_seconds,
            follow_redirects=False,
        )
    except httpx.TimeoutException:
        raise ModelTimeoutError("等待模型服务超时。") from None
    except httpx.RequestError:
        raise ModelRequestError("发送模型请求失败。") from None

    # 检查模型服务是否拒绝认证。失败时提示需要检查的配置项
    if response.status_code == 401:
        raise ModelAuthenticationError("模型服务认证失败，请检查 MODEL_API_KEY。")

    # 只有成功状态才进入响应转换
    if not response.is_success:
        raise ModelRequestError(f"模型服务返回 HTTP {response.status_code}。")

    # 将响应体解码成 Python 数据
    try:
        raw_response = response.json()
    except ValueError as exc:
        raise ModelResponseError("模型服务返回的内容无法解析为 JSON。") from exc

    # 复用已有解析函数，将服务响应转换成 Agent 使用的结果
    return parse_model_response(raw_response)