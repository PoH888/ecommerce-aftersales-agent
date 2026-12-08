import json
from asyncio import get_running_loop, timeout_at
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.telemetry import start_agent_span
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

def build_assistant_tool_message(response: ModelResponse) -> dict[str, Any]:
    """将含工具调用的模型回复转换为可回填的 assistant 消息。
    
    Args:
        response: 已解析的模型回复，包含正文和本次提出的工具调用。
    
    Returns:
        一条 assistant 消息，包含原正文和按原顺序排列的工具调用。

    Raises:
        TypeError: 工具参数包含无法序列化的值。
        ValueError: 回复没有工具调用，或工具参数无法编码为合法 JSON。
    """
    # 检查模型回复是否含有工具调用
    if not response.tool_calls:
        raise ValueError("模型回复没有工具调用。")

    # 按模型给出的顺序保存整组调用，供下一次请求回填
    tool_calls: list[dict[str, Any]] = []
    for call in response.tool_calls:
        tool_calls.append(
            {
                "id": call.call_id,            # 保留原始调用标识，供工具结果与这次请求配对
                "type": "function",            # 标明本次调用使用函数工具
                "function": {
                    "name": call.name,         # 保留模型请求的工具名称
                    "arguments": json.dumps(    # 将参数字典转为 JSON 字符串，保留中文并拒绝非有限数值
                        call.arguments,
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                },
            }
        )

    return {
        "role": "assistant",
        "content": response.text, # 保留模型正文。仅有工具调用时，沿用空字符串
        "tool_calls": tool_calls, # 将本次回复的全部调用放在同一条消息里
    }

def build_tool_result_message(
    call_id: str,
    result: dict[str, Any],    
) -> dict[str, Any]:
    """将一次工具返回转换为可回填的 tool 消息。
    
    Args:
        call_id: 对应工具请求的原始调用标识。
        result: 工具的完整返回字典，包含成功数据或错误信息。

    Returns:
        一条 tool 消息，包含对应的调用标识和 JSON 格式的结果正文。

    Raises:
        TypeError: 工具结果包含无法序列化的值。
        ValueError: 工具结果无法编码为合法 JSON。
    """
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(result, ensure_ascii=False, allow_nan=False),
    }


class ModelRequestError(RuntimeError):
    """表示模型请求在网络传输或 HTTP 状态检查阶段失败。"""


class ModelRetryableError(ModelRequestError):
    """表示网络或模型服务暂时异常，供运行时判断是否重试。"""


class ModelTimeoutError(ModelRetryableError):
    """表示等待模型服务超时，能否重试取决于本轮剩余时间。"""


class ModelAuthenticationError(ModelRequestError):
    """表示模型服务拒绝了本次请求使用的访问凭证。"""


# 限制一次异步请求的等待时间，为故障后的重试留出时间
_MODEL_ATTEMPT_TIMEOUT_SECONDS = 20.0


def _build_model_request_parts(
    settings: Settings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Literal["auto", "required"],
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """构造一次模型请求需要的地址、请求头和请求体。
    
    Args:
        settings: 模型服务地址、模型名称和访问凭证。
        messages: 按发送顺序排列的对话消息。
        tools: 提供给模型的工具定义。
        tool_choice: 有工具时使用的调用选择方式。

    Returns:
        二元请求内容及其地址，按 url、headers、payload 的顺序返回。
    """
    # 将服务根地址转为对话接口地址
    url = f"{str(settings.model_base_url).rstrip('/')}/chat/completions"

    # 将访问凭证放进认证请求头
    headers = {"Authorization": f"Bearer {settings.model_api_key.get_secret_value()}"}

    # 指定模型和消息，使用非流式响应和当前工具调用模式
    payload: dict[str, Any] = {
        "model": settings.model_name,
        "messages": messages,
        "stream": False,
        "thinking": {"type": "disabled"},
    }

    # 检查是否提供了工具
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice

    return url, headers, payload

def _parse_model_http_response(response: httpx.Response) -> ModelResponse:
    """检查模型服务的 HTTP 响应，并转换为项目使用的模型结果。
    
    Args:
        response: 模型服务返回的 HTTP 响应。

    Returns:
        包含正文、工具调用和可用 Token 用量的模型结果。

    Raises:
        ModelAuthenticationError: 服务返回 HTTP 401。
        ModelRetryableError: 服务返回 HTTP 500、502、503 或 504。
        ModelRequestError: 服务返回其他非成功状态。
        ModelResponseError: 响应无法解码，或模型字段不符合约定。
    """
    # 检查服务是否拒绝认证
    if response.status_code == 401:
        raise ModelAuthenticationError("模型服务认证失败，请检查 MODEL_API_KEY。")

    # 检查 HTTP 状态是否属于允许重试的服务故障。命中时交给运行时判断预算
    if response.status_code in (500, 502, 503, 504):
        raise ModelRetryableError(f"模型服务暂时异常（HTTP {response.status_code}）。")

    # 检查其他 HTTP 状态
    if not response.is_success:
        raise ModelRequestError(f"模型服务返回 HTTP {response.status_code}。")

    # 将响应解码为 Python 数据
    try:
        raw_response = response.json()
    except ValueError as exc:
        raise ModelResponseError("模型服务返回的内容无法解析为 JSON。") from exc

    # 复用现有的字段校验和转化，返回统一的模型回复
    return parse_model_response(raw_response)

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
        ModelRetryableError: 连接或读写失败，或服务返回暂时故障状态。
        ModelRequestError: 发生其他网络错误，或服务器返回其他非成功状态。
        ModelResponseError: 响应无法解码为 JSON，或响应结构无效
    """
    # 构造一次模型请求需要的地址、请求头和请求体
    url, headers, payload = _build_model_request_parts(
        settings, messages, tools, tool_choice
    )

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
    except httpx.NetworkError:
        # 连接或读写失败时，返回可重试的请求错误
        raise ModelRetryableError("模型服务网络暂时异常。") from None
    except httpx.RequestError:
        raise ModelRequestError("发送模型请求失败。") from None

    return _parse_model_http_response(response)

async def request_model_async(
    client: httpx.AsyncClient,
    settings: Settings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    deadline: float,
    tool_choice: Literal["auto", "required"] = "auto",
    max_tokens: int | None = None,
) -> ModelResponse:
    """在本次等待上限和本轮总时限内发起一次模型请求。

    Args:
        client: 由调用方管理的异步 HTTP 客户端。
        settings: 模型服务地址、模型名称和访问凭证。
        messages: 按顺序发给模型的消息，包含已回填的工具结果。
        tools: 本次提供给模型的工具定义。
        deadline: 调用方用事件循环时钟计算的本轮总截止点。
        tool_choice: 有工具时使用的调用方式。auto 由模型决定是否调用，
            required 要求模型发起工具调用。
        max_tokens: 本次响应的生成上限。为 None 时使用服务端默认值。

    Returns:
        校验通过的模型回复，供运行时回答用户或执行工具。

    Raises:
        ModelTimeoutError: 本次请求等待超时，或本轮总时限已到。
        ModelAuthenticationError: 服务返回 HTTP 401。
        ModelRetryableError: 连接或读写失败，或服务返回暂时故障状态。
        ModelRequestError: 发生其他请求错误，或服务返回其他非成功状态。
        ModelResponseError: 响应无法解析为 JSON，或响应字段不符合约定。
    """
    # 把本轮消息和工具定义转换为一次 HTTP 请求的内容
    url, headers, payload = _build_model_request_parts(
        settings, messages, tools, tool_choice
    )

    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    # 用本轮总截止点和单次等待上限计算本次截止点
    loop = get_running_loop()
    started_at = loop.time()
    request_deadline = min(deadline, started_at + _MODEL_ATTEMPT_TIMEOUT_SECONDS)
    request_timeout = request_deadline - started_at

    # 检查本轮是否还有时间发送请求。时间用尽时直接结束
    if request_timeout <= 0:
        raise ModelTimeoutError("本轮处理时间已用尽。")

    with start_agent_span("model.request") as span:
        span.set_attribute("langfuse.observation.type", "generation")
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.request.model", settings.model_name)
        # 用截止点约束整个网络等待，再把剩余秒数交给 HTTPX
        try:
            async with timeout_at(request_deadline):
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=request_timeout,
                    follow_redirects=False,
                )
        except (TimeoutError, httpx.TimeoutException):
            span.set_attribute("agent.timeout", True)
            # 检查整轮是否也已到点，方便调用方给出准确的超时说明
            if loop.time() >= deadline:
                raise ModelTimeoutError("本轮处理时间已用尽。") from None
            raise ModelTimeoutError("等待模型服务超时。") from None
        except httpx.NetworkError:
            # 连接或读写失败时，交给运行时检查能否再试
            raise ModelRetryableError("模型服务网络暂时异常。") from None
        except httpx.RequestError:
            # 其他请求错误交给运行时结束本轮
            raise ModelRequestError("发送模型请求失败。") from None

        # 解析并校验响应。校验结束后再检查是否还有时间使用结果
        span.set_attribute("http.response.status_code", response.status_code)
        result = _parse_model_http_response(response)
        span.set_attribute("gen_ai.response.model", result.model)
        span.set_attribute("agent.tool_requests", len(result.tool_calls))
        if result.usage is not None:
            for key, amount in (
                ("input_tokens", result.usage.input_tokens),
                ("output_tokens", result.usage.output_tokens),
                ("total_tokens", result.usage.total_tokens),
            ):
                if amount is not None:
                    span.set_attribute(f"gen_ai.usage.{key}", amount)
        if loop.time() >= deadline:
            span.set_attribute("agent.timeout", True)
            raise ModelTimeoutError("本轮处理时间已用尽。")
        return result
