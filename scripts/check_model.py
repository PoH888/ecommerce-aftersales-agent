import sys

import httpx
from pydantic import ValidationError

from app.agent.model_client import ModelRequestError, ModelResponseError, request_model
from app.config import Settings


def main() -> int:
    """验证真实模型能否返回正文和工具调用，并输出两条验收记录。
    
    Returns:
        int: 两次请求都达到预期时返回 0，配置或请求失败时返回 1.
    """
    # 加载模型配置
    try:
        settings = Settings()
    except (ValidationError, OSError, UnicodeError):
        print("模型配置加载失败，请检查本地配置。", file=sys.stderr)
        return 1

    # 声明一个接收演示订单号的工具，用于验证模型能否生成具名参数。
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_demo_order",
                "description": "根据订单号查询演示订单。",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        }
    ]

    try:
        # 两次请求复用同一个客户端，验收结束后关闭连接
        with httpx.Client() as client:
            # 先发普通请求，检查服务能否返回可用正文
            text_result = request_model(
                client,
                settings,
                [{"role": "user", "content": "请只回复“连接成功”。"}],
            )
            if not text_result.text.strip() or text_result.tool_calls:
                raise ModelResponseError("普通请求未返回纯正文。")

            # 保存正文请求的统一结果，供验收时核对模型和用量
            print(text_result.model_dump_json())

            # 要求模型调用演示工具，检查能否取得结构化调用结果
            tool_result = request_model(
                client,
                settings,
                [{"role": "user", "content": "请调用 get_demo_order 工具查询演示订单 DEMO-001。"}],
                tools=tools,
                tool_choice="required",
            )
            if not tool_result.tool_calls:
                raise ModelResponseError("工具请求未返回工具调用。")

            # 保存工具请求的统一结果，供验收时核对调用标识和参数
            print(tool_result.model_dump_json())
    except (ModelRequestError, ModelResponseError) as exc:
        # 请求或响应转换失败时输出错误类别和提示，返回失败退出码
        print(f"{type(exc).__name__} {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())