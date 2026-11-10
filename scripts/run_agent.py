import asyncio
import sys

import httpx
from pydantic import ValidationError

from app.agent.model_client import ModelRequestError
from app.agent.runtime import TurnLimitError, run_agent_turn
from app.config import Settings
from app.data.loader import DemoData, load_demo_data
from app.agent.prompts import ORDER_QUERY_SYSTEM_PROMPT
from app.agent.trace_store import save_turn_trace
from app.agent.tracing import TurnTrace


# 固定终端演示账号，供订单工具核对订单归属
DEMO_USER_ID = "user_a"


async def _run_once(
    settings: Settings,
    user_message: str,
    demo_data: DemoData,
    *,
    trace: TurnTrace | None = None,
) -> str:
    """管理本轮使用的 HTTP 客户端，并将记录对象传入 Agent。
    
    Args:
        settings: 已校验的模型配置和本轮调用预算。
        user_message: 从终端读取的问题原文。
        demo_data: 订单工具在本轮使用的演示资料快照。
         trace: 本轮执行记录，传入时采集模型与工具事件。

    Returns:
        可展示给用户的答复或追问。

    Raises:
        TurnLimitError: 本轮次数或时间预算已用尽。
        ModelRequestError: 模型请求超时、认证失败或发生其他请求错误。
        ModelResponseError: 模型回复格式或工具调用标识不合法。
        TypeError: 工具参数或结果包含无法序列化的值。
        ValueError: 问题为空白，或工具参数或结果无法编码为合法 JSON。
    """
    # 本轮的模型请求共用一个客户端，离开上下文时关闭连接
    async with httpx.AsyncClient() as client:
        # 问题交给模型理解，演示账号和资料交给工具核对归属
        return await run_agent_turn(
            client,
            settings,
            user_message,
            current_user_id=DEMO_USER_ID,
            demo_data=demo_data,
            trace=trace,
        )


def main() -> int:
    """读取一个订单问题，展示结果并保存本轮执行记录。
    
    Returns:
        答复已展示且记录保存成功时返回 0。
        已处理的失败返回 1，本轮执行被取消时返回 130。

    Raises:
        BaseException: 本轮执行中的其他系统级异常，在记录收尾后原样传回。
    """
    # 读取本轮问题原文。输入流提前结束时提示用户并退出
    try:
        user_message = input("请输入订单问题：")
    except EOFError:
        print("未收到订单问题。", file=sys.stderr)
        return 1

    # 检查问题是否有正文。只有空白时直接退出，避免发起模型请求
    if not user_message.strip():
        print("订单问题不能为空。", file=sys.stderr)
        return 1

    # 加载模型配置和调用预算。读取或校验失败时给出固定提示
    try:
        settings = Settings()
    except (ValidationError, OSError, UnicodeError):
        print(
            "模型配置加载失败。可运行 python -m app.main 查看配置提示。",
            file=sys.stderr,
        )
        return 1

    # 加载本轮订单工具使用的资料快照。加载失败时结束本轮
    try:
        demo_data = load_demo_data()
    except ValueError:
        print("演示资料加载失败，请检查 fixtures 目录。", file=sys.stderr)
        return 1

    # 检查固定账号是否存在于演示用户列表。找不到时停止查询
    if not any(user.id == DEMO_USER_ID for user in demo_data.users):
        print(f"演示资料缺少用户 {DEMO_USER_ID}。", file=sys.stderr)
        return 1

    # 为即将开始的 Agent 执行创建记录，保存模型目标和本轮规则版本
    trace = TurnTrace.start(
        model_name=settings.model_name,
        system_prompt=ORDER_QUERY_SYSTEM_PROMPT,
    )

    # 汇总本次命令行运行结果，运行或保存失败时调整退出码
    exit_code = 0
    try:
        # 先展示本轮编号，供用户关联终端结果与本地记录
        print(f"本轮标识：{trace.turn_id}", file=sys.stderr)

        # 将记录对象传入异步入口，保存 Agent 返回的答复或追问
        answer = asyncio.run(
            _run_once(
                settings,
                user_message,
                demo_data,
                trace=trace,
            )
        )
    except (TurnLimitError, ModelRequestError) as error:
        # 预算或模型请求失败时结束记录，并展示项目生成的错误提示
        trace.finish(error)
        print(str(error), file=sys.stderr)
        exit_code = 1
    except (TypeError, ValueError) as error:
        # 回复解析或工具消息转换失败时结束记录，并给出固定提示
        trace.finish(error)
        print("模型回复或工具消息处理失败。", file=sys.stderr)
        exit_code = 1
    except (KeyboardInterrupt, asyncio.CancelledError) as error:
        # 本轮执行被取消时记录失败类别，并使用取消退出码结束运行。
        trace.finish(error)
        print("本轮查询已取消。", file=sys.stderr)
        exit_code = 130
    except Exception as error:
        # 其他执行错误使用固定提示和异常类名，供用户结合记录排查
        trace.finish(error)
        print(f"本轮执行失败（{type(error).__name__}）。", file=sys.stderr)
        exit_code = 1
    except BaseException as error:
        # 其他系统级异常先完成记录收尾，再原样交回调用方
        trace.finish(error)
        raise
    else:
        # Agent 正常返回时结束记录，并展示本轮答复或追问
        trace.finish()
        print(answer)
    finally:
        # 本轮记录完成收尾后尝试保存，成功和失败的执行都走这条路径
        try:
            trace_path = save_turn_trace(trace)
        except (OSError, TypeError, ValueError) as save_error:
            # 保存失败时展示异常类别和本轮编号，供用户定位本次运行
            print(
                f"执行记录保存失败（{type(save_error).__name__}），"
                f"本轮标识为 {trace.turn_id}。",
                file=sys.stderr,
            )

            # Agent 已正常答复时，将保存失败也计入命令行运行结果
            if exit_code == 0:
                exit_code = 1
        else:
            # 保存成功后展示绝对路径，供用户直接查找本轮记录
            print(f"执行记录已保存至 {trace_path}", file=sys.stderr)

    # 返回同时反映执行结果和记录保存结果的退出码
    return exit_code


if __name__ == "__main__":
    # 将 main 的返回值转换成终端可读取的进程退出码。
    raise SystemExit(main())