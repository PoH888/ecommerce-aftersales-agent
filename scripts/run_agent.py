"""
python -m scripts.run_agent --multi-turn
"""


import asyncio
import sys
from datetime import UTC, datetime, timedelta, timezone

import httpx
from pydantic import ValidationError

from sqlalchemy.exc import SQLAlchemyError

from app.agent.model_client import ModelRequestError, ModelResponseError
from app.agent.runtime import TurnLimitError
from app.agent.consultation_turn import ConsultationSearchError
from app.agent.persistent_turn import run_persistent_conversation_turn
from app.config import DatabaseSettings, Settings
from app.data.loader import DemoData, load_demo_data
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.trace_store import save_turn_trace
from app.agent.tracing import TurnTrace
from argparse import ArgumentParser
from app.agent.conversation_store import InMemoryConversationStore
from app.services.proposal import Proposal
from app.db import create_db_engine, create_session_factory


# 固定终端演示账号，供订单工具核对订单归属
DEMO_USER_ID = "user_a"


# 终端统一按北京时间显示方案到期时间。
BEIJING_TIME = timezone(timedelta(hours=8))


def _format_proposal_summary(proposal: Proposal) -> str:
    """将已核实的待确认方案格式化为终端摘要。

    Args:
        proposal: 当前有效的方案，提供用户需要核对的申请内容和依据。

    Returns:
        多行摘要，包含等待确认状态、申请内容、政策出处和到期时间。
    """
    # 将已确认的售后类型转换为对应的中文名称
    business_name = "退货" if proposal.business_type == "RETURN" else "物流异常"

    # 把 UTC 到期时间转为北京时间，按年月日和时分秒显示
    expires_at = proposal.expires_at.astimezone(BEIJING_TIME)
    expires_text = expires_at.strftime("%Y-%m-%d %H:%M:%S")

    # 读取生成方案时保存的政策条款，供用户核对原文和出处
    policy = proposal.policy

    # 将方案状态和申请内容按行排列，供用户逐项核对
    return "\n".join(
        [
            "【等待确认】",
            f"方案编号：{proposal.proposal_id}",
            f"订单编号：{proposal.order_id}",
            f"申请类型：{business_name}",
            f"申请原因：{proposal.reason}",
            f"资格依据：{proposal.eligibility_reason}",
            f"政策依据：《{policy.source_title}》 · {policy.title}"
            f"（{policy.policy_clause_id}，版本 {policy.policy_version}）",
            f"原文位置：{policy.source_location}",
            f"政策原文：{policy.content}",
            f"有效至：{expires_text}（北京时间）",
        ]
    )

def _run_logged_turn(
    settings: Settings,
    user_message: str,
    demo_data: DemoData,
    *,
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
) -> int:
    """执行一轮，展示结果并保存该轮执行记录。

    Args:
        settings: 用于执行本轮的模型配置和预算。
        user_message: 本轮要处理的问题原文。
        demo_data: 订单工具使用的演示资料。
        store: 终端各轮共用的会话存储。
        conversation_id: 这条消息所属的会话编号。
        current_user_id: 终端已确认的演示账号。

    Returns:
        答复已展示且记录保存成功时返回 0。
        已处理的失败返回 1，本轮取消时返回 130。

    Raises:
        BaseException: 其他系统级异常在执行记录收尾后原样传回。
    """
    # 为即将开始的 Agent 执行创建记录，保存模型目标和本轮规则版本
    trace = TurnTrace.start(
        model_name=settings.model_name,
        system_prompt=ROUTED_TURN_PROMPT_SNAPSHOT,
    )

    # 汇总本次命令行运行结果，运行或保存失败时调整退出码
    exit_code = 0
    try:
        # 先展示本轮编号，供用户关联终端结果与本地记录
        print(f"本轮标识：{trace.turn_id}", file=sys.stderr)

        # 把当前会话和本轮执行记录交给异步入口，取得答复正文
        answer = asyncio.run(
            _run_once(
                settings,
                user_message,
                demo_data,
                store=store,
                conversation_id=conversation_id,
                current_user_id=current_user_id,
                trace=trace,
            )
        )
    except (TurnLimitError, ModelRequestError, ModelResponseError, ConsultationSearchError) as error:
        # 记录失败类型，并展示项目生成的具体错误说明
        trace.finish(error)
        print(str(error), file=sys.stderr)
        exit_code = 1
    except ValidationError as error:
        # 数据库配置校验失败时，记录异常类型并提示配置位置。
        # 使用固定提示，避免把配置中的原始值输出到终端。
        trace.finish(error)
        print("数据库配置校验失败，请检查 .env.database。", file=sys.stderr)
        exit_code = 1
    except SQLAlchemyError as error:
        # 数据库执行失败时记录失败，不把内存中的临时方案展示为成功。
        # 提示检查服务和配置，具体异常类型保留在本轮执行记录中。
        trace.finish(error)
        print("数据库操作失败，请检查 PostgreSQL 服务和数据库配置。", file=sys.stderr)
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
        # 本轮执行成功后结束记录，再读取会话中的方案和状态
        trace.finish()
        conversation = store.get(
            conversation_id,
            current_user_id=current_user_id,
        )
        proposal = conversation.proposal

        # 本轮咨询答复必须展示；已有方案不能覆盖用户刚问的问题。
        print(answer)
        if (
            conversation.status == "WAITING_FOR_CONFIRMATION"
            and proposal is not None
            and trace.business_action not in {"NONE", "READ_ONLY_QUERY"}
        ):
            if proposal.is_active(now=datetime.now(UTC)):
                print(_format_proposal_summary(proposal))
            else:
                print("当前方案已到期，请重新发起申请。")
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

async def _run_once(
    settings: Settings,
    user_message: str,
    demo_data: DemoData,
    *,
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
    trace: TurnTrace | None = None,
) -> str:
    """管理本轮使用的 HTTP 客户端，并将记录对象传入 Agent。
    
    Args:
        settings: 已校验的模型配置和本轮调用预算。
        user_message: 从终端读取的问题原文。
        demo_data: 订单工具在本轮使用的演示资料快照。
        store: 终端各轮共用的会话存储。
        conversation_id: 本轮要继续的会话编号。
        current_user_id: 终端已确认的演示账号，用于校验归属。
        trace: 本轮执行记录，传入时采集模型与工具事件。

    Returns:
        可展示的答复。新方案已经保存并从数据库重新读取，
        其快照保存在当前会话的 proposal 字段中。

    Raises:
        ValidationError: 数据库配置不符合要求。
        SQLAlchemyError: 数据库连接或业务操作失败。
        ConversationNotFoundError: 找不到当前用户的内存会话。
        ConversationBusyError: 当前会话已有一轮正在处理。
        LookupError: 找不到当前用户可访问的数据库会话。
        ModelRequestError: 模型请求失败。
        ModelResponseError: 模型响应不符合约定。
        TurnLimitError: 本轮次数或时间预算用尽。
        TypeError: 工具消息或方案快照无法正确转换。
        ValueError: 输入、业务时间或轮次状态不符合要求。
        CancelledError: 本轮任务被取消。
    """
    # 为终端业务明确选择演示库，连接信息由已有数据库配置提供
    # 每轮创建自己的引擎，避免连接池跨 asyncio.run 的事件循环复用
    engine = create_db_engine(DatabaseSettings(), target="demo")
    try:
        # 工厂为各次存储操作创建独立会话，事务由持久化业务服务管理
        session_factory = create_session_factory(engine)

        # 本轮的模型请求共用一个 HTTP 客户端，离开上下文时关闭连接
        async with httpx.AsyncClient() as client:
            # 将可信用户、会话和数据库工厂交给持久化入口
            # 保存或核查失败时异常继续向外传播，终端不会展示保存成功
            return await run_persistent_conversation_turn(
                client,
                settings,
                user_message,
                session_factory=session_factory,
                store=store,
                conversation_id=conversation_id,
                current_user_id=current_user_id,
                demo_data=demo_data,
                trace=trace,
            )
    finally:
        # 本轮成功、失败或取消后都释放连接池，结束本轮数据库资源使用
        await engine.dispose()

def _run_chat(
    settings: Settings,
    demo_data: DemoData,
    *,
    store: InMemoryConversationStore,
) -> int:
    """在终端处理连续消息、新建会话和演示账号切换。

    Args:
        settings: 本次终端对话使用的模型配置和执行预算。
        demo_data: 订单工具和账号校验使用的演示资料。
        store: 从启动到退出共用的会话存储。

    Returns:
        正常退出时返回 0，用户取消时返回 130。
    """
    # 为已校验的默认用户建会话，后续消息复用这个编号
    current_user_id = DEMO_USER_ID
    conversation = store.create(current_user_id=current_user_id)

    # 保存可切换的演示账号编号，供 /user 校验
    demo_user_ids = {user.id for user in demo_data.users}
    print("输入 /new 新建会话，/user <用户编号> 切换账号，/exit 退出。")

    while True:
        try:
            user_message = input(f"[{current_user_id}] 请输入订单问题：")
        except EOFError:
            # 输入流结束时正常退出连续模式
            return 0
        except KeyboardInterrupt:
            # 等待输入时收到 Ctrl+C，按取消退出
            print("\n会话已取消。", file=sys.stderr)
            return 130

        # 拆出命令名和参数。普通问题使用用户输入的原文
        parts = user_message.strip().split(maxsplit=1)
        if not parts:
            print("订单问题不能为空。", file=sys.stderr)
            continue

        if parts == ["/exit"]:
            return 0

        if parts == ["/new"]:
            # 为同一账号创建空会话，下一条消息使用新编号
            conversation = store.create(current_user_id=current_user_id)
            print("已新建会话。")
            continue

        if parts[0] == "/user":
            # 检查命令是否指定了预置账号。校验失败时继续使用当前会话
            if len(parts) != 2 or parts[1] not in demo_user_ids:
                print("请输入有效的演示用户编号。", file=sys.stderr)
                continue

            # 切换到已校验的账号，并为它开启一段空会话。
            current_user_id = parts[1]
            conversation = store.create(current_user_id=current_user_id)
            continue

        # 用当前用户和会话编号处理本轮，单独保存这轮的执行记录
        exit_code = _run_logged_turn(
            settings,
            user_message,
            demo_data,
            store=store,
            conversation_id=conversation.conversation_id,
            current_user_id=current_user_id,
        )

        # 取消时结束连续模式。可处理的单轮失败由上面的函数提示
        if exit_code == 130:
            return exit_code

def main() -> int:
    """根据终端参数启动单轮查询或连续对话。
    
    Returns:
        正常完成时返回 0，已处理的启动或单轮失败返回 1，
        用户取消时返回 130。

    Raises:
        SystemExit: 命令行参数无效或用户请求帮助时，由 argparse 结束进程。
        BaseException: 执行中的其他系统级异常在记录收尾后原样传回。
    """
    # 读取运行模式。指定 --multi-turn 时由会话循环读取问题。
    parser = ArgumentParser(description="在终端运行电商售后 Agent。")
    parser.add_argument("--multi-turn", action="store_true", help="开启连续对话")
    args = parser.parse_args()

    # None 表示由连续模式读取输入。单轮模式在启动前校验本次问题
    user_message: str | None = None
    if not args.multi_turn:
        try:
            user_message = input("请输入订单问题：")
        except EOFError:
            print("未收到订单问题。", file=sys.stderr)
            return 1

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

    # 为这次终端运行创建一份存储，连续模式中的各轮共用它
    store = InMemoryConversationStore()
    if user_message is None:
        return _run_chat(settings, demo_data, store=store)

    # 单轮模式创建一段会话，执行一次后返回该轮退出码
    conversation = store.create(current_user_id=DEMO_USER_ID)
    return _run_logged_turn(
        settings,
        user_message,
        demo_data,
        store=store,
        conversation_id=conversation.conversation_id,
        current_user_id=DEMO_USER_ID,
    )


if __name__ == "__main__":
    # 将 main 的返回值转换成终端可读取的进程退出码。
    raise SystemExit(main())
