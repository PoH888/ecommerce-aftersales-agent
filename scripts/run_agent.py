"""运行售后 Agent，支持持久化连续对话、恢复会话和只读历史。"""

import asyncio
import sys
from argparse import ArgumentParser
from datetime import UTC, datetime, timedelta, timezone

import httpx
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.telemetry import setup_tracing, shutdown_tracing
from app.agent.aftersales_turn import AFTERSALES_TOOL_NAME
from app.agent.consultation_turn import ConsultationSearchError
from app.agent.conversation import ConversationState
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.model_client import ModelRequestError, ModelResponseError
from app.agent.persistent_turn import run_persistent_conversation_turn
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.runtime import TurnLimitError
from app.agent.trace_store import save_turn_trace
from app.agent.tracing import TurnTrace
from app.config import DatabaseSettings, Settings
from app.data.loader import DemoData, load_demo_data
from app.db import create_db_engine, create_session_factory
from app.services.conversation_recovery import (
    ConversationRuntimeBusyError,
    exclusive_conversation_runtime,
    recover_interrupted_conversations,
)
from app.services.conversation_service import create_conversation, load_conversation
from app.services.proposal import Proposal


# 默认演示账号仍由预置资料核对，终端只允许切换到资料中的演示账号
DEMO_USER_ID = "user_a"

# 将数据库保存的 UTC 时间转换为终端使用的北京时间
BEIJING_TIME = timezone(timedelta(hours=8))

# 将处理状态转换成用户能直接理解的进度
_STATUS_LABELS = {
    "IDLE": "空闲",
    "RUNNING": "处理中",
    "WAITING_FOR_INPUT": "等待补充信息",
    "WAITING_FOR_CONFIRMATION": "等待确认方案",
    "FAILED": "上一轮失败",
    "INTERRUPTED": "上一轮中断",
}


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


async def _run_logged_turn(
    settings: Settings,
    user_message: str,
    demo_data: DemoData,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
) -> int:
    """执行一轮，展示结果并保存该轮执行记录。

    Args:
        settings: 用于执行本轮的模型配置和预算。
        user_message: 本轮要处理的问题原文。
        demo_data: 订单工具使用的演示资料。
        session_factory: 当前终端共用的数据库会话工厂。
        store: 终端各轮共用的会话缓存。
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
        answer = await _run_once(
            settings,
            user_message,
            demo_data,
            session_factory=session_factory,
            store=store,
            conversation_id=conversation_id,
            current_user_id=current_user_id,
            trace=trace,
        )
    except (TurnLimitError, ModelRequestError, ModelResponseError, ConsultationSearchError) as error:
        # 记录失败类型，并展示项目生成的具体错误说明
        trace.finish(error)
        print(str(error), file=sys.stderr)
        exit_code = 1
    except ValidationError as error:
        # 数据校验失败时使用固定提示，避免输出异常携带的原始配置或记录内容
        trace.finish(error)
        print("本轮数据校验失败，请检查已保存的会话和执行记录。", file=sys.stderr)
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
        show_proposal = trace.business_action not in {"NONE", "READ_ONLY_QUERY"}
        if trace.business_action == "PLAN_TASK":
            show_proposal = any(
                call.tool_name == AFTERSALES_TOOL_NAME and call.status == "SUCCEEDED"
                for call in trace.tool_calls
            )
        if (
            conversation.status == "WAITING_FOR_CONFIRMATION"
            and proposal is not None
            and show_proposal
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
    session_factory: async_sessionmaker[AsyncSession],
    store: InMemoryConversationStore,
    conversation_id: str,
    current_user_id: str,
    trace: TurnTrace | None = None,
) -> str:
    """管理本轮 HTTP 客户端，调用持久化 Agent 入口。

    Args:
        settings: 已校验的模型配置和调用预算。
        user_message: 本轮用户原文。
        demo_data: 本轮使用的当前业务资料。
        session_factory: 当前事件循环共用的数据库会话工厂。
        store: 终端本地的会话缓存。
        conversation_id: 本轮所属会话编号。
        current_user_id: 已核对的演示用户编号。
        trace: 本轮执行记录，省略时由 Agent 入口创建。

    Returns:
        已保存会话结果后的答复。

    Raises:
        Exception: 模型、预算或存储失败时原样交给日志入口处理。
    """
    # 每轮复用一个 HTTP 客户端，离开本轮时关闭连接；数据库资源由终端入口管理
    async with httpx.AsyncClient() as client:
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


async def _open_conversation(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    store: InMemoryConversationStore,
    current_user_id: str,
    conversation_id: str | None = None,
    demo_data: DemoData | None = None,
) -> ConversationState:
    """创建或恢复一段持久化会话，并放入当前终端缓存。

    Args:
        session_factory: 当前终端使用的数据库会话工厂。
        store: 接收数据库返回状态的本地缓存。
        current_user_id: 已核对的演示用户编号。
        conversation_id: 要恢复的编号，None 表示创建新会话。
        demo_data: 续聊时用于复核旧方案的当前资料，只看历史时省略。

    Returns:
        已入库或已恢复的独立会话状态。

    Raises:
        LookupError: 找不到当前用户可访问的会话。
        ValueError: 保存的上下文不合法。
        SQLAlchemyError: 数据库存取失败。
    """
    # 按是否提供会话编号选择恢复或创建，任何操作失败都不替换当前缓存
    if conversation_id is None:
        conversation = await create_conversation(
            session_factory, current_user_id=current_user_id,
        )
    else:
        conversation = await load_conversation(
            session_factory,
            conversation_id=conversation_id,
            current_user_id=current_user_id,
            demo_data=demo_data,
        )
    store.remember(conversation, current_user_id=current_user_id)

    # 展示编号供程序退出后恢复；中断仅说明上轮未完成，不会自动再次执行
    print(f"会话编号：{conversation.conversation_id}")
    print(f"会话状态：{_STATUS_LABELS[conversation.status]}")
    if conversation.status == "INTERRUPTED":
        print("上一轮处理已中断。请重新输入问题，继续处理前会重新核查。")
    return conversation


def _print_history(conversation: ConversationState) -> None:
    """展示历史用户消息和助手答复。

    Args:
        conversation: 已核对用户归属的会话，只使用其中已保存的历史消息。
    """
    # 历史只展示对话正文，工具参数和内部调用记录继续留在执行摘要中
    labels = {"user": "用户", "assistant": "助手"}
    displayed = False
    for message in conversation.messages:
        role = message.get("role")
        content = message.get("content")
        if role in labels and isinstance(content, str) and content:
            print(f"{labels[role]}：{content}")
            displayed = True
    if not displayed:
        print("暂无历史对话。")


async def _run_chat(
    settings: Settings,
    demo_data: DemoData,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    store: InMemoryConversationStore,
    conversation: ConversationState,
    current_user_id: str,
) -> int:
    """处理连续对话、持久化会话切换和历史查看。

    Args:
        settings: 当前终端使用的模型配置。
        demo_data: 订单工具及演示用户校验使用的资料。
        session_factory: 当前事件循环共用的数据库会话工厂。
        store: 终端本地会话缓存。
        conversation: 已创建或恢复的初始会话。
        current_user_id: 初始会话所属的演示用户。

    Returns:
        正常退出返回 0，用户取消返回 130。
    """
    # 只允许切换到预置的演示用户，保留现有终端身份边界
    demo_user_ids = {user.id for user in demo_data.users}
    print("输入 /new 新建会话，/resume <会话编号> 恢复，/history 查看历史，")
    print("/user <用户编号> 切换账号，/exit 退出。")

    while True:
        try:
            user_message = input(f"[{current_user_id}] 请输入订单问题：")
        except EOFError:
            return 0
        except KeyboardInterrupt:
            print("\n会话已取消。", file=sys.stderr)
            return 130

        # 区分终端命令和用户原文，普通问题不修改其表达
        parts = user_message.strip().split(maxsplit=1)
        if not parts:
            print("订单问题不能为空。", file=sys.stderr)
            continue
        if parts == ["/exit"]:
            return 0
        if parts == ["/history"]:
            _print_history(conversation)
            continue

        try:
            if parts == ["/new"]:
                conversation = await _open_conversation(
                    session_factory, store=store,
                    current_user_id=current_user_id, demo_data=demo_data,
                )
                continue
            if parts[0] == "/resume":
                if len(parts) != 2 or not parts[1].strip():
                    print("请提供要恢复的会话编号。", file=sys.stderr)
                    continue
                conversation = await _open_conversation(
                    session_factory, store=store, current_user_id=current_user_id,
                    conversation_id=parts[1], demo_data=demo_data,
                )
                continue
            if parts[0] == "/user":
                if len(parts) != 2 or parts[1] not in demo_user_ids:
                    print("请输入有效的演示用户编号。", file=sys.stderr)
                    continue
                # 持有终端独占资格时才能恢复该用户遗留记录，随后创建它的新会话
                next_user_id = parts[1]
                await recover_interrupted_conversations(
                    session_factory, current_user_id=next_user_id,
                )
                next_conversation = await _open_conversation(
                    session_factory, store=store, current_user_id=next_user_id,
                    demo_data=demo_data,
                )
                current_user_id = next_user_id
                conversation = next_conversation
                continue
        except LookupError:
            print("找不到当前用户可访问的会话。", file=sys.stderr)
            continue
        except (SQLAlchemyError, ValueError, TypeError):
            print("会话存取失败，请检查数据库和已保存的会话记录。", file=sys.stderr)
            continue

        # 正常消息统一经过持久化入口，单轮失败不丢失已有历史
        exit_code = await _run_logged_turn(
            settings, user_message, demo_data,
            session_factory=session_factory, store=store,
            conversation_id=conversation.conversation_id,
            current_user_id=current_user_id,
        )
        if exit_code == 130:
            return exit_code


async def _run_cli(
    settings: Settings | None,
    demo_data: DemoData,
    *,
    current_user_id: str,
    conversation_id: str | None,
    multi_turn: bool,
    history: bool,
    user_message: str | None,
) -> int:
    """在同一事件循环中管理数据库、启动恢复及终端会话。

    Args:
        settings: 对话模式的模型配置，只读历史模式可为 None。
        demo_data: 当前演示资料及用户列表。
        current_user_id: 已按演示资料核对的用户。
        conversation_id: 启动时要恢复的会话编号，None 表示创建新会话。
        multi_turn: 是否连续读取用户输入。
        history: 是否只展示已保存历史，不请求模型。
        user_message: 单轮模式的问题原文，其他模式可为 None。

    Returns:
        正常结束返回 0，已处理失败返回 1，用户取消返回 130。

    Raises:
        ConversationRuntimeBusyError: 已有终端在运行，不能执行启动恢复。
        SQLAlchemyError: 数据库连接、恢复或会话存取失败。
        LookupError: 会话不存在或不属于当前用户。
        ValueError: 运行参数或历史快照不合法。
    """
    # 所有异步数据库操作复用同一个事件循环，连接池不会跨 asyncio.run 使用
    engine = create_db_engine(DatabaseSettings(), target="demo")
    try:
        session_factory = create_session_factory(engine)
        # 独占资格覆盖启动恢复到终端退出，防止把另一终端的活跃请求误标为中断
        async with exclusive_conversation_runtime(engine):
            recovered = await recover_interrupted_conversations(
                session_factory, current_user_id=current_user_id,
            )
            if recovered["conversations"] or recovered["executions"]:
                print(
                    f"已标记中断：{recovered['conversations']} 段会话，"
                    f"{recovered['executions']} 次执行。",
                    file=sys.stderr,
                )
            store = InMemoryConversationStore()
            conversation = await _open_conversation(
                session_factory, store=store, current_user_id=current_user_id,
                conversation_id=conversation_id,
                demo_data=None if history else demo_data,
            )
            if history:
                _print_history(conversation)
                return 0
            if settings is None:
                raise ValueError("对话模式需要模型配置。")
            if multi_turn:
                return await _run_chat(
                    settings, demo_data, session_factory=session_factory,
                    store=store, conversation=conversation,
                    current_user_id=current_user_id,
                )
            if user_message is None:
                raise ValueError("单轮模式需要用户问题。")
            return await _run_logged_turn(
                settings, user_message, demo_data,
                session_factory=session_factory, store=store,
                conversation_id=conversation.conversation_id,
                current_user_id=current_user_id,
            )
    finally:
        # 正常退出、错误或取消都释放数据库资源，进程异常退出时数据库也会释放运行锁
        await engine.dispose()


def main() -> int:
    """根据命令行参数运行新会话、续聊或历史查询。

    Returns:
        正常结束返回 0，已处理失败返回 1，用户取消返回 130。

    Raises:
        SystemExit: 参数不合法或请求帮助时由 argparse 结束进程。
    """
    parser = ArgumentParser(description="在终端运行电商售后 Agent。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--multi-turn", action="store_true", help="开启连续对话")
    mode.add_argument("--history", action="store_true", help="只查看指定会话的历史")
    parser.add_argument("--conversation-id", help="恢复已保存的会话")
    parser.add_argument("--user", default=DEMO_USER_ID, help="使用预置的演示账号")
    args = parser.parse_args()
    if args.history and not args.conversation_id:
        parser.error("--history 需要同时指定 --conversation-id。")
    if args.conversation_id is not None and not args.conversation_id.strip():
        parser.error("会话编号不能为空。")

    # 只读历史不要求模型配置，也不读取用户问题
    user_message = None
    if not args.multi_turn and not args.history:
        try:
            user_message = input("请输入订单问题：")
        except EOFError:
            print("未收到订单问题。", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 130
        if not user_message.strip():
            print("订单问题不能为空。", file=sys.stderr)
            return 1

    try:
        settings = None if args.history else Settings()
    except (ValidationError, OSError, UnicodeError):
        print("模型配置加载失败。可运行 python -m app.main 查看配置提示。", file=sys.stderr)
        return 1
    try:
        demo_data = load_demo_data()
    except ValueError:
        print("演示资料加载失败，请检查 fixtures 目录。", file=sys.stderr)
        return 1
    if args.user not in {user.id for user in demo_data.users}:
        print("请输入有效的演示用户编号。", file=sys.stderr)
        return 1

    try:
        setup_tracing()
        return asyncio.run(_run_cli(
            settings, demo_data,
            current_user_id=args.user,
            conversation_id=args.conversation_id,
            multi_turn=args.multi_turn,
            history=args.history,
            user_message=user_message,
        ))
    except ConversationRuntimeBusyError as error:
        print(str(error), file=sys.stderr)
    except ValidationError:
        print("数据库配置校验失败，请检查 .env.database。", file=sys.stderr)
    except SQLAlchemyError:
        print("数据库操作失败，请检查 PostgreSQL 服务和数据库配置。", file=sys.stderr)
    except LookupError:
        print("找不到当前用户可访问的会话。", file=sys.stderr)
    except (ValueError, TypeError):
        print("会话记录或启动参数不合法，无法恢复。", file=sys.stderr)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    finally:
        shutdown_tracing()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
