from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.conversation import ConversationState
from app.agent.conversation_storage import (
    conversation_from_record,
    conversation_to_record,
)
from app.agent.conversation_store import ConversationNotFoundError
from app.data.loader import DemoData
from app.services.proposal_service import get_active_proposal
from app.storage import AfterSalesStore


async def create_conversation(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
) -> ConversationState:
    """为当前用户创建会话，并提交到数据库。

    Args:
        session_factory: 为本次创建提供独立数据库事务的工厂。
        current_user_id: 程序确认的业务用户编号，作为新会话的归属。

    Returns:
        已经完成数据库提交的新会话，供调用方继续对话。

    Raises:
        ValueError: 当前用户编号为空或只包含空白字符。
        SQLAlchemyError: 插入或提交失败，本次写入会回滚。
    """
    # 为可信用户生成空会话；用户编号为空时直接报错，不进入数据库事务
    conversation = ConversationState.create(current_user_id)

    # 把空会话转换成存储快照；尚未开始处理，所以轮次编号为 None
    record = conversation_to_record(
        conversation,
        current_turn_id=None,
    )

    # 会话创建成功后提交，插入或提交失败时由事务统一回滚
    async with session_factory.begin() as session:
        # 绑定本次事务和用户归属，后续写入只能属于当前用户
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 插入新会话并让数据库检查约束；失败时继续抛出异常
        await store.insert(record)

    # 退出事务后才返回会话，确保调用方拿到的是已经入库的会话
    return conversation


async def load_conversation(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    conversation_id: str,
    current_user_id: str,
    demo_data: DemoData | None = None,
    now: datetime | None = None,
    read_only: bool = False,
) -> ConversationState:
    """读取当前用户的会话，并恢复为内存状态。

    Args:
        session_factory: 为本次读取提供独立数据库会话的工厂。
        conversation_id: 要恢复的会话编号，用于定位历史记录。
        current_user_id: 程序确认的业务用户编号，用于限制读取范围。
        demo_data: 继续处理时使用的当前资料，传入后重新核查历史待确认方案。
            None 表示只读历史上下文，不恢复方案资格。
        now: 带时区的方案检查时间，None 表示使用当前 UTC 时间。
        read_only: True 时只展示有效方案，跳过作废状态的写入。

    Returns:
        从数据库恢复的独立会话对象，消息和上下文可供后续处理。
        传入当前资料时附带重新核查后的有效方案，否则 proposal 为 None。

    Raises:
        ConversationNotFoundError: 会话不存在或不属于当前用户。
        ValueError: 用户编号为空、选中订单号不一致，或方案线索、检查时间不合法。
        ValidationError: 已保存的状态、申请类型或上下文字段结构不合法。
        TypeError: 已保存方案的政策字段不符合约定。
        SQLAlchemyError: 数据库查询失败。
    """
    # 创建本次读取使用的数据库会话，离开代码块时自动关闭
    async with session_factory() as session:
        # 绑定可信用户，后续查询同时限制会话编号和用户归属
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 从数据库读取记录，不依赖当前进程中的会话缓存
        record = await store.get_conversation(conversation_id)

        # 当前用户查不到记录时统一报错，不区分会话不存在还是属于他人
        if record is None:
            raise ConversationNotFoundError("找不到可访问的会话。")

        # 在数据库会话关闭前完成转换；记录不合法时直接抛出异常，停止恢复
        conversation = conversation_from_record(record)
        # 只取方案编号作为查询线索，不能把 JSON 中的编号直接当作有效方案
        proposal_id = record.context.get("proposal_id")

    if demo_data is not None and proposal_id is not None and (
        not read_only or conversation.status == "WAITING_FOR_CONFIRMATION"
    ):
        # 检查查询线索的格式；错误格式拒绝恢复，不猜测方案编号
        if not isinstance(proposal_id, str) or not proposal_id.strip():
            raise ValueError("保存的方案编号必须是非空文本。")
        conversation.proposal = await get_active_proposal(
            session_factory,
            current_user_id=current_user_id,
            proposal_id=proposal_id,
            expected_conversation_id=conversation_id,
            demo_data=demo_data,
            now=now,
            read_only=read_only,
        )
        # 旧方案失效后不再展示等待确认；真正继续处理时仍会重新登记轮次
        if conversation.proposal is None and conversation.status == "WAITING_FOR_CONFIRMATION":
            conversation.status = "IDLE"

    # 返回独立的内存会话，后续修改不会自动写回数据库
    return conversation
