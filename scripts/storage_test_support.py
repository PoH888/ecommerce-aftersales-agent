from uuid import UUID

from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db_models import ConversationRecord, ExecutionRecord, ProposalRecord, TicketRecord


async def cleanup_test_records(session: AsyncSession, *, run_id: UUID) -> None:
    """在测试库删除指定测试批次创建的业务记录。

    Args:
        session: 调用方在数据库事务中创建的会话。
        run_id: 测试开始时生成的 UUID，用来确定这次记录的用户编号。

    Raises:
        PermissionError: 实际连接的库名或角色与测试库配置不符。
    """
    # 查询 PostgreSQL 实际使用的库和角色。检查通过才允许执行删除
    identity = await session.execute(text("SELECT current_database(), current_user"))
    if tuple(identity.one()) != ("aftersales_test", "aftersales_test"):
        raise PermissionError("测试清理只允许连接 aftersales_test。")

    # 只匹配本次测试创建的用户。先删引用记录，再删它们引用的记录
    test_user_id = f"t18-test-{run_id.hex}"
    for model in (ExecutionRecord, ProposalRecord, TicketRecord, ConversationRecord):
        await session.execute(delete(model).where(model.user_id == test_user_id))