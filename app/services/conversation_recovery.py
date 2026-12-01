from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import UTC, datetime

from sqlalchemy import or_, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db_models import ConversationRecord, ExecutionRecord
from app.storage import AfterSalesStore


# 为当前演示库的 CLI 保留单实例运行资格，防止启动恢复误伤另一个正在运行的终端
_CLI_RUNTIME_LOCK_ID = 0x4146543233


class ConversationRuntimeBusyError(RuntimeError):
    """表示已有售后 Agent 终端占用当前数据库的运行资格。"""


@asynccontextmanager
async def exclusive_conversation_runtime(engine: AsyncEngine) -> AsyncIterator[None]:
    """在终端启动恢复到退出之间保留单实例运行资格。

    Args:
        engine: 当前终端使用的数据库引擎，锁随数据库连接释放。

    Yields:
        已获得运行资格的控制权，供调用方恢复历史并处理终端请求。

    Raises:
        ConversationRuntimeBusyError: 另一个终端仍在运行，不能执行启动恢复。
        SQLAlchemyError: 连接数据库或申请运行资格失败。
    """
    # 使用独立连接持有会话级锁，业务事务提交时不会提前释放运行资格
    async with engine.connect() as connection:
        acquired = await connection.scalar(
            text("SELECT pg_try_advisory_lock(:lock_id)"),
            {"lock_id": _CLI_RUNTIME_LOCK_ID},
        )
        await connection.commit()
        if not acquired:
            raise ConversationRuntimeBusyError("已有售后 Agent 终端正在运行，请先退出该终端。")

        try:
            yield
        finally:
            # 正常退出时主动解锁；连接失效时关闭物理连接，由 PostgreSQL 释放锁
            try:
                await connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_id)"),
                    {"lock_id": _CLI_RUNTIME_LOCK_ID},
                )
                await connection.commit()
            except SQLAlchemyError:
                await connection.invalidate()


async def recover_interrupted_conversations(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    now: datetime | None = None,
) -> dict[str, int]:
    """把当前用户遗留的处理中记录标记为中断，不重新执行任务。

    调用方须先获得终端运行资格，确保没有活跃终端仍在处理这些记录。

    Args:
        session_factory: 为启动恢复提供独立数据库事务的工厂。
        current_user_id: 程序确认的业务用户编号，限制本次恢复范围。
        now: 带时区的恢复时间，None 表示获得会话锁后使用当前 UTC 时间。

    Returns:
        conversations 表示被标记中断的会话数。
        executions 表示被标记中断的 Agent 执行数，包含旧的遗留执行。

    Raises:
        ValueError: 用户编号为空，或指定时间缺少时区。
        SQLAlchemyError: 恢复或提交失败，本次状态修改一起回滚。
    """
    # 检查恢复时间是否明确；缺少时区时拒绝修改历史记录
    if now is not None and now.utcoffset() is None:
        raise ValueError("恢复时间必须带时区。")

    # 分别计数会话和执行记录，供启动提示与验收核对实际恢复结果
    counts = {"conversations": 0, "executions": 0}
    async with session_factory.begin() as session:
        # 复用用户编号校验，恢复查询也始终限定同一可信用户
        AfterSalesStore(session, current_user_id=current_user_id)

        # 同时定位处理中会话和含有遗留执行的会话，避免旧执行永远停在处理中
        running_conversation_ids = select(ExecutionRecord.conversation_id).where(
            ExecutionRecord.user_id == current_user_id,
            ExecutionRecord.phase == "AGENT_TURN",
            ExecutionRecord.status == "RUNNING",
        )
        statement = (
            select(ConversationRecord)
            .where(
                ConversationRecord.user_id == current_user_id,
                or_(
                    ConversationRecord.status == "RUNNING",
                    ConversationRecord.conversation_id.in_(running_conversation_ids),
                ),
            )
            .order_by(ConversationRecord.conversation_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        conversations = list(await session.scalars(statement))
        recovered_at = datetime.now(UTC) if now is None else now

        for conversation in conversations:
            # 只改变尚未结束的会话，保留当前轮次编号，迟到结果仍会被拒绝
            if conversation.status == "RUNNING":
                conversation.status = "INTERRUPTED"
                counts["conversations"] += 1

            # 会话先加锁，再处理它的执行记录，与正常登记和收尾保持相同顺序
            executions = await session.scalars(
                select(ExecutionRecord)
                .where(
                    ExecutionRecord.user_id == current_user_id,
                    ExecutionRecord.conversation_id == conversation.conversation_id,
                    ExecutionRecord.phase == "AGENT_TURN",
                    ExecutionRecord.status == "RUNNING",
                )
                .order_by(ExecutionRecord.execution_id)
                .with_for_update()
            )
            for execution in executions:
                # 处理中记录没有可确认的最终结果，标记中断并保留已有版本及调用摘要
                execution.status = "INTERRUPTED"
                execution.finished_at = recovered_at
                summary = deepcopy(execution.summary)
                summary.update(
                    status="INTERRUPTED",
                    finished_at=recovered_at.isoformat(),
                    duration_ms=None,
                    error_type="ProcessInterrupted",
                )
                execution.summary = summary
                counts["executions"] += 1

    # 返回实际修改数量，不调用模型、不补提交，也不改动任何已结束的执行记录
    return counts
