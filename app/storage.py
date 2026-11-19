from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db_models import ConversationRecord, ExecutionRecord, ProposalRecord, TicketRecord


#                    会话记录            提案记录         工单记录         执行记录
StorageRecord = ConversationRecord | ProposalRecord | TicketRecord | ExecutionRecord


class AfterSalesStore:
    """在当前用户的数据库事务内存取售后记录。

    Attributes:
        _session: 调用方为本次操作提供的数据库会话。
        _current_user_id: 由程序确认的用户编号，用于约束整次存取的归属。
    """

    def __init__(self, session: AsyncSession, *, current_user_id: str) -> None:
        """绑定一次业务操作使用的会话和用户。

        Args:
            session: 调用方在事务中创建的数据库会话。
            current_user_id: 程序确认的当前用户编号。

        Raises:
            ValueError: 当前用户编号为空或只有空白字符。
        """
        # 检查当前用户是否有可用编号。空编号不能作为记录归属
        if not current_user_id.strip():
            raise ValueError("当前用户编号不能为空。")

        self._session = session
        self._current_user_id = current_user_id

    async def insert(self, record: StorageRecord) -> None:
        """插入一条属于当前用户的新记录。

        Args:
            record: 调用方已组装好的会话、方案、工单或执行记录。

        Raises:
            PermissionError: 新记录的归属与当前用户不符。
            ValueError: 记录已入库或已加入数据库会话。
            IntegrityError: 数据库拒绝违反主键、唯一键或外键等约束的写入。
        """
        # 先检查对象是否为新建状态。已有对象的字段可能需要重新加载
        # inspect() 用来检查 ORM 对象的状态。
        if not inspect(record).transient: # 判断 record 是否不是 SQLAlchemy 的临时对象（Transient）
            raise ValueError("只能插入新建的记录。")

        # 检查新记录的所有者。归属不符时拒绝写入
        if record.user_id != self._current_user_id:
            raise PermissionError("只能写入当前用户的记录。")

        # 将记录加入会话，再把写入发送给 PostgreSQL 检查约束
        self._session.add(record) # 将 record 对象加入 SQLAlchemy 的 Session
        # 写入失败时让异常传给调用方，由外层事务统一回滚。
        await self._session.flush() # 把 Session 中尚未同步的修改发送给数据库

    async def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """按编号读取当前用户的会话。

        Args:
            conversation_id: 要继续处理的会话编号。

        Returns:
            当前用户的会话记录。查不到时返回 None。
        """
        # 同时检查会话编号和用户归属，命中才返回记录
        statement = select(ConversationRecord).where( # 查询 SQLAlchemy ORM 模型类，对应数据库中的一张表
            ConversationRecord.conversation_id == conversation_id,
            ConversationRecord.user_id == self._current_user_id,
        )
        return await self._session.scalar(statement) # 执行查询并直接获取单个结果，直接返回第一行第一列的值

    async def get_proposal(self, proposal_id: str) -> ProposalRecord | None:
        """按编号读取当前用户的方案。

        Args:
            proposal_id: 要查看或确认的方案编号。

        Returns:
            当前用户的方案记录。查不到时返回 None。
        """
        # 同时检查方案编号和用户归属，命中才返回记录
        statement = select(ProposalRecord).where(
            ProposalRecord.proposal_id == proposal_id,
            ProposalRecord.user_id == self._current_user_id,
        )
        return await self._session.scalar(statement)

    async def get_ticket(self, ticket_id: str) -> TicketRecord | None:
        """按编号读取当前用户的正式工单。

        Args:
            ticket_id: 要查看的工单编号。

        Returns:
            当前用户的工单记录。查不到时返回 None。
        """
        # 同时检查工单编号和用户归属，命中才返回记录。
        statement = select(TicketRecord).where(
            TicketRecord.ticket_id == ticket_id,
            TicketRecord.user_id == self._current_user_id,
        )
        return await self._session.scalar(statement)

    async def get_execution(self, execution_id: str) -> ExecutionRecord | None:
        """按编号读取当前用户的执行摘要。

        Args:
            execution_id: 一轮对话或一次确认提交的执行编号。

        Returns:
            当前用户的执行记录。查不到时返回 None。
        """
        # 同时检查执行编号和用户归属，命中才返回记录。
        statement = select(ExecutionRecord).where(
            ExecutionRecord.execution_id == execution_id,
            ExecutionRecord.user_id == self._current_user_id,
        )
        return await self._session.scalar(statement)