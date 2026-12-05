from sqlalchemy import inspect, select, update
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

    async def lock_conversation(
        self,
        conversation_id: str,
    ) -> ConversationRecord | None:
        """读取并锁住当前用户的会话，保护后续方案变更。

        调用方须在事务中调用。行锁由外层事务提交或回滚时释放。

        Args:
            conversation_id: 本次需要创建、替换或作废方案的会话编号。

        Returns:
            已锁定且字段已刷新的会话记录。
            会话不存在或不属于当前用户时返回 None。
        """
        # 为让同一会话的变更按顺序执行，只选择当前用户的目标会话并请求行锁
        # 等到锁后刷新已加载字段，避免使用缓存中的旧状态或旧轮次
        statement = (
            select(ConversationRecord)      # 构建一条 SQL 查询语句，查询 ConversationRecord 模型对应的数据库表
            .where(
                ConversationRecord.conversation_id == conversation_id, # 查询指定会话
                ConversationRecord.user_id == self._current_user_id,   # 确保该会话属于当前用户，防止越权访问
            )
            .with_for_update()                         # 尝试给查询到的数据库记录加上行级排他锁，防止其他事务同时修改同一条数据库记录
            .execution_options(populate_existing=True) # 强制使用本次数据库查询结果刷新 ORM 对象，即使这个对象之前已经加载到当前 Session 中，防止继续使用 Session 中已经加载的旧数据
        )

        # 其他事务持有该行的冲突锁时会等待
        # 查询失败时把异常传给外层事务，由外层统一回滚
        return await self._session.scalar(statement)

    async def invalidate_waiting_proposals(
        self,
        conversation_id: str,
    ) -> None:
        """作废当前用户在指定会话中的待确认方案。

        调用方须先在同一事务中锁住对应会话。
        本方法执行更新，由外层事务统一决定提交或回滚。

        Args:
            conversation_id: 需要清除旧待确认方案的会话编号。
        """
        # 为给新方案腾出待确认位置，检查用户、会话和方案状态
        # 只将匹配的待确认方案改为已作废，保留原申请内容作为历史
        statement = (
            update(ProposalRecord)      # 创建一条 SQL UPDATE 语句，准备修改 ProposalRecord 对应的数据库表
            .where(
                ProposalRecord.conversation_id == conversation_id,
                ProposalRecord.user_id == self._current_user_id,
                ProposalRecord.status == "WAITING_FOR_CONFIRMATION",
            )
            .values(status="INVALIDATED") # 将符合条件的记录的 status 字段修改为 "INVALIDATED"
        )

        # 先让数据库执行旧方案更新，随后才能插入新的待确认方案
        # 更新失败时继续抛出异常，由外层事务撤销本次操作
        await self._session.execute(statement)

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

    async def lock_proposal(
        self,
        proposal_id: str,
        *,
        conversation_id: str,
    ) -> ProposalRecord | None:
        """读取并锁住当前用户在指定会话中的方案。

        调用方须先在同一事务中锁住对应会话，统一按会话、方案的顺序加锁。

        Args:
            proposal_id: 本次需要检查或修改的方案编号。
            conversation_id: 调用方已经锁定的会话编号。

        Returns:
            归属和会话均匹配、且字段已刷新的方案记录。
            查不到匹配记录时返回 None。
        """
        # 为在正确的会话保护范围内检查方案，同时核对方案编号、会话和用户。等到方案锁后刷新字段，避免继续使用第一次查询缓存的旧状态
        statement = (
            select(ProposalRecord)
            .where(
                ProposalRecord.proposal_id == proposal_id,
                ProposalRecord.conversation_id == conversation_id,
                ProposalRecord.user_id == self._current_user_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        # 锁一直保留到外层事务结束，查询失败时由外层统一回滚
        return await self._session.scalar(statement)

    async def list_tickets(self) -> list[TicketRecord]:
        """查询当前用户的全部正式工单。

        Returns:
            当前用户的工单列表，按创建时间从新到旧排列。
            创建时间相同时，按工单编号倒序排列。
            没有工单时返回空列表。

        Raises:
            SQLAlchemyError: 数据库查询失败，交给外层事务处理。
        """
        # 为展示当前用户的申请，只查询归属匹配的工单。创建时间相同时，再按工单编号排序，使返回顺序保持确定
        # statement 保存本次查询的归属条件和展示顺序。
        statement = (
            select(TicketRecord)
            .where(TicketRecord.user_id == self._current_user_id)
            .order_by(
                TicketRecord.created_at.desc(),
                TicketRecord.ticket_id.desc(),
            )
        )

        # 为取得完整工单记录，执行查询并提取每行对应的 ORM 对象
        # result 保存数据库返回的工单对象集合
        result = await self._session.scalars(statement)

        # 将查询结果转换为普通列表，供查询服务逐条整理。
        return list(result.all())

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

    async def get_ticket_by_proposal(
        self,
        proposal_id: str,
    ) -> TicketRecord | None:
        """按原方案查询当前用户已经成功提交的工单。

        Args:
            proposal_id: 用户原先确认的方案编号，用于追溯提交结果。

        Returns:
            原方案已提交，且方案与工单归属均匹配时，返回原工单。
            方案不存在、属于他人或尚未提交时，返回 None。

        Raises:
            SQLAlchemyError: 数据库查询失败，由上层区分故障与未找到。
        """
        # 为查回原方案的实际结果，沿方案保存的 ticket_id 关联工单。只按订单查找可能找到其他方案的结果，因此这里使用明确的成功关联
        # statement 保存关联关系、用户归属和成功状态等查询条件
        statement = (
            select(TicketRecord)
            .join(
                ProposalRecord,
                TicketRecord.ticket_id == ProposalRecord.ticket_id,
            )
            .where(
                # 检查原方案的编号和提交状态，只接受已经提交的方案
                ProposalRecord.proposal_id == proposal_id,
                ProposalRecord.status == "SUBMITTED",
                # 检查方案和工单的所属用户，两者都必须属于当前用户
                ProposalRecord.user_id == self._current_user_id,
                TicketRecord.user_id == self._current_user_id,
                # 检查关联工单的订单和类型，必须与原方案保持一致
                TicketRecord.order_id == ProposalRecord.order_id,
                TicketRecord.business_type == ProposalRecord.business_type,
            )
        )

        # 为取得原工单，在当前事务中执行关联查询
        # result 保存本次关联查询的结果。
        result = await self._session.execute(statement)

        # 匹配一条时返回原工单，没有匹配时返回 None
        return result.scalar_one_or_none()

    async def get_ticket_by_order_type(
        self,
        *,
        order_id: str,
        business_type: str,
    ) -> TicketRecord | None:
        """按订单和工单类型查询当前用户的原工单。

        本方法只查询，不修改工单，也不提交或回滚事务。

        Args:
            order_id: 已保存方案中的订单编号，用于定位申请对象。
            business_type: 已保存方案中的工单类型。
                RETURN 表示退货，LOGISTICS_EXCEPTION 表示物流异常。

        Returns:
            三项条件全部匹配时，返回原工单及其原始内容。
            没有匹配工单时返回 None，供提交服务继续判断。

        Raises:
            MultipleResultsFound: 同一用户、订单和类型出现多条工单。
            SQLAlchemyError: 数据库查询失败，交给外层事务处理。
        """
        # 为识别同一笔申请，同时检查当前用户、订单和工单类型。三项必须全部匹配；会话编号、方案编号和原因不参与去重
        # statement 保存查询条件。
        statement = select(TicketRecord).where(
            TicketRecord.user_id == self._current_user_id,
            TicketRecord.order_id == order_id,
            TicketRecord.business_type == business_type,
        )

        # 为取得原工单，在当前数据库会话中执行上述查询
        # result 保存查询结果，供下一步提取工单记录
        result = await self._session.execute(statement)

        # 匹配一条时返回原工单，匹配零条时返回 None
        # 如果出现多条则报错，避免随意选一条并掩盖重复数据
        return result.scalar_one_or_none()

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

    async def get_client_message_execution(
        self,
        *,
        conversation_id: str,
        client_message_id: str,
    ) -> ExecutionRecord | None:
        """查询当前用户某条消息首次登记的轮次。

        Args:
            conversation_id: 消息所属的会话编号。
            client_message_id: 转成 32 位小写十六进制后的消息 UUID。

        Returns:
            当前用户的原执行记录。这条消息尚未登记时返回 None。
        """
        # 重试只查当前账号、指定会话和该消息的对话执行记录。
        statement = select(ExecutionRecord).where(
            ExecutionRecord.user_id == self._current_user_id,
            ExecutionRecord.conversation_id == conversation_id,
            ExecutionRecord.client_message_id == client_message_id,
            ExecutionRecord.phase == "AGENT_TURN",
        )
        return await self._session.scalar(statement)
