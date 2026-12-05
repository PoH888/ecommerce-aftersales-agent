from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase): # DeclarativeBase 是 SQLAlchemy 提供的声明式基类，用于定义 ORM 模型
    """汇总售后 Agent 的数据库表定义。

    Attributes:
        metadata: 收集字段和约束，供 Alembic 生成迁移。
    """


class ConversationRecord(Base):
    """保存一段售后会话中下一轮需要继续使用的状态。

    Attributes:
        conversation_id: 会话编号，沿用 ConversationState 的编号。
        user_id: 会话所属用户，用于限制会话和下游记录的访问。
        status: 当前处理状态。INTERRUPTED 表示上一次处理因进程退出而中断。
        current_turn_id: 当前轮次编号，用于识别迟到的处理结果。
        intent: 已识别的售后类型，等用户补充时可以为空。
        reason: 用户已提供的退货原因或物流问题描述。
        selected_order_id: 已选中的订单编号，供确认时复核。
        messages: 已完成轮次的消息快照，供下一轮继续对话。
        context: 候选订单、选择来源和待补字段，供程序恢复追问进度。
    """
    __tablename__ = "conversations"
    __table_args__ = (
        # 唯一约束，防止字段组合重复
        UniqueConstraint(                      # 让方案和执行记录能同时核对会话编号与所属用户。
            "conversation_id",
            "user_id",
            name="uq_conversations_id_user"
        ),
        # 检查约束
        CheckConstraint(                       # 检查会话状态。只保存已有状态和重启时会用到的中断状态。
            "status IN ('IDLE', 'RUNNING', 'WAITING_FOR_INPUT', "
            "'WAITING_FOR_CONFIRMATION', 'FAILED', 'INTERRUPTED')",
            name="ck_conversations_status",
        ),
        # 检查约束
        CheckConstraint(                       # 诉求尚未明确时允许为空，明确后只接受当前支持的类型。
            "intent IN ('RETURN', 'LOGISTICS_EXCEPTION')",
            name="ck_conversations_intent",
        ),
    )

    conversation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    current_turn_id: Mapped[str | None] = mapped_column(Text)
    intent: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    selected_order_id: Mapped[str | None] = mapped_column(Text)

    # 把消息列表和追问上下文保存为结构化 JSON，读取时可以整份恢复。
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB(none_as_null=True))
    context: Mapped[dict[str, Any]] = mapped_column(JSONB(none_as_null=True))


class TicketRecord(Base):
    """保存用户确认后正式创建的工单。

    Attributes:
        ticket_id: 工单编号，供用户查询结果。
        user_id: 工单所属用户，供查询时核对归属。
        order_id: 工单对应的订单编号。
        business_type: 退货或物流异常，用于同类工单去重。
        reason: 正式提交时保存的用户申请原因。
        evidence: 正式提交时使用的事实、规则和政策依据快照。
        created_at: 工单创建时间，用于展示历史。
    """
    __tablename__ = "tickets"
    __table_args__ = (
        UniqueConstraint(    # 检查同一用户、订单和类型是否已有工单。重复写入由数据库拒绝
            "user_id", "order_id", "business_type", name="uq_tickets_user_order_type"
        ),
        UniqueConstraint(    # 供方案关联提交结果时同时核对工单编号、归属、订单和类型
            "ticket_id", "user_id", "order_id", "business_type", name="uq_tickets_result_key"
        ),
        CheckConstraint(     # 只允许项目当前支持的两种工单类型
            "business_type IN ('RETURN', 'LOGISTICS_EXCEPTION')",
            name="ck_tickets_business_type",
        ),
    )

    ticket_id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text)
    order_id: Mapped[str] = mapped_column(Text)
    business_type: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ProposalRecord(Base):
    """保存用户可以确认的申请方案及其提交结果。

    Attributes:
        proposal_id: 方案编号，沿用 Proposal 的编号。
        conversation_id: 生成方案的会话编号。
        user_id: 申请人编号，必须与该会话的所属用户一致。
        order_id: 申请针对的订单，用于确认时复核。
        business_type: 退货或物流异常。
        reason: 用户确认时要看到的申请原因。
        eligibility_reason: 方案生成时符合资格的理由。
        facts: 方案生成时使用的订单事实，包含订单事实版本。
        data_version: 方案核查时使用的资料批次。
        rule_version: 资格规则版本，供确认时与当前规则比较。
        policy: 命中的条款快照，包含版本、原文和出处。
        created_at: 方案生成时间。
        expires_at: 到达此时刻就失效。
        status: 待确认、已作废或已有提交结果。
        ticket_id: 提交成功后关联的正式工单编号。
    """

    __tablename__ = "proposals"
    __table_args__ = (
        # 核对会话编号和申请人。任一项对不上时拒绝保存方案。
        ForeignKeyConstraint(
            ["conversation_id", "user_id"],
            ["conversations.conversation_id", "conversations.user_id"],
            name="fk_proposals_conversation_user",
        ),
        # 有工单编号时，核对工单和方案的用户、订单及售后类型。
        ForeignKeyConstraint(
            ["ticket_id", "user_id", "order_id", "business_type"],
            ["tickets.ticket_id", "tickets.user_id", "tickets.order_id", "tickets.business_type"],
            name="fk_proposals_ticket_result",
        ),
        # 让提交执行记录可以核对方案所属的会话和用户。
        UniqueConstraint(
            "proposal_id", "conversation_id", "user_id", name="uq_proposals_id_conversation_user"
        ),
        # 检查方案类型和有效期。到期时间必须晚于生成时间。
        CheckConstraint(
            "business_type IN ('RETURN', 'LOGISTICS_EXCEPTION')",
            name="ck_proposals_business_type",
        ),
        CheckConstraint("expires_at > created_at", name="ck_proposals_expiry"),
        # 检查方案状态。SUBMITTED 和工单编号必须同时出现。
        CheckConstraint(
            "status IN ('WAITING_FOR_CONFIRMATION', 'INVALIDATED', 'SUBMITTED')",
            name="ck_proposals_status",
        ),
        CheckConstraint(
            "(status = 'SUBMITTED') = (ticket_id IS NOT NULL)",
            name="ck_proposals_submit_result",
        ),
        # 同一会话只保留一条待确认方案。替换时先作废原记录，再写入新记录。
        Index(
            "uq_proposals_waiting_conversation",
            "conversation_id",
            unique=True,
            postgresql_where=text("status = 'WAITING_FOR_CONFIRMATION'"),
        ),
    )

    proposal_id: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(Text)
    user_id: Mapped[str] = mapped_column(Text)
    order_id: Mapped[str] = mapped_column(Text)
    business_type: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    eligibility_reason: Mapped[str] = mapped_column(Text)
    facts: Mapped[dict[str, str | int | bool | None]] = mapped_column(JSONB(none_as_null=True))
    data_version: Mapped[str] = mapped_column(Text)
    rule_version: Mapped[int] = mapped_column(Integer)
    policy: Mapped[dict[str, Any]] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text)
    ticket_id: Mapped[str | None] = mapped_column(Text)


class ExecutionRecord(Base):
    """保存一轮 Agent 处理或一次提交的执行摘要。

    Attributes:
        execution_id: 执行编号。Agent 轮次沿用 TurnTrace.turn_id。
        conversation_id: 本次处理发生在哪段会话。
        user_id: 本次处理代表的用户。
        phase: AGENT_TURN 表示一轮对话处理，SUBMIT 表示确认提交。
        status: 处理中、成功、失败或中断，供排查执行结果。
        proposal_id: 提交操作针对的方案编号，普通对话轮次为空。
        started_at: 本次执行的开始时间。
        finished_at: 本次执行的结束时间，处理中为空。
        summary: 模型及提示词版本、工具摘要、错误类型、调用次数、耗时和可用的 Token 数据。
        client_message_id: 浏览器消息标识，供重试查回原轮次。终端和确认提交记录为空。
    """
    __tablename__ = "execution_records"
    __table_args__ = (
        # 外键约束，建立表之间的引用关系
        ForeignKeyConstraint(    # 检查执行记录是否挂在同一用户的会话下
            ["conversation_id", "user_id"],
            ["conversations.conversation_id", "conversations.user_id"],
            name="fk_execution_records_conversation_user",
        ),
        # 外键约束，建立表之间的引用关系
        ForeignKeyConstraint(    # 提交记录要引用本会话、本用户的方案，沿方案可以查回提交结果
            ["proposal_id", "conversation_id", "user_id"],
            ["proposals.proposal_id", "proposals.conversation_id", "proposals.user_id"],
            name="fk_execution_records_proposal",
        ),
        CheckConstraint(         # 检查阶段与方案编号。确认提交时必填，普通对话轮次留空
            "(phase = 'AGENT_TURN' AND proposal_id IS NULL) OR "
            "(phase = 'SUBMIT' AND proposal_id IS NOT NULL)",
            name="ck_execution_records_phase_proposal",
        ),
        CheckConstraint(
            "status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'INTERRUPTED')",
            name="ck_execution_records_status",
        ),
        CheckConstraint(         # 执行结束时同时保存最终状态和结束时间，便于识别还在处理的记录
            "(status = 'RUNNING') = (finished_at IS NULL)", # bool
            name="ck_execution_records_finished",
        ),
        # 同一会话只为一个非空消息标识保存一条执行记录。
        UniqueConstraint(
            "conversation_id",
            "client_message_id",
            name="uq_execution_records_conversation_client_message",
        ),
        # 确认提交使用方案编号追溯结果，因此消息标识必须留空。
        CheckConstraint(
            "client_message_id IS NULL OR phase = 'AGENT_TURN'",
            name="ck_execution_records_client_message_phase",
        ),
    )

    execution_id: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(Text)
    user_id: Mapped[str] = mapped_column(Text)
    phase: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    proposal_id: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB(none_as_null=True))
    client_message_id: Mapped[str | None] = mapped_column(Text)


class FixtureVersionRecord(Base):
    """登记一批演示资料及其内容指纹。

    Attributes:
        data_version: 整套演示资料的批次版本，用作登记记录的主键。
        content_sha256: 资料内容的 SHA-256 指纹，用于核对同版本是否有改动。
    """
    __tablename__ = "fixture_versions"

    data_version: Mapped[str] = mapped_column(Text, primary_key=True)
    content_sha256: Mapped[str] = mapped_column(Text)

class DemoLoginRecord(Base):
    """保存一次浏览器演示登录与预置账号的绑定。

    Attributes:
        token_hash: 浏览器登录凭据的 SHA-256 摘要，用于查询登录记录。
        user_id: 本次登录绑定的演示账号编号，用于检查业务资料归属。
        created_at: 登录创建时间，由登录服务写入带时区的 UTC 时间。
        expires_at: 登录到期时间，后续请求据此判断是否需要重新选择账号。
    """

    # 为后续请求查回当前账号，单独保存演示登录绑定
    __tablename__ = "demo_logins"

    # 检查登录记录的有效期；到期时间必须晚于创建时间，否则拒绝写入
    __table_args__ = (
        CheckConstraint(
            "expires_at > created_at",
            name="ck_demo_logins_expires_after_created",
        ),
    )

    token_hash: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
