"""
建立售后 Agent 的初始存储表。包含：
会话表、工单表、方案表、执行记录表
"""

from alembic import op # Alembic 提供的数据库操作对象
import sqlalchemy as sa # sa.Column()：定义一个数据库字段 | sa.Text()：字段类型，表示文本
from sqlalchemy.dialects import postgresql


# 首版使用 0001 作为版本号，供后续迁移引用。
revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """按依赖顺序创建四张业务表及其约束和索引。"""
    # 先建会话表。组合唯一键供方案和执行记录核对会话归属
    op.create_table(
        "conversations",
        sa.Column("conversation_id", sa.Text(), primary_key=True),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("current_turn_id", sa.Text(), nullable=True),
        sa.Column("intent", sa.Text(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("selected_order_id", sa.Text(), nullable=True),
        sa.Column("messages", postgresql.JSONB(), nullable=False),
        sa.Column("context", postgresql.JSONB(), nullable=False),
        sa.UniqueConstraint("conversation_id", "user_id", name="uq_conversations_id_user"),
        sa.CheckConstraint(
            "status IN ('IDLE', 'RUNNING', 'WAITING_FOR_INPUT', "
            "'WAITING_FOR_CONFIRMATION', 'FAILED', 'INTERRUPTED')",
            name="ck_conversations_status",
        ),
        sa.CheckConstraint(
            "intent IN ('RETURN', 'LOGISTICS_EXCEPTION')",
            name="ck_conversations_intent",
        ),
    )

    # 工单表按用户、订单和类型去重。提交后保存当时的依据快照
    op.create_table(
        "tickets",
        sa.Column("ticket_id", sa.Text(), primary_key=True),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("order_id", sa.Text(), nullable=False),
        sa.Column("business_type", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("evidence", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "user_id", "order_id", "business_type", name="uq_tickets_user_order_type"
        ),
        sa.UniqueConstraint(
            "ticket_id", "user_id", "order_id", "business_type", name="uq_tickets_result_key"
        ),
        sa.CheckConstraint(
            "business_type IN ('RETURN', 'LOGISTICS_EXCEPTION')",
            name="ck_tickets_business_type",
        ),
    )

    # 会话与工单表已存在。方案现在可以引用所属会话和提交结果
    op.create_table(
        "proposals",
        sa.Column("proposal_id", sa.Text(), primary_key=True),
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("order_id", sa.Text(), nullable=False),
        sa.Column("business_type", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("eligibility_reason", sa.Text(), nullable=False),
        sa.Column("facts", postgresql.JSONB(), nullable=False),
        sa.Column("data_version", sa.Text(), nullable=False),
        sa.Column("rule_version", sa.Integer(), nullable=False),
        sa.Column("policy", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("ticket_id", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["conversation_id", "user_id"],
            ["conversations.conversation_id", "conversations.user_id"],
            name="fk_proposals_conversation_user",
        ),
        sa.ForeignKeyConstraint(
            ["ticket_id", "user_id", "order_id", "business_type"],
            ["tickets.ticket_id", "tickets.user_id", "tickets.order_id", "tickets.business_type"],
            name="fk_proposals_ticket_result",
        ),
        sa.UniqueConstraint(
            "proposal_id", "conversation_id", "user_id", name="uq_proposals_id_conversation_user"
        ),
        sa.CheckConstraint(
            "business_type IN ('RETURN', 'LOGISTICS_EXCEPTION')",
            name="ck_proposals_business_type",
        ),
        sa.CheckConstraint("expires_at > created_at", name="ck_proposals_expiry"),
        sa.CheckConstraint(
            "status IN ('WAITING_FOR_CONFIRMATION', 'INVALIDATED', 'SUBMITTED')",
            name="ck_proposals_status",
        ),
        sa.CheckConstraint(
            "(status = 'SUBMITTED') = (ticket_id IS NOT NULL)",
            name="ck_proposals_submit_result",
        ),
    )

    # 创建一个部分唯一索引
    # 同一个会话（conversation_id）最多只能有一条状态为 WAITING_FOR_CONFIRMATION 的方案（proposal）
    op.create_index(
        "uq_proposals_waiting_conversation", # 索引名称
        "proposals",         # 要创建索引的表
        ["conversation_id"], # 建立索引的字段
        unique=True,         # 索引中的 conversation_id 不能重复
        postgresql_where=sa.text("status = 'WAITING_FOR_CONFIRMATION'"), # 只对满足指定条件的记录建立索引
    )

    # 最后建执行记录表。普通轮次关联会话，提交还要关联本会话的方案
    op.create_table(
        "execution_records",
        sa.Column("execution_id", sa.Text(), primary_key=True),
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("phase", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("proposal_id", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("summary", postgresql.JSONB(), nullable=False),
        sa.ForeignKeyConstraint(
            ["conversation_id", "user_id"],
            ["conversations.conversation_id", "conversations.user_id"],
            name="fk_execution_records_conversation_user",
        ),
        sa.ForeignKeyConstraint(
            ["proposal_id", "conversation_id", "user_id"],
            ["proposals.proposal_id", "proposals.conversation_id", "proposals.user_id"],
            name="fk_execution_records_proposal",
        ),
        sa.CheckConstraint(
            "(phase = 'AGENT_TURN' AND proposal_id IS NULL) OR "
            "(phase = 'SUBMIT' AND proposal_id IS NOT NULL)",
            name="ck_execution_records_phase_proposal",
        ),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'INTERRUPTED')",
            name="ck_execution_records_status",
        ),
        sa.CheckConstraint(
            "(status = 'RUNNING') = (finished_at IS NULL)",
            name="ck_execution_records_finished",
        ),
    )


# downgrade()（降级函数），用于撤销 upgrade() 创建的数据库结构
def downgrade() -> None:
    """删除初始版本创建的四张表及表中的数据。"""
    # 先删引用别人的表，再删被引用的表。删除方案表时一并移除所属索引。
    op.drop_table("execution_records")
    op.drop_table("proposals")
    op.drop_table("tickets")
    op.drop_table("conversations")