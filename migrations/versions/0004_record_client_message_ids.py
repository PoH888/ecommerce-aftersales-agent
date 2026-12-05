"""为 Agent 执行记录增加客户端消息标识。"""

from alembic import op
import sqlalchemy as sa


revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """添加消息标识列和数据库约束。

    Raises:
        sa.exc.SQLAlchemyError: 修改表结构失败，由迁移事务回滚。
    """
    # 已有执行记录没有浏览器标识，新增列允许留空。
    op.add_column(
        "execution_records",
        sa.Column("client_message_id", sa.Text(), nullable=True),
    )
    # 同一会话重复登记一个非空标识时，由数据库拒绝。
    op.create_unique_constraint(
        "uq_execution_records_conversation_client_message",
        "execution_records",
        ["conversation_id", "client_message_id"],
    )
    # 消息标识只对应对话轮次，提交记录必须留空。
    op.create_check_constraint(
        "ck_execution_records_client_message_phase",
        "execution_records",
        "client_message_id IS NULL OR phase = 'AGENT_TURN'",
    )


def downgrade() -> None:
    """移除消息标识和相关约束，保留执行记录。

    Raises:
        sa.exc.SQLAlchemyError: 回退失败，由迁移事务回滚。
    """
    # 先移除依赖本列的约束，再删除消息标识列。
    op.drop_constraint(
        "ck_execution_records_client_message_phase",
        "execution_records",
        type_="check",
    )
    op.drop_constraint(
        "uq_execution_records_conversation_client_message",
        "execution_records",
        type_="unique",
    )
    op.drop_column("execution_records", "client_message_id")
