"""建立浏览器演示登录与预置账号的绑定表。"""

from alembic import op
import sqlalchemy as sa


# 标记本次数据库变更，供 Alembic 判断哪些迁移尚未执行。
revision = "0003"

# 要求先完成 0002，再建立本次新增的演示登录表。
down_revision = "0002"

# 沿用项目现有的单一迁移链，不增加分支或额外迁移依赖。
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建演示登录表及其有效期约束。

    Returns:
        None。成功后，数据库可以保存登录凭据摘要与账号的绑定。

    Raises:
        sa.exc.SQLAlchemyError: 建表失败，异常交给外层迁移事务处理并回滚。
    """
    # 为浏览器请求提供可查询的身份绑定，创建独立的演示登录表。
    op.create_table(
        "demo_logins",

        # 用凭据摘要唯一定位登录；重复摘要由主键约束拒绝。
        sa.Column("token_hash", sa.Text(), primary_key=True),

        # 保存绑定的账号编号；缺少账号时拒绝保存这次登录。
        sa.Column("user_id", sa.Text(), nullable=False),

        # 保存带时区的创建时间；缺少起点时拒绝保存登录记录。
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        # 保存带时区的到期时间；缺少终点时拒绝保存登录记录。
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        # 检查这条登录记录的时间顺序；到期不晚于创建时拒绝写入。
        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_demo_logins_expires_after_created",
        ),
    )


def downgrade() -> None:
    """回退本次迁移，移除演示登录表。

    Returns:
        None。成功后，演示登录表及其中的登录绑定被移除。

    Raises:
        sa.exc.SQLAlchemyError: 删表失败，异常交给外层迁移事务处理并回滚。
    """
    # 回退到 0002 时移除本次新增的表，表内已有登录绑定也会一并删除。
    op.drop_table("demo_logins")