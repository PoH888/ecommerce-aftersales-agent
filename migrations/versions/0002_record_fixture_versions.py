"""建立演示资料版本登记表。"""

from alembic import op
import sqlalchemy as sa


# 先执行 0001 建立业务表，再执行 0002 建立资料版本登记表。
revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """创建资料版本登记表，为每个版本保留一条内容指纹。"""
    # 使用资料版本作为主键。同一版本只能有一条登记
    op.create_table(
        "fixture_versions",
        sa.Column("data_version", sa.Text(), primary_key=True),
        sa.Column("content_sha256", sa.Text(), nullable=False),
    )


def downgrade() -> None:
    """移除资料版本登记表及其登记记录。"""
    op.drop_table("fixture_versions")