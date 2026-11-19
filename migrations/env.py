import asyncio
from typing import cast

from alembic import context
from sqlalchemy.engine import Connection

from app.config import DatabaseSettings
from app.db import DatabaseTarget, create_db_engine
from app.db_models import Base


def run_migrations(connection: Connection | None = None) -> None:
    """配置 Alembic 并执行本次命令。

    Args:
        connection: 目标库的同步连接。None 表示输出 PostgreSQL SQL。
    """
    # 检查是否已有实际连接。预览时只指定 PostgreSQL 语法
    # 没有数据库连接时，使用 PostgreSQL 方言配置离线迁移环境
    if connection is None:
        # context.configure(): Alembic 提供的方法，用于配置数据库迁移环境。告诉 Alembic 应该如何生成或执行迁移
        context.configure(dialect_name="postgresql", literal_binds=True)
    else:
        # 用于 配置 Alembic 的数据库迁移环境，告诉 Alembic 使用哪个数据库连接，以及参考哪些 ORM 模型
        context.configure(connection=connection, target_metadata=Base.metadata)

    # 将建表语句和版本变更纳入事务。任一步失败时一起回滚
    with context.begin_transaction(): # 创建一个迁移事务上下文（管理事务环境）
        context.run_migrations() # 真正执行迁移


async def run_migrations_online() -> None:
    """从命令行选库，通过项目的异步连接执行 Alembic 命令。

    Raises:
        SystemExit: 缺少目标库参数或填写了未知的用途。
    """
    # 检查调用方明确指定的库用途。参数写错时立即退出
    target = context.get_x_argument(as_dictionary=True).get("target") # 获取 Alembic 命令行中通过 -x 传入的参数 | as_dictionary=True：将参数解析为字典 | .get("target")：读取字典中 target 对应的值
    if target not in ("demo", "test"):
        raise SystemExit("请用 -x target=demo 或 -x target=test 指定数据库。")

    # 使用已校验的用途选择对应的登录角色和数据库
    settings = DatabaseSettings()
    engine = create_db_engine(settings, target=cast(DatabaseTarget, target)) # 告诉静态类型检查器，将 target 视为 DatabaseTarget 类型
    try:
        async with engine.connect() as connection: # engine.connect()：获取一个数据库连接
            # 在同一条连接上调用 Alembic 的同步接口
            await connection.run_sync(run_migrations)
            # Alembic 传统迁移接口是同步的，而当前数据库连接是异步的
            # run_sync() 允许同步迁移函数在异步连接环境中运行
    finally:
        # 迁移完成或报错后都释放连接池
        await engine.dispose()


if context.is_offline_mode(): # 离线模式，不连接数据库，生成 SQL
    run_migrations()
else: # 在线模式，连接数据库并执行迁移
    # 初始化脚本传入已有连接时，在它的事务中执行迁移。
    shared_connection = context.config.attributes.get("connection")
    if shared_connection is None:
        # 命令行直接运行 Alembic 时，按 -x target 参数建立连接
        asyncio.run(run_migrations_online())
    else:
        run_migrations(shared_connection)
