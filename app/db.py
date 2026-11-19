from typing import Literal

from sqlalchemy import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import DatabaseSettings


# 调用方必须明确选择演示库或测试库
DatabaseTarget = Literal["demo", "test"]


def create_db_engine(settings: DatabaseSettings, *, target: DatabaseTarget) -> AsyncEngine:
    """为指定用途创建 PostgreSQL 异步引擎。

    Args:
        settings: 已校验的数据库连接配置。
        target: 本次连接用途。demo 用于演示，test 用于测试。

    Returns:
        对应数据库的异步引擎，供迁移或创建会话工厂使用。

    Raises:
        ValueError: 数据库用途超出 demo 和 test 的取值范围。
    """
    # 检查调用方选择的用途，取出对应的库名和角色密码
    if target == "demo":
        database_name = "aftersales_demo"
        password = settings.demo_database_password
    elif target == "test":
        database_name = "aftersales_test"
        password = settings.test_database_password
    else:
        # 用途拼错时立即报错，避免选错数据库
        raise ValueError("数据库用途必须是 demo 或 test。")

    # 把角色、地址和库名组装成连接地址。角色与库同名，密码按原始字符传入
    url = URL.create(
        drivername="postgresql+asyncpg",
        username=database_name,
        password=password.get_secret_value(),
        host="127.0.0.1",
        port=settings.postgres_port,
        database=database_name,
    )

    # 引擎管理可复用的数据库连接。隐藏 SQLAlchemy 输出的 SQL 参数列表
    return create_async_engine(url, hide_parameters=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """创建绑定到目标数据库的异步会话工厂。

    Args:
        engine: 负责目标数据库连接的异步引擎。

    Returns:
        可为每次数据库操作创建独立会话的工厂。
    """
    # 每次调用工厂都创建新会话。提交后保留已加载的字段，方便调用方返回结果
    return async_sessionmaker(engine, expire_on_commit=False)