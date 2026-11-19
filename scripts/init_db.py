import argparse
import asyncio
import json
import sys
from hashlib import sha256
from typing import cast

from alembic import command
from alembic.config import Config
from alembic.util import CommandError
from sqlalchemy import insert, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection

from app.config import PROJECT_ROOT, DatabaseSettings
from app.data.loader import DemoData, load_demo_data
from app.db import DatabaseTarget, create_db_engine
from app.db_models import FixtureVersionRecord


def compute_fixture_sha256(demo_data: DemoData) -> str:
    """计算整套已校验演示资料的内容指纹。

    Args:
        demo_data: 加载器返回的一批用户、订单、物流和政策资料。

    Returns:
        64 位十六进制字符串，用于识别同版本的内容变化。
    """
    # 转成固定格式的 JSON。对象键排序，列表顺序保留
    payload = json.dumps(
        demo_data.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    # 用 UTF-8 编码计算 SHA-256。同样的序列化内容会得到同一个指纹
    return sha256(payload.encode("utf-8")).hexdigest()


def upgrade_schema(connection: Connection) -> None:
    """在初始化事务的连接上运行 Alembic 升级。

    Args:
        connection: 由 AsyncConnection.run_sync 提供的同步连接。
    """
    # 把现有连接交给 env.py，使迁移和资料登记共用事务
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["connection"] = connection
    command.upgrade(config, "head")


async def register_fixture_version(
    connection: AsyncConnection,
    *,
    data_version: str,
    content_sha256: str,
) -> bool:
    """在已取得初始化锁的事务中核对并登记资料版本。

    Args:
        connection: 初始化事务正在使用的数据库连接。
        data_version: 已校验的演示资料批次版本。
        content_sha256: 本批资料的内容指纹。

    Returns:
        新登记返回 True。相同版本与内容已登记时返回 False。

    Raises:
        ValueError: 同一版本已有不同的内容指纹。
    """
    # 按批次主键读取已登记的指纹
    stored_sha256 = await connection.scalar(
        select(FixtureVersionRecord.content_sha256).where(
            FixtureVersionRecord.data_version == data_version
        )
    )
    if stored_sha256 is not None:
        # 核对同版本的内容。发生冲突时抛出异常，由初始化事务回滚
        if stored_sha256 != content_sha256:
            raise ValueError(f"资料版本 {data_version} 的内容与已登记记录不同，请更新资料版本。")
        return False

    # 这个版本首次出现时，保存一条版本和指纹的对应关系
    await connection.execute(
        insert(FixtureVersionRecord).values(
            data_version=data_version,
            content_sha256=content_sha256,
        )
    )
    return True


async def initialize_database(target: DatabaseTarget, demo_data: DemoData) -> bool:
    """迁移目标库并在同一个事务中登记演示资料。

    Args:
        target: demo 选择演示库，test 选择测试库。
        demo_data: 已经完成加载和校验的演示资料。

    Returns:
        本次新登记资料版本时返回 True，已有相同登记时返回 False。

    Raises:
        ValueError: 资料版本相同但内容不同。
        SQLAlchemyError: 数据库连接或执行失败。
        CommandError: Alembic 无法执行所需迁移。
    """
    # 先生成指纹，再打开事务，减少占用数据库连接的时间
    content_sha256 = compute_fixture_sha256(demo_data)
    engine = create_db_engine(DatabaseSettings(), target=target)
    try:
        async with engine.begin() as connection:
            # 同一库内的初始化按顺序执行。提交或回滚后 PostgreSQL 会释放这把锁。
            await connection.execute(text("SELECT pg_advisory_xact_lock(18001)"))
            await connection.run_sync(upgrade_schema)
            return await register_fixture_version(
                connection,
                data_version=demo_data.data_version,
                content_sha256=content_sha256,
            )
    finally:
        # 执行成功或失败都释放连接池
        await engine.dispose()


def main() -> int:
    """从命令行选择数据库，加载资料并执行初始化。

    Returns:
        0 表示初始化完成，1 表示初始化失败。
    """
    # 要求明确选库，避免命令落到意外的库
    parser = argparse.ArgumentParser(description="初始化售后 Agent 数据库。")
    parser.add_argument("--target", choices=("demo", "test"), required=True)
    args = parser.parse_args()
    target = cast(DatabaseTarget, args.target)

    try:
        # 先校验四份固定资料。加载失败时直接报告错误
        demo_data = load_demo_data()
        registered = asyncio.run(initialize_database(target, demo_data))
    except (ValueError, SQLAlchemyError, CommandError) as error:
        # 初始化事务结束后再报告失败，并用退出码告知调用方。
        print(f"初始化失败：{error}", file=sys.stderr)
        return 1

    result = "已登记新版本" if registered else "已复用相同版本"
    print(f"{target} 库初始化完成。{result} {demo_data.data_version}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())