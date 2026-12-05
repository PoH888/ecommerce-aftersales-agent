from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from secrets import token_urlsafe

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.data.loader import DemoData, DemoUser
from app.db_models import DemoLoginRecord


class DemoLoginChangedError(PermissionError):
    """表示旧登录不存在，不能继续使用它替换账号绑定。"""


@dataclass(frozen=True)
class DemoLoginResult:
    """保存已经建立成功的演示登录结果。

    Attributes:
        token: 浏览器后续需要携带的原始凭据，供 API 写入 Cookie。
        user_id: 本次登录绑定的预置账号编号。
        expires_at: 登录到期时间，供 API 设置 Cookie 有效期。
    """

    token: str = field(repr=False)
    user_id: str
    expires_at: datetime


def _hash_login_token(token: str) -> str:
    """将浏览器凭据转换成数据库查询使用的摘要。

    Args:
        token: 浏览器持有的原始登录凭据。

    Returns:
        64 位十六进制 SHA-256 摘要。
        凭据按原样处理，不去空白，也不转换大小写。
    """
    # 为用固定长度的摘要查询登录记录，将原凭据按 UTF-8 编码后计算摘要
    return sha256(token.encode("utf-8")).hexdigest()


def _get_utc_now(now: datetime | None) -> datetime:
    """取得本次登录操作使用的带时区 UTC 时间。

    Args:
        now: 程序内部验证使用的固定时间，None 表示读取当前时间。

    Returns:
        带时区的 UTC 时间，供创建登录和检查过期使用。

    Raises:
        ValueError: 传入的固定时间没有时区，停止本次操作。
    """
    if now is None:
        return datetime.now(timezone.utc)

    if now.utcoffset() is None:
        raise ValueError("登录检查时间必须带时区。")

    return now.astimezone(timezone.utc)


async def create_demo_login(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    demo_data: DemoData,
    user_id: str,
    login_lifetime: timedelta,
    previous_token: str | None = None,
    now: datetime | None = None,
) -> DemoLoginResult:
    """为预置账号建立登录，并在同一事务中替换旧登录。

    Args:
        session_factory: 为本次登录提供独立数据库事务的工厂。
        demo_data: 已校验的演示资料，用于检查目标账号是否存在。
        user_id: 用户选择的目标账号编号，不能超出预置账号清单。
        login_lifetime: 后端规定的登录持续时间，必须大于零。
        previous_token: 浏览器携带的旧凭据，首次登录时为 None。
        now: 程序内部验证使用的固定时间，None 表示使用当前 UTC 时间。

    Returns:
        已经完成数据库提交的登录结果。
        原始凭据仅供 API 写入 Cookie，不交给 Agent 或模型。

    Raises:
        ValueError: 目标账号不存在、登录时长无效或固定时间没有时区。
        DemoLoginChangedError: 旧登录不存在，拒绝再次使用它建立新绑定。
        SQLAlchemyError: 数据库操作或提交失败，旧记录删除与新记录保存一起回滚。
    """
    if not any(user.id == user_id for user in demo_data.users):
        raise ValueError("只能选择预置演示账号。")

    if login_lifetime <= timedelta(0):
        raise ValueError("登录持续时间必须大于零。")

    # 为让账号切换完整生效，将旧登录删除与新登录保存放在同一事务中
    async with session_factory.begin() as session:
        # 浏览器携带旧凭据时，先检查并替换原绑定
        if previous_token is not None:
            # 将旧凭据转换成摘要，用于定位浏览器原来的登录记录
            previous_hash = _hash_login_token(previous_token)

            # 为避免同一旧登录被同时替换两次，查询时锁住这条记录
            old_login = await session.scalar(
                select(DemoLoginRecord)
                .where(DemoLoginRecord.token_hash == previous_hash)
                .with_for_update()
            )

            # 检查旧记录是否仍存在；不存在时拒绝替换，由事务统一回滚
            if old_login is None:
                raise DemoLoginChangedError(
                    "旧登录已失效，请重新选择演示账号。"
                )

            # 旧绑定存在时将它删除，使原凭据在本次事务提交后失效
            await session.delete(old_login)

        created_at = _get_utc_now(now)
        expires_at = created_at + login_lifetime
        token = token_urlsafe(32)
        token_hash = _hash_login_token(token)
        session.add(
            DemoLoginRecord(
                token_hash=token_hash,
                user_id=user_id,
                created_at=created_at,
                expires_at=expires_at,
            )
        )

    return DemoLoginResult(
        token=token,
        user_id=user_id,
        expires_at=expires_at,
    )


async def get_current_demo_user(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    demo_data: DemoData,
    token: str | None,
    now: datetime | None = None,
) -> DemoUser | None:
    """根据浏览器凭据查询当前有效的预置账号。

    Args:
        session_factory: 为本次查询提供独立数据库会话的工厂。
        demo_data: 当前演示资料，用于确认绑定账号仍在预置清单中。
        token: 浏览器携带的原始凭据，没有凭据时为 None。
        now: 程序内部验证使用的固定时间，None 表示使用当前 UTC 时间。

    Returns:
        登录有效时返回对应的预置账号。
        凭据缺失、记录不存在、登录过期或账号已移除时返回 None。

    Raises:
        ValueError: 传入的固定时间没有时区，停止本次查询。
        SQLAlchemyError: 数据库查询失败，继续抛出异常，由 API 处理故障。
    """
    if not token:
        return None

    token_hash = _hash_login_token(token)

    async with session_factory() as session:
        # 按凭据摘要查找绑定，不使用请求正文中的 user_id 判断当前身份
        record = await session.get(DemoLoginRecord, token_hash)

        if record is None:
            return None

        checked_at = _get_utc_now(now)

        if record.expires_at <= checked_at:
            return None

        # 检查绑定账号是否仍在预置清单中；已移除时不再承认这份登录
        return next(
            (
                user
                for user in demo_data.users
                if user.id == record.user_id
            ),
            None,
        )