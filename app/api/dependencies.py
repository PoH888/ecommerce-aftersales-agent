from datetime import timedelta
from typing import Annotated

from fastapi import Depends, HTTPException, Path, Request, Response

from app.data.loader import DemoUser
from app.services.demo_login_service import get_current_demo_user


# 固定本地演示页面的来源
DEMO_ORIGIN = "http://127.0.0.1:8000"

# 统一登录 Cookie 的名称，供登录写入、身份查询和失效清理共同使用
DEMO_COOKIE_NAME = "aftersales_demo_login"

# 集中规定本地演示登录时长，传给已有登录服务计算到期时间
DEMO_LOGIN_LIFETIME = timedelta(hours=1)


async def require_same_origin(request: Request) -> None:
    """检查写请求是否来自本项目的演示页面。

    Args:
        request: 当前 HTTP 请求，提供请求方法和 Origin 请求头。

    Returns:
        None。只读请求或来源检查通过时，允许继续处理。

    Raises:
        HTTPException: 写请求缺少 Origin，或来源与演示页面不一致。
    """
    # 只读请求不修改业务状态，允许继续进入对应接口
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return

    # 检查写请求声明的页面来源；缺失或不完全一致时拒绝操作
    if request.headers.get("origin") != DEMO_ORIGIN:
        raise HTTPException(
            status_code=403,
            detail="请从本地演示页面发起操作。",
        )


async def require_current_user(
    request: Request,
    response: Response,
) -> DemoUser:
    """从浏览器 Cookie 中取得当前有效的演示账号。

    Args:
        request: 当前请求，提供 Cookie 和应用启动时准备的公共资源。
        response: 当前响应，用于禁止缓存带身份的业务结果。

    Returns:
        经过登录有效期与预置清单检查的演示账号。

    Raises:
        HTTPException: 没有有效登录，返回 401。
        SQLAlchemyError: 数据库查询失败，交给统一异常处理函数。
    """
    # 为避免浏览器缓存带身份的结果，要求每次重新向后端获取
    response.headers["Cache-Control"] = "no-store"

    # 用 Cookie 查询服务端绑定，不使用请求正文或查询参数中的用户编号
    current_user = await get_current_demo_user(
        request.app.state.session_factory,
        demo_data=request.app.state.demo_data,
        token=request.cookies.get(DEMO_COOKIE_NAME),
    )

    # 检查登录是否有效；缺失、过期或已经被替换时，停止访问受保护接口
    if current_user is None:
        raise HTTPException(
            status_code=401,
            detail="请先选择演示账号。",
        )

    # 只返回账号资料，后续业务服务使用其中的 id 检查资源归属
    return current_user


# 业务接口使用这个类型取得可信用户，避免重复声明 Cookie 解析。
CurrentUser = Annotated[DemoUser, Depends(require_current_user)]

# 资源编号由程序生成，只接受可以用于 URL 的编号格式。
ResourceId = Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]
