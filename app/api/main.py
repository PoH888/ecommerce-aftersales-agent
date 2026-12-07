from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.agent.telemetry import setup_tracing, shutdown_tracing
from app.api.conversations import router as conversations_router
from app.api.dependencies import (
    DEMO_COOKIE_NAME,
    DEMO_LOGIN_LIFETIME,
    require_current_user,
    require_same_origin,
)
from app.api.messages import router as messages_router
from app.api.proposals import router as proposals_router
from app.api.queries import router as queries_router
from app.config import PROJECT_ROOT, DatabaseSettings
from app.data.loader import DemoUser, load_demo_data
from app.db import create_db_engine, create_session_factory
from app.services.conversation_recovery import (
    exclusive_conversation_runtime,
    recover_interrupted_conversations,
)
from app.services.demo_login_service import (
    DemoLoginChangedError,
    create_demo_login,
)


# 将本单元的三个接口统一放在 /api 路径下，供演示页面调用
router = APIRouter(prefix="/api")
WEB_ROOT = PROJECT_ROOT / "app" / "web"


class DemoLoginRequest(BaseModel):
    """限定账号选择接口允许接收的字段。

    Attributes:
        user_id: 用户选择的预置演示账号编号，由登录服务核对账号清单。
    """
    model_config = ConfigDict(extra="forbid", strict=True)

    user_id: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """在应用启动和关闭时管理公共资源。

    Args:
        app: 当前 FastAPI 应用，用于保存请求需要复用的资源。

    Yields:
        None。资源准备完成后，允许应用开始处理请求。

    Raises:
        ValueError: 演示资料或数据库配置无效，停止应用启动。
    """
    # 启动时加载并校验一次资料，后续请求使用同一份演示资料
    demo_data = load_demo_data()

    # 为网页演示创建数据库引擎，由连接池管理可复用的数据库连接
    engine = create_db_engine(DatabaseSettings(), target="demo")

    try:
        setup_tracing()
        app.state.demo_data = demo_data
        app.state.session_factory = create_session_factory(engine)

        async with exclusive_conversation_runtime(engine), httpx.AsyncClient() as model_client:
            for user in demo_data.users:
                await recover_interrupted_conversations(
                    app.state.session_factory,
                    current_user_id=user.id,
                )
            app.state.model_client = model_client
            yield
    finally:
        try:
            await engine.dispose()
        finally:
            shutdown_tracing()


@router.get("/demo-users", response_model=list[DemoUser])
async def list_demo_users(request: Request) -> list[DemoUser]:
    """返回页面可以选择的预置演示账号。

    Args:
        request: 当前请求，用于取得应用启动时加载的演示资料。

    Returns:
        只包含账号编号和展示名称的预置账号列表。
    """
    # 页面需要先展示账号选项，因此从固定资料返回可选择的演示账号
    return request.app.state.demo_data.users


@router.post("/demo-login", response_model=DemoUser)
async def choose_demo_user(
    body: DemoLoginRequest,
    request: Request,
    response: Response,
) -> DemoUser:
    """选择演示账号，并把登录凭据写入浏览器 Cookie。

    Args:
        body: 已通过字段检查的账号选择请求。
        request: 当前请求，提供公共资源和浏览器原来的登录凭据。
        response: 当前响应，用于写入新登录 Cookie。

    Returns:
        本次已经建立登录的账号资料，不包含登录凭据。

    Raises:
        HTTPException: 所选账号无效，返回 400。
        DemoLoginChangedError: 旧登录已失效，交给统一异常处理函数。
        SQLAlchemyError: 数据库操作失败，交给统一异常处理函数。
    """
    try:
        # 为所选账号建立登录；存在旧 Cookie 时，在同一事务中替换旧绑定
        login = await create_demo_login(
            request.app.state.session_factory,
            demo_data=request.app.state.demo_data,
            user_id=body.user_id,
            login_lifetime=DEMO_LOGIN_LIFETIME,
            previous_token=request.cookies.get(DEMO_COOKIE_NAME),
        )
    except ValueError as error:
        # 所选账号不在预置清单时，返回明确的请求错误，不写入新 Cookie
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    # 根据数据库已经保存的到期时间计算剩余秒数，避免重新延长登录有效期
    remaining_seconds = max(
        0,
        int(
            (
                login.expires_at - datetime.now(timezone.utc)
            ).total_seconds()
        ),
    )

    # 登录结果与浏览器身份相关，要求浏览器不要缓存本次响应
    response.headers["Cache-Control"] = "no-store"

    # 登录已经提交成功，将原始凭据写入仅供浏览器携带的 Cookie
    # 本地演示使用 HTTP，因此 secure 为 False；HttpOnly 阻止页面脚本读取凭据
    response.set_cookie(
        key=DEMO_COOKIE_NAME,
        value=login.token,
        max_age=remaining_seconds,
        expires=login.expires_at,
        path="/",
        secure=False,
        httponly=True,
        samesite="strict",
    )

    # 登录服务已经检查账号存在，从同一份资料中取出可展示的账号信息
    return next(
        user
        for user in request.app.state.demo_data.users
        if user.id == login.user_id
    )


@router.get("/me", response_model=DemoUser)
async def get_me(
    current_user: Annotated[DemoUser, Depends(require_current_user)],
) -> DemoUser:
    """返回经过登录检查的当前账号。

    Args:
        current_user: 由身份依赖查询得到的账号，不由请求自行指定。

    Returns:
        当前有效登录绑定的账号编号和展示名称。
    """
    # 身份依赖已经完成检查，直接返回账号资料供页面恢复当前身份
    return current_user


async def handle_api_error(
    request: Request,
    error: Exception,
) -> Response:
    """把已登记的接口异常转换成页面可以处理的响应。

    Args:
        request: 发生异常的请求，供 FastAPI 默认错误处理函数使用。
        error: HTTP 错误、旧登录失效异常或数据库异常。

    Returns:
        包含状态码和错误说明的响应。
        登录无效时同时清理 Cookie，数据库故障时保留原 Cookie。

    Raises:
        Exception: 收到未登记的异常类型时继续抛出，避免错误分类。
    """
    # HTTP 错误已经确定状态码与说明，沿用 FastAPI 的标准响应格式
    if isinstance(error, StarletteHTTPException):
        response = await http_exception_handler(request, error)

    # 旧登录已经被删除或替换时，要求页面重新选择账号
    elif isinstance(error, DemoLoginChangedError):
        response = JSONResponse(
            status_code=401,
            content={"detail": "登录状态已变化，请重新选择演示账号。"},
        )

    # 数据库故障属于系统问题，返回 503，不把它误报为登录失效
    elif isinstance(error, SQLAlchemyError):
        response = JSONResponse(
            status_code=503,
            content={"detail": "数据库暂时不可用，请稍后重试。"},
        )

    # 未登记的异常不猜测业务含义，交回框架继续处理
    else:
        raise error

    # 错误可能与当前身份有关，要求浏览器不要缓存
    response.headers["Cache-Control"] = "no-store"

    # 只有登录无效时才清理 Cookie，数据库临时故障不会主动删除原登录
    if response.status_code == 401:
        response.delete_cookie(
            key=DEMO_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="strict",
        )

    return response


def show_demo_page() -> FileResponse:
    return FileResponse(
        WEB_ROOT / "index.html",
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'self'; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'self'"
            ),
        },
    )


def create_app() -> FastAPI:
    """组装网页演示需要的应用、保护规则和接口。

    Returns:
        已登记资源管理、全局来源检查、异常处理和账号接口的应用。
    """
    # 为所有业务路由统一接入来源检查，后续新增写接口也经过相同入口
    application = FastAPI(
        title="电商售后工单 Agent",
        lifespan=lifespan,
        dependencies=[Depends(require_same_origin)],
    )

    # 本地演示只使用 127.0.0.1，访问主机不符合约定时由中间件拒绝
    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1"],
        www_redirect=False,
    )

    # 只登记本项目已经明确分类的异常，分别返回对应的业务或故障响应
    for error_type in (
        StarletteHTTPException,
        DemoLoginChangedError,
        SQLAlchemyError,
    ):
        application.add_exception_handler(
            error_type,
            handle_api_error,
        )

    # 将账号列表、登录和当前身份接口加入应用
    application.include_router(router)

    # 注册会话接口，使它们使用应用已有的同源检查和异常处理
    application.include_router(conversations_router)
    application.include_router(messages_router)
    application.include_router(proposals_router)
    application.include_router(queries_router)

    application.add_api_route("/", show_demo_page, methods=["GET"], include_in_schema=False)
    application.mount("/assets", StaticFiles(directory=WEB_ROOT / "assets"), name="demo-assets")

    return application


# 创建供 Uvicorn 加载的应用对象，数据库资源在 lifespan 启动时准备
app = create_app()
