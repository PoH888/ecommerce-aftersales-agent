import logging
import os
from base64 import b64encode
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import NoOpTracer, Span, StatusCode, Tracer


_logger = logging.getLogger(__name__)
_provider: TracerProvider | None = None
_tracer: Tracer = NoOpTracer()


def _langfuse_processor() -> BatchSpanProcessor:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    base_url = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
    public_key = os.environ["LANGFUSE_PUBLIC_KEY"]
    secret_key = os.environ["LANGFUSE_SECRET_KEY"]
    if not base_url or not public_key or not secret_key:
        raise ValueError("Langfuse 缺少必填配置。")
    credentials = b64encode(f"{public_key}:{secret_key}".encode("utf-8")).decode("ascii")
    exporter = OTLPSpanExporter(
        endpoint=f"{base_url}/api/public/otel/v1/traces",
        headers={
            "Authorization": f"Basic {credentials}",
            "x-langfuse-ingestion-version": "4",
        },
        timeout=3,
    )
    return BatchSpanProcessor(exporter)


def setup_tracing() -> None:
    """应用启动时，根据环境变量初始化追踪。"""
    global _provider, _tracer

    mode = os.getenv("AGENT_TRACING", "off").strip().lower()
    if _provider is not None or mode == "off":
        return
    if mode not in {"console", "langfuse"}:
        _logger.warning("AGENT_TRACING 应为 off、console 或 langfuse。")
        return

    try:
        provider = TracerProvider(
            resource=Resource({"service.name": "aftersales-agent"}),
            shutdown_on_exit=False,
        )
        if mode == "console":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        else:
            provider.add_span_processor(_langfuse_processor())
    except Exception as error:
        # 追踪初始化失败时保留空操作，业务入口仍可正常启动。
        _logger.warning("追踪初始化失败（%s）。", type(error).__name__)
        return

    _tracer = provider.get_tracer("aftersales.agent")
    _provider = provider


def mark_span_error(span: Span, error: BaseException) -> None:
    """只记录异常类别，避免异常正文携带业务数据。"""
    span.set_attribute("error.type", type(error).__name__)
    if isinstance(error, TimeoutError):
        span.set_attribute("agent.timeout", True)
    span.set_status(StatusCode.ERROR)


@contextmanager
def start_agent_span(name: str) -> Iterator[Span]:
    """创建一个 Span，结束后恢复原来的父节点。"""
    with _tracer.start_as_current_span(
        name,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as error:
            mark_span_error(span, error)
            raise


def proposal_trace_ref(proposal_id: str) -> str:
    """使用服务端生成的方案 UUID 关联两条追踪。"""
    return sha256(proposal_id.encode("utf-8")).hexdigest()


def shutdown_tracing() -> None:
    """应用退出时关闭追踪，并恢复为空操作。"""
    global _provider, _tracer

    provider = _provider
    if provider is None:
        return

    _provider = None
    _tracer = NoOpTracer()
    try:
        provider.shutdown()
    except Exception as error:
        _logger.warning("追踪关闭失败（%s）。", type(error).__name__)
