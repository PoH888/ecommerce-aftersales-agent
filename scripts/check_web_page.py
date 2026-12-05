"""在隔离的 PostgreSQL schema 中运行 M5 浏览器验收或手动演示。"""

import argparse
import asyncio
import json
import re
import socket
import sys
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
import uvicorn
from sqlalchemy import func, select

from app.api.main import create_app
from app.config import PROJECT_ROOT, DatabaseSettings, Settings
from app.data.loader import DemoLogisticsEvent, DemoOrder, load_demo_data
from app.db import create_db_engine, create_session_factory
from app.db_models import ExecutionRecord, ProposalRecord, TicketRecord
from scripts.check_web_api import CHANGE, ModelStub, _isolated_engine


def browser_demo_data(at):
    """在每次演示开始时准备两类可办理订单，整个验收期间使用同一快照。"""
    data = load_demo_data()
    for index, order in enumerate(data.orders):
        if order.id in {"order_a_001", "order_a_002"}:
            age = int(order.id[-1])
            data.orders[index] = order.model_copy(update={
                "purchased_at": at - timedelta(days=age + 1),
                "delivered_at": at - timedelta(days=age),
            })
    data.orders.append(DemoOrder(
        id="order_b_002", user_id="user_b", product_name="机械键盘", status="SHIPPED",
        purchased_at=at - timedelta(days=5), delivered_at=None, returnable=True, version=1,
    ))
    data.logistics_events.append(DemoLogisticsEvent(
        order_id="order_b_002", sequence_no=1, occurred_at=at - timedelta(days=4),
        description="快件到达转运中心，此后无更新",
    ))
    return data


class BrowserModel(ModelStub):
    """在既有模拟模型基础上，控制会话竞争和重启时机。"""

    async def respond(self, request):
        payload = json.loads(request.content)
        name = payload["tools"][0]["function"]["name"]
        if name == "route_question":
            message = json.loads(payload["messages"][-1]["content"])["current_message"]
            if message in {CHANGE, "等待中的重复消息"}:
                await asyncio.sleep(2)
            if message == "等待服务重启":
                await asyncio.sleep(45)
            if message == "检查纯文本":
                return httpx.Response(200, json={"model": "m5-check", "choices": [{
                    "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                        "tool_calls": [{"type": "function", "id": "plain-text", "function": {
                            "name": name, "arguments": json.dumps({
                                "route": "CLARIFY", "reply": "<b>模型返回的原文</b>",
                            }, ensure_ascii=False),
                        }}],
                    },
                }]})
        return await super().respond(request)


async def offline_model(request):
    raise httpx.ConnectError("本次验收的模型连接已断开。", request=request)


async def serve(engine, mode, anchor, port):
    data = browser_demo_data(anchor)
    with (
        patch("app.api.dependencies.DEMO_ORIGIN", f"http://127.0.0.1:{port}"),
        patch("app.api.main.create_db_engine", return_value=engine),
        patch("app.api.main.load_demo_data", return_value=data),
        patch("app.services.submit_service.load_demo_data", return_value=data),
    ):
        application = create_app()
        if mode != "live":
            lifespan = application.router.lifespan_context
            handler = BrowserModel().respond if mode == "faults" else offline_model
            settings = Settings(
                _env_file=None, model_name="m5-check", model_base_url="https://example.invalid/v1",
                model_api_key="test-placeholder",
            )

            @asynccontextmanager
            async def test_lifespan(app):
                with patch("app.api.messages.Settings", return_value=settings):
                    async with lifespan(app), httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                        app.state.model_client = client
                        yield

            application.router.lifespan_context = test_lifespan

        server = uvicorn.Server(uvicorn.Config(application, port=port, log_level="warning", access_log=False))
        await server.serve()


async def run_server_child(mode, schema, anchor, port):
    if not re.fullmatch(r"t24_api_[a-f0-9]{32}", schema):
        raise ValueError("网页验收服务只接受本次生成的隔离 schema。")
    base = create_db_engine(DatabaseSettings(), target="test")
    await serve(base.execution_options(schema_translate_map={None: schema}), mode, anchor, port)


async def wait_for_server(process, port):
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=1, trust_env=False) as client:
        for _ in range(60):
            if process.returncode is not None:
                break
            try:
                response = await client.get("/")
                if response.status_code == 200 and "售后对话" in response.text:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.2)
    raise RuntimeError("本地验收网页启动失败。")


async def stop_process(process):
    if process is not None and process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
        await process.wait()


async def start_server(mode, schema, anchor, port):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "scripts.check_web_page", "_server", mode, schema, anchor.isoformat(), str(port),
    )
    try:
        await wait_for_server(process, port)
    except BaseException:
        await stop_process(process)
        raise
    return process


async def verify_database(factory, event):
    async with factory.begin() as session:
        if event["action"] == "expire":
            proposal = await session.get(ProposalRecord, event["proposal"])
            assert proposal.status == "WAITING_FOR_CONFIRMATION"
            proposal.created_at -= timedelta(hours=1)
            proposal.expires_at -= timedelta(hours=1)
            return

        tickets = (await session.scalars(select(TicketRecord))).all()
        assert {ticket.ticket_id for ticket in tickets} == {item["id"] for item in event["tickets"]}
        for expected in event["tickets"]:
            ticket = await session.get(TicketRecord, expected["id"])
            proposal = await session.get(ProposalRecord, expected["proposal"])
            assert (ticket.user_id, ticket.order_id, ticket.business_type, ticket.reason) == (
                expected["user"], expected["order"], expected["type"], expected["reason"],
            )
            assert ticket.evidence["policy"]["policy_clause_id"] == expected["policy"]
            assert ticket.evidence["policy"]["policy_version"] == expected["policyVersion"]
            assert proposal.ticket_id == ticket.ticket_id and proposal.status == "SUBMITTED"
        if "message" in event:
            count = await session.scalar(select(func.count()).select_from(ExecutionRecord).where(
                ExecutionRecord.client_message_id == event["message"].replace("-", ""),
            ))
            assert count == 1


async def run_checks(engine, mode, anchor, port):
    schema = engine.get_execution_options()["schema_translate_map"][None]
    factory = create_session_factory(engine)
    server = None
    browser = None
    try:
        server = await start_server(mode, schema, anchor, port)
        browser = await asyncio.create_subprocess_exec(
            "node", str(PROJECT_ROOT / "scripts" / "check_web_page.cjs"), mode, str(port),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        while (line := await browser.stdout.readline()):
            event = json.loads(line)
            action = event["action"]
            if action == "pass":
                print(json.dumps(event, ensure_ascii=False), flush=True)
                continue
            if action in {"restart", "offline"}:
                await stop_process(server)
                server = await start_server("offline" if action == "offline" else mode, schema, anchor, port)
            elif action in {"expire", "verify"}:
                await verify_database(factory, event)
            else:
                raise ValueError(f"未知验收动作 {action}")
            browser.stdin.write(b"ok\n")
            await browser.stdin.drain()
        if await browser.wait():
            raise SystemExit("浏览器验收存在失败。")
    finally:
        await stop_process(server)
        await stop_process(browser)


async def main(mode):
    anchor = datetime.now(UTC)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    async with _isolated_engine() as engine:
        if mode == "serve":
            print(f"演示页面 http://127.0.0.1:{port}，退出后清理本次演示工单。", flush=True)
            with suppress(asyncio.CancelledError):
                await serve(engine, "live", anchor, port)
                # Uvicorn 重放 Ctrl+C 后先接收取消，再退出外层上下文清理临时 schema。
                await asyncio.sleep(0)
        else:
            await asyncio.wait_for(run_checks(engine, mode, anchor, port), timeout=360)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_server"]:
        asyncio.run(run_server_child(sys.argv[2], sys.argv[3], datetime.fromisoformat(sys.argv[4]), int(sys.argv[5])))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("mode", choices=("live", "faults", "serve"))
        asyncio.run(main(parser.parse_args().mode))
