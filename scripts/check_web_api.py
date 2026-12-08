"""在隔离 PostgreSQL schema 中验收 T24 网页接口。"""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from alembic import command
from alembic.config import Config
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import SQLAlchemyError

from app.agent.tracing import TurnTrace
from app.api.dependencies import DEMO_ORIGIN
from app.api.main import create_app
from app.config import PROJECT_ROOT, DatabaseSettings, Settings
from app.data.loader import load_demo_data
from app.data.project_rules import load_project_rules
from app.db import create_db_engine, create_session_factory
from app.db_models import ExecutionRecord, ProposalRecord, TicketRecord
from app.services.consultation_search import ConsultationChunk
from app.services.conversation_service import create_conversation
from app.services.conversation_turn_service import begin_conversation_turn
from app.services.policy_search import build_policy_chunks


ORIGIN = {"origin": DEMO_ORIGIN}
START = "我要把蓝牙耳机退了，不好用"
CHANGE = "把退货原因改成佩戴不舒服"
STALLED = "请稍等"
CONSULT = "退货政策是什么？"
LOGISTICS = "订单 order_a_004 的物流一直没更新，我要申请物流异常"


def _migrate(connection, revision: str, *, down: bool = False) -> None:
    """在调用方的隔离连接上运行指定迁移。

    Args:
        connection: 已将搜索路径限制到本次测试 schema 的同步连接。
        revision: 目标版本号。
        down: True 时执行回退，False 时执行升级。
    """
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["connection"] = connection
    (command.downgrade if down else command.upgrade)(config, revision)


@asynccontextmanager
async def _isolated_engine():
    """在测试库创建只供本次验收使用的 schema。

    Yields:
        所有 ORM 访问都重定向到本次 schema 的引擎。
    """
    engine = create_db_engine(DatabaseSettings(), target="test")
    schema = f"t24_api_{uuid4().hex}"
    scoped = engine.execution_options(schema_translate_map={None: schema})
    schema_created = False
    try:
        async with engine.begin() as connection:
            identity = (await connection.execute(text("SELECT current_database(), current_user"))).one()
            if tuple(identity) != ("aftersales_test", "aftersales_test"):
                raise PermissionError("T24 验收只允许使用 aftersales_test。")
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        schema_created = True

        async with engine.begin() as connection:
            # 迁移使用实际建表语句，不能误改测试库的公共 schema。
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            await connection.run_sync(_migrate, "0003")
            await connection.execute(text(
                "INSERT INTO conversations (conversation_id, user_id, status, messages, context) "
                "VALUES ('legacy', 'user_a', 'IDLE', '[]', '{}')"
            ))
            await connection.execute(text(
                "INSERT INTO execution_records "
                "(execution_id, conversation_id, user_id, phase, status, started_at, finished_at, summary) "
                "VALUES ('legacy-turn', 'legacy', 'user_a', 'AGENT_TURN', 'SUCCEEDED', now(), now(), '{}')"
            ))
            await connection.run_sync(_migrate, "0004")
            assert (await connection.execute(text(
                "SELECT client_message_id FROM execution_records WHERE execution_id = 'legacy-turn'"
            ))).one() == (None,)
            await connection.run_sync(_migrate, "0003", down=True)
            columns = await connection.run_sync(
                lambda sync: inspect(sync).get_columns("execution_records", schema=schema)
            )
            assert "client_message_id" not in {column["name"] for column in columns}
            await connection.run_sync(_migrate, "0004")
            assert await connection.scalar(text("SELECT count(*) FROM execution_records")) == 1
        print("PASS migration: 0003 -> 0004 -> 0003 -> 0004, legacy execution retained")
        yield scoped
    finally:
        try:
            if schema_created:
                async with engine.begin() as connection:
                    assert schema.startswith("t24_api_") and len(schema) == 40
                    await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
                print("PASS cleanup: isolated PostgreSQL schema removed")
        finally:
            await engine.dispose()


class ModelStub:
    """模拟模型 HTTP 响应，并可暂停指定请求以检查业务竞争。

    Attributes:
        hold: 要暂停的用户原文，为 None 时正常返回。
        entered: 模型收到需要暂停的消息后置位。
        release: 验收发送竞争请求后置位，让原请求继续。
        calls: 模拟模型收到的请求数，供核对重试是否重复调用。
    """

    def __init__(self) -> None:
        """为本次验收建立独立的计数与协作信号。"""
        self.hold = None
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def respond(self, request: httpx.Request) -> httpx.Response:
        """按测试用输入返回协议完整的工具调用。

        Args:
            request: 由真实模型客户端构造、交给模拟传输层的请求。

        Returns:
            当前场景对应的工具调用或模拟故障。
        """
        assert "cookie" not in request.headers
        self.calls += 1
        payload = json.loads(request.content)
        name = payload["tools"][0]["function"]["name"]
        raw = payload["messages"][-1]["content"]
        if name == "route_question":
            raw = json.loads(raw)["current_message"]
            if raw == self.hold:
                self.entered.set()
                await self.release.wait()
            if raw == "模拟上游失败":
                return httpx.Response(401)
            if raw in {START, CHANGE, LOGISTICS, "确认"}:
                args = {
                    "route": "BUSINESS_ACTION", "action_text": raw,
                    "action": "VIEW_PROPOSAL" if raw == "确认" else "UPDATE_APPLICATION",
                }
            elif raw == CONSULT:
                args = {"route": "CONSULTATION", "business_type": "RETURN"}
            else:
                args = {"route": "CLARIFY", "reply": "请描述需要办理的售后业务。"}
        elif name == "collect_aftersales_input":
            if raw == START:
                args = {"intent": "RETURN", "product_name": "蓝牙耳机退了", "reason": "不好用"}
            elif raw == LOGISTICS:
                args = {"intent": "LOGISTICS_EXCEPTION", "order_id": "order_a_004", "reason": "物流一直没更新"}
            else:
                args = {"reason": "佩戴不舒服"}
        else:
            assert name == "assess_evidence"
            evidence = json.loads(raw)
            clause = evidence["clauses"][0]
            args = {"points": [{
                "question": evidence["current_message"], "has_sufficient_evidence": True,
                "answer": "退货规则见所引条款。",
                "citations": [{"clause_id": clause["clause_id"], "quote": clause["content"]}],
            }]}
        return httpx.Response(200, json={
            "model": "t24-check", "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"type": "function", "id": f"call_{self.calls}", "function": {
                    "name": name, "arguments": json.dumps(args, ensure_ascii=False),
                }}],
            }}],
        })


async def _check_messages(a, b, cid, model, interrupted_id, interrupted_message) -> None:
    """验证消息重试、忙碌、故障和重启恢复。

    Args:
        a: 会话归属账号的 HTTP 客户端。
        b: 其他账号的 HTTP 客户端。
        cid: 本次消息测试使用的会话编号。
        model: 支持在模型请求处同步竞争的模拟模型。
        interrupted_id: 启动前仍标记为运行中的会话。
        interrupted_message: 该会话遗留的消息标识。
    """
    route = f"/api/conversations/{cid}/messages"
    first = {"client_message_id": str(uuid4()), "message": STALLED}
    second = {"client_message_id": str(uuid4()), "message": "新消息"}
    model.hold = STALLED
    pending = asyncio.create_task(a.post(route, headers=ORIGIN, json=first))
    try:
        await asyncio.wait_for(model.entered.wait(), timeout=8)
        duplicate, busy = await asyncio.gather(
            a.post(route, headers=ORIGIN, json=first), a.post(route, headers=ORIGIN, json=second),
        )
        assert duplicate.status_code == 202 and duplicate.json()["status"] == "RUNNING"
        assert busy.status_code == 409 and busy.json()["detail"]["code"] == "CONVERSATION_BUSY"
        assert (await a.get(f"{route}/{second['client_message_id']}")).status_code == 404
        assert (await b.get(f"{route}/{first['client_message_id']}")).status_code == 404
        assert (await b.post(route, headers=ORIGIN, json=first)).status_code == 404
        assert model.calls == 1
    finally:
        model.release.set()
        completed = await pending
        model.hold = None
    assert completed.status_code == 200 and completed.json()["status"] == "SUCCEEDED"
    assert (await a.post(route, headers=ORIGIN, json=second)).json()["status"] == "SUCCEEDED"
    old = (await a.post(route, headers=ORIGIN, json=first)).json()
    assert old["duplicate"] and old["turn_id"] == completed.json()["turn_id"] and model.calls == 2
    failed_id = str(uuid4())
    failed = await a.post(route, headers=ORIGIN, json={"client_message_id": failed_id, "message": "模拟上游失败"})
    assert failed.status_code == 502 and failed.json()["status"] == "FAILED"
    assert (await a.get(f"{route}/{failed_id}")).json()["status"] == "FAILED"
    interrupted = await a.get(f"/api/conversations/{interrupted_id}/messages/{interrupted_message}")
    assert interrupted.status_code == 200 and interrupted.json()["status"] == "INTERRUPTED"
    print("PASS messages: concurrent retry, competing ID, old retry, model error, startup interruption")


async def _check_application(a, b, factory, model) -> None:
    """从网页接口串联售后流程，核对订单、方案和工单的边界。

    Args:
        a: 具备两笔候选订单的演示账号客户端。
        b: 另一个演示账号客户端。
        factory: 独立测试 schema 的数据库会话工厂。
        model: 用于暂停申请修改的模拟模型。
    """
    conversation = await a.post("/api/conversations", headers=ORIGIN)
    assert conversation.status_code == 201
    url = f"/api/conversations/{conversation.json()['conversation_id']}"

    async def send(message):
        """向本次会话发送一条具有新 UUID 的消息。

        Args:
            message: 要发送给售后 Agent 的用户原文。

        Returns:
            页面收到的消息接口响应。
        """
        return await a.post(f"{url}/messages", headers=ORIGIN, json={
            "client_message_id": str(uuid4()), "message": message,
        })

    assert (await send(START)).status_code == 200
    batch = (await a.get(url)).json()["candidate_batch"]
    assert {order["order_id"] for order in batch["orders"]} == {"order_a_001", "order_a_002"}
    product_reply = await send("蓝牙耳机")
    assert product_reply.status_code == 200 and product_reply.json()["model_calls"] == 0
    batch = (await a.get(url)).json()["candidate_batch"]
    assert {order["order_id"] for order in batch["orders"]} == {"order_a_001", "order_a_002"}
    choice = {"client_message_id": str(uuid4()), "batch_id": batch["batch_id"], "order_id": "order_a_001"}
    route = f"{url}/selection"
    before_choice = model.calls
    assert (await a.post(route, headers=ORIGIN, json={**choice, "order_id": "order_b_001"})).status_code == 409
    assert (await a.post(route, headers=ORIGIN, json={**choice, "batch_id": str(uuid4())})).status_code == 409
    assert (await a.get(f"{url}/messages/{choice['client_message_id']}")).status_code == 404
    chosen = await a.post(route, headers=ORIGIN, json=choice)
    assert chosen.status_code == 200 and model.calls == before_choice
    view = (await a.get(url)).json()
    proposal = view["proposal"]
    assert view["selected_order_id"] == proposal["order_id"] == "order_a_001"
    assert proposal["reason"] == "不好用"
    assert not view["candidate_batch"]
    assert (await a.post(route, headers=ORIGIN, json=choice)).json()["duplicate"]
    proposal_url = f"/api/proposals/{proposal['proposal_id']}"
    assert (await b.post(f"{proposal_url}/confirm", headers=ORIGIN)).status_code == 404
    assert (await b.post(f"{proposal_url}/cancel", headers=ORIGIN)).status_code == 404
    assert (await a.post(f"{proposal_url}/confirm", headers=ORIGIN, json={"reason": "篡改"})).status_code == 422
    assert (await a.post(f"{proposal_url}/confirm")).status_code == 403
    assert (await send("确认")).status_code == 200
    assert (await a.get("/api/tickets")).json() == []

    # 修改轮次先进入 RUNNING，竞争确认不能通过。修改完成后旧卡片继续失效。
    model.hold = CHANGE
    model.entered.clear()
    model.release.clear()
    modifying = asyncio.create_task(send(CHANGE))
    try:
        await asyncio.wait_for(model.entered.wait(), timeout=8)
        refused = await a.post(f"{proposal_url}/confirm", headers=ORIGIN)
        assert refused.status_code == 409
    finally:
        model.release.set()
        assert (await modifying).status_code == 200
        model.hold = None
    current = (await a.get(url)).json()["proposal"]
    assert current["proposal_id"] != proposal["proposal_id"] and current["reason"] == "佩戴不舒服"
    assert (await a.post(f"{proposal_url}/cancel", headers=ORIGIN)).status_code == 409
    assert (await a.post(f"{proposal_url}/confirm", headers=ORIGIN)).status_code == 409

    # 竞态确认必须获得同一工单，后续取消和修改不能撤销已提交内容。
    current_url = f"/api/proposals/{current['proposal_id']}"
    confirmations = await asyncio.gather(*[a.post(f"{current_url}/confirm", headers=ORIGIN) for _ in range(2)])
    assert all(item.status_code == 200 for item in confirmations)
    ticket = confirmations[0].json()["ticket_id"]
    assert confirmations[1].json()["ticket_id"] == ticket
    assert (await a.post(f"{current_url}/cancel", headers=ORIGIN)).status_code == 409
    assert (await send(CHANGE)).status_code == 200
    async with factory() as session:
        assert await session.scalar(select(func.count()).select_from(TicketRecord)) == 1
        assert (await session.get(TicketRecord, ticket)).reason == current["reason"]
    with patch("app.api.messages.Settings", side_effect=AssertionError("查询不能初始化模型")):
        assert (await a.get(f"{current_url}/submission")).json()["ticket"]["ticket_id"] == ticket
        assert (await a.get(f"/api/tickets/{ticket}")).json()["reason"] == current["reason"]
        assert len((await a.get("/api/tickets")).json()) == 1
        assert (await b.get("/api/tickets")).json() == []
        assert (await b.get(f"/api/tickets/{ticket}")).status_code == 404
        assert (await b.get(f"{current_url}/submission")).status_code == 404
    print("PASS proposals: candidate binding, no chat submission, edit/confirm race, one ticket, ownership")

    # 在另一笔订单上验证确认卡片逾期后消失，GET 不更改存储状态。
    new_conversation = await a.post("/api/conversations", headers=ORIGIN)
    url = f"/api/conversations/{new_conversation.json()['conversation_id']}"
    assert (await send(START)).status_code == 200
    batch = (await a.get(url)).json()["candidate_batch"]
    response = await a.post(f"{url}/selection", headers=ORIGIN, json={
        "client_message_id": str(uuid4()), "batch_id": batch["batch_id"], "order_id": "order_a_002",
    })
    assert response.status_code == 200
    pending = (await a.get(url)).json()["proposal"]
    pending_url = f"/api/proposals/{pending['proposal_id']}"
    assert (await a.post(f"{pending_url}/cancel", headers=ORIGIN)).json()["status"] == "CANCELLED"
    assert (await a.get(url)).json()["proposal"] is None
    assert (await a.post(f"{pending_url}/confirm", headers=ORIGIN)).status_code == 409
    assert (await send(START)).status_code == 200
    batch = (await a.get(url)).json()["candidate_batch"]
    assert (await a.post(f"{url}/selection", headers=ORIGIN, json={
        "client_message_id": str(uuid4()), "batch_id": batch["batch_id"], "order_id": "order_a_002",
    })).status_code == 200
    expired = (await a.get(url)).json()["proposal"]["proposal_id"]
    async with factory.begin() as session:
        record = await session.get(ProposalRecord, expired)
        record.created_at -= timedelta(hours=1)
        record.expires_at -= timedelta(hours=1)
    assert (await a.get(url)).json()["proposal"] is None
    async with factory() as session:
        assert (await session.get(ProposalRecord, expired)).status == "WAITING_FOR_CONFIRMATION"
    assert (await a.post(f"/api/proposals/{expired}/confirm", headers=ORIGIN)).status_code == 409
    print("PASS cancellation and expiry: exact proposal cancellation, read-only preview, expired confirmation denied")

    # 另一类业务使用固定资料中的已发货订单，确保资格与工单类型一同进入提交。
    logistics_conversation = await a.post("/api/conversations", headers=ORIGIN)
    url = f"/api/conversations/{logistics_conversation.json()['conversation_id']}"
    assert (await send(LOGISTICS)).status_code == 200
    logistics = (await a.get(url)).json()["proposal"]
    assert logistics["business_type"] == "LOGISTICS_EXCEPTION" and logistics["order_id"] == "order_a_004"
    confirmed = await a.post(f"/api/proposals/{logistics['proposal_id']}/confirm", headers=ORIGIN)
    assert confirmed.status_code == 200
    ticket = (await a.get(f"/api/tickets/{confirmed.json()['ticket_id']}")).json()
    assert ticket["business_type"] == "LOGISTICS_EXCEPTION" and ticket["order_id"] == "order_a_004"
    print("PASS logistics: application, confirmation and ticket agree on business type and order")


async def run_checks() -> None:
    """运行 T24 新增的网页路径，不调用外部模型服务。"""
    demo_data = load_demo_data()
    now = datetime.now(UTC)
    # 只在这次测试中让两笔耳机订单位于退货窗口，正式资料不改动。
    demo_data = demo_data.model_copy(update={"orders": [
        order.model_copy(update={"purchased_at": now - timedelta(days=2), "delivered_at": now - timedelta(days=1)})
        if order.id in {"order_a_001", "order_a_002"} else order for order in demo_data.orders
    ]})
    settings = Settings(
        _env_file=None, model_name="t24-check", model_base_url="https://example.invalid/v1",
        model_api_key="test-placeholder", max_turn_seconds=20,
    )
    model = ModelStub()
    async with _isolated_engine() as engine:
        factory = create_session_factory(engine)
        abandoned = await create_conversation(factory, current_user_id="user_a")
        interrupted_id = uuid4()
        await begin_conversation_turn(
            factory, conversation_id=abandoned.conversation_id, current_user_id="user_a",
            trace=TurnTrace.start("t24-check", "startup check"), client_message_id=interrupted_id,
        )
        application = create_app()
        with (
            patch("app.api.main.create_db_engine", return_value=engine),
            patch("app.api.main.load_demo_data", return_value=demo_data),
            patch("app.services.submit_service.load_demo_data", return_value=demo_data),
            patch("app.api.messages.Settings", return_value=settings),
        ):
            async with application.router.lifespan_context(application):
                transport = httpx.ASGITransport(app=application)
                async with (
                    httpx.AsyncClient(transport=transport, base_url=DEMO_ORIGIN) as a,
                    httpx.AsyncClient(transport=transport, base_url=DEMO_ORIGIN) as b,
                    httpx.AsyncClient(transport=httpx.MockTransport(model.respond)) as model_client,
                ):
                    application.state.model_client = model_client
                    assert (await a.get("/api/tickets")).status_code == 401
                    for browser, uid in ((a, "user_a"), (b, "user_b")):
                        assert (await browser.post("/api/demo-login", headers=ORIGIN, json={"user_id": uid})).status_code == 200
                    created = await a.post("/api/conversations", headers=ORIGIN)
                    cid = created.json()["conversation_id"]
                    await _check_messages(a, b, cid, model, abandoned.conversation_id, interrupted_id)
                    await _check_application(a, b, factory, model)

                    # 固定召回条款，只验引用校验与网页原文查询，不评估检索效果。
                    source = build_policy_chunks(demo_data.policies)[0]
                    match = ConsultationChunk(
                        **asdict(source), document_type="APPLICATION_POLICY", document_version=source.policy_version,
                    )
                    with patch("app.agent.consultation_turn.retrieve_consultation_chunks", AsyncMock(return_value=[match])):
                        answer = await a.post(f"/api/conversations/{cid}/messages", headers=ORIGIN, json={
                            "client_message_id": str(uuid4()), "message": CONSULT,
                        })
                    assert answer.status_code == 200
                    ref, = answer.json()["sources"]
                    policy_path = f"/api/policy-sources/{ref['source_id']}"
                    policy = await a.get(policy_path, params={"version": ref["version"]})
                    assert policy.status_code == 200 and policy.json()["content"] == source.content
                    assert (await a.get(policy_path, params={"version": ref["version"] + 1})).status_code == 404
                    rules = load_project_rules()
                    workflow = await b.get(f"/api/policy-sources/{rules.rules[0].id}", params={"version": rules.corpus_version})
                    assert workflow.json()["document_type"] == "WORKFLOW_RULE"
                    assert workflow.json()["content"] == rules.rules[0].content
                    print("PASS policy sources: verified citation, exact version, policy and workflow originals")


if __name__ == "__main__":
    try:
        asyncio.run(asyncio.wait_for(run_checks(), timeout=90))
    except SQLAlchemyError as error:
        raise SystemExit(f"数据库验收失败：{type(error).__name__}") from None
