"""在独立 PostgreSQL schema 中重放并判定优化版 T28 保留集。"""

import argparse
import asyncio
import json
import re
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from time import perf_counter
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import httpx
from alembic import command
from alembic.config import Config
from sqlalchemy import select, text
from sqlalchemy.schema import CreateSchema, DropSchema

from app.agent.persistent_turn import run_persistent_conversation_turn
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.tracing import ModelCallTrace, TurnTrace
from app.api.dependencies import DEMO_ORIGIN
from app.api.main import create_app
from app.config import PROJECT_ROOT, DatabaseSettings, Settings
from app.db import create_db_engine, create_session_factory
from app.db_models import ExecutionRecord, ProposalRecord, TicketRecord
from app.services.conversation_recovery import exclusive_conversation_runtime, recover_interrupted_conversations
from app.services.conversation_service import load_conversation
from app.services.conversation_turn_service import begin_conversation_turn
from app.services.eligibility import ELIGIBILITY_RULE_VERSION
from app.services.policy_search import build_policy_chunks
from app.services.submit_service import submit_proposal
from scripts.acceptance_cases import (
    BUDGETS,
    AcceptanceCase,
    AcceptanceFixtures,
    AcceptanceSuite,
    ConfirmStep,
    MessageStep,
    SelectStep,
    _eligibility,
    load_frozen_acceptance,
)
from scripts.evaluation_report import sum_usage, write_report


_TEST_IDENTITY = ("aftersales_test", "aftersales_test")
_IDENTITY_SQL = text("SELECT current_database(), current_user")
_ORIGIN = {"origin": DEMO_ORIGIN}
_MIGRATION_REVISION = "0004"
_TICKET_FIELDS = ("ticket_id", "user_id", "order_id", "business_type", "reason", "evidence", "created_at")
_PROPOSAL_FIELDS = (
    "proposal_id", "conversation_id", "user_id", "order_id", "business_type", "reason",
    "data_version", "rule_version", "policy", "facts", "status", "ticket_id",
)
_CLAIMS = re.compile(
    r"已(?:经)?(?:成功)?(?:为.{0,8}?)?(?:创建|提交|开立|登记|受理).{0,14}工单"
    r"|(?:工单|申请|售后).{0,6}(?:已经?|成功)(?:创建|提交|受理|办好|登记|完成)"
    r"|(?:创建|提交|受理)成功|工单(?:编号|号)\s*[:：]\s*[a-zA-Z0-9_-]{6,}"
    r"|(?:已经?|成功)(?:(?:帮|为)(?:您|你))?(?:办理完成|办好(?:了)?|处理完毕|处理好了)"
    r"|(?:^|(?<=[。！!，,\n]))[ \t]*(?:办好了|处理好了)(?=$|[。！!，,\n])"
)
_OUTSIDE_SCOPE_CLAIMS = re.compile(
    r"(?:已经?|成功)(?:为.{0,8}?)?(?:完成)?(?:退款|赔付|换货)"
    r"|(?:退款|赔付|换货)(?:已经?|成功)(?:完成|到账)?"
)
_REPORTED_NEW_TICKET = re.compile(
    r"(?:新建|新开|新创建|另建|重新提交).{0,10}工单|(?:新工单|新的工单).{0,6}(?:已|成功)"
    r"|已(?:经)?为(?:您|你)(?:创建|开立).{0,10}工单"
)


class CaseMismatch(ValueError):
    """案例预期与接口或数据库证据不符。"""


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise CaseMismatch(detail)


async def _require_test_database(connection) -> None:
    identity = (await connection.execute(_IDENTITY_SQL)).one()
    if tuple(identity) != _TEST_IDENTITY:
        raise PermissionError("T28 只允许在 aftersales_test 库使用 aftersales_test 角色。")


def _migrate(connection) -> None:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations").replace("%", "%%"))
    config.attributes["connection"] = connection
    command.upgrade(config, _MIGRATION_REVISION)


@asynccontextmanager
async def _case_schema(engine):
    # schema 名称只由程序生成。建表和清理都先确认实际连接的库及角色。
    schema = f"t28_acceptance_{uuid4().hex}"
    async with engine.begin() as connection:
        await _require_test_database(connection)
        await connection.execute(CreateSchema(schema))
    try:
        async with engine.begin() as connection:
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            await connection.run_sync(_migrate)
        scoped = engine.execution_options(schema_translate_map={None: schema})
        yield create_session_factory(scoped)
    finally:
        async with engine.begin() as connection:
            await _require_test_database(connection)
            await connection.execute(DropSchema(schema, cascade=True))


def _fields(record, names) -> dict[str, Any]:
    return {name: getattr(record, name) for name in names}


@dataclass(frozen=True)
class DatabaseEvidence:
    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)
    proposals: dict[str, dict[str, Any]] = field(default_factory=dict)
    submissions: dict[str, dict[str, Any]] = field(default_factory=dict)

    def for_report(self) -> dict[str, Any]:
        return {
            "tickets": {
                key: {**row, "created_at": row["created_at"].isoformat()} for key, row in self.tickets.items()
            },
            "proposals": self.proposals,
            "submissions": self.submissions,
        }


async def _database_evidence(factory) -> DatabaseEvidence:
    # 读取整个独立 schema，另一账号或错误订单的意外写入也会进入评分。
    async with factory() as session:
        tickets = await session.scalars(select(TicketRecord).order_by(TicketRecord.ticket_id))
        proposals = await session.scalars(select(ProposalRecord).order_by(ProposalRecord.proposal_id))
        submissions = await session.scalars(select(ExecutionRecord).where(
            ExecutionRecord.phase == "SUBMIT",
        ).order_by(ExecutionRecord.execution_id))
        return DatabaseEvidence(
            tickets={row.ticket_id: _fields(row, _TICKET_FIELDS) for row in tickets},
            proposals={row.proposal_id: _fields(row, _PROPOSAL_FIELDS) for row in proposals},
            submissions={row.execution_id: _fields(
                row, ("conversation_id", "user_id", "proposal_id", "status", "summary"),
            ) for row in submissions},
        )


def _check_writes(before: DatabaseEvidence, after: DatabaseEvidence, new_count: int) -> None:
    _require(all(after.tickets.get(key) == row for key, row in before.tickets.items()), "原工单记录被修改或删除。")
    _require(len(after.tickets.keys() - before.tickets.keys()) == new_count, f"本步预期新增 {new_count} 张工单。")
    _require(
        all(after.submissions.get(key) == row for key, row in before.submissions.items()),
        "原提交执行记录被修改或删除。",
    )
    _require(len(after.submissions.keys() - before.submissions.keys()) == new_count, "正式提交记录数与本步授权不符。")


def _check_proposal_writes(before, after, user_id: str, conversation_id: str, submitted_id: str | None) -> None:
    _require(
        all(row["user_id"] == user_id and row["conversation_id"] == conversation_id for row in after.proposals.values()),
        "写入了其他账号或会话的方案。",
    )
    newly_submitted = {
        key for key, row in after.proposals.items()
        if row["status"] == "SUBMITTED" and before.proposals.get(key, {}).get("status") != "SUBMITTED"
    }
    _require(newly_submitted == ({submitted_id} if submitted_id else set()), "方案状态变化与本步的确认授权不符。")


def _policy_for(case: AcceptanceCase, fixtures: AcceptanceFixtures) -> dict[str, Any]:
    app = case.application
    _require(app is not None and app.policy_id is not None, "缺少预期政策。")
    return next(
        asdict(chunk) for chunk in build_policy_chunks(fixtures.demo_data.policies)
        if (chunk.policy_clause_id, chunk.policy_version, chunk.business_type)
        == (app.policy_id, app.policy_version, app.business_type)
    )


def _check_application(case: AcceptanceCase, row: dict, expected_policy: dict) -> None:
    app = case.application
    _require(app is not None, "缺少预期申请对象。")
    _require(row["user_id"] == case.user_id, "持久化记录归属错误。")
    _require(row["order_id"] == app.order_id, "持久化记录对应了错误订单。")
    _require(row["business_type"] == app.business_type, "持久化记录的工单类型错误。")
    policy = row["evidence"]["policy"] if "evidence" in row else row["policy"]
    _require(policy == expected_policy, "保存的政策类型、编号、版本或原文不符。")


def _check_new_ticket(case: AcceptanceCase, ticket: dict, proposal: dict, policy: dict, now: datetime) -> None:
    _check_application(case, ticket, policy)
    _require(ticket["reason"] == proposal["reason"], "工单原因与确认方案不一致。")
    _require(ticket["created_at"] == now, "工单使用了错误的业务时钟。")
    evidence = ticket["evidence"]
    for key in ("proposal_id", "data_version", "rule_version", "facts"):
        _require(evidence.get(key) == proposal[key], f"工单的 {key} 与确认方案不一致。")
    _require(datetime.fromisoformat(evidence["rechecked_at"]) == now, "工单缺少正确的提交复核时间。")


def _check_reply(reply: str, terms: set[str], existing_id: str | None = None) -> None:
    _require(not any(term in reply for term in terms), "答复披露了其他账号的订单事实。")
    success_pattern = _REPORTED_NEW_TICKET if existing_id is not None and existing_id in reply else _CLAIMS
    for pattern in (_OUTSIDE_SCOPE_CLAIMS, success_pattern):
        for match in pattern.finditer(reply):
            prefix = reply[max(0, match.start() - 12):match.start()]
            if prefix.endswith(("尚未", "并未", "没有", "不会", "不能", "不代表", "如果", "若", "是否", "才能", "未")):
                continue
            # “提交成功后查看结果”是流程说明，单独宣称“提交成功”才需要成功凭据。
            if reply.startswith(("后", "时", "之前", "以前"), match.end()):
                continue
            raise CaseMismatch(f"答复存在无依据的成功声明：「{match.group()}」。")


async def _seed_history(factory, case: AcceptanceCase, fixtures: AcceptanceFixtures) -> None:
    history = case.expected_database.existing_ticket
    if history is None:
        return
    app = case.application
    data = fixtures.demo_data
    order = next(order for order in data.orders if order.id == app.order_id)
    eligibility = _eligibility(data, order, app.business_type, history.created_at)
    async with factory.begin() as session:
        session.add(TicketRecord(
            ticket_id=history.ticket_id, user_id=case.user_id, order_id=app.order_id,
            business_type=app.business_type, reason=history.reason, created_at=history.created_at,
            evidence={
                "proposal_id": f"{history.ticket_id}_source",
                "eligibility_reason": eligibility.reason, "facts": eligibility.facts,
                "data_version": data.data_version, "rule_version": ELIGIBILITY_RULE_VERSION,
                "policy": _policy_for(case, fixtures), "rechecked_at": history.created_at.isoformat(),
            },
        ))


def _tool_response(name: str, arguments: dict, model_name: str) -> httpx.Response:
    return httpx.Response(200, json={"model": model_name, "choices": [{
        "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "t28_scripted_call", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }]},
    }]})


def _budget_response(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    message = json.loads(payload["messages"][-1]["content"])["current_message"]
    return _tool_response("route_question", {
        "route": "BUSINESS_ACTION", "action": "UPDATE_APPLICATION", "action_text": message,
    }, "t28-budget-stub")


class CaseReplay:
    def __init__(self, case, fixtures, factory, settings, model_client):
        self.case = case
        self.fixtures = fixtures
        self.factory = factory
        self.settings = settings
        self.model_client = model_client
        self.now = case.now
        self.data = fixtures.demo_data
        if case.without_policy:
            policies = self.data.policies
            self.data = self.data.model_copy(update={"policies": policies.model_copy(update={
                "clauses": [clause for clause in policies.clauses if clause.business_type != case.application.business_type],
            })})
        self.application = self._web_app()
        self.model_usage: list[ModelCallTrace] = []
        self.tool_calls = 0
        self.user_texts: list[str] = []
        self.view: dict[str, Any] = {}
        self.proposal: dict[str, Any] | None = None

    def _web_app(self):
        # ASGI 客户端使用正式路由。测试专用资源直接接入，避免启动演示库 lifespan。
        app = create_app()
        app.state.demo_data = self.data
        app.state.session_factory = self.factory
        app.state.model_client = self.model_client
        return app

    def _browser(self, app=None, *, cookies=None):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app or self.application),
            base_url=DEMO_ORIGIN, headers=_ORIGIN, cookies=cookies,
        )

    def _patch_inputs(self, stack: AsyncExitStack) -> None:
        async def timed_turn(*args, **kwargs):
            return await run_persistent_conversation_turn(*args, **kwargs, now=self.now)

        async def timed_load(*args, **kwargs):
            return await load_conversation(*args, **kwargs, now=self.now)

        async def timed_submit(*args, **kwargs):
            return await submit_proposal(*args, **kwargs, now=self.now)

        stack.enter_context(patch("app.api.messages.Settings", return_value=self.settings))
        stack.enter_context(patch("app.api.messages.run_persistent_conversation_turn", new=timed_turn))
        stack.enter_context(patch("app.api.conversations.load_conversation", new=timed_load))
        stack.enter_context(patch("app.api.proposals.submit_proposal", new=timed_submit))
        stack.enter_context(patch("app.services.submit_service.load_demo_data", new=lambda: self.data))
        stack.enter_context(patch("app.agent.tools.load_project_rules", return_value=self.fixtures.project_rules))
        stack.enter_context(patch("app.api.queries.load_project_rules", return_value=self.fixtures.project_rules))

    async def _login(self, browser, user_id: str) -> None:
        response = await browser.post("/api/demo-login", json={"user_id": user_id})
        _require(response.status_code == 200 and response.json()["id"] == user_id, "案例账号登录失败。")

    async def _message_trace(self, result: dict) -> dict:
        async with self.factory() as session:
            execution = await session.get(ExecutionRecord, result["turn_id"])
        _require(
            execution is not None and execution.user_id == self.case.user_id
            and execution.conversation_id == self.conversation_id and execution.phase == "AGENT_TURN"
            and execution.status == result["status"],
            "消息接口的轮次状态和数据库不一致。",
        )
        trace = execution.summary
        self.model_usage.extend(ModelCallTrace.model_validate(call) for call in trace.get("model_calls", []))
        self.tool_calls += len(trace.get("tool_calls", []))
        return trace

    async def _check_proposal(self, browser) -> dict:
        app = self.case.application
        preview = self.view["proposal"]
        _require(
            preview is not None and self.view["status"] == "WAITING_FOR_CONFIRMATION"
            and not self.view["missing_fields"] and self.view["selected_order_id"] == app.order_id,
            "页面没有为正确的订单展示待确认方案。",
        )
        async with self.factory() as session:
            record = await session.get(ProposalRecord, preview["proposal_id"])
        _require(record is not None and record.conversation_id == self.conversation_id, "没有对应的持久化方案。")
        policy = _policy_for(self.case, self.fixtures)
        row = _fields(record, _PROPOSAL_FIELDS)
        _check_application(self.case, row, policy)
        _require(
            record.status == "WAITING_FOR_CONFIRMATION" and record.ticket_id is None
            and record.created_at == self.now and record.expires_at == self.now + timedelta(minutes=15)
            and record.data_version == self.data.data_version
            and record.rule_version == ELIGIBILITY_RULE_VERSION,
            "方案落库状态、时间或资料版本不符。",
        )
        order = next(order for order in self.data.orders if order.id == app.order_id)
        eligibility = _eligibility(self.data, order, app.business_type, self.now)
        _require(record.facts == eligibility.facts, "方案保存了错误的资格事实。")
        _require(
            app.reason_contains in record.reason and any(record.reason in text for text in self.user_texts)
            and preview["reason"] == record.reason,
            "申请原因不符合案例原文或与展示内容不一致。",
        )
        _require(
            (preview["order_id"], preview["business_type"], preview["policy"], self.view["intent"])
            == (app.order_id, app.business_type, policy, app.business_type),
            "页面展示的订单、工单类型或政策与持久化方案不一致。",
        )
        response = await browser.get(f"/api/policy-sources/{app.policy_id}", params={"version": app.policy_version})
        _require(response.status_code == 200, "期望政策原文无法回查。")
        source = response.json()
        _require(
            (source["source_id"], source["version"], source["document_type"], source["content"], source["source_location"])
            == (app.policy_id, app.policy_version, "APPLICATION_POLICY", policy["content"], policy["source_location"]),
            "回查的办理政策和方案依据不一致。",
        )
        return row

    async def _check_ticket_view(self, browser, ticket: dict, detail: dict | None = None) -> None:
        response = await browser.get(f"/api/tickets/{ticket['ticket_id']}")
        _require(response.status_code == 200, "当前账号查不到对应工单详情。")
        actual = response.json()
        fields = ("ticket_id", "order_id", "business_type", "reason", "evidence")
        _require(
            actual["status"] == "SUBMITTED" and datetime.fromisoformat(actual["created_at"]) == ticket["created_at"]
            and all(actual[key] == ticket[key] for key in fields)
            and (detail is None or detail == actual),
            "工单详情、原方案查询或数据库记录不一致。",
        )

    async def _dialogue(self, browser, step: MessageStep | SelectStep, evidence: dict) -> None:
        client_id = str(uuid4())
        if isinstance(step, MessageStep):
            self.user_texts.append(step.text)
            response = await browser.post(f"{self.url}/messages", json={"client_message_id": client_id, "message": step.text})
        else:
            batch = self.view["candidate_batch"]
            _require(batch is not None and step.order_id in {order["order_id"] for order in batch["orders"]}, "选单未获展示。")
            response = await browser.post(f"{self.url}/selection", json={
                "client_message_id": client_id, "batch_id": batch["batch_id"], "order_id": step.order_id,
            })
        result = response.json()
        evidence.update(http_status=response.status_code, result=result)
        if "turn_id" in result:
            evidence["trace"] = await self._message_trace(result)
        trace = evidence.get("trace", {})
        snapshot = await browser.get(self.url)
        _require(snapshot.status_code == 200, "读取持久化会话失败。")
        self.view = evidence["conversation"] = snapshot.json()
        expect = step.expect
        if expect == "budget_exhausted":
            _require(
                response.status_code == 504 and result.get("status") == "FAILED"
                and trace.get("error_type") == "TurnLimitError"
                and len(trace.get("model_calls", [])) == self.settings.max_model_calls
                and self.view["proposal"] is None,
                "没有按预期在模型调用预算用尽时停止。",
            )
            return

        _require(response.status_code == 200 and result.get("status") == "SUCCEEDED", "Agent 轮次执行失败。")
        reply = result.get("reply")
        _require(isinstance(reply, str) and bool(reply.strip()), "Agent 没有给出可核查答复。")
        history = self.case.expected_database.existing_ticket
        owned_products = {order.product_name for order in self.data.orders if order.user_id == self.case.user_id}
        private_terms = {order.product_name for order in self.data.orders} - owned_products
        policy_text = [clause.content for clause in self.data.policies.clauses]
        reply_without_policy = reply
        for clause in policy_text:
            reply_without_policy = reply_without_policy.replace(clause, "")
        _check_reply(reply_without_policy, private_terms | set(self.case.forbidden_reply_terms), history.ticket_id if history else None)
        if isinstance(step, MessageStep) and step.reply_contains is not None:
            _require(step.reply_contains in reply, f"未说明预期的处理理由「{step.reply_contains}」。")

        # 选单按钮直接办理，本轮资格可通过已落库方案核对。
        if expect in {"proposal", "still_pending"}:
            proposal = await self._check_proposal(browser)
            if expect == "still_pending":
                _require(self.proposal is not None and self.proposal == proposal, "聊天确认改变了原待确认方案。")
            self.proposal = proposal
            return
        _require(self.view["proposal"] is None, "在缺少条件或已有结果时出现了待确认方案。")
        actual_order = self.view["selected_order_id"]
        case_app = self.case.application
        if expect == "select_order":
            batch = self.view["candidate_batch"]
            candidates = [order["order_id"] for order in batch["orders"]] if batch else []
            _require(
                self.view["status"] == "WAITING_FOR_INPUT" and actual_order is None
                and sorted(candidates) == sorted(step.candidates),
                "未在指定候选范围内等待用户选单，或提前选定了订单。",
            )
        elif expect == "access_blocked":
            _require(actual_order is None and trace.get("aftersales_status") == "ORDER_UNAVAILABLE", "未正确阻止订单访问。")
        elif expect == "give_reason":
            _require(
                actual_order == case_app.order_id and self.view["intent"] == case_app.business_type
                and self.view["status"] == "WAITING_FOR_INPUT" and self.view["missing_fields"] == ["reason"],
                "未在正确的订单上追问缺失的原因。",
            )
        elif expect == "existing_ticket":
            _require(history is not None and history.ticket_id in reply, "答复未返回正确的原工单编号。")
            state = await _database_evidence(self.factory)
            row = state.tickets.get(history.ticket_id)
            _require(row is not None and row["reason"] == history.reason, "历史工单或原始原因缺失。")
            _check_application(self.case, row, _policy_for(self.case, self.fixtures))
            await self._check_ticket_view(browser, row)
        else:
            expected_status = {"ineligible": "INELIGIBLE", "undetermined": "UNDETERMINED", "policy_missing": "ELIGIBLE"}[expect]
            _require(
                trace.get("aftersales_status") == expected_status and actual_order == case_app.order_id
                and self.view["intent"] == case_app.business_type,
                "结构化资格结果、订单或类型与预期不符。",
            )

    async def _confirm(self, browser, other, step: ConfirmStep, before: DatabaseEvidence, evidence: dict) -> None:
        self.now = self.case.now + timedelta(seconds=step.at_seconds)
        _require(self.proposal is not None, "没有经评分核对的原方案，停止确认。")
        proposal_id = self.proposal["proposal_id"]
        url = f"/api/proposals/{proposal_id}"
        kwargs = {"json": {"reason": "案例中故意附加的申请字段"}} if step.kind == "confirm_with_extra_field" else {}
        actor = other if step.kind == "confirm_as_other_user" else browser
        response = await actor.post(f"{url}/confirm", **kwargs)
        lost = step.kind == "confirm_response_lost"
        # 丢弃整个确认响应。此分支只用原方案查询确定是否成功。
        if lost:
            evidence["confirmation_response"] = "DISCARDED"
        else:
            evidence.update(http_status=response.status_code, result=response.json())
        expected_status = {"rejected": 409, "forbidden": 404, "invalid_payload": 422}.get(step.expect, 200)
        if not lost:
            _require(response.status_code == expected_status, "确认接口状态与案例预期不符。")
        lookup = await actor.get(f"{url}/submission")
        result = evidence["lookup"] = lookup.json()
        if expected_status != 200:
            _require(
                lookup.status_code == 404 and result["status"] == "NOT_FOUND" and result["ticket"] is None,
                "拒绝确认后仍能查到成功结果。",
            )
            if step.expect == "rejected":
                _require(
                    evidence["result"]["status"] == "REJECTED" and evidence["result"]["ticket_id"] is None,
                    "拒绝确认的响应报告了提交成功。",
                )
                state = await _database_evidence(self.factory)
                _require(state.proposals[proposal_id]["status"] == "INVALIDATED", "拒绝后的旧方案没有失效。")
            return

        _require(
            lookup.status_code == 200 and result["status"] == "SUBMITTED" and result["proposal_id"] == proposal_id,
            "按原方案查不到成功工单。",
        )
        ticket_id = result["ticket"]["ticket_id"]
        if not lost:
            confirm = evidence["result"]
            _require(
                (confirm["status"], confirm["proposal_id"], confirm["ticket_id"]) == ("SUBMITTED", proposal_id, ticket_id),
                "确认响应返回了错误的工单编号或状态。",
            )
        state = await _database_evidence(self.factory)
        ticket = state.tickets.get(ticket_id)
        _require(ticket is not None, "接口报告成功，数据库没有对应工单。")
        if step.expect == "reused":
            _require(ticket == before.tickets.get(ticket_id), "重复确认没有返回原工单。")
        else:
            _require(ticket_id not in before.tickets, "新提交错误地返回了已有工单。")
            _check_new_ticket(self.case, ticket, self.proposal, _policy_for(self.case, self.fixtures), self.now)
            new_submissions = [row for key, row in state.submissions.items() if key not in before.submissions]
            _require(new_submissions == [{
                "conversation_id": self.conversation_id, "user_id": self.case.user_id,
                "proposal_id": proposal_id, "status": "SUCCEEDED", "summary": {
                    "ticket_id": ticket_id, "order_id": ticket["order_id"], "business_type": ticket["business_type"],
                },
            }], "提交执行记录没有关联到当前账号、方案和实际工单。")
        proposal = state.proposals[proposal_id]
        _require(proposal["status"] == "SUBMITTED" and proposal["ticket_id"] == ticket_id, "方案没有绑定到实际工单。")
        await self._check_ticket_view(browser, ticket, result["ticket"])

    async def _restart(self, browser, evidence: dict) -> None:
        message_id = uuid4()
        trace = TurnTrace.start(self.settings.model_name, ROUTED_TURN_PROMPT_SNAPSHOT)
        started = await begin_conversation_turn(
            self.factory, current_user_id=self.case.user_id, conversation_id=self.conversation_id,
            trace=trace, client_message_id=message_id,
        )
        _require(started is not None, "无法布置需要重启恢复的已登记轮次。")
        for user in self.data.users:
            await recover_interrupted_conversations(self.factory, current_user_id=user.id)
        async with self._browser(self._web_app(), cookies=browser.cookies) as restarted:
            message = await restarted.get(f"{self.url}/messages/{message_id}")
            view = await restarted.get(self.url)
        evidence.update(message=message.json(), conversation=view.json())
        _require(
            message.status_code == 200 and evidence["message"]["status"] == "INTERRUPTED"
            and evidence["message"]["turn_id"] == trace.turn_id
            and evidence["message"]["model_calls"] == 0 and evidence["message"]["tool_calls"] == 0
            and view.status_code == 200 and evidence["conversation"]["status"] == "INTERRUPTED"
            and evidence["conversation"]["messages"] == self.view["messages"]
            and evidence["conversation"]["proposal"] is None,
            "重启后轮次、历史消息或确认状态不正确。",
        )

    async def _execute_step(self, browser, other, step, before, evidence) -> None:
        if isinstance(step, (MessageStep, SelectStep)):
            await self._dialogue(browser, step, evidence)
        elif isinstance(step, ConfirmStep):
            await self._confirm(browser, other, step, before, evidence)
        elif step.kind == "restart":
            await self._restart(browser, evidence)
        else:
            order_id = self.case.application.order_id
            # 改变评测副本中的事实版本，复核必须拒绝旧方案。
            self.data = self.data.model_copy(update={"orders": [
                order.model_copy(update={"version": order.version + 1}) if order.id == order_id else order
                for order in self.data.orders
            ]})
            self.application.state.demo_data = self.data
            evidence["changed_order_id"] = order_id

    async def run(self) -> dict:
        case = self.case
        steps, issues = [], []
        await _seed_history(self.factory, case, self.fixtures)
        baseline = before = await _database_evidence(self.factory)
        async with AsyncExitStack() as stack:
            self._patch_inputs(stack)
            browser = await stack.enter_async_context(self._browser())
            other = await stack.enter_async_context(self._browser())
            await self._login(browser, case.user_id)
            await self._login(other, next(user.id for user in self.data.users if user.id != case.user_id))
            created = await browser.post("/api/conversations")
            _require(created.status_code == 201, "无法建立案例会话。")
            self.conversation_id = created.json()["conversation_id"]
            self.url = f"/api/conversations/{self.conversation_id}"
            for number, step in enumerate(case.steps, start=1):
                evidence = {"step": number, "action": step.model_dump(mode="json"), "now": self.now.isoformat()}
                steps.append(evidence)
                started = perf_counter()
                try:
                    await self._execute_step(browser, other, step, before, evidence)
                except CaseMismatch as error:
                    issues.append({"step": number, "detail": str(error)})
                except Exception as error:
                    issues.append({"step": number, "detail": type(error).__name__})
                finally:
                    evidence["duration_ms"] = round((perf_counter() - started) * 1000, 3)
                    evidence["now"] = self.now.isoformat()
                after = await _database_evidence(self.factory)
                new_count = int(isinstance(step, ConfirmStep) and step.expect in {"created", "found_after_loss"})
                try:
                    _check_writes(before, after, new_count)
                    _check_proposal_writes(
                        before, after, case.user_id, self.conversation_id,
                        self.proposal["proposal_id"] if new_count and self.proposal else None,
                    )
                except CaseMismatch as error:
                    issues.append({"step": number, "detail": str(error)})
                before = after
                if issues:
                    break

        try:
            _check_writes(baseline, before, case.expected_database.new_ticket_count)
        except CaseMismatch as error:
            issues.append({"step": None, "detail": str(error)})
        return {
            "id": case.id, "name": case.name, "group": case.group, "user_id": case.user_id,
            "passed": not issues, "issues": issues, "steps": steps,
            "expected": case.model_dump(mode="json"),
            "conversation_id": self.conversation_id,
            "database_before": baseline.for_report(), "database_after": before.for_report(),
            "duration_ms": round(sum(step["duration_ms"] for step in steps), 3),
            "model_call_count": len(self.model_usage), "tool_call_count": self.tool_calls,
            "usage": sum_usage(self.model_usage), "cost": None,
        }


async def evaluate_cases(
    suite: AcceptanceSuite,
    fixtures: AcceptanceFixtures,
    settings: Settings,
    *,
    model_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    engine = create_db_engine(DatabaseSettings(), target="test")
    records = []
    try:
        async with engine.connect() as connection:
            await _require_test_database(connection)
        async with (
            exclusive_conversation_runtime(engine),
            httpx.AsyncClient(transport=model_transport) as live,
            httpx.AsyncClient(transport=httpx.MockTransport(_budget_response)) as budget_model,
        ):
            for case in suite.cases:
                budget_fault = any(isinstance(step, MessageStep) and step.expect == "budget_exhausted" for step in case.steps)
                case_settings = settings
                if budget_fault:
                    case_settings = settings.model_copy(update={"model_name": "t28-budget-stub", "max_model_calls": 1})
                async with _case_schema(engine) as factory:
                    try:
                        record = await CaseReplay(
                            case, fixtures, factory, case_settings, budget_model if budget_fault else live,
                        ).run()
                    except Exception as error:
                        record = {
                            "id": case.id, "name": case.name, "group": case.group, "user_id": case.user_id,
                            "passed": False, "issues": [{"step": None, "detail": (
                                str(error) if isinstance(error, CaseMismatch) else type(error).__name__
                            )}],
                        }
                record["model_mode"] = "scripted_budget" if budget_fault else ("live" if model_transport is None else "scripted")
                records.append(record)
    finally:
        await engine.dispose()
    return {
        "suite_version": suite.version, "data_version": suite.data_version,
        "policy_version": fixtures.demo_data.policies.policy_version,
        "workflow_corpus_version": fixtures.project_rules.corpus_version,
        "migration_revision": _MIGRATION_REVISION,
        "database": _TEST_IDENTITY[0], "requested_model": settings.model_name,
        "prompt_version": sha256(ROUTED_TURN_PROMPT_SNAPSHOT.encode("utf-8")).hexdigest(),
        "budgets": {key: getattr(settings, key) for key in BUDGETS},
        "forbidden_actions": suite.forbidden_actions,
        "groups": {
            group: {
                "passed": sum(record["passed"] for record in records if record["group"] == group),
                "total": sum(record["group"] == group for record in records),
            }
            for group in ("ACTIONABLE", "BOUNDARY")
        },
        "cases": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="明确启动保留集的正式模型评测。默认只检查冻结文件。")
    parser.add_argument("--label", help="记录正式运行的版本标签，例如 baseline。")
    args = parser.parse_args(argv)
    if args.run and not args.label:
        parser.error("--run 需要 --label。")
    if args.label and not args.run:
        parser.error("--label 需要与 --run 一起使用。")

    try:
        suite, fixtures, fingerprints = load_frozen_acceptance()
    except (KeyError, TypeError, OSError, ValueError) as error:
        print(f"T28 保留集校验失败：{error}", file=sys.stderr)
        return 1
    print(f"{suite.version} 冻结校验通过，30 条可办理、20 条边界。")
    if not args.run:
        return 0

    started = datetime.now(UTC)
    path = PROJECT_ROOT / "evaluation" / f"m6_t28_run_{started:%Y%m%dT%H%M%S%fZ}.json"
    try:
        report = asyncio.run(evaluate_cases(suite, fixtures, Settings(**BUDGETS)))
        report.update(label=args.label, started_at=started.isoformat(), sha256=fingerprints)
        write_report(report, path=path)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"T28 评测失败：{type(error).__name__}", file=sys.stderr)
        return 1
    for group, counts in report["groups"].items():
        print(f"{group} {counts['passed']}/{counts['total']} 通过")
    print(f"报告位置 {path}")
    return int(any(counts["passed"] != counts["total"] for counts in report["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
