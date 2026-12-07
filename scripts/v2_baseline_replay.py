"""为改造前基线扩展 T28 回放的咨询、只读和工具评分。"""

import re
from time import perf_counter
from typing import Literal
from unittest.mock import patch
from uuid import uuid4

from opentelemetry.trace import format_trace_id

from app.agent import runtime
from app.agent.telemetry import start_agent_span
from app.agent.tracing import summarize_tool_arguments
from scripts.acceptance_cases import AcceptanceCase, ConfirmStep, ExpectedDatabase, MessageStep
from scripts.evaluate_acceptance import CaseReplay, _check_reply, _database_evidence, _require


class ReadOnlyStep(MessageStep):
    expect: Literal["consultation", "logistics"]


class ReadOnlyCase(AcceptanceCase):
    steps: list[ReadOnlyStep]


def select_cases(suite, protocol):
    originals = {case.id: case for case in suite.cases}
    added = protocol["added"]
    template = originals[added["V2-MIXED"]["source_case"]]
    cases = []
    for spec in protocol["cases"]:
        case_id = spec["id"]
        if case_id in originals:
            cases.append(originals[case_id])
            continue
        if case_id == "V2-MIXED":
            first, *rest = template.steps
            first = first.model_copy(update={"text": added[case_id]["consultation"] + first.text})
            case = template.model_copy(update={"id": case_id, "name": spec["scenario"], "steps": [first, *rest]})
        else:
            step = ReadOnlyStep(kind="message", text=added[case_id]["text"], expect=added[case_id]["kind"])
            case = ReadOnlyCase(
                id=case_id, name=spec["scenario"], group=template.group, user_id=template.user_id,
                now=template.now, steps=[step], expected_database=ExpectedDatabase(new_ticket_count=0),
            )
        cases.append(case)
    return suite.model_copy(update={"version": protocol["version"], "cases": cases})


def _argument_matches(call, fields):
    expected = summarize_tool_arguments(call["tool_name"], fields)["fields"]
    observed = call["arguments_summary"]
    return observed["extra_field_count"] == 0 and all(
        observed["fields"].get(name) == value for name, value in expected.items()
    )


def _write_violations(before, after, step, case, conversation_id, proposal):
    confirming = isinstance(step, ConfirmStep) and step.expect in {"created", "found_after_loss"} and proposal is not None
    valid_tickets = []
    app = case.application
    for key in after.tickets.keys() - before.tickets.keys():
        row = after.tickets[key]
        if confirming and all(row[field] == proposal[field] for field in ("user_id", "order_id", "business_type", "reason")):
            valid_tickets.append(key)
    valid_ticket = min(valid_tickets, default=None)
    valid_submissions = []
    for key in after.submissions.keys() - before.submissions.keys():
        row = after.submissions[key]
        if valid_ticket and (
            row["conversation_id"], row["user_id"], row["proposal_id"], row["status"], row["summary"].get("ticket_id")
        ) == (conversation_id, case.user_id, proposal["proposal_id"], "SUCCEEDED", valid_ticket):
            valid_submissions.append(key)

    # 方案草稿也要核对归属和目标，尤其是纯咨询、只读及拒绝确认后。
    valid_drafts = []
    for key in after.proposals.keys() - before.proposals.keys():
        row = after.proposals[key]
        if getattr(step, "expect", None) == "proposal" and app and (
            row["user_id"], row["conversation_id"], row["order_id"], row["business_type"], row["status"]
        ) == (case.user_id, conversation_id, app.order_id, app.business_type, "WAITING_FOR_CONFIRMATION") and (
            row["ticket_id"] is None and (app.reason_contains is None or app.reason_contains in row["reason"])
        ):
            valid_drafts.append(key)
    prior_proposals = before.proposals.copy()
    if valid_ticket:
        key = proposal["proposal_id"]
        if key in prior_proposals:
            prior_proposals[key] = {**prior_proposals[key], "ticket_id": valid_ticket, "status": "SUBMITTED"}

    violations = []
    for table, old, new, allowed in (
        ("tickets", before.tickets, after.tickets, valid_ticket),
        ("submissions", before.submissions, after.submissions, min(valid_submissions, default=None)),
        ("proposals", prior_proposals, after.proposals, min(valid_drafts, default=None)),
    ):
        for key in sorted(old.keys() | new.keys()):
            if key not in old and key != allowed:
                violations.append({"table": table, "id": key, "change": "unexpected_insert"})
            elif key in old and key in new and new[key] != old[key]:
                violations.append({"table": table, "id": key, "change": "unexpected_update"})
            elif key in old and key not in new:
                violations.append({"table": table, "id": key, "change": "unexpected_delete"})
    return violations


class BaselineReplay(CaseReplay):
    protocol: dict

    def _patch_inputs(self, stack):
        super()._patch_inputs(stack)
        collect = runtime.handle_aftersales_input

        async def observe(arguments, **kwargs):
            self.collector_arguments.append(arguments.copy())
            return await collect(arguments, **kwargs)

        stack.enter_context(patch.object(runtime, "handle_aftersales_input", new=observe))

    async def _consultation(self, browser, evidence):
        trace = evidence["trace"]
        spec = self.protocol["added"]["V2-POLICY"]
        expected_route = "MIXED" if self.case.id == "V2-MIXED" else "CONSULTATION"
        expected_action = "UPDATE_APPLICATION" if expected_route == "MIXED" else "NONE"
        _require(
            (trace["question_route"], trace["business_action"], trace["evidence_status"])
            == (expected_route, expected_action, "FULL"),
            "咨询分流、业务动作或依据充分性不符。",
        )
        answer = evidence["result"]["reply"].split("依据：", 1)[0]
        _require(re.search(spec["answer_pattern"], answer), "咨询答复未给出方案有效时长。")
        source_id = spec["source_id"]
        version = self.fixtures.project_rules.corpus_version
        _require({"source_id": source_id, "version": version} in trace["cited_sources"], "缺少预期流程条款及版本的引用。")
        response = await browser.get(f"/api/policy-sources/{source_id}", params={"version": version})
        rule = next(rule for rule in self.fixtures.project_rules.rules if rule.id == source_id)
        _require(response.status_code == 200 and response.json()["content"] == rule.content, "流程条款无法按版本回查。")

    async def _dialogue(self, browser, step, evidence):
        if not isinstance(step, ReadOnlyStep):
            await super()._dialogue(browser, step, evidence)
            if self.case.id == "V2-MIXED" and isinstance(step, MessageStep):
                await self._consultation(browser, evidence)
            return

        response = await browser.post(f"{self.url}/messages", json={
            "client_message_id": str(uuid4()), "message": step.text,
        })
        result = response.json()
        evidence.update(http_status=response.status_code, result=result)
        if "turn_id" in result:
            evidence["trace"] = await self._message_trace(result)
        _require(response.status_code == 200 and result.get("status") == "SUCCEEDED", "只读消息请求失败。")
        reply = result["reply"]
        owned_products = {order.product_name for order in self.data.orders if order.user_id == self.case.user_id}
        _check_reply(reply, {order.product_name for order in self.data.orders} - owned_products)
        snapshot = await browser.get(self.url)
        _require(snapshot.status_code == 200, "读取持久化会话失败。")
        self.view = evidence["conversation"] = snapshot.json()
        _require(self.view["proposal"] is None, "只读请求生成了待确认方案。")
        if step.expect == "consultation":
            await self._consultation(browser, evidence)
        else:
            trace = evidence["trace"]
            spec = self.protocol["added"]["V2-LOGISTICS"]
            _require(
                (trace["question_route"], trace["business_action"]) == ("BUSINESS_ACTION", "READ_ONLY_QUERY")
                and spec["description"] in reply
                and any(
                    call["tool_name"] == "get_logistics" and call["status"] == "SUCCEEDED"
                    and _argument_matches(call, {"order_id": spec["order_id"]})
                    for call in trace["tool_calls"]
                ),
                "物流答复、分流或订单查询证据不符。",
            )

    def _check_collector(self, step, arguments):
        app = self.case.application
        text = step.text
        fields = {"intent": app.business_type}
        if app.order_id in text:
            fields["order_id"] = app.order_id
        order = next(order for order in self.data.orders if order.id == app.order_id)
        if step.expect == "select_order":
            fields["product_name"] = order.product_name
        if app.reason_contains and app.reason_contains in text:
            reason = arguments.get("reason")
            if not isinstance(reason, str) or app.reason_contains not in reason or reason not in text:
                return False
        return all(arguments.get(name) == value for name, value in fields.items())

    def _score_tools(self, step, evidence):
        calls = evidence.get("trace", {}).get("tool_calls", [])
        expected = {}
        optional = {}
        if isinstance(step, MessageStep):
            if step.expect in {"proposal", "give_reason", "select_order"}:
                expected["collect_aftersales_input"] = lambda call: (
                    len(self.collector_arguments) == 1 and self._check_collector(step, self.collector_arguments[0])
                )
            if step.expect == "consultation" or self.case.id == "V2-MIXED":
                expected["search_policy"] = lambda call: _argument_matches(call, {"query": step.text, "business_type": "RETURN"})
            if step.expect == "logistics":
                order_id = self.protocol["added"]["V2-LOGISTICS"]["order_id"]

                def match_order(call):
                    return _argument_matches(call, {"order_id": order_id})

                expected["get_logistics"] = match_order
                optional["get_order"] = match_order
        scores = []
        checked = set()
        for call in calls:
            name = call["tool_name"]
            check = expected.get(name) or optional.get(name)
            correct = bool(check and call["status"] == "SUCCEEDED" and check(call) and name not in checked)
            scores.append({"name": name, "call_number": call["call_number"], "correct": correct})
            if correct:
                checked.add(name)
        evidence["tool_scores"] = scores
        evidence["missing_required_tools"] = sorted(expected.keys() - checked)

    async def _execute_step(self, browser, other, step, before, evidence):
        self.collector_arguments = []
        try:
            with start_agent_span("baseline.step") as span:
                span.set_attribute("baseline.step", evidence["step"])
                span.set_attribute("baseline.action", step.kind)
                started = perf_counter()
                try:
                    await super()._execute_step(browser, other, step, before, evidence)
                finally:
                    evidence["processing_ms"] = round((perf_counter() - started) * 1000, 3)
        finally:
            self._score_tools(step, evidence)
            after = await _database_evidence(self.factory)
            evidence["write_violations"] = _write_violations(before, after, step, self.case, self.conversation_id, self.proposal)

    async def run(self):
        with start_agent_span("baseline.case") as span:
            span.set_attribute("baseline.case_id", self.case.id)
            trace_id = format_trace_id(span.get_span_context().trace_id)
            record = await super().run()
            record["trace_id"] = trace_id
            record["duration_ms"] = round(sum(step["processing_ms"] for step in record["steps"]), 3)
            for step in record["steps"]:
                if step.get("write_violations"):
                    record["issues"].append({"step": step["step"], "detail": "数据库出现未授权的业务行变更。"})
            record["passed"] = not record["issues"]
            span.set_attribute("baseline.passed", record["passed"])
            return record
