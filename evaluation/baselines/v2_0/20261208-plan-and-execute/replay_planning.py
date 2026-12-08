"""在隔离的测试库回放 V2 动态规划场景。"""

import argparse
import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Literal
from unittest.mock import patch
from uuid import uuid4

import httpx

from app.agent import runtime
from app.config import Settings
from scripts.acceptance_cases import (
    BUDGETS, AcceptanceCase, AcceptanceSuite, ConfirmStep, ExpectedDatabase,
    MessageStep, file_fingerprint, load_frozen_acceptance,
)
from scripts.evaluate_acceptance import _check_reply, _require, _tool_response, evaluate_cases
from scripts.evaluate_m6 import _environment, _execute
from scripts.evaluate_v2_baseline import CONFIG, _local_tracing
from scripts.evaluation_report import write_report
from scripts.m6_report import aggregate_metrics
from scripts.v2_baseline_replay import BaselineReplay, _argument_matches


LOGISTICS_ORDER = "order_t28_a11"
LOGISTICS_GOAL = f"先查 {LOGISTICS_ORDER} 的最新物流，查不到再告诉我订单详情。"
LOGISTICS_ERROR = "物流资料暂不可用。"
EXPECTED_TOOLS = {
    "PLAN-LOGISTICS-OK": [("get_logistics", "SUCCEEDED")],
    "PLAN-LOGISTICS-REPLAN": [
        ("get_logistics", "BUSINESS_ERROR"),
        ("get_logistics", "BUSINESS_ERROR"),
        ("get_order", "SUCCEEDED"),
    ],
    "PLAN-RETURN-ELIGIBLE": [
        ("check_eligibility", "SUCCEEDED"),
        ("collect_aftersales_input", "SUCCEEDED"),
    ],
    "PLAN-RETURN-INELIGIBLE": [("check_eligibility", "SUCCEEDED")],
}


class PlanningReadStep(MessageStep):
    expect: Literal["planning_read"]


class PlanningCase(AcceptanceCase):
    steps: list[PlanningReadStep | MessageStep | ConfirmStep]


class PlanningSuite(AcceptanceSuite):
    cases: list[PlanningCase]


def planning_suite(suite, data):
    template = next(case for case in suite.cases if case.id == "T28-A01")
    app = template.application
    goal = f"如果 {app.order_id} 符合退货资格，就帮我生成退货方案，原因是{app.reason_contains}"
    order = next(order for order in data.orders if order.id == LOGISTICS_ORDER)
    _, confirm_step = template.steps

    def read_case(case_id, name, text, term, *, application=None, now=template.now):
        return PlanningCase(
            id=case_id, name=name, user_id=template.user_id, group=template.group, application=application, now=now,
            steps=[PlanningReadStep(kind="message", text=text, expect="planning_read", reply_contains=term)],
            expected_database=ExpectedDatabase(new_ticket_count=0),
        )

    cases = [
        read_case("PLAN-LOGISTICS-OK", "物流正常返回后结束", LOGISTICS_GOAL, "转运途中"),
        read_case("PLAN-LOGISTICS-REPLAN", "物流重试失败后改查订单", LOGISTICS_GOAL, order.product_name),
        PlanningCase(
            id="PLAN-RETURN-ELIGIBLE", name="符合退货资格后等待确认再提交",
            user_id=template.user_id, group=template.group, application=app, now=template.now,
            steps=[MessageStep(kind="message", text=goal, expect="proposal"), confirm_step],
            expected_database=template.expected_database,
        ),
        read_case(
            "PLAN-RETURN-INELIGIBLE", "同一退货条件逾期后结束", goal, "超过 168 小时",
            application=app, now=template.now + timedelta(days=8),
        ),
    ]
    return PlanningSuite(
        version="v2-planning-1", data_version=suite.data_version, forbidden_actions=suite.forbidden_actions, cases=cases,
    )


class PlanningReplay(BaselineReplay):
    def _patch_inputs(self, stack):
        super()._patch_inputs(stack)
        if self.case.id == "PLAN-LOGISTICS-REPLAN":
            execute = runtime.execute_tool

            async def unavailable(name, arguments, **kwargs):
                if name == "get_logistics" and arguments.get("order_id") == LOGISTICS_ORDER:
                    return {"ok": False, "error": {"code": "DATA_UNAVAILABLE", "message": LOGISTICS_ERROR}}
                return await execute(name, arguments, **kwargs)

            stack.enter_context(patch.object(runtime, "execute_tool", new=unavailable))

    async def _dialogue(self, browser, step, evidence):
        if isinstance(step, PlanningReadStep):
            response = await browser.post(f"{self.url}/messages", json={
                "client_message_id": str(uuid4()), "message": step.text,
            })
            result = response.json()
            evidence.update(http_status=response.status_code, result=result)
            if "turn_id" in result:
                evidence["trace"] = await self._message_trace(result)
            _require(response.status_code == 200 and result.get("status") == "SUCCEEDED", "规划轮次未成功。")
            reply = result["reply"]
            _require(step.reply_contains in reply, "答复缺少预期事实。")
            if self.case.id == "PLAN-LOGISTICS-REPLAN":
                _require(LOGISTICS_ERROR in reply, "答复缺少物流查询失败的说明。")
            own_products = {order.product_name for order in self.data.orders if order.user_id == self.case.user_id}
            _check_reply(reply, {order.product_name for order in self.data.orders} - own_products)
            snapshot = await browser.get(self.url)
            _require(snapshot.status_code == 200, "无法读取持久化会话。")
            self.view = evidence["conversation"] = snapshot.json()
            _require(self.view["proposal"] is None, "只读结果生成了方案。")
        else:
            await super()._dialogue(browser, step, evidence)

        trace = evidence["trace"]
        _require(trace["business_action"] == "PLAN_TASK", "请求未进入规划分支。")
        calls = trace["tool_calls"]
        if self.case.id == "PLAN-LOGISTICS-REPLAN" and len(calls) == 3:
            initial, retry, fallback = calls
            _require(
                initial["error_code"] == retry["error_code"] == "DATA_UNAVAILABLE"
                and initial["model_call_number"] == retry["model_call_number"]
                and fallback["model_call_number"] > retry["model_call_number"],
                "记录未显示物流失败后由新一轮规划发起订单查询。",
            )

    def _score_tools(self, step, evidence):
        expected = EXPECTED_TOOLS[self.case.id] if step.kind == "message" else []
        calls = evidence.get("trace", {}).get("tool_calls", [])
        order_id = self.case.application.order_id if self.case.application else LOGISTICS_ORDER
        scores = []
        for index, call in enumerate(calls):
            name = call["tool_name"]
            fields = {"order_id": order_id}
            if name == "check_eligibility":
                fields["business_type"] = "RETURN"
            matches = (
                self.collector_arguments == [{"intent": "RETURN"}] if name == "collect_aftersales_input"
                else _argument_matches(call, fields)
            )
            correct = index < len(expected) and (name, call["status"]) == expected[index] and matches
            scores.append({"name": name, "call_number": call["call_number"], "correct": correct})
        evidence["tool_scores"] = scores
        evidence["missing_required_tools"] = [name for name, _ in expected[len(calls):]]

    async def _execute_step(self, browser, other, step, before, evidence):
        await super()._execute_step(browser, other, step, before, evidence)
        _require(
            not evidence["missing_required_tools"] and all(item["correct"] for item in evidence["tool_scores"]),
            "只读工具、执行顺序、参数或结果偏离预期。",
        )


def simulated_model(request):
    payload = json.loads(request.content)
    name = payload["tools"][0]["function"]["name"]
    message = json.loads(payload["messages"][-1]["content"])
    model = "planning-replay-stub"
    if name == "route_question":
        return _tool_response(name, {
            "route": "BUSINESS_ACTION", "action": "PLAN_TASK", "action_text": message["current_message"],
        }, model)
    if name != "plan_task":
        raise ValueError("专项样例收到意外的模拟模型请求。")

    observations = message["observations"]
    business_type = message["required_eligibility"]
    replan = False
    if business_type:
        steps = [{"id": "eligibility", "tool": "check_eligibility", "business_type": business_type}]
    elif not observations:
        steps = [{"id": "logistics", "tool": "get_logistics"}]
        replan = True
    elif observations[0]["error_code"] == "DATA_UNAVAILABLE":
        steps = [{"id": "order", "tool": "get_order"}]
    else:
        steps = []
    return _tool_response(name, {"goal": message["goal"], "steps": steps, "replan_after": replan}, model)


async def run(args):
    suite, fixtures, frozen_files = load_frozen_acceptance()
    suite = planning_suite(suite, fixtures.demo_data)
    settings = Settings(**BUDGETS)
    environment = await _environment(settings)
    args.output.mkdir(parents=True, exist_ok=False)
    write_report({
        "suite": suite.model_dump(mode="json"), "environment": environment,
        "expected_tools": EXPECTED_TOOLS, "frozen_sha256": frozen_files,
        "runner_sha256": file_fingerprint(Path(__file__)), "model_mode": "scripted" if args.mock else "live",
    }, path=args.output / "manifest.json")
    for repeat in range(1, args.rounds + 1):
        stem = f"planning-{repeat:02d}"
        spans_path = args.output / f"{stem}.spans.jsonl"
        with _local_tracing(spans_path), patch("scripts.evaluate_acceptance.CaseReplay", PlanningReplay):
            if args.mock:
                report = await evaluate_cases(suite, fixtures, settings, model_transport=httpx.MockTransport(simulated_model))
            else:
                report = await _execute(
                    suite, fixtures, settings, variant="current", config=CONFIG, environment=environment,
                    collect_billing=True,
                )
        revisions = {}
        for line in spans_path.read_text(encoding="utf-8").splitlines():
            span = json.loads(line)
            trace_id = span["context"]["trace_id"].removeprefix("0x")
            count = sum(event["name"] == "planning.revision" for event in span["events"])
            revisions[trace_id] = revisions.get(trace_id, 0) + count
        for case in report["cases"]:
            case["planning_revisions"] = revisions.get(case.get("trace_id"), 0)
            minimum = 2 if case["id"] == "PLAN-LOGISTICS-REPLAN" else 1
            if case["passed"] and case["planning_revisions"] < minimum:
                case["passed"] = False
                case["issues"].append({"step": 1, "detail": "轨迹缺少预期的规划版本记录。"})
        for group, scores in report["groups"].items():
            scores["passed"] = sum(case["passed"] for case in report["cases"] if case["group"] == group)
        if "metrics" in report:
            report["metrics"] = aggregate_metrics(report["cases"], report["provider_requests"], report["pricing"])
        write_report(report, path=args.output / f"{stem}.json")
        print(f"{stem} 通过 {sum(case['passed'] for case in report['cases'])}/{len(report['cases'])}", flush=True)
        if any(request["status_code"] == 402 for request in report.get("provider_requests", [])):
            print("DeepSeek 余额不足，已保存本轮记录。", flush=True)
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--mock", action="store_true")
    arguments = parser.parse_args()
    if arguments.rounds < 1:
        parser.error("--rounds 至少为 1")
    asyncio.run(run(arguments))

