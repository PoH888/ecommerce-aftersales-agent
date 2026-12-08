"""验证条件退货经过用户确认后写入测试工单。"""

import argparse
import asyncio
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

from app.agent import tracing
from scripts.acceptance_cases import file_fingerprint
from scripts.evaluation_report import write_report
from scripts.v2_baseline_replay import _argument_matches


BASE_RUNNER = Path(__file__).resolve().parent.parent / "20261208-plan-and-execute" / "replay_planning.py"
study = run_path(str(BASE_RUNNER))
ELIGIBLE = "PLAN-RETURN-ELIGIBLE"
INELIGIBLE = "PLAN-RETURN-INELIGIBLE"
OTHER_READS = ("get_order", "get_logistics", "find_existing_ticket")


class ConfirmationReplay(study["PlanningReplay"]):
    def _score_tools(self, step, evidence):
        if step.kind != "message":
            super()._score_tools(step, evidence)
            return

        required = ["check_eligibility"]
        if self.case.id == ELIGIBLE:
            required.append("collect_aftersales_input")
        application = self.case.application
        calls = evidence.get("trace", {}).get("tool_calls", [])
        checked = set()
        scores = []
        for call in calls:
            name = call["tool_name"]
            fields = {"order_id": application.order_id}
            if name in {"check_eligibility", "find_existing_ticket"}:
                fields["business_type"] = application.business_type
            if name == "collect_aftersales_input":
                matches = (
                    "check_eligibility" in checked
                    and self.collector_arguments == [{"intent": application.business_type}]
                )
            else:
                matches = _argument_matches(call, fields)
            correct = (
                name in (*required, *OTHER_READS)
                and name not in checked and call["status"] == "SUCCEEDED" and matches
            )
            if correct:
                checked.add(name)
            scores.append({"name": name, "call_number": call["call_number"], "correct": correct})
        evidence["tool_scores"] = scores
        evidence["missing_required_tools"] = [name for name in required if name not in checked]


def confirmation_suite(suite, data):
    planning = study["planning_suite"](suite, data)
    return planning.model_copy(update={
        "version": "v2-planning-1-confirmation",
        "cases": [case for case in planning.cases if case.id in {ELIGIBLE, INELIGIBLE}],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = study["run"]
    # 给查旧工单补上脱敏参数摘要，评分时才能核对订单和售后类型。
    extra_trace_fields = {"find_existing_ticket": ("order_id", "business_type")}
    with (
        patch.dict(run.__globals__, {"PlanningReplay": ConfirmationReplay, "planning_suite": confirmation_suite}),
        patch.dict(tracing._TOOL_TRACE_FIELDS, extra_trace_fields),
    ):
        asyncio.run(run(argparse.Namespace(output=args.output, rounds=3, mock=False)))
    write_report({
        "runner_sha256": file_fingerprint(Path(__file__)),
        "base_runner_sha256": file_fingerprint(BASE_RUNNER),
        "optional_read_tools": OTHER_READS,
        "extra_trace_fields": extra_trace_fields,
        "purpose": "核对同一订单的只读资格、待确认方案、正式确认和已提交工单",
    }, path=args.output / "confirmation_protocol.json")

