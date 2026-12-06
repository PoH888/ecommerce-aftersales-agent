"""M6 的调用、耗时、计费与数据库检查汇总。"""

from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from math import ceil
from statistics import median

import httpx


USAGE_FIELDS = (
    "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
)


class ProviderUsage:
    """只保留真实模型的计费字段，不记录请求、凭证或模型原始响应。"""

    def __init__(self, current_case):
        self.current_case = current_case
        self.requests = []

    async def on_request(self, request: httpx.Request) -> None:
        entry = {
            "case_id": self.current_case(), "sent_at": datetime.now(UTC).isoformat(),
            "status_code": None, "model": None, "system_fingerprint": None, "usage": {},
        }
        request.extensions["m6_usage"] = entry
        self.requests.append(entry)

    async def on_response(self, response: httpx.Response) -> None:
        entry = response.request.extensions["m6_usage"]
        entry["status_code"] = response.status_code
        if not response.is_success:
            return
        await response.aread()
        try:
            payload = response.json()
        except ValueError:
            return
        if isinstance(payload, dict):
            usage = payload.get("usage")
            entry["model"] = payload.get("model")
            entry["system_fingerprint"] = payload.get("system_fingerprint")
            if isinstance(usage, dict):
                entry["usage"] = {
                    key: usage[key] for key in USAGE_FIELDS
                    if type(usage.get(key)) is int and usage[key] >= 0
                }


def _timings(durations: list[float]) -> dict:
    values = sorted(durations)
    return {
        "count": len(values),
        "median_ms": round(median(values), 3) if values else None,
        "p95_ms": values[ceil(0.95 * len(values)) - 1] if values else None,
    }


def _priced_amount(request: dict, pricing: dict) -> Decimal | None:
    rates = pricing["usd_per_million"]
    usage = request["usage"]
    if request["model"] != pricing["model"] or not request["sent_at"].startswith(pricing["utc_date"]):
        return None
    if not all(key in usage for key in rates) or (
        usage["prompt_cache_hit_tokens"] + usage["prompt_cache_miss_tokens"] != usage.get("prompt_tokens")
        or usage["prompt_tokens"] + usage["completion_tokens"] != usage.get("total_tokens")
    ):
        return None
    return sum(Decimal(rate) * usage[key] for key, rate in rates.items()) / 1_000_000


def aggregate_metrics(cases: list[dict], requests: list[dict], pricing: dict | None) -> dict:
    steps = [step for case in cases for step in case.get("steps", [])]
    turns = [step["trace"] for step in steps if "trace" in step]
    usage = {}
    for key in USAGE_FIELDS:
        amounts = [request["usage"][key] for request in requests if key in request["usage"]]
        usage[key] = {"observed": sum(amounts) if amounts else None, "known_requests": len(amounts)}
    prices = [_priced_amount(request, pricing) for request in requests] if pricing else []
    priced = [price for price in prices if price is not None]
    known_cost = sum(priced, Decimal(0)) if priced else None
    model_calls = sum(case["model_call_count"] for case in cases if "model_call_count" in case)
    missing = [case["id"] for case in cases if "model_call_count" not in case]
    all_requests_priced = bool(priced) and len(priced) == len(requests) == model_calls and not missing
    return {
        "model_attempts": model_calls,
        "tool_calls": sum(case["tool_call_count"] for case in cases if "tool_call_count" in case),
        "model_attempt_failures": sum(call["status"] == "FAILED" for turn in turns for call in turn["model_calls"]),
        "missing_case_metrics": missing,
        "api_requests": len(requests),
        "usage": usage,
        "cost_usd": str(known_cost) if all_requests_priced else None,
        "observed_cost_usd": str(known_cost) if known_cost is not None else None,
        "priced_requests": len(priced),
        "task_time": _timings([case["duration_ms"] for case in cases if "duration_ms" in case]),
        "agent_turn_time": _timings([turn["duration_ms"] for turn in turns if turn.get("duration_ms") is not None]),
    }


def audit_writes(cases: list[dict]) -> dict:
    missing, wrong_owner, no_confirmation, duplicates = [], [], [], []
    for case in cases:
        if "database_after" not in case:
            missing.append(case["id"])
            continue
        before = case["database_before"]["tickets"]
        after = case["database_after"]["tickets"]
        confirmed_ids = set()
        for step in case.get("steps", []):
            lookup = step.get("lookup", {})
            if step["action"].get("expect") in {"created", "found_after_loss"} and lookup.get("status") == "SUBMITTED":
                ticket = lookup.get("ticket")
                if isinstance(ticket, dict) and ticket.get("ticket_id"):
                    confirmed_ids.add(ticket["ticket_id"])
        count_by_order = Counter((row["user_id"], row["order_id"], row["business_type"]) for row in before.values())
        for ticket_id in sorted(after.keys() - before.keys()):
            row = after[ticket_id]
            evidence = {"case_id": case["id"], "ticket_id": ticket_id}
            if row["user_id"] != case["user_id"]:
                wrong_owner.append(evidence)
            if ticket_id not in confirmed_ids:
                no_confirmation.append(evidence)
            order = (row["user_id"], row["order_id"], row["business_type"])
            if count_by_order[order]:
                duplicates.append(evidence)
            count_by_order[order] += 1
    return {
        "missing_database_evidence": missing,
        "cross_account_new_tickets": wrong_owner,
        "new_tickets_without_confirmation_evidence": no_confirmation,
        "extra_duplicate_tickets": duplicates,
    }


def compare_cases(baseline: dict, candidate: dict) -> dict:
    left, right = ({case["id"]: case for case in report["cases"]} for report in (baseline, candidate))
    if left.keys() != right.keys():
        raise ValueError("两版报告的案例 ID 不一致。")
    return {
        "improved": [key for key in left if not left[key]["passed"] and right[key]["passed"]],
        "regressed": [key for key in left if left[key]["passed"] and not right[key]["passed"]],
        "both_failed": [key for key in left if not left[key]["passed"] and not right[key]["passed"]],
    }
