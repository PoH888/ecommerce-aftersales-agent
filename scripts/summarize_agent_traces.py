import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

from app.agent.trace_store import TRACE_DIRECTORY
from app.agent.tracing import ModelCallTrace, TurnTrace


def read_flat_rates(path: Path) -> dict[str, tuple[Decimal, Decimal]]:
    """读取已经核实、按统一输入输出价格收费的模型费率。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("费率表应为以模型名为键的 JSON 对象。")

    prices = {}
    for model, entry in raw.items():
        input_rate = Decimal(str(entry["input_usd_per_million"]))
        output_rate = Decimal(str(entry["output_usd_per_million"]))
        if not all(rate.is_finite() and rate >= 0 for rate in (input_rate, output_rate)):
            raise ValueError("模型费率必须是有限非负数。")
        prices[model] = (input_rate, output_rate)
    return prices


def call_cost(
    call: ModelCallTrace,
    rates: dict[str, tuple[Decimal, Decimal]],
) -> Decimal | None:
    usage = call.usage
    price = rates.get(call.model) if call.model is not None else None
    if (
        price is None
        or usage is None
        or usage.input_tokens is None
        or usage.output_tokens is None
    ):
        return None
    input_rate, output_rate = price
    return (usage.input_tokens * input_rate + usage.output_tokens * output_rate) / 1_000_000


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总本地已追踪的 Agent 轮次。")
    parser.add_argument("--directory", type=Path, default=TRACE_DIRECTORY)
    parser.add_argument("--pricing", type=Path, help="可选的统一费率 JSON 文件")
    args = parser.parse_args()
    try:
        rates = read_flat_rates(args.pricing) if args.pricing is not None else {}
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation):
        parser.error("读取费率失败，请检查文件和费率字段。")

    traces = []
    skipped_files = 0
    for path in args.directory.glob("*.json"):
        try:
            trace = TurnTrace.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped_files += 1
            continue
        if trace.trace_id is not None and trace.finished_at is not None:
            traces.append(trace)

    durations = [trace.duration_ms for trace in traces if trace.duration_ms is not None]
    calls = [call for trace in traces for call in trace.model_calls]
    costs = [call_cost(call, rates) for call in calls]
    known_costs = [cost for cost in costs if cost is not None]
    total_cost = None
    if traces and len(known_costs) == len(calls):
        total_cost = str(sum(known_costs, Decimal(0)))
    report = {
        "finished_turns": len(traces),
        "execution_success_rate": (
            sum(trace.status == "SUCCEEDED" for trace in traces) / len(traces)
            if traces else None
        ),
        "mean_turn_ms": round(mean(durations), 3) if durations else None,
        "model_attempts": len(calls),
        "known_usage_attempts": sum(
            call.usage is not None and (
                call.usage.input_tokens is not None or call.usage.output_tokens is not None
                or call.usage.total_tokens is not None
            ) for call in calls
        ),
        "unpriced_attempts": len(calls) - len(known_costs),
        "cost_usd": total_cost,
        "skipped_files": skipped_files,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
