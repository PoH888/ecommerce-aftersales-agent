"""冻结并复跑 Agent 2.0 改造前的端到端基线。"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from opentelemetry.sdk.trace.export import ConsoleSpanExporter

from app.agent import telemetry
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.tools import execute_tool
from app.config import PROJECT_ROOT, Settings
from app.services.hybrid_search import EMBEDDING_MODEL, EMBEDDING_REVISION, _get_document_vectors, _get_embedding_model
from app.services.policy_search import _get_bm25_index
from scripts.acceptance_cases import BUDGETS, file_fingerprint, load_frozen_acceptance
from scripts.dev_cases import DEV_CASES_FILE
from scripts.evaluate_m6 import _environment, _execute, _runtime_fingerprints
from scripts.evaluation_report import write_report
from scripts.m6_report import _priced_amount, _timings
from scripts.v2_baseline_replay import BaselineReplay, select_cases


PROTOCOL_FILE = PROJECT_ROOT / "evaluation/baselines/v2_0/suite.json"
CONFIG = {"variants": {"current": {"order_aliases": {}}}, "pricing": None}


class BaselineError(ValueError):
    """评测输入或输出与冻结条件不符。"""


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source_fingerprints(frozen_files):
    files = _runtime_fingerprints() | frozen_files
    extra_files = [
        PROTOCOL_FILE, Path(__file__), Path(__file__).with_name("v2_baseline_replay.py"),
        PROJECT_ROOT / "evaluation/holdout/m6_t28/manifest.json",
        DEV_CASES_FILE,
        *(PROJECT_ROOT / "app/web/assets").glob("*.*"),
    ]
    return files | {path.relative_to(PROJECT_ROOT).as_posix(): file_fingerprint(path) for path in extra_files}


def _freeze(output, conditions):
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source.zip"
    with ZipFile(snapshot, "x", compression=ZIP_DEFLATED) as archive:
        for name in sorted(conditions["source_sha256"]):
            archive.write(PROJECT_ROOT / name, name)
        archive.writestr("prompt_snapshot.txt", ROUTED_TURN_PROMPT_SNAPSHOT)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    write_report({
        **conditions, "git_head": head, "frozen_at": datetime.now(UTC).isoformat(),
        "source_archive_sha256": sha256(snapshot.read_bytes()).hexdigest(),
    }, path=output / "manifest.json")
    print(f"已冻结工作区源码、配置和评测集 {output}", flush=True)


def _cache_sizes():
    return {
        "bm25": _get_bm25_index.cache_info().currsize,
        "embedding_model": _get_embedding_model.cache_info().currsize,
        "document_vectors": _get_document_vectors.cache_info().currsize,
    }


async def _preheat(fixtures, question):
    with patch("app.agent.tools.load_project_rules", return_value=fixtures.project_rules):
        for scope in ("RETURN", "LOGISTICS_EXCEPTION"):
            result = await execute_tool(
                "search_policy", {"query": question, "business_type": scope},
                current_user_id=fixtures.demo_data.users[0].id, demo_data=fixtures.demo_data,
            )
            if not result["ok"]:
                raise BaselineError(f"预热 {scope} 检索失败（{result['error']['code']}）。")
    if not all(_cache_sizes().values()):
        raise BaselineError("检索缓存尚未预热。")


@contextmanager
def _local_tracing(path):
    with path.open("x", encoding="utf-8") as file, patch.dict(os.environ, {"AGENT_TRACING": "console"}), patch.object(
        telemetry, "ConsoleSpanExporter",
        return_value=ConsoleSpanExporter(out=file, formatter=lambda span: span.to_json(indent=None) + "\n"),
    ):
        telemetry.setup_tracing()
        try:
            yield
        finally:
            telemetry.shutdown_tracing()


def _model_cost(case, requests, official, pricing):
    if case["model_mode"] != "live":
        return {"estimated_usd": "0", "priced_requests": 0}
    prices = []
    if official:
        for request in requests:
            hour = datetime.fromisoformat(request["sent_at"]).hour
            peak = any(start <= hour < end for start, end in pricing["peak_hours_utc"])
            price = _priced_amount(request, {
                "model": pricing["model"], "utc_date": pricing["utc_date"],
                "usd_per_million": pricing["peak" if peak else "off_peak"],
            })
            if price is not None:
                prices.append(price)
    complete = len(prices) == len(requests) == case.get("model_call_count")
    return {"estimated_usd": str(sum(prices, Decimal(0))) if complete else None, "priced_requests": len(prices)}


def _prepare_record(case, spec, planned_turns, requests, environment, protocol):
    fault = spec.get("fault")
    steps = case.get("steps", ())
    fault_reached = {
        "lost_response": any(step.get("confirmation_response") == "DISCARDED" for step in steps),
        "restart": any(step["action"]["kind"] == "restart" for step in steps),
        "budget": any(step.get("trace", {}).get("model_calls") for step in steps),
    }.get(fault)
    case.update(
        scenario=spec["scenario"], complexity=spec["complexity"], planned_turns=planned_turns,
        fault=fault, fault_reached=fault_reached, provider_requests=requests,
        cost=_model_cost(case, requests, environment["official_deepseek_origin"], protocol["pricing"]),
    )


async def _run(output, suite, fixtures, settings, environment, protocol, case_id):
    mode = "cold" if case_id else "warm"
    repeats = 1 if case_id else protocol["warm_repetitions"]
    if case_id:
        if case_id not in protocol["cold_cases"]:
            raise BaselineError("冷启动案例需要来自冻结清单。")
        suite = suite.model_copy(update={"cases": [case for case in suite.cases if case.id == case_id]})
        if any(_cache_sizes().values()):
            raise BaselineError("冷启动需要在新 Python 进程运行。")
    else:
        await _preheat(fixtures, protocol["added"]["V2-POLICY"]["text"])
    specs = {spec["id"]: spec for spec in protocol["cases"]}
    planned_turns = {
        case.id: sum(step.kind in {"message", "select"} for step in case.steps) for case in suite.cases
    }

    for repeat in range(1, repeats + 1):
        stem = f"cold-{case_id}" if case_id else f"warm-{repeat:02d}"
        path = output / f"{stem}.json"
        if path.exists():
            raise BaselineError(f"已存在 {path.name}，请保留本次结果并使用新的输出目录。")
        spans = output / f"{stem}.spans.jsonl"
        caches_before = _cache_sizes()
        print(f"{stem} 开始评测 {len(suite.cases)} 个场景。", flush=True)
        with _local_tracing(spans), patch.object(BaselineReplay, "protocol", protocol, create=True), patch(
            "scripts.evaluate_acceptance.CaseReplay", BaselineReplay,
        ):
            report = await _execute(
                suite, fixtures, settings, variant="current", config=CONFIG, environment=environment, collect_billing=True,
            )
        for case in report["cases"]:
            requests = [request for request in report["provider_requests"] if request["case_id"] == case["id"]]
            _prepare_record(case, specs[case["id"]], planned_turns[case["id"]], requests, environment, protocol)
        write_report({
            "cache": mode, "repeat": repeat, "spans": spans.name,
            "caches_before": caches_before, "caches_after": _cache_sizes(),
            "started_at": report["started_at"], "finished_at": report["finished_at"],
            "manifest_sha256": file_fingerprint(output / "manifest.json"),
            "cases": report["cases"],
        }, path=path)
        print(f"{stem} 完成 {sum(case['passed'] for case in report['cases'])}/{len(report['cases'])} 通过", flush=True)


def _average(values):
    known = [value for value in values if value is not None]
    return {"mean": round(mean(known), 6) if known else None, "known": len(known), "total": len(values)}


def _metrics(cases):
    steps = [step for case in cases for step in case.get("steps", ())]
    scores = [score for step in steps for score in step.get("tool_scores", ())]
    elapsed = [case.get("duration_ms") for case in cases]
    planned_faults = [case for case in cases if case["fault"]]
    reached_faults = [case for case in planned_faults if case["fault_reached"]]
    return {
        "tasks": {"passed": sum(case["passed"] for case in cases), "total": len(cases)},
        "tools": {
            "correct": sum(score["correct"] for score in scores), "observed": len(scores),
            "missing_required": sum(len(step.get("missing_required_tools", ())) for step in steps),
        },
        "task_ms": {**_timings([value for value in elapsed if value is not None]), "mean_ms": _average(elapsed)["mean"]},
        "model_calls": _average([case.get("model_call_count") for case in cases]),
        "tokens": {
            field: _average([case.get("usage", {}).get(field) for case in cases])
            for field in ("input_tokens", "output_tokens", "total_tokens")
        },
        "cost_usd": _average([
            float(amount) if (amount := case["cost"]["estimated_usd"]) is not None else None for case in cases
        ]),
        "illegal_writes": sum(len(step.get("write_violations", ())) for step in steps),
        "database_steps_checked": sum("write_violations" in step for step in steps),
        "database_steps_observed": len(steps),
        "recovery": {
            "passed": sum(case["passed"] for case in reached_faults),
            "reached": len(reached_faults), "planned": len(planned_faults),
        },
    }


def _summarize(output):
    manifest = _read_json(output / "manifest.json")
    protocol = manifest["protocol"]
    filenames = [f"cold-{case_id}" for case_id in protocol["cold_cases"]]
    filenames.extend(f"warm-{repeat:02d}" for repeat in range(1, protocol["warm_repetitions"] + 1))
    groups = {"live_cold": [], "live_warm": [], "scripted_budget_warm": []}
    manifest_sha = file_fingerprint(output / "manifest.json")
    seen_traces = set()
    for stem in filenames:
        run = _read_json(output / f"{stem}.json")
        if run["manifest_sha256"] != manifest_sha:
            raise BaselineError(f"{stem} 不是本次冻结的运行记录。")
        cache, _, run_id = stem.partition("-")
        expected_cases = [run_id] if cache == "cold" else [case["id"] for case in protocol["cases"]]
        if run["cache"] != cache or [case["id"] for case in run["cases"]] != expected_cases:
            raise BaselineError(f"{stem} 的运行条件或场景顺序与计划不一致。")
        with (output / run["spans"]).open(encoding="utf-8") as file:
            spans = [json.loads(line) for line in file]
        case_spans = {
            span["context"]["trace_id"].removeprefix("0x"): span["attributes"]["baseline.case_id"]
            for span in spans if span["name"] == "baseline.case"
        }
        turn_spans = {
            (
                span["context"]["trace_id"].removeprefix("0x"), span["attributes"]["agent.run_id"],
            )
            for span in spans if span["name"] == "agent.turn"
        }
        for case in run["cases"]:
            trace_id = case.get("trace_id")
            if case_spans.get(trace_id) != case["id"] or trace_id in seen_traces:
                raise BaselineError(f"{stem} {case['id']} 缺少可回查的任务 Trace。")
            seen_traces.add(trace_id)
            for step in case.get("steps", ()):
                if "trace" in step:
                    trace = step["trace"]
                    if trace["trace_id"] != trace_id or (trace_id, trace["turn_id"]) not in turn_spans:
                        raise BaselineError(f"{stem} {case['id']} 轮次 Trace 与 Span 不一致。")
            groups[f"{case['model_mode']}_{run['cache']}"].append(case)

    summary = {}
    for label, cases in groups.items():
        summary[label] = {"overall": _metrics(cases)}
        for field in ("complexity", "planned_turns", "scenario"):
            summary[label][field] = {
                value: _metrics([case for case in cases if case[field] == value])
                for value in sorted({case[field] for case in cases})
            }
    write_report({"manifest_sha256": manifest_sha, "runs": filenames, "conditions": summary}, path=output / "summary.json")
    print(f"汇总已保存 {output / 'summary.json'}", flush=True)


async def _main(args):
    output = args.output.resolve()
    if args.stage == "summarize":
        _summarize(output)
        return
    protocol = _read_json(PROTOCOL_FILE)
    suite, fixtures, frozen_files = load_frozen_acceptance()
    suite = select_cases(suite, protocol)
    settings = Settings(**BUDGETS)
    environment = await _environment(settings)
    environment["dependencies"].update({name: version(name) for name in ("opentelemetry-sdk", "opentelemetry-api")})
    conditions = {
        "protocol": protocol, "environment": environment, "source_sha256": _source_fingerprints(frozen_files),
        "data_version": suite.data_version, "policy_version": fixtures.demo_data.policies.policy_version,
        "workflow_corpus_version": fixtures.project_rules.corpus_version,
        "embedding": {"model": EMBEDDING_MODEL, "revision": EMBEDDING_REVISION},
    }
    if args.stage == "freeze":
        _freeze(output, conditions)
        return
    manifest = _read_json(output / "manifest.json")
    if any(manifest.get(key) != value for key, value in conditions.items()):
        raise BaselineError("当前源码、模型环境或评测集与冻结清单不一致，请保留旧记录并重新冻结。")
    await _run(output, suite, fixtures, settings, environment, protocol, case_id=getattr(args, "case_id", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="本次实验的输出目录。")
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    stages.add_parser("cold").add_argument("case_id")
    stages.add_parser("warm")
    stages.add_parser("summarize")
    try:
        asyncio.run(_main(parser.parse_args()))
    except BaselineError as error:
        print(f"基线评测失败。{error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        print(f"基线评测失败（{type(error).__name__}）。", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
