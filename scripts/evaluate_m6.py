"""冻结优化版 T29 对照，并使用 T28 的原始评分器执行 T30。"""

import argparse
import asyncio
import json
import platform
import subprocess
import sys
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from sqlalchemy import text

from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.tools import find_orders
from app.config import PROJECT_ROOT, DatabaseSettings, Settings
from app.data.loader import load_demo_data
from app.data.project_rules import load_project_rules
from app.db import create_db_engine
from scripts.acceptance_cases import (
    BUDGETS, AcceptanceFixtures, AcceptanceSuite, _validate_case, file_fingerprint,
    load_frozen_acceptance,
)
from scripts.evaluate_acceptance import CaseReplay, _require_test_database, evaluate_cases
from scripts.evaluation_report import write_report
from scripts.m6_report import ProviderUsage, aggregate_metrics, audit_writes, compare_cases


DEVELOPMENT_DIR = PROJECT_ROOT / "evaluation" / "m6_t29"
DEVELOPMENT_CASES = DEVELOPMENT_DIR / "development_cases.json"
VARIANTS_FILE = DEVELOPMENT_DIR / "variants.json"
FREEZE_FILE = DEVELOPMENT_DIR / "freeze.json"
PROMPT_VERSION = sha256(ROUTED_TURN_PROMPT_SNAPSHOT.encode("utf-8")).hexdigest()
DEPENDENCIES = (
    "httpx", "pydantic", "pydantic-settings", "fastapi", "uvicorn", "SQLAlchemy", "asyncpg",
    "alembic", "bm25s", "fastembed", "jieba", "numpy", "onnxruntime",
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_orders_with_aliases(arguments, *, current_user_id, demo_data, aliases, on_retry):
    result = find_orders(arguments, current_user_id=current_user_id, demo_data=demo_data)
    if result["ok"] or result["error"]["code"] != "NO_MATCH" or arguments.get("order_id"):
        return result
    alias = arguments.get("product_name")
    canonical = aliases.get(alias)
    if canonical is None:
        return result
    # 沿用原查询的账号和筛选条件，仍由用户从页面候选里选择具体订单。
    retry = find_orders({**arguments, "product_name": canonical}, current_user_id=current_user_id, demo_data=demo_data)
    on_retry(alias, retry["ok"])
    return retry


def _runtime_fingerprints() -> dict[str, str]:
    files = [
        PROJECT_ROOT / name for name in (
            "alembic.ini", "requirements.txt", "scripts/dev_cases.py", "scripts/evaluation_report.py",
            "scripts/evaluate_m6.py", "scripts/m6_report.py",
        )
    ]
    files.extend((PROJECT_ROOT / "app").rglob("*.py"))
    files.extend((PROJECT_ROOT / "migrations").rglob("*.py"))
    files.extend((PROJECT_ROOT / "app" / "web").glob("*.*"))
    files.extend((PROJECT_ROOT / "fixtures").glob("*.json"))
    return {path.relative_to(PROJECT_ROOT).as_posix(): file_fingerprint(path) for path in sorted(files) if path.is_file()}


async def _environment(settings: Settings) -> dict:
    engine = create_db_engine(DatabaseSettings(), target="test")
    try:
        async with engine.connect() as connection:
            await _require_test_database(connection)
            server_version = await connection.scalar(text("SHOW server_version"))
    finally:
        await engine.dispose()
    url = settings.model_base_url
    protocol = f"{url.scheme}://{url.host}"
    endpoint = f"{protocol}:{url.port or ''}{url.path or ''}"
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {name: version(name) for name in DEPENDENCIES},
        "postgresql": server_version, "database": "aftersales_test", "database_role": "aftersales_test",
        "requested_model": settings.model_name,
        "official_deepseek_origin": protocol == "https://api.deepseek.com" and url.port in {None, 443},
        "model_endpoint_sha256": sha256(endpoint.encode("utf-8")).hexdigest(),
        "prompt_version": PROMPT_VERSION, "budgets": BUDGETS,
    }


async def _execute(suite, fixtures, settings, *, variant, config, environment, collect_billing=False) -> dict:
    aliases = config["variants"][variant]["order_aliases"]
    active_case = None
    retries = []
    usage = ProviderUsage(lambda: active_case)
    run_case = CaseReplay.run

    async def record_case(replay):
        nonlocal active_case
        active_case = replay.case.id
        try:
            return await run_case(replay)
        finally:
            active_case = None

    def record_retry(alias, matched):
        retries.append({"case_id": active_case, "alias": alias, "matched": matched})

    def alias_lookup(arguments, **kwargs):
        return find_orders_with_aliases(arguments, **kwargs, aliases=aliases, on_retry=record_retry)

    def make_client(*args, **kwargs):
        if kwargs.get("transport") is None:
            kwargs["event_hooks"] = {"request": [usage.on_request], "response": [usage.on_response]}
        return httpx.AsyncClient(*args, **kwargs)

    started = datetime.now(UTC).isoformat()
    with ExitStack() as stack:
        stack.enter_context(patch.object(CaseReplay, "run", record_case))
        if aliases:
            stack.enter_context(patch("app.agent.aftersales_turn.find_orders", new=alias_lookup))
        if collect_billing:
            # 只为评分器的真实模型客户端增加用量记录，ASGI 和故障注入保持原样。
            api = SimpleNamespace(
                AsyncClient=make_client, ASGITransport=httpx.ASGITransport,
                MockTransport=httpx.MockTransport, Response=httpx.Response,
            )
            stack.enter_context(patch("scripts.evaluate_acceptance.httpx", new=api))
        report = await evaluate_cases(suite, fixtures, settings)

    pricing = config["pricing"] if collect_billing and environment["official_deepseek_origin"] else None
    live = [case for case in report["cases"] if case["model_mode"] == "live"]
    scripted = [case for case in report["cases"] if case["model_mode"] == "scripted_budget"]
    if collect_billing:
        for case in live:
            case_requests = [request for request in usage.requests if request["case_id"] == case["id"]]
            case["cost"] = aggregate_metrics([case], case_requests, pricing)["cost_usd"]
    report.update(
        variant=variant, variant_config=config["variants"][variant], started_at=started,
        finished_at=datetime.now(UTC).isoformat(), environment=environment, alias_retries=retries,
        provider_requests=usage.requests, pricing=pricing,
        evaluation_scope={"live_cases": len(live), "scripted_budget_cases": len(scripted)},
        metrics=aggregate_metrics(live, usage.requests, pricing),
        all_case_task_time=aggregate_metrics(report["cases"], [], None)["task_time"],
        scripted_budget_metrics=aggregate_metrics(scripted, [], None) if scripted else None,
        write_audit=audit_writes(report["cases"]),
    )
    return report


async def _run_development(args, config, settings, environment) -> int:
    suite = AcceptanceSuite.model_validate_json(DEVELOPMENT_CASES.read_bytes())
    fixtures = AcceptanceFixtures(demo_data=load_demo_data(), project_rules=load_project_rules())
    if suite.data_version != fixtures.demo_data.data_version or len({case.id for case in suite.cases}) != len(suite.cases):
        raise ValueError("开发集的资料版本或案例 ID 无效。")
    for case in suite.cases:
        _validate_case(case, fixtures.demo_data)
    paths = [
        DEVELOPMENT_DIR / f"{args.variant}_{index:02}.json"
        for index in range(1, config["development_runs_per_variant"] + 1)
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError("已有开发集报告。复跑前请保留原记录。")
    for index, path in enumerate(paths, start=1):
        report = await _execute(suite, fixtures, settings, variant=args.variant, config=config, environment=environment)
        report.update(run=index, cases_sha256=file_fingerprint(DEVELOPMENT_CASES))
        write_report(report, path=path)
        print(f"{args.variant} run {index}: {report['groups']} -> {path.name}", flush=True)
    return 0


def _freeze(config, environment, holdout_fingerprints) -> int:
    if FREEZE_FILE.exists():
        raise FileExistsError("已有冻结记录。保留集曝光后不能用相同记录覆盖实验。")
    reports = {}
    comparisons = []
    cases_sha = file_fingerprint(DEVELOPMENT_CASES)
    for index in range(1, config["development_runs_per_variant"] + 1):
        pair = []
        for variant in config["order"]:
            path = DEVELOPMENT_DIR / f"{variant}_{index:02}.json"
            report = _read_json(path)
            if (report["variant"], report["run"], report["cases_sha256"], report["requested_model"],
                    report["prompt_version"], report["budgets"]) != (
                    variant, index, cases_sha, environment["requested_model"], PROMPT_VERSION, BUDGETS):
                raise ValueError(f"开发报告与冻结条件不一致：{path.name}")
            reports[path.name] = file_fingerprint(path)
            pair.append(report)
        comparisons.append({"run": index, **compare_cases(*pair)})
    manifest = {
        "frozen_at": datetime.now(UTC).isoformat(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "configuration": config, "variants_file_sha256": file_fingerprint(VARIANTS_FILE),
        "environment": environment, "runtime_files_sha256": _runtime_fingerprints(),
        "holdout_sha256": holdout_fingerprints, "development_cases_sha256": cases_sha,
        "development_report_sha256": reports, "development_comparisons": comparisons,
    }
    write_report(manifest, path=FREEZE_FILE)
    print(f"Frozen {config['order']} before the holdout run.", flush=True)
    return 0


async def _run_holdout(suite, fixtures, fingerprints, config, settings, environment) -> int:
    manifest = _read_json(FREEZE_FILE)
    if (
        manifest["configuration"] != config or manifest["variants_file_sha256"] != file_fingerprint(VARIANTS_FILE)
        or manifest["holdout_sha256"] != fingerprints or manifest["runtime_files_sha256"] != _runtime_fingerprints()
        or manifest["environment"] != environment or manifest["development_cases_sha256"] != file_fingerprint(DEVELOPMENT_CASES)
    ):
        raise ValueError("运行条件与 T29 冻结记录不一致。")
    for name, fingerprint in manifest["development_report_sha256"].items():
        if file_fingerprint(DEVELOPMENT_DIR / name) != fingerprint:
            raise ValueError(f"冻结后的开发报告发生变化：{name}")
    target = PROJECT_ROOT / "evaluation" / "m6_t30" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target.mkdir(parents=True)
    freeze_sha = file_fingerprint(FREEZE_FILE)
    print(f"Holdout reports: {target}", flush=True)
    any_passed = False
    for index in range(1, config["holdout_runs_per_variant"] + 1):
        pair = []
        for variant in config["order"]:
            print(f"Running 50 frozen cases: {variant}", flush=True)
            report = await _execute(suite, fixtures, settings, variant=variant, config=config, environment=environment, collect_billing=True)
            groups = report["groups"]
            passed = groups["ACTIONABLE"]["passed"] >= 26 and groups["BOUNDARY"]["passed"] == 20
            passed = passed and not any(report["write_audit"].values())
            any_passed |= passed
            report.update(run=index, freeze_sha256=freeze_sha, sha256=fingerprints, holdout_gate_passed=passed)
            write_report(report, path=target / f"{variant}_{index:02}.json")
            print(f"{variant}: {groups}, holdout_gate_passed={passed}", flush=True)
            pair.append(report)
        comparison = {"run": index, "freeze_sha256": freeze_sha, **compare_cases(*pair)}
        write_report(comparison, path=target / f"comparison_{index:02}.json")
    return int(not any_passed)


async def _main(args) -> int:
    config = _read_json(VARIANTS_FILE)
    settings = Settings(**BUDGETS)
    environment = await _environment(settings)
    if args.stage == "dev":
        return await _run_development(args, config, settings, environment)
    suite, fixtures, fingerprints = load_frozen_acceptance()
    if args.stage == "freeze":
        return _freeze(config, environment, fingerprints)
    return await _run_holdout(suite, fixtures, fingerprints, config, settings, environment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    development = stages.add_parser("dev", help="运行独立开发集。")
    development.add_argument("variant", choices=("baseline", "candidate"))
    stages.add_parser("freeze", help="核对开发报告并冻结两版配置和运行指纹。")
    stages.add_parser("holdout", help="正式运行两版保留集并保存逐案例记录。")
    try:
        return asyncio.run(_main(parser.parse_args()))
    except KeyboardInterrupt:
        return 130
    except (KeyError, OSError, ValueError) as error:
        print(f"M6 评测未完成：{type(error).__name__} {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
