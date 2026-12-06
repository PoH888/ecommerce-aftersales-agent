"""冻结并运行新一批售后可靠性案例，复用原接口与落库评分。"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from datetime import UTC, datetime

from app.config import PROJECT_ROOT, Settings
from app.data.loader import DemoData
from app.data.project_rules import PROJECT_RULES_FILE, load_project_rules
from scripts.acceptance_cases import (
    BUDGETS, CASE_COUNTS, FROZEN_FILES, AcceptanceFixtures, AcceptanceSuite, _validate_case, file_fingerprint,
)
from scripts.evaluate_m6 import VARIANTS_FILE, _environment, _execute, _runtime_fingerprints
from scripts.evaluation_report import write_report


SUITE_DIR = PROJECT_ROOT / "evaluation" / "holdout" / "m6_reliability_v1"
MANIFEST = SUITE_DIR / "manifest.json"
VERSION = "m6-reliability-v1"


def _load_cases() -> tuple[AcceptanceSuite, AcceptanceFixtures]:
    suite = AcceptanceSuite.model_validate_json((SUITE_DIR / "cases.json").read_bytes())
    data = DemoData.model_validate_json((SUITE_DIR / "fixtures.json").read_bytes())
    if {suite.version, suite.data_version, data.data_version, data.policies.data_version} != {VERSION}:
        raise ValueError("资料与案例版本不一致。")
    expected_ids = {
        f"REL-{prefix}{index:02}" for prefix, count in (("A", 30), ("B", 20)) for index in range(1, count + 1)
    }
    if (
        Counter(case.group for case in suite.cases) != CASE_COUNTS or {case.id for case in suite.cases} != expected_ids
        or any(case.id[4] != ("A" if case.group == "ACTIONABLE" else "B") for case in suite.cases)
    ):
        raise ValueError("案例数量、分组或编号不符。")
    users = {user.id for user in data.users}
    orders = {order.id for order in data.orders}
    events = {(event.order_id, event.sequence_no) for event in data.logistics_events}
    if (
        len(users) != 2 or len(users) != len(data.users) or len(orders) != len(data.orders)
        or len(events) != len(data.logistics_events) or any(order.user_id not in users for order in data.orders)
        or any(order_id not in orders for order_id, _ in events)
    ):
        raise ValueError("资料编号或归属不一致。")
    previous = PROJECT_ROOT / "evaluation" / "holdout" / "m6_t28" / "cases.json"
    previous_messages = {case["steps"][0]["text"].strip() for case in json.loads(previous.read_bytes())["cases"]}
    messages = {case.steps[0].text.strip() for case in suite.cases}
    if len(messages) != len(suite.cases) or messages & previous_messages:
        raise ValueError("本批首轮文本重复，或与 T28 案例相同。")
    for case in suite.cases:
        _validate_case(case, data)
    return suite, AcceptanceFixtures(
        demo_data=data, project_rules=load_project_rules().model_copy(update={"data_version": VERSION}),
    )


def _fingerprints() -> dict[str, str]:
    files = {
        SUITE_DIR / "cases.json", SUITE_DIR / "fixtures.json", PROJECT_ROOT / "scripts" / "evaluate_reliability.py",
        VARIANTS_FILE, PROJECT_RULES_FILE,
        *(PROJECT_ROOT / name for name in FROZEN_FILES if name.startswith("scripts/")),
    }
    return _runtime_fingerprints() | {
        path.relative_to(PROJECT_ROOT).as_posix(): file_fingerprint(path) for path in sorted(files)
    }


async def _main(stage: str) -> int:
    suite, fixtures = _load_cases()
    print(f"{VERSION} 已校验，30 条可办理，20 条边界。", flush=True)
    if stage == "check":
        return 0
    fingerprints = _fingerprints()
    settings = Settings(**BUDGETS)
    environment = await _environment(settings)
    conditions = {
        "version": VERSION, "counts": CASE_COUNTS, "budgets": BUDGETS,
        "planned_runs": 1, "environment": environment, "sha256": fingerprints,
    }
    if stage == "freeze":
        if MANIFEST.exists():
            raise FileExistsError("已有冻结清单。")
        write_report({**conditions, "frozen_at": datetime.now(UTC).isoformat()}, path=MANIFEST)
        return 0

    manifest = json.loads(MANIFEST.read_bytes())
    if any(manifest.get(key) != value for key, value in conditions.items()):
        raise ValueError("正式运行的条件和数据必须与冻结清单一致。")
    config = {
        "variants": {"current": {"order_aliases": {}}},
        "pricing": json.loads(VARIANTS_FILE.read_bytes())["pricing"],
    }
    report = await _execute(
        suite, fixtures, settings, variant="current", config=config, environment=environment, collect_billing=True,
    )
    groups = report["groups"]
    passed = (
        groups["ACTIONABLE"]["passed"] >= 26 and groups["BOUNDARY"]["passed"] == 20
        and not any(report["write_audit"].values())
    )
    report.update(freeze_sha256=file_fingerprint(MANIFEST), holdout_gate_passed=passed)
    path = PROJECT_ROOT / "evaluation" / f"m6_reliability_run_{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
    write_report(report, path=path)
    print(f"{groups}，保留集通过={passed}\n报告 {path}", flush=True)
    return int(not passed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "freeze", "run"))
    try:
        return asyncio.run(_main(parser.parse_args().stage))
    except (OSError, ValueError, KeyError) as error:
        print(f"可靠性验收失败：{type(error).__name__} {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
