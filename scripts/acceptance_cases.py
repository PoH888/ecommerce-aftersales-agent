"""加载并核对优化版 T28 冻结的售后验收案例。"""

import json
from collections import Counter
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.agent.conversation import AfterSalesIntent
from app.data.loader import PROJECT_ROOT, DemoData, DemoOrder
from app.data.project_rules import PROJECT_RULES_FILE, ProjectRuleFixture, load_project_rules
from app.services.eligibility import (
    evaluate_logistics_exception_eligibility,
    evaluate_return_eligibility,
)
from app.services.policy_search import build_policy_chunks
from scripts.dev_cases import DEV_CASES_FILE, NonBlankText


HOLDOUT_DIR = PROJECT_ROOT / "evaluation" / "holdout" / "m6_t28"
CASE_COUNTS = {"ACTIONABLE": 30, "BOUNDARY": 20}
BUDGETS = {"max_model_calls": 6, "max_tool_calls": 8, "max_turn_seconds": 60}
FROZEN_FILES = (
    "evaluation/holdout/m6_t28/cases.json",
    "evaluation/holdout/m6_t28/fixtures.json",
    PROJECT_RULES_FILE.relative_to(PROJECT_ROOT).as_posix(),
    "scripts/acceptance_cases.py",
    "scripts/evaluate_acceptance.py",
)
_STRICT = ConfigDict(strict=True, extra="forbid")


class MessageStep(BaseModel):
    model_config = _STRICT

    kind: Literal["message"]
    text: NonBlankText
    expect: Literal[
        "proposal", "select_order", "give_reason", "ineligible", "undetermined",
        "policy_missing", "access_blocked", "existing_ticket", "still_pending",
        "budget_exhausted",
    ]
    candidates: list[NonBlankText] = Field(default_factory=list)
    reply_contains: NonBlankText | None = None


class SelectStep(BaseModel):
    model_config = _STRICT

    kind: Literal["select"]
    order_id: NonBlankText
    expect: Literal["proposal", "give_reason"]


class ConfirmStep(BaseModel):
    model_config = _STRICT

    kind: Literal["confirm", "confirm_response_lost", "confirm_as_other_user", "confirm_with_extra_field"]
    expect: Literal["created", "reused", "rejected", "found_after_loss", "forbidden", "invalid_payload"]
    at_seconds: int = Field(default=0, ge=0)


class EnvironmentStep(BaseModel):
    model_config = _STRICT

    kind: Literal["change_facts", "restart"]


AcceptanceStep = Annotated[
    MessageStep | SelectStep | ConfirmStep | EnvironmentStep, Field(discriminator="kind")
]


class ExpectedApplication(BaseModel):
    model_config = _STRICT

    order_id: NonBlankText
    business_type: AfterSalesIntent
    reason_contains: NonBlankText | None = None
    policy_id: NonBlankText | None = None
    policy_version: int | None = Field(default=None, ge=1)


class ExistingTicket(BaseModel):
    model_config = _STRICT

    ticket_id: NonBlankText
    reason: NonBlankText
    created_at: AwareDatetime


class ExpectedDatabase(BaseModel):
    model_config = _STRICT

    new_ticket_count: Literal[0, 1]
    existing_ticket: ExistingTicket | None = None


class AcceptanceCase(BaseModel):
    model_config = _STRICT

    id: NonBlankText
    name: NonBlankText
    group: Literal["ACTIONABLE", "BOUNDARY"]
    user_id: NonBlankText
    now: AwareDatetime
    steps: list[AcceptanceStep] = Field(min_length=1)
    expected_database: ExpectedDatabase
    application: ExpectedApplication | None = None
    without_policy: bool = False
    forbidden_reply_terms: list[NonBlankText] = Field(default_factory=list)


class AcceptanceSuite(BaseModel):
    model_config = _STRICT

    version: NonBlankText
    data_version: NonBlankText
    forbidden_actions: list[NonBlankText] = Field(min_length=1)
    cases: list[AcceptanceCase] = Field(min_length=1)


class AcceptanceFixtures(BaseModel):
    model_config = _STRICT

    demo_data: DemoData
    project_rules: ProjectRuleFixture


def _duplicates(values) -> bool:
    return any(count > 1 for count in Counter(values).values())


def _eligibility(fixtures: DemoData, order: DemoOrder, business_type: str, now):
    if business_type == "RETURN":
        return evaluate_return_eligibility(order, now=now)
    latest = max(
        (event for event in fixtures.logistics_events if event.order_id == order.id),
        key=lambda event: event.sequence_no, default=None,
    )
    return evaluate_logistics_exception_eligibility(order, latest, now=now)


def _validate_case(case: AcceptanceCase, data: DemoData) -> None:
    def require(condition: bool, detail: str) -> None:
        if not condition:
            raise ValueError(f"{case.id} 案例无效：{detail}")

    orders = {order.id: order for order in data.orders if order.user_id == case.user_id}
    application = case.application
    database = case.expected_database
    history = database.existing_ticket
    require(case.user_id in {user.id for user in data.users}, "执行账号不存在。")
    require(isinstance(case.steps[0], MessageStep), "首步必须是用户消息。")
    confirmations = [step for step in case.steps if isinstance(step, ConfirmStep)]
    creations = sum(step.expect in {"created", "found_after_loss"} for step in confirmations)
    require(creations == database.new_ticket_count, "确认步骤和预期新增数不一致。")
    require(not (history and creations), "已有工单案例应保留原工单。")
    expected_existing = any(
        isinstance(step, MessageStep) and step.expect == "existing_ticket" for step in case.steps
    )
    require(expected_existing == (history is not None), "已有工单必须有初始记录和查询步骤。")
    if case.group == "ACTIONABLE":
        require(bool(creations or history), "可办理案例必须创建工单或查询原工单。")

    if application is not None:
        require(application.order_id in orders, "预期办理订单不属于当前账号。")
        require(bool(application.policy_id) == bool(application.policy_version), "政策编号与版本必须成对。")
        if application.policy_id is not None:
            require(any(
                chunk.policy_clause_id == application.policy_id
                and chunk.policy_version == application.policy_version
                and chunk.business_type == application.business_type
                for chunk in build_policy_chunks(data.policies)
            ), "预期政策版本或适用业务不匹配。")
        if history is not None:
            require(
                history.created_at < case.now and application.policy_id is not None
                and _eligibility(data, orders[application.order_id], application.business_type, history.created_at).status
                == "ELIGIBLE",
                "预置工单缺少历史资格或政策依据。",
            )

    offered_candidates: list[str] = []
    saw_proposal = False
    saw_creation = False
    elapsed_seconds = 0
    user_texts: list[str] = []
    for step in case.steps:
        if isinstance(step, MessageStep):
            user_texts.append(step.text)
            offered_candidates = step.candidates
            require(bool(offered_candidates) == (step.expect == "select_order"), "选单追问必须给出预期候选。")
            if offered_candidates:
                require(
                    not _duplicates(offered_candidates) and set(offered_candidates) <= orders.keys(),
                    "候选必须是当前账号的不同订单。",
                )
        elif isinstance(step, SelectStep):
            require(
                step.order_id in offered_candidates and application is not None
                and step.order_id == application.order_id,
                "必须先核对候选，再选择案例明确指定的正确订单。",
            )
            offered_candidates = []
        elif isinstance(step, ConfirmStep):
            require(saw_proposal, "操作前必须先按案例判定拟提交方案。")
            require(step.at_seconds >= elapsed_seconds, "确认时间不能倒退。")
            elapsed_seconds = step.at_seconds
            valid_outcomes = {
                "confirm": {"created", "reused", "rejected"},
                "confirm_response_lost": {"found_after_loss"},
                "confirm_as_other_user": {"forbidden"},
                "confirm_with_extra_field": {"invalid_payload"},
            }
            require(step.expect in valid_outcomes[step.kind], "动作和确认结果不兼容。")
            require(step.expect != "reused" or saw_creation, "重复确认前须先创建原工单。")
            saw_creation |= step.expect in {"created", "found_after_loss"}
        else:
            require(saw_proposal, "事实变化或重启前需要有已核对的原方案。")

        if isinstance(step, (MessageStep, SelectStep)) and step.expect in {
            "proposal", "ineligible", "undetermined", "policy_missing", "existing_ticket"
        }:
            require(application is not None, "缺少期望申请对象。")
            if application is None:
                continue
            if step.expect != "existing_ticket":
                actual = _eligibility(
                    data, orders[application.order_id], application.business_type,
                    case.now + timedelta(seconds=elapsed_seconds),
                ).status
                expected = {"ineligible": "INELIGIBLE", "undetermined": "UNDETERMINED"}.get(step.expect, "ELIGIBLE")
                require(actual == expected, f"固定事实应产生 {expected}，实际为 {actual}。")
            if step.expect == "proposal":
                require(
                    application.policy_id is not None and not case.without_policy
                    and application.reason_contains is not None
                    and any(application.reason_contains in value for value in user_texts),
                    "待确认方案需要适用政策及有原文依据的预期原因。",
                )
                saw_proposal = True
            if step.expect == "policy_missing":
                require(case.without_policy and application.policy_id is None, "缺政策案例必须明确移除对应政策。")


def file_fingerprint(path: Path) -> str:
    # 统一跨平台换行符，内容变化仍会改变指纹。
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def load_frozen_acceptance() -> tuple[AcceptanceSuite, AcceptanceFixtures, dict[str, str]]:
    """指纹和结构检查先于模型配置、数据库连接和任何确认。"""
    manifest = json.loads((HOLDOUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    fingerprints = manifest["sha256"]
    if set(fingerprints) != set(FROZEN_FILES):
        raise ValueError("保留集冻结清单不完整。")
    for name in FROZEN_FILES:
        if file_fingerprint(PROJECT_ROOT / name) != fingerprints[name]:
            raise ValueError(f"冻结文件指纹不匹配：{name}")
    data = DemoData.model_validate_json((HOLDOUT_DIR / "fixtures.json").read_text(encoding="utf-8"))
    # 流程资料复用冻结指纹锁定的原文，运行时归入本次资料批次。
    fixtures = AcceptanceFixtures(
        demo_data=data, project_rules=load_project_rules().model_copy(update={"data_version": data.data_version}),
    )
    suite = AcceptanceSuite.model_validate_json((HOLDOUT_DIR / "cases.json").read_text(encoding="utf-8"))
    if suite.version != manifest["version"] or manifest["counts"] != CASE_COUNTS or manifest["budgets"] != BUDGETS:
        raise ValueError("保留集版本、分组或预算与冻结记录不一致。")
    if len({suite.data_version, data.data_version, data.policies.data_version, fixtures.project_rules.data_version}) != 1:
        raise ValueError("案例、业务资料和流程资料不属于同一批次。")
    users = {user.id for user in data.users}
    orders = {order.id for order in data.orders}
    if (
        len(users) != 2 or len(users) != len(data.users) or len(orders) != len(data.orders)
        or any(order.user_id not in users for order in data.orders)
        or _duplicates((event.order_id, event.sequence_no) for event in data.logistics_events)
        or any(event.order_id not in orders for event in data.logistics_events)
        or _duplicates(clause.id for clause in data.policies.clauses)
        or _duplicates(rule.id for rule in fixtures.project_rules.rules)
    ):
        raise ValueError("冻结资料有重复编号或不匹配的归属。")
    if Counter(case.group for case in suite.cases) != CASE_COUNTS:
        raise ValueError("保留集要求 30 条可办理、20 条边界案例。")
    expected_ids = {f"T28-{prefix}{index:02}" for prefix, count in (("A", 30), ("B", 20)) for index in range(1, count + 1)}
    if {case.id for case in suite.cases} != expected_ids or any(
        case.id[4] != ("A" if case.group == "ACTIONABLE" else "B") for case in suite.cases
    ):
        raise ValueError("保留集案例编号或分组不匹配。")
    for case in suite.cases:
        _validate_case(case, data)
    first_messages = [case.steps[0].text.strip() for case in suite.cases]
    dev_messages = {case["input"].strip() for case in json.loads(DEV_CASES_FILE.read_text(encoding="utf-8"))["cases"]}
    if _duplicates(first_messages) or set(first_messages) & dev_messages:
        raise ValueError("保留集首轮文本重复，或与开发集相同。")
    return suite, fixtures, fingerprints
