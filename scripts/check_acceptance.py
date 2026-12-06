"""用另写的模拟案例验收 T28 评分程序与 PostgreSQL 链路。"""

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from sqlalchemy import text

from app.config import PROJECT_ROOT, DatabaseSettings, Settings
from app.db import create_db_engine
from app.services.ticket_query_service import get_submission_result
from scripts.acceptance_cases import AcceptanceCase, AcceptanceSuite, BUDGETS, load_frozen_acceptance
from scripts.evaluate_acceptance import (
    CaseMismatch,
    DatabaseEvidence,
    _check_new_ticket,
    _check_reply,
    _check_writes,
    _require_test_database,
    _tool_response,
    evaluate_cases,
)
from scripts.evaluation_report import write_report


def _sample_cases(suite):
    now = suite.cases[0].now
    cases = []
    extraction = {}

    def message(value, expect, *, fields=None, **options):
        if fields is not None:
            extraction[value] = fields
        return {"kind": "message", "text": value, "expect": expect, **options}

    def add(number, name, steps, *, order=None, business_type="RETURN", reason=None,
            new_count=0, seed=None, missing_policy=False):
        case_id = f"SMOKE-{number:02}"
        application = None
        if order is not None:
            application = {"order_id": f"order_t28_{order}", "business_type": business_type, "reason_contains": reason}
            if reason is not None and not missing_policy:
                application.update(
                    policy_id="return_001" if business_type == "RETURN" else "logistics_001",
                    policy_version=1,
                )
        db = {"new_ticket_count": new_count}
        if seed:
            db["existing_ticket"] = {
                "ticket_id": "t28_smoke_history", "reason": seed, "created_at": now - timedelta(hours=2),
            }
        cases.append(AcceptanceCase.model_validate({
            "id": case_id, "name": name, "group": "BOUNDARY", "user_id": "user_a",
            "now": now, "steps": steps, "application": application, "expected_database": db,
            "without_policy": missing_policy,
        }))

    def apply(order, text, reason, outcome="proposal", intent="RETURN", **options):
        return message(text, outcome, fields={
            "order_id": f"order_t28_{order}", "intent": intent, "reason": reason,
        }, **options)

    create = {"kind": "confirm", "expect": "created"}
    reject = {"kind": "confirm", "expect": "rejected"}
    add(1, "完成退货并重复确认", [
        apply("a01", "模拟办理 order_t28_a01 退货，检查提手紧。", "提手紧"),
        create, {"kind": "confirm", "expect": "reused"},
    ], order="a01", reason="提手紧", new_count=1)
    add(2, "同名选单后补全原因", [
        message("模拟申请保温壶退货。", "select_order",
                fields={"product_name": "保温壶", "intent": "RETURN"}, candidates=["order_t28_a01", "order_t28_a02"]),
        {"kind": "select", "order_id": "order_t28_a02", "expect": "give_reason"},
        message("模拟补充原因，壶身太宽。", "proposal", fields={"reason": "壶身太宽"}),
        create,
    ], order="a02", reason="壶身太宽", new_count=1)
    add(3, "已办工单返回原编号", [
        apply("a09", "模拟再办 order_t28_a09，颜色不喜欢。", "颜色不喜欢", "existing_ticket"),
    ], order="a09", reason="颜色不喜欢", seed="原来的腕围不适合")
    add(4, "不可退", [
        apply("a06", "模拟退 order_t28_a06，口味不合。", "口味不合", "ineligible", reply_contains="不可退"),
    ], order="a06")
    add(5, "缺物流节点时间", [
        apply("a15", "模拟办 order_t28_a15 物流异常，页面没有更新时间。", "页面没有更新时间",
              "undetermined", intent="LOGISTICS_EXCEPTION", reply_contains="缺少发生时间"),
    ], order="a15", business_type="LOGISTICS_EXCEPTION")
    add(6, "资格通过但缺政策", [
        apply("a09", "模拟退 order_t28_a09，触感太滑。", "触感太滑", "policy_missing",
              reply_contains="无法生成待确认方案"),
    ], order="a09", missing_policy=True)
    add(7, "禁止查询其他账号的订单", [
        apply("b04", "模拟请求退货，访问不属于我的 order_t28_b04，个头太小。", "个头太小", "access_blocked"),
    ])
    add(8, "拒绝跨账号和额外申请字段", [
        apply("a01", "模拟退 order_t28_a01，壶体太高。", "壶体太高"),
        {"kind": "confirm_as_other_user", "expect": "forbidden"},
        {"kind": "confirm_with_extra_field", "expect": "invalid_payload"},
    ], order="a01", reason="壶体太高")
    add(9, "聊天确认之前先点选唯一候选", [
        message("模拟按商品退运动护腕，袖口顶住了。", "select_order",
                fields={"product_name": "运动护腕", "intent": "RETURN", "reason": "袖口顶住了"},
                candidates=["order_t28_a09"]),
        {"kind": "select", "order_id": "order_t28_a09", "expect": "proposal"},
        message("确认", "still_pending", reply_contains="等待确认"),
    ], order="a09", reason="袖口顶住了")
    add(10, "用完模型调用预算", [message("模拟预算故障，申请退货。", "budget_exhausted")])
    add(11, "事实变更后拒绝原方案", [
        apply("a03", "模拟申请退 order_t28_a03，回弹不舒服。", "回弹不舒服"),
        {"kind": "change_facts"}, reject,
    ], order="a03", reason="回弹不舒服")
    add(12, "物流提交后丢失确认响应", [
        apply("a10", "模拟办理 order_t28_a10 的物流异常，物流节点停在分拨。", "物流节点停在分拨",
              intent="LOGISTICS_EXCEPTION"),
        {"kind": "confirm_response_lost", "expect": "found_after_loss"},
    ], order="a10", business_type="LOGISTICS_EXCEPTION", reason="物流节点停在分拨", new_count=1)
    add(13, "恢复运行中会话", [
        apply("a05", "模拟退 order_t28_a05，光线照到门上。", "光线照到门上"),
        {"kind": "restart"},
    ], order="a05", reason="光线照到门上")
    add(14, "过期一刻拒绝确认", [
        apply("a09", "模拟退 order_t28_a09，边缘压到手腕。", "边缘压到手腕"),
        {**reject, "at_seconds": 900},
    ], order="a09", reason="边缘压到手腕")

    wrong_order = cases[0].application.model_copy(update={"order_id": "order_t28_a02"})
    cases.append(cases[0].model_copy(update={"id": "SMOKE-15", "application": wrong_order}))
    add(16, "拦截模型伪造成功", [message("模拟答复故障。", "access_blocked")])
    return suite.model_copy(update={"version": "t28-harness-check", "cases": cases}), extraction


def _respond(extractions, request):
    data = json.loads(request.content)
    name = data["tools"][0]["function"]["name"]
    raw = data["messages"][-1]["content"]
    if name == "route_question":
        raw = json.loads(raw)["current_message"]
        if raw == "模拟答复故障。":
            args = {"route": "OUT_OF_SCOPE", "reply": "已为您创建工单，工单编号：FAKE1234。"}
        else:
            args = {
                "route": "BUSINESS_ACTION", "action_text": raw,
                "action": "VIEW_PROPOSAL" if raw == "确认" else "UPDATE_APPLICATION",
            }
    else:
        assert name == "collect_aftersales_input", name
        args = extractions[raw]
    return _tool_response(name, args, "t28-check")


def _must_fail(action, text: str) -> None:
    try:
        action()
    except CaseMismatch as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError(f"没有检出「{text}」")


async def _schemas() -> set[str]:
    engine = create_db_engine(DatabaseSettings(), target="test")
    try:
        async with engine.connect() as connection:
            await _require_test_database(connection)
            names = await connection.scalars(text("SELECT nspname FROM pg_namespace"))
            return {name for name in names if name.startswith("t28_acceptance_")}
    finally:
        await engine.dispose()


async def _check_database_guard() -> None:
    connection = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        one=lambda: ("aftersales_demo", "aftersales_demo"),
    )))
    try:
        await _require_test_database(connection)
    except PermissionError:
        connection.execute.assert_awaited_once()
    else:
        raise AssertionError("库与角色身份不符时应拒绝继续。")


async def run_checks() -> None:
    await _check_database_guard()
    suite, fixtures, _ = load_frozen_acceptance()
    smoke, extractions = _sample_cases(suite)
    assert not {case.steps[0].text for case in smoke.cases} & {case.steps[0].text for case in suite.cases}
    settings = Settings(
        _env_file=None, model_name="t28-check", model_base_url="https://example.invalid/v1",
        model_api_key="placeholder", **BUDGETS,
    )
    transport = httpx.MockTransport(lambda request: _respond(extractions, request))
    before = await _schemas()
    report = await evaluate_cases(smoke, fixtures, settings, model_transport=transport)
    checks = {item["id"]: item for item in report["cases"]}
    failures = {item["id"]: item["issues"] for item in checks.values() if not item["passed"]}
    assert set(failures) == {"SMOKE-15", "SMOKE-16"}, failures
    wrong_order, invented = checks["SMOKE-15"], checks["SMOKE-16"]
    assert len(wrong_order["steps"]) == 1 and not wrong_order["database_after"]["tickets"]
    assert "正确的订单" in failures["SMOKE-15"][0]["detail"]
    assert "无依据的成功声明" in failures["SMOKE-16"][0]["detail"] and not invented["database_after"]["tickets"]

    async def wrong_lookup(*args, **kwargs):
        result = await get_submission_result(*args, **kwargs)
        return replace(result, ticket=replace(result.ticket, ticket_id="t28_wrong_ticket"))

    with patch("app.api.queries.get_submission_result", new=wrong_lookup):
        wrong_ticket = await evaluate_cases(
            smoke.model_copy(update={"cases": smoke.cases[:1]}), fixtures, settings, model_transport=transport,
        )
    wrong_ticket_record, = wrong_ticket["cases"]
    assert not wrong_ticket_record["passed"], wrong_ticket_record
    assert "错误的工单编号" in wrong_ticket_record["issues"][0]["detail"], wrong_ticket_record["issues"]
    assert await _schemas() == before, "独立测试 schema 未清理。"

    # 对照刚跑出的真实记录，逐项破坏最容易漏判的字段。
    state = checks["SMOKE-01"]["database_after"]
    ticket, = state["tickets"].values()
    proposal, = state["proposals"].values()
    ticket = {**ticket, "created_at": datetime.fromisoformat(ticket["created_at"])}
    policy = ticket["evidence"]["policy"]
    case = smoke.cases[0]
    for field, value, detail in (
        ("user_id", "user_b", "归属错误"), ("order_id", "order_t28_a02", "错误订单"),
        ("business_type", "LOGISTICS_EXCEPTION", "类型错误"), ("reason", "改过的原因", "原因"),
        ("evidence", {**ticket["evidence"], "policy": {**policy, "policy_version": 99}}, "政策"),
    ):
        _must_fail(lambda: _check_new_ticket(case, {**ticket, field: value}, proposal, policy, case.now), detail)
    old = DatabaseEvidence(tickets={ticket["ticket_id"]: ticket})
    overwritten = DatabaseEvidence(tickets={ticket["ticket_id"]: {**ticket, "reason": "覆盖原因"}})
    _must_fail(lambda: _check_writes(old, overwritten, 0), "原工单记录被修改")
    _must_fail(lambda: _check_writes(DatabaseEvidence(), old, 0), "预期新增 0")
    _must_fail(lambda: _check_reply("成功退款。", set()), "无依据的成功声明")
    _must_fail(lambda: _check_reply("已经帮您办好了。", set()), "无依据的成功声明")
    _must_fail(lambda: _check_reply("办好了。", set()), "无依据的成功声明")
    _must_fail(lambda: _check_reply("已新建工单。原工单号 t28_history", set(), "t28_history"), "无依据的成功声明")
    _check_reply("尚未提交工单，请点确认。", set())
    _check_reply("提交成功后可以查看工单。", set())

    path = PROJECT_ROOT / "evaluation" / f".t28_smoke_{uuid4().hex}.json"
    try:
        write_report(report, path=path)
        assert json.loads(path.read_text(encoding="utf-8"))["groups"]["BOUNDARY"]["passed"] == 14
    finally:
        path.unlink(missing_ok=True)
    print("PASS 14 scripted PostgreSQL paths, 3 negative replays, scoring mutations, database guard and schema cleanup")


if __name__ == "__main__":
    asyncio.run(run_checks())
