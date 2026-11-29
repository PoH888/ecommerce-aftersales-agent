"""咨询语料接入、失效来源、金标约束及正式办理依据的相关回归。"""

import asyncio
import json
from datetime import datetime
from uuid import uuid4

import pytest

import app.agent.tools as agent_tools
import app.data.project_rules as rule_loader
import scripts.evaluate_policy_retrieval as evaluation
from app.agent.conversation import ConversationState
from app.agent.order_selection import OrderSelection
from app.data.loader import PROJECT_ROOT, load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
from app.services.proposal_service import matches_current_basis
from app.services.proposal_storage import proposal_from_record, proposal_to_record


NOW = datetime.fromisoformat("2026-11-05T12:00:00+08:00")


@pytest.fixture(scope="module")
def demo_data():
    return load_demo_data()


@pytest.fixture(scope="module")
def rules():
    return load_project_rules()


@pytest.fixture
def workspace_tmp_path():
    # 本机pytest以0700创建临时目录会触发Windows ACL问题，使用继承工作区权限的目录。
    path = PROJECT_ROOT / ".pytest_cache" / f"rag_data_{uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        for name in ("project_rules.json", "cases.json"):
            (path / name).unlink(missing_ok=True)
        path.rmdir()


def create_application(data, business_type):
    conversation = ConversationState.create("user_a")
    conversation.intent = business_type
    conversation.reason = "佩戴不舒服" if business_type == "RETURN" else "物流没有更新"
    conversation.order_selection = OrderSelection(
        order_id="order_a_001" if business_type == "RETURN" else "order_a_004",
        source_batch=None, user_message_index=0,
    )
    return asyncio.run(agent_tools.prepare_proposal(conversation, demo_data=data, now=NOW))


@pytest.mark.parametrize("business_type", ["RETURN", "LOGISTICS_EXCEPTION"])
def test_consultation_has_unique_scoped_candidates(demo_data, rules, business_type):
    result = select_consultation_candidates(demo_data.policies, rules, business_type=business_type)
    assert result.status == "READY"
    ids = [chunk.policy_clause_id for chunk in result.candidates]
    assert 30 <= len(demo_data.policies.clauses) + len(rules.rules) <= 50
    assert len(ids) == len(set(ids)) == len(rules.rules) + 1
    expected_policy = "return_001" if business_type == "RETURN" else "logistics_001"
    assert {chunk.policy_clause_id for chunk in result.candidates if chunk.document_type == "APPLICATION_POLICY"} == {expected_policy}
    for chunk in result.candidates:
        if chunk.document_type == "WORKFLOW_RULE":
            assert chunk.policy_version is None
            assert chunk.document_version == rules.corpus_version
            assert chunk.source_location.startswith("knowledge_base/project_rules.json#rules[")


def test_consultation_rules_have_current_evidence(rules):
    assert evaluation.validate_corpus_evidence(rules)


def test_consultation_rejects_stale_evidence_quote(rules):
    changed = rules.model_copy(deep=True)
    changed.rules[0].evidence[0].quote = "不存在的来源摘录"
    with pytest.raises(ValueError, match="依据摘录已失效"):
        evaluation.validate_corpus_evidence(changed)


def test_consultation_filters_scope_specific_workflow(demo_data, rules):
    restricted = rules.model_copy(deep=True)
    restricted.rules[0].business_types = ["RETURN"]
    result = select_consultation_candidates(demo_data.policies, restricted, business_type="LOGISTICS_EXCEPTION")
    assert len(result.candidates) == len(rules.rules)
    assert restricted.rules[0].id not in {chunk.policy_clause_id for chunk in result.candidates}
    assert "return_001" not in {chunk.policy_clause_id for chunk in result.candidates}


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [("missing", "KNOWLEDGE_SOURCE_UNAVAILABLE"),
     ("version", "KNOWLEDGE_VERSION_CONFLICT"),
     ("collision", "KNOWLEDGE_SOURCE_INVALID")],
)
def test_consultation_rejects_unusable_sources(demo_data, rules, scenario, expected):
    changed = rules.model_copy(deep=True)
    if scenario == "missing":
        changed = None
    elif scenario == "version":
        changed.data_version = "other-batch"
    else:
        changed.rules[0].id = "return_001"
    result = select_consultation_candidates(demo_data.policies, changed, business_type="RETURN")
    assert result.status == expected
    assert result.candidates == []


@pytest.mark.parametrize("scenario", ["duplicate_id", "duplicate_scope", "unknown_scope", "blank_text", "missing_file"])
def test_consultation_loader_rejects_invalid_data(monkeypatch, workspace_tmp_path, scenario):
    payload = json.loads(rule_loader.PROJECT_RULES_FILE.read_text(encoding="utf-8"))
    path = workspace_tmp_path / "project_rules.json"
    if scenario == "duplicate_id":
        payload["rules"].append(payload["rules"][0])
    elif scenario == "duplicate_scope":
        payload["rules"][0]["business_types"] = ["RETURN", "RETURN"]
    elif scenario == "unknown_scope":
        payload["rules"][0]["business_types"] = ["REFUND"]
    elif scenario == "blank_text":
        payload["rules"][0]["content"] = "   "
    if scenario != "missing_file":
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(rule_loader, "PROJECT_RULES_FILE", path)
    with pytest.raises(ValueError):
        load_project_rules()


def test_consultation_real_tool_returns_verifiable_source_types(demo_data, rules):
    result = asyncio.run(agent_tools.execute_tool(
        "search_policy", {"business_type": "RETURN", "query": "退货 方案 15分钟"},
        current_user_id="user_a", demo_data=demo_data,
    ))
    assert result["ok"] is True
    expected = evaluation.expected_sources(demo_data, rules)
    assert len(result["data"]["matches"]) == evaluation.POLICY_SEARCH_TOP_K
    assert all(match == expected[(match["policy_clause_id"], "RETURN")] for match in result["data"]["matches"])
    selection = select_consultation_candidates(demo_data.policies, rules, business_type="RETURN")
    all_matches = agent_tools.rank_hybrid_candidates(
        "退货 方案 15分钟", selection.candidates
    )
    assert len(all_matches) > evaluation.POLICY_SEARCH_TOP_K
    assert [match["policy_clause_id"] for match in result["data"]["matches"]] == [
        chunk.policy_clause_id for chunk in all_matches[:evaluation.POLICY_SEARCH_TOP_K]
    ]


@pytest.mark.parametrize("scenario", ["policy_version", "data_batch"])
def test_consultation_policy_guard_runs_before_workflow_loading(demo_data, monkeypatch, scenario):
    def must_not_load():
        raise AssertionError("不应读取流程资料")

    monkeypatch.setattr(agent_tools, "load_project_rules", must_not_load)
    snapshot = demo_data.model_copy(deep=True)
    if scenario == "data_batch":
        snapshot.policies.data_version = "other-batch"
    result = agent_tools.search_policy(
        {"business_type": "RETURN", "query": "退货条件"},
        current_user_id="user_a", demo_data=snapshot,
        expected_policy_version=(2 if scenario == "policy_version" else None),
    )
    assert result["error"]["code"] == "POLICY_VERSION_CONFLICT"


@pytest.mark.parametrize("business_type", ["RETURN", "LOGISTICS_EXCEPTION"])
def test_application_basis_never_uses_consultation_ranking(demo_data, monkeypatch, business_type):
    def forbidden(*args, **kwargs):
        raise AssertionError("办理依据不应来自咨询检索或排序")

    monkeypatch.setattr(agent_tools, "search_policy", forbidden)
    monkeypatch.setattr(
        agent_tools, "rank_hybrid_candidates", forbidden
    )
    proposal, result = create_application(demo_data, business_type)
    assert result["ok"] is True
    assert proposal.policy.policy_clause_id == ("return_001" if business_type == "RETURN" else "logistics_001")
    assert proposal.policy.source_location.startswith("fixtures/policies.json#clauses[")
    assert matches_current_basis(proposal, demo_data=demo_data, now=NOW)


def test_application_rejects_missing_canonical_policy(demo_data):
    snapshot = demo_data.model_copy(deep=True)
    snapshot.policies.clauses[0].id = "other_return_rule"
    proposal, result = create_application(snapshot, "RETURN")
    assert proposal is None
    assert result["error"]["code"] == "NO_APPLICABLE_POLICY"


def test_consultation_failure_does_not_block_direct_application(demo_data, monkeypatch):
    def unavailable():
        raise ValueError("资料不可用")

    monkeypatch.setattr(agent_tools, "load_project_rules", unavailable)
    result = agent_tools.search_policy(
        {"business_type": "RETURN", "query": "退货条件"}, current_user_id="user_a", demo_data=demo_data,
    )
    assert result["error"]["code"] == "KNOWLEDGE_SOURCE_UNAVAILABLE"
    proposal, result = create_application(demo_data, "RETURN")
    assert result["ok"] is True and proposal is not None


@pytest.mark.parametrize("business_type", ["RETURN", "LOGISTICS_EXCEPTION"])
def test_application_policy_snapshot_round_trip_is_compatible(demo_data, business_type):
    proposal, _ = create_application(demo_data, business_type)
    record = proposal_to_record(proposal)
    assert "document_type" not in record.policy
    assert "document_version" not in record.policy
    restored = proposal_from_record(record)
    assert restored == proposal
    assert matches_current_basis(restored, demo_data=demo_data, now=NOW)


@pytest.mark.parametrize("business_type", ["RETURN", "LOGISTICS_EXCEPTION"])
def test_application_recheck_still_rejects_policy_version_changes(demo_data, business_type):
    proposal, _ = create_application(demo_data, business_type)
    changed = demo_data.model_copy(deep=True)
    changed.policies.policy_version += 1
    assert not matches_current_basis(proposal, demo_data=changed, now=NOW)


@pytest.mark.parametrize("scenario", [
    "stale_fingerprint", "removed_old_failure", "missing_gold_group", "partial_without_missing_parts",
    "gold_change_without_reason", "false_review_status", "development_renamed_as_test",
])
def test_consultation_gold_changes_are_not_silent(demo_data, monkeypatch, workspace_tmp_path, scenario):
    payload = json.loads(evaluation.CURRENT_CASE_FILE.read_text(encoding="utf-8"))
    if scenario == "stale_fingerprint":
        payload["project_rules_sha256"] = "0" * 64
    elif scenario == "removed_old_failure":
        payload["cases"] = [case for case in payload["cases"] if case["id"] != "return_short"]
    elif scenario == "missing_gold_group":
        payload["cases"][0]["evidence_groups"] = []
    elif scenario == "partial_without_missing_parts":
        payload["cases"][0].update(group="partial_answer", answerability="partial")
    elif scenario == "gold_change_without_reason":
        changed = next(case for case in payload["cases"] if case["id"] == "application_order_choice")
        changed.pop("gold_change_reason")
    elif scenario == "false_review_status":
        payload["annotation_status"] = "user_reviewed"
        payload["reviewed_at"] = None
    else:
        payload["split"] = "test"
    case_path = workspace_tmp_path / "cases.json"
    case_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.load_cases(demo_data, case_path)


def test_consultation_gold_covers_new_corpus_and_preserves_old_queries(demo_data):
    cases = evaluation.load_cases(demo_data, evaluation.CURRENT_CASE_FILE)
    assert len(cases.cases) == 40
    assert sum(case.answerable for case in cases.cases) == 29
    assert sum(len(case.evidence_groups) > 1 for case in cases.cases) == 4
    assert sum(any(len(group.acceptable_clause_ids) > 1 for group in case.evidence_groups)
               for case in cases.cases) == 2
    assert sum(case.group == "no_answer" for case in cases.cases) == 9
    parent = json.loads((PROJECT_ROOT / cases.parent_case_file).read_text(encoding="utf-8"))
    assert [(case.id, case.query, case.business_type) for case in cases.cases] == [
        (case["id"], case["query"], case["business_type"]) for case in parent["cases"]
    ]


def test_real_comparison_requires_human_review(demo_data, rules):
    cases = evaluation.load_cases(demo_data, evaluation.CURRENT_CASE_FILE)
    pending = cases.model_copy(update={"annotation_status": "assistant_reviewed_pending_user_review"})
    with pytest.raises(ValueError, match="尚未完成人工审核"):
        evaluation.require_human_review(pending, rules)
    reviewed = cases.model_copy(update={
        "annotation_status": "user_reviewed", "reviewed_by": "test fixture", "reviewed_at": NOW,
    })
    with pytest.raises(ValueError, match="尚未完成人工审核"):
        evaluation.require_human_review(reviewed, rules.model_copy(update={"review_status": "pending_user_review"}))
    evaluation.require_human_review(reviewed, rules.model_copy(update={"review_status": "user_reviewed"}))


def test_consultation_execution_failure_is_kept(demo_data, monkeypatch):
    cases = evaluation.load_cases(demo_data, evaluation.CURRENT_CASE_FILE)
    cases = cases.model_copy(update={"cases": [next(case for case in cases.cases if case.group == "no_answer")]})

    async def broken(*args, **kwargs):
        raise RuntimeError("simulated retrieval failure")

    monkeypatch.setattr(evaluation, "execute_tool", broken)
    report = asyncio.run(evaluation.evaluate(cases, demo_data))
    assert report["summary"]["execution_failure_case_ids"] == [cases.cases[0].id]
    assert report["summary"]["no_answer"]["correct_no_match_count"] == 0
    assert len(report["cases"]) == 1


def test_consultation_evaluation_detects_forged_citation(demo_data, monkeypatch):
    cases = evaluation.load_cases(demo_data, evaluation.CURRENT_CASE_FILE)
    cases = cases.model_copy(update={"cases": cases.cases[:1]})
    execute = agent_tools.execute_tool

    async def forged(*args, **kwargs):
        result = await execute(*args, **kwargs)
        assert result["ok"] is True
        result["data"]["matches"][0]["source_location"] = "fixtures/policies.json#clauses[999].content"
        return result

    monkeypatch.setattr(evaluation, "execute_tool", forged)
    report = asyncio.run(evaluation.evaluate(cases, demo_data))
    assert report["summary"]["citation_failure_case_ids"] == [cases.cases[0].id]
    assert report["cases"][0]["passed"] is False


def test_consultation_does_not_reuse_legacy_gold_for_new_corpus(demo_data):
    legacy = evaluation.load_cases(demo_data)
    with pytest.raises(ValueError):
        asyncio.run(evaluation.evaluate(legacy, demo_data))
