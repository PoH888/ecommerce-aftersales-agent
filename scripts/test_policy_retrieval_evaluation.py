"""手算指标样例和现有政策边界；不访问模型或数据库。"""

from datetime import datetime, timedelta

import pytest

from app.data.loader import load_demo_data
from app.agent.tools import search_policy
from app.services.eligibility import (
    evaluate_logistics_exception_eligibility,
    evaluate_return_eligibility,
)
from scripts.evaluate_policy_retrieval import (
    answerable_metrics,
    load_cases,
    rejection_summary,
    score_at_k,
)


@pytest.mark.parametrize(
    ("gold", "ranked", "k", "expected"),
    [
        (["A", "B"], ["X", "A", "B"], 1, (0.0, 0.0, 0.0)),
        (["A", "B"], ["X", "A", "B"], 2, (0.5, 1.0, 0.5)),
        (["A", "B"], ["X", "A", "B"], 3, (1.0, 1.0, 0.5)),
        (["A"], ["A"], 5, (1.0, 1.0, 1.0)),
        (["A"], [], 3, (0.0, 0.0, 0.0)),
        (["A"], ["X", "Y", "A"], 2, (0.0, 0.0, 0.0)),
    ],
)
def test_metric_hand_calculated_examples(gold, ranked, k, expected):
    actual = score_at_k(gold, ranked, k)
    assert (actual["recall"], actual["hit_rate"], actual["mrr"]) == expected


@pytest.mark.parametrize(("gold", "k"), [([], 1), (["A"], 0), (["A"], -1)])
def test_metric_rejects_invalid_denominators(gold, k):
    with pytest.raises(ValueError):
        score_at_k(gold, [], k)


def test_metric_macro_average_keeps_misses_and_excludes_no_answer():
    records = [
        {"case": {"answerable": True, "relevant_clause_ids": ["A", "B"]}, "ranked_ids": ["A"]},
        {"case": {"answerable": True, "relevant_clause_ids": ["C"]}, "ranked_ids": []},
        {"case": {"answerable": False, "relevant_clause_ids": []}, "ranked_ids": ["X"]},
    ]
    result = answerable_metrics(records)
    assert result["case_count"] == 2
    assert result["at_k"]["1"] == {
        "precision": 0.5, "recall": 0.25, "hit_rate": 0.5, "mrr": 0.5,
        "evidence_recall": 0.25, "complete_evidence": 0.0,
    }


@pytest.mark.parametrize(
    ("gold", "groups", "ranked", "k", "precision", "recall", "evidence_recall", "complete"),
    [
        (["A", "B"], [["A", "B"]], ["B"], 1, 1.0, 0.5, 1.0, 1.0),
        (["A", "B"], [["A"], ["B"]], ["A"], 1, 1.0, 0.5, 0.5, 0.0),
        (["A", "B", "C"], [["A", "B"], ["C"]], ["B", "A"], 2, 1.0, 2 / 3, 0.5, 0.0),
        (["A", "B", "C"], [["A", "B"], ["C"]], ["B", "C"], 3, 2 / 3, 2 / 3, 1.0, 1.0),
        (["A"], [["A"]], ["A"], 3, 1 / 3, 1.0, 1.0, 1.0),
        (["A"], [["A"]], [], 3, 0.0, 0.0, 0.0, 0.0),
    ],
)
def test_evidence_alternatives_and_required_groups(
    gold, groups, ranked, k, precision, recall, evidence_recall, complete,
):
    actual = score_at_k(gold, ranked, k, groups)
    assert (actual["precision"], actual["recall"], actual["evidence_recall"], actual["complete_evidence"]) == (
        precision, recall, evidence_recall, complete,
    )


def test_evidence_groups_must_correspond_to_gold():
    with pytest.raises(ValueError, match="证据组"):
        score_at_k(["A", "B"], ["A"], 3, [["A"]])


def test_partial_answer_only_scores_supported_parts():
    record = {
        "case": {
            "answerable": True, "group": "partial_answer", "relevant_clause_ids": ["A"],
            "evidence_groups": [{"acceptable_clause_ids": ["A"]}],
            "unanswerable_parts": ["资料中没有依据的子问题"],
        },
        "ranked_ids": ["A"],
    }
    result = answerable_metrics([record])
    assert result["case_count"] == 1
    assert result["at_k"]["1"]["complete_evidence"] == 1.0
    assert record["case"]["group"] == "partial_answer"


def test_metric_no_answer_does_not_count_tool_errors_as_correct_rejection():
    records = [
        {"case": {"group": "no_answer"}, "ranked_ids": [], "status": "NO_POLICY_MATCH", "passed": True},
        {"case": {"group": "no_answer"}, "ranked_ids": ["X"], "status": "MATCH", "passed": False},
        {"case": {"group": "no_answer"}, "ranked_ids": [], "status": "POLICY_SOURCE_UNAVAILABLE", "passed": False},
    ]
    assert rejection_summary(records, "no_answer") == {
        "case_count": 3, "correct_no_match_count": 1,
        "false_match_count": 1, "false_match_rate": 1 / 3,
        "unexpected_status_count": 1,
    }


@pytest.fixture(scope="module")
def demo_data():
    return load_demo_data()


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "ELIGIBLE"), (168 * 3600, "ELIGIBLE"), (168 * 3600 + 1, "INELIGIBLE"), (-1, "UNDETERMINED")],
)
def test_policy_return_time_boundary(demo_data, seconds, expected):
    now = datetime.fromisoformat("2026-11-05T12:00:00+08:00")
    order = demo_data.orders[0].model_copy(update={"delivered_at": now - timedelta(seconds=seconds)})
    assert evaluate_return_eligibility(order, now=now).status == expected


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"delivered_at": None}, "UNDETERMINED"),
        ({"returnable": False}, "INELIGIBLE"),
        ({"status": "SHIPPED"}, "INELIGIBLE"),
    ],
)
def test_policy_return_required_facts(demo_data, changes, expected):
    now = datetime.fromisoformat("2026-11-05T12:00:00+08:00")
    order = demo_data.orders[0].model_copy(update=changes)
    assert evaluate_return_eligibility(order, now=now).status == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(72 * 3600 - 1, "INELIGIBLE"), (72 * 3600, "INELIGIBLE"), (72 * 3600 + 1, "ELIGIBLE"), (-1, "UNDETERMINED")],
)
def test_policy_logistics_time_boundary(demo_data, seconds, expected):
    now = datetime.fromisoformat("2026-11-05T12:00:00+08:00")
    order = next(order for order in demo_data.orders if order.id == "order_a_004")
    event = next(event for event in demo_data.logistics_events if event.order_id == order.id)
    event = event.model_copy(update={"occurred_at": now - timedelta(seconds=seconds)})
    assert evaluate_logistics_exception_eligibility(order, event, now=now).status == expected


@pytest.mark.parametrize("missing_event", [True, False])
def test_policy_logistics_missing_facts(demo_data, missing_event):
    now = datetime.fromisoformat("2026-11-05T12:00:00+08:00")
    order = next(order for order in demo_data.orders if order.id == "order_a_004")
    event = next(event for event in demo_data.logistics_events if event.order_id == order.id)
    event = None if missing_event else event.model_copy(update={"occurred_at": None})
    assert evaluate_logistics_exception_eligibility(order, event, now=now).status == "UNDETERMINED"


def test_policy_logistics_requires_shipped_order(demo_data):
    now = datetime.fromisoformat("2026-11-05T12:00:00+08:00")
    order = demo_data.orders[0]
    assert evaluate_logistics_exception_eligibility(order, None, now=now).status == "INELIGIBLE"


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("missing_source", "POLICY_SOURCE_UNAVAILABLE"),
        ("wrong_version", "POLICY_VERSION_CONFLICT"),
        ("empty_clauses", "NO_APPLICABLE_POLICY"),
    ],
)
def test_policy_retrieval_source_and_version_guards(demo_data, scenario, expected_error):
    snapshot = demo_data.model_copy(deep=True)
    if scenario == "missing_source":
        snapshot = None
    elif scenario == "empty_clauses":
        snapshot.policies.clauses = []
    result = search_policy(
        {"business_type": "RETURN", "query": "退货申请条件是什么？"},
        current_user_id="user_a",
        demo_data=snapshot,
        expected_policy_version=(demo_data.policies.policy_version + 1 if scenario == "wrong_version" else None),
    )
    assert result["ok"] is False
    assert result["error"]["code"] == expected_error


def test_case_annotations_match_current_corpus_and_inherit_existing_cases(demo_data):
    case_set = load_cases(demo_data)
    assert len(case_set.cases) == 20
    assert sum(case.origin == "existing_policy_case" for case in case_set.cases) == 9
