"""新增融合选项、补充题隔离和Top-K口径的必要回归。"""

from dataclasses import replace
import json

import pytest

from app.data.loader import PROJECT_ROOT, load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
import app.services.hybrid_search as hybrid
from scripts.evaluate_policy_retrieval import CUTOFFS, answerable_metrics, load_cases
import scripts.optimize_hybrid_retrieval as optimization


@pytest.fixture(scope="module")
def candidates():
    data = load_demo_data()
    return select_consultation_candidates(data.policies, load_project_rules(), business_type="RETURN").candidates


def test_weighted_rrf_can_preserve_single_route_head_without_duplicate_boost(candidates):
    a, b, c = candidates[:3]
    rankings = [[a, b, c], [b, c, a]]
    assert hybrid.reciprocal_rank_fusion(candidates, rankings)[0] == b
    assert hybrid.reciprocal_rank_fusion(candidates, rankings, weights=(2., 1.))[0] == a
    assert hybrid.reciprocal_rank_fusion(candidates, [[a, a], [b]])[:2] == [a, b]


@pytest.mark.parametrize("kwargs", [
    {"bm25_weight": 0.}, {"vector_weight": float("inf")}, {"vector_weight": float("nan")},
    {"recall_top_k": 0}, {"final_top_k": 4}, {"candidate_min_score": 1.1},
])
def test_invalid_experiment_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        hybrid.RetrievalConfig(**kwargs)


def test_all_candidates_mode_preserves_business_filtered_scope(candidates, monkeypatch):
    calls = []
    monkeypatch.setattr(hybrid, "rank_policy_candidates", lambda q, c: c)

    def vector(query, supplied, **kwargs):
        calls.append((supplied, kwargs))
        return [(c, .8) for c in supplied]

    monkeypatch.setattr(hybrid, "rank_vector_candidates", vector)
    assert hybrid.rank_hybrid_candidates("政策", candidates, recall_top_k=None) == candidates
    assert calls == [(candidates, {"top_k": len(candidates), "min_score": .55})]


def test_optional_relevance_filter_does_not_use_rrf_as_confidence(candidates, monkeypatch):
    a, b = candidates[:2]
    monkeypatch.setattr(hybrid, "rank_policy_candidates", lambda q, c: [a])
    monkeypatch.setattr(hybrid, "rank_vector_candidates", lambda *a, **kw: [(b, .8), (candidates[0], .3)])
    result = hybrid.rank_hybrid_candidates("咨询", candidates, candidate_min_score=.5)
    assert result == [b]


def test_top5_metrics_keep_top3_prefix_and_original_cutoffs():
    record = {"case": {"answerable": True, "relevant_clause_ids": ["A", "B"],
                       "evidence_groups": [{"acceptable_clause_ids": ["A"]}, {"acceptable_clause_ids": ["B"]}]},
              "ranked_ids": ["A", "X", "Y", "B", "Z"]}
    original = answerable_metrics([record])
    expanded = answerable_metrics([record], cutoffs=(1, 3, 5))
    assert CUTOFFS == (1, 3)
    assert expanded["at_k"]["3"] == original["at_k"]["3"]
    assert expanded["at_k"]["3"]["complete_evidence"] == 0
    assert expanded["at_k"]["5"]["complete_evidence"] == 1


def test_supplemental_cases_are_separate_and_not_user_reviewed():
    data = load_demo_data()
    original = load_cases(data, PROJECT_ROOT / "evaluation/rag_dev_cases_v3.json")
    path = PROJECT_ROOT / "evaluation/rag_optimization_extra_dev_v1.json"
    extra = load_cases(data, path, supplemental=True)
    assert len(original.cases) == 40 and len(extra.cases) == 18
    assert not {c.id for c in original.cases} & {c.id for c in extra.cases}
    assert extra.annotation_status == "assistant_reviewed_pending_user_review"
    assert sum(c.group == "partial_answer" for c in extra.cases) == 5
    assert sum(c.category == "multiple_evidence" for c in extra.cases) == 5
    assert sum(c.category == "hard_colloquial" for c in extra.cases) == 5
    with pytest.raises(ValueError, match="原有检索用例"):
        load_cases(data, path)


def test_formal_requires_review_and_manifest_before_loading_cases(monkeypatch):
    monkeypatch.setattr(optimization, "load_cases", lambda *a: pytest.fail("不应读取未审核独立题"))
    with pytest.raises(ValueError, match="正式评测需要"):
        optimization.validate_formal_inputs(None, None, None, None)


def test_formal_pending_human_review_cannot_load_questions(monkeypatch):
    from uuid import uuid4
    directory = PROJECT_ROOT / ".pytest_cache" / ("optimization_guard_" + uuid4().hex)
    directory.mkdir()
    paths = [directory / name for name in ("cases.json", "manifest.json", "review.json")]
    for path in paths:
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(optimization, "INDEPENDENT_DIR", directory)
    monkeypatch.setattr(optimization, "assert_optimization_frozen", lambda m: None)
    monkeypatch.setattr(optimization, "load_cases", lambda *a: pytest.fail("不应读取未审核独立题"))
    try:
        with pytest.raises(ValueError, match="尚未获得有效人工审核"):
            optimization.validate_formal_inputs(paths[0], paths[1], paths[2], None)
    finally:
        for path in paths:
            path.unlink()
        directory.rmdir()


def test_optimization_freeze_rejects_source_drift(monkeypatch):
    monkeypatch.setattr(optimization, "inputs", lambda: {"source": "new"})
    with pytest.raises(ValueError, match="冻结"):
        optimization.assert_optimization_frozen({
            "kind": "rag_optimization_freeze_v1", "source_sha256": {"source": "old"},
        })
