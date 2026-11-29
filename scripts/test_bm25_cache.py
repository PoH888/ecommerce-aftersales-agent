"""验证索引复用不改变结果，且不会跨快照返回旧条款。"""

from dataclasses import replace
import importlib.util
import json
import sys

import pytest

from app.data.loader import PROJECT_ROOT, load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
import app.services.policy_search as policy


@pytest.fixture(scope="module")
def baseline():
    path = PROJECT_ROOT / "evaluation/baselines/rag_hybrid_v1_20261129/app/services/policy_search.py"
    spec = importlib.util.spec_from_file_location("_cache_test_frozen_policy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def candidates():
    policy._get_bm25_index.cache_clear()
    data = load_demo_data()
    return select_consultation_candidates(
        data.policies, load_project_rules(), business_type="RETURN",
    ).candidates


def test_original_40_queries_match_uncached_baseline(baseline):
    data, rules = load_demo_data(), load_project_rules()
    cases = json.loads((PROJECT_ROOT / "evaluation/rag_dev_cases_v3.json").read_text(encoding="utf-8"))["cases"]
    policy._get_bm25_index.cache_clear()
    for case in cases:
        candidates = select_consultation_candidates(data.policies, rules, business_type=case["business_type"]).candidates
        expected = baseline.rank_policy_candidates(case["query"], candidates)
        assert policy.rank_policy_candidates(case["query"], candidates) == expected
        assert policy.rank_policy_candidates(case["query"], candidates) == expected
    assert policy._get_bm25_index.cache_info().currsize == 2


@pytest.mark.parametrize("field,value", [
    ("title", "更新标题"), ("content", "签收退货规则已更新"),
    ("policy_clause_id", "new_clause"), ("business_type", "LOGISTICS_EXCEPTION"),
    ("policy_version", 2), ("document_version", 2),
    ("source_title", "新来源"), ("source_location", "new.json#content"),
])
def test_changed_snapshot_rebuilds_and_returns_current_chunks(candidates, baseline, field, value):
    policy.rank_policy_candidates("退货", candidates)
    changed = [replace(candidates[0], **{field: value}), *candidates[1:]]
    assert policy.rank_policy_candidates("退货", changed) == baseline.rank_policy_candidates("退货", changed)
    assert policy._get_bm25_index.cache_info().misses == 2


def test_ties_follow_current_order_and_never_return_cached_objects(candidates, baseline):
    first = replace(candidates[0], title="退货", content="签收退货")
    second = replace(first, policy_clause_id="same_text")
    policy.rank_policy_candidates("退货", [first, second])
    fresh = replace(first)
    assert policy.rank_policy_candidates("退货", [fresh, second])[0] is fresh
    assert policy.rank_policy_candidates("退货", [second, fresh]) == [second, fresh]
    assert baseline.rank_policy_candidates("退货", [second, fresh]) == [second, fresh]


@pytest.mark.parametrize("name,value", [("BM25_K1", .9), ("BM25_B", .5), ("BM25_TOKENIZER_VERSION", "new-tokenizer")])
def test_index_configuration_change_invalidates_cache(candidates, monkeypatch, name, value):
    policy.rank_policy_candidates("退货", candidates)
    monkeypatch.setattr(policy, name, value)
    policy.rank_policy_candidates("退货", candidates)
    assert policy._get_bm25_index.cache_info().misses == 2


def test_empty_input_and_bounded_cache(candidates):
    assert policy.rank_policy_candidates("！！！", candidates) == []
    assert policy.rank_policy_candidates("退货", []) == []
    for version in range(10):
        policy.rank_policy_candidates("退货", [replace(candidates[0], policy_version=version)])
    assert policy._get_bm25_index.cache_info().currsize == 8
