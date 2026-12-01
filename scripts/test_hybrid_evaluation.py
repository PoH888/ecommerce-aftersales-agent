"""三路接入、真实原文绑定与冻结防漂移的关键回归；不产出量化成绩。"""

import asyncio
from copy import deepcopy
from hashlib import sha256
import json

import pytest

import app.agent.runtime as runtime
import app.agent.tools as tools
import app.services.hybrid_search as hybrid
import scripts.evaluate_hybrid_retrieval as evaluation
from app.agent.model_client import ModelResponse, ToolCall
from app.agent.tracing import TurnTrace
from app.agent.prompts import ORDER_QUERY_SYSTEM_PROMPT
from app.data.loader import load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates


@pytest.fixture(scope="module")
def data():
    return load_demo_data()


@pytest.mark.parametrize("method", ["bm25", "vector", "hybrid"])
def test_three_methods_share_query_candidates_and_final_scope(data, monkeypatch, method):
    expected = select_consultation_candidates(data.policies, load_project_rules(), business_type="RETURN").candidates
    calls = []

    def rank(query, candidates, **kwargs):
        calls.append((query, candidates, kwargs))
        return candidates[:5]

    monkeypatch.setattr(tools, "rank_policy_candidates", rank)
    monkeypatch.setattr(tools, "rank_hybrid_candidates", rank)
    monkeypatch.setattr(tools, "rank_vector_candidates", lambda q, c, **kw: [(x, .8) for x in rank(q, c, **kw)])
    config = hybrid.RetrievalConfig(5, 10, .55)
    result = tools.search_policy({"business_type": "RETURN", "query": "不退货，先咨询规则"},
                                 current_user_id="user_a", demo_data=data,
                                 retrieval_method=method, retrieval_config=config)
    assert len(calls) == 1 and calls[0][0] == "不退货，先咨询规则"
    assert calls[0][1] == expected
    assert len(result["data"]["matches"]) == 3
    assert result["data"]["matches"][0]["content"] == expected[0].content
    assert "retrieval_method" not in tools.SearchPolicyArgs.model_json_schema()["properties"]
    if method == "vector":
        assert calls[0][2] == {"top_k": 5, "min_score": .55}


def test_hybrid_depth_and_rrf_constant_are_applied(data, monkeypatch):
    candidates = select_consultation_candidates(data.policies, load_project_rules(), business_type="RETURN").candidates
    monkeypatch.setattr(hybrid, "rank_policy_candidates", lambda *a: candidates[:4])

    def vector(query, supplied, **kwargs):
        assert kwargs == {"top_k": 2, "min_score": .55}
        return [(candidates[3], .9), (candidates[2], .8)]

    monkeypatch.setattr(hybrid, "rank_vector_candidates", vector)
    actual = hybrid.rank_hybrid_candidates("咨询", candidates, recall_top_k=2, rank_constant=10, vector_min_score=.55)
    expected = hybrid.reciprocal_rank_fusion(candidates, [candidates[:2], [candidates[3], candidates[2]]], rank_constant=10)
    assert actual == expected and len(actual) == 4


def test_vector_failure_is_not_correct_no_match(data, monkeypatch):
    def fail(*a, **kw):
        raise hybrid.VectorSearchError("unit failure")

    monkeypatch.setattr(tools, "rank_vector_candidates", fail)
    result = tools.search_policy({"business_type": "RETURN", "query": "咨询"},
                                 current_user_id="user_a", demo_data=data, retrieval_method="vector")
    assert result["error"]["code"] == "POLICY_SEARCH_FAILED"


@pytest.mark.parametrize("arguments,should_bind", [
    ({"business_type": "RETURN", "query": "模型擅自改写"}, True),
    ({"business_type": "RETURN"}, False),
    ({"business_type": "RETURN", "query": " "}, False),
    ({"business_type": "RETURN", "query": 3}, False),
])
def test_runtime_binds_original_without_repairing_invalid_query(monkeypatch, arguments, should_bind):
    captured = []

    async def execute(name, args, **kwargs):
        captured.append(deepcopy(args))
        return {"ok": True, "data": {}}

    monkeypatch.setattr(runtime, "execute_tool", execute)
    original = "不是退款到账问题，签收刚好168小时能申请退货吗？"

    async def run():
        state = runtime._TurnState(
            messages=[],
            budget=runtime.TurnBudget(
                max_model_calls=6,
                max_tool_calls=3,
                deadline=asyncio.get_running_loop().time() + 10,
            ),
        )
        trace = TurnTrace.start(model_name="unit-test", system_prompt="unit-test")
        response = ModelResponse(model="unit-test", tool_calls=[ToolCall(
            call_id="call_unit", name="search_policy", arguments=arguments)])
        await runtime._execute_tool_batch(response, state, current_user_id="user_a", demo_data=None,
                                          user_message=original, trace=trace)
        return response, trace

    response, trace = asyncio.run(run())
    assert captured[0] == ({**arguments, "query": original} if should_bind else arguments)
    assert response.tool_calls[0].arguments == arguments
    if should_bind:
        expected = sha256(json.dumps(original, ensure_ascii=True).encode("ascii")).hexdigest()
        assert trace.tool_calls[0].arguments_summary["fields"]["query"]["sha256"] == expected


def test_p95_nearest_rank_and_mean_are_not_median():
    result = evaluation.timings([1., 2., 3., 100.])
    assert result["mean_ms"] == 26.5 and result["p95_ms"] == 100.


def test_effective_prompt_cancels_rewrite_and_preserves_extraction():
    assert "查询改写仅用于" not in ORDER_QUERY_SYSTEM_PROMPT
    assert "使用用户本轮原话，不改写" in ORDER_QUERY_SYSTEM_PROMPT
    assert "reason、order_id、product_name 等字段仍按原文提取。" in ORDER_QUERY_SYSTEM_PROMPT


def test_freeze_rejects_model_or_code_drift(monkeypatch):
    monkeypatch.setattr(evaluation, "fingerprints", lambda: {"source": "same"})
    monkeypatch.setattr(evaluation, "configuration", lambda config: {"model": "same"})
    monkeypatch.setattr(evaluation, "file_sha256", lambda path: "same")
    manifest = {"kind": "raw_query_three_way_hybrid_v1", "sha256": {"source": "same"},
                "configuration": {"model": "same"}, "test_dataset_sha256": "same",
                "test_review_sha256": "same", "original_authoring_manifest_sha256": "same"}
    evaluation.assert_frozen(manifest, hybrid.RetrievalConfig())
    manifest["configuration"]["model"] = "changed"
    with pytest.raises(ValueError, match="已改变"):
        evaluation.assert_frozen(manifest, hybrid.RetrievalConfig())


@pytest.mark.parametrize("flag", ["--sweep", "--e2e", "--freeze"])
def test_development_mode_cannot_open_holdout(monkeypatch, flag):
    monkeypatch.setattr("sys.argv", ["eval", "--cases", str(evaluation.HOLDOUT), flag])
    monkeypatch.setattr(evaluation, "load_cases", lambda *a: pytest.fail("不应加载独立题"))
    with pytest.raises(ValueError, match="只能使用固定40题"):
        evaluation.main()


def test_formal_requires_manifest_before_loading_holdout(monkeypatch):
    monkeypatch.setattr("sys.argv", ["eval", "--cases", str(evaluation.HOLDOUT), "--formal"])
    monkeypatch.setattr(evaluation, "load_cases", lambda *a: pytest.fail("不应加载独立题"))
    with pytest.raises(ValueError, match="需要冻结清单"):
        evaluation.main()


def test_selection_keeps_no_answer_constraint_and_original_tie_preference():
    def row(threshold, depth=10, constant=60, false_rate=.5, coverage=.8):
        return {"config": {"recall_top_k": depth, "rrf_k": constant, "vector_min_score": threshold},
                "quality": {"bm25": {"no_answer": {"false_match_rate": .5}},
                            "hybrid": {"no_answer": {"false_match_rate": false_rate},
                                       "answerable": {"at_k": {
                                           "1": {"hit_rate": .7}, "3": {"complete_evidence": coverage,
                                               "evidence_recall": .8, "mrr": .7}}}}}}

    result = evaluation.select_configuration([row(.55), row(None), row(.45, false_rate=1., coverage=1.)])
    assert result["eligible_count"] == 2
    assert result["config"]["vector_min_score"] is None
    result = evaluation.select_configuration([row(.55), row(.45), row(.45, constant=10), row(.45, depth=20)])
    assert result["config"] == {"recall_top_k": 10, "rrf_k": 60, "vector_min_score": .45}
