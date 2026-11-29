"""只验证评测接入与计分：MockTransport不用于产生任何正式或开发量化结果。"""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

import scripts.evaluate_rag_comparison as comparison
import scripts.evaluate_policy_retrieval as retrieval_evaluation
from app.config import Settings
from app.data.loader import PROJECT_ROOT, load_demo_data
from scripts.evaluate_policy_retrieval import CURRENT_CASE_FILE, load_cases


@pytest.fixture(scope="module")
def demo_data():
    return load_demo_data()


@pytest.fixture(scope="module")
def case_set(demo_data):
    return load_cases(demo_data, CURRENT_CASE_FILE)


@pytest.fixture
def settings():
    return Settings(_env_file=None, model_name="unit-test-model",
                    model_base_url="https://example.invalid/v1", model_api_key="unit-test-key")


@pytest.fixture
def report_path():
    directory = PROJECT_ROOT / ".pytest_cache" / f"rag_pair_{uuid4().hex}"
    directory.mkdir(parents=True)
    path = directory / "report.json"
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)
        directory.rmdir()


def model_reply(*, arguments=None, text="unit test reply"):
    message = {"role": "assistant", "content": text}
    if arguments is not None:
        message["content"] = ""
        message["tool_calls"] = [{"id": "call_unit", "type": "function", "function": {
            "name": "search_policy", "arguments": json.dumps(arguments, ensure_ascii=False),
        }}]
    return {"model": "unit-test-model", "choices": [{
        "finish_reason": "tool_calls" if arguments is not None else "stop", "message": message,
    }], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


@pytest.mark.parametrize("generated_business_type", ["RETURN", "LOGISTICS_EXCEPTION"])
def test_complete_agent_capture_and_controlled_replay(
    settings, case_set, demo_data, generated_business_type,
):
    requests = []

    async def server(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return httpx.Response(200, json=model_reply(arguments={
                "business_type": generated_business_type, "query": "退货申请条件",
            }))
        return httpx.Response(200, json=model_reply())

    async def run():
        async with comparison.RecordingClient(transport=httpx.MockTransport(server)) as client:
            agent = await comparison.run_recorded_agent(
                client, settings, case_set.cases[0].query, "RETURN", demo_data,
            )
        rewrite = comparison.first_rewrite(agent, "RETURN")
        baseline = await comparison.retrieve(case_set, case_set.cases[0], demo_data, case_set.cases[0].query)
        experimental = await comparison.retrieve(case_set, case_set.cases[0], demo_data, rewrite["query"])
        return agent, rewrite, baseline, experimental

    agent, rewrite, baseline, experimental = asyncio.run(run())
    assert len(requests) == 2
    assert agent["status"] == "SUCCEEDED"
    assert len(agent["tool_results"]) == 1
    assert rewrite["query"] == "退货申请条件"
    assert rewrite["matches_fixed_filter"] == (generated_business_type == "RETURN")
    assert rewrite["generation_duration_ms"] <= agent["duration_ms"]
    assert baseline["candidate_ids"] == experimental["candidate_ids"]
    assert experimental["actual_tool_result"]["data"]["business_type"] == "RETURN"
    assert requests[0]["messages"][0]["content"] == comparison.ORDER_QUERY_SYSTEM_PROMPT
    assert requests[0]["messages"][-1]["content"] == case_set.cases[0].query
    assert len(requests[0]["tools"]) == len(comparison.get_tool_definitions()) + 1
    serialized = json.dumps(agent, ensure_ascii=False)
    assert "unit-test-key" not in serialized and "Authorization" not in serialized
    assert "relevant_clause_ids" not in json.dumps(requests)


def test_first_invalid_search_is_not_replaced_with_a_later_better_query():
    agent = {"error_type": None, "model_calls": [{
        "finished_after_turn_start_ms": 10.0,
        "response": {"tool_calls": [
            {"name": "search_policy", "arguments": {"query": "missing business type"}},
            {"name": "search_policy", "arguments": {"business_type": "RETURN", "query": "valid"}},
        ]},
    }]}
    rewrite = comparison.first_rewrite(agent, "RETURN")
    assert rewrite["status"] == "INVALID_ARGUMENTS" and rewrite["query"] is None


def test_no_search_call_is_not_fabricated():
    agent = {"error_type": None, "model_calls": [{
        "response": {"tool_calls": [], "text": "请补充申请类型。"},
    }]}
    assert comparison.first_rewrite(agent, "RETURN")["status"] == "NO_SEARCH_CALL"


@pytest.mark.parametrize("group", ["answerable", "no_answer"])
def test_missing_query_keeps_sample_and_never_becomes_correct_rejection(case_set, demo_data, group):
    case = next(case for case in case_set.cases if case.group == group)
    baseline = asyncio.run(comparison.retrieve(case_set, case, demo_data, case.query))
    missing = comparison.missing_query_record(baseline, "AGENT_ERROR")
    assert missing["retrieval_executed"] is False and missing["ranked_ids"] == []
    assert missing["passed"] is False and missing["retrieval_duration_ms"] is None
    if group == "answerable":
        assert all(value == 0 for metric in missing["metrics_at_k"].values() for value in metric.values())
    else:
        summary = comparison.side_summary([{"experimental": missing}], "experimental")
        assert summary["no_answer"]["case_count"] == 1
        assert summary["no_answer"]["correct_no_match_count"] == 0
        assert summary["no_answer"]["unexpected_status_count"] == 1


def test_transport_failure_is_recorded_without_error_body(settings):
    async def server(request):
        raise httpx.ConnectError("unit test connection failure", request=request)

    async def run():
        async with comparison.RecordingClient(transport=httpx.MockTransport(server)) as client:
            with pytest.raises(httpx.ConnectError):
                await client.post("https://example.invalid/v1/chat/completions", json={"model": "unit"},
                                  headers={"Authorization": "Bearer unit-test-key"})
            return client.captures

    captures = asyncio.run(run())
    assert captures[0]["transport_error_type"] == "ConnectError"
    assert captures[0]["response"] is None
    assert "unit-test-key" not in json.dumps(captures)


def test_runtime_fingerprint_omits_credentials_and_covers_current_sources(settings):
    config = comparison.runtime_config(settings)
    assert config["endpoint_host"] == "example.invalid"
    assert "unit-test-key" not in json.dumps(config)
    sources = comparison.source_fingerprints()
    assert "app/agent/prompts.py" in sources and "scripts/evaluate_rag_comparison.py" in sources
    assert "evaluation/rag_e2e_cases.json" in sources


def test_frozen_config_drift_is_rejected(settings, monkeypatch):
    monkeypatch.setattr(comparison, "source_fingerprints", lambda: {"source": "current"})
    manifest = {"sha256": {"source": "current"}, "runtime_config": comparison.runtime_config(settings)}
    comparison.assert_frozen(manifest, settings)
    manifest["sha256"]["source"] = "old"
    with pytest.raises(ValueError, match="发生变化"):
        comparison.assert_frozen(manifest, settings)


def test_independent_test_cannot_switch_freeze_binding(case_set, report_path):
    manifest = {"frozen_at_utc": comparison.FIXED_NOW.isoformat()}
    report_path.write_text(json.dumps(manifest), encoding="utf-8")
    bound = case_set.model_copy(update={
        "frozen_manifest_sha256": comparison.file_sha256(report_path),
        "authoring_started_at": comparison.FIXED_NOW,
    })
    comparison.validate_test_binding(bound, report_path, manifest)
    changed = bound.model_copy(update={"frozen_manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="未绑定"):
        comparison.validate_test_binding(changed, report_path, manifest)


def test_formal_entry_rejects_development_cases_before_requests(settings, monkeypatch):
    monkeypatch.setattr(comparison, "Settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["evaluate_rag_comparison", "--formal", "--runs", "3"])
    with pytest.raises(ValueError, match="50题独立集"):
        comparison.main()


def test_partial_usage_is_unknown_instead_of_zero():
    records = [{"agent": {"model_calls": [
        {"response": {"usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}},
        {"response": None},
    ]}}]
    assert comparison.usage_total(records) == {"input_tokens": None, "output_tokens": None, "total_tokens": None}


@pytest.mark.parametrize("authentication_failure", [False, True])
def test_pair_report_and_fail_fast_preserve_all_attempts(
    settings, case_set, demo_data, report_path, monkeypatch, authentication_failure,
):
    attempts = []

    async def server(request):
        attempts.append(request)
        if authentication_failure:
            return httpx.Response(401, json={"error": "unit-test-key must never be saved"})
        return httpx.Response(200, json=model_reply(
            arguments={"business_type": "RETURN", "query": "退货申请条件"} if len(attempts) == 1 else None,
        ))

    client_class = comparison.RecordingClient
    monkeypatch.setattr(comparison, "RecordingClient", lambda: client_class(transport=httpx.MockTransport(server)))
    selected = case_set.model_copy(update={"cases": case_set.cases[:2] if authentication_failure else case_set.cases[:1]})
    report = asyncio.run(comparison.compare(
        settings, selected, demo_data, runs=1, output=report_path,
        run_metadata={"kind": "unit_test_mock_transport", "llm_called": False},
    ))
    on_disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(on_disk["rounds"][0]["cases"]) == 1
    if authentication_failure:
        assert len(attempts) == 1
        assert report["complete"] is False
        assert report["unrun_case_ids"] == [selected.cases[1].id]
        assert report["rounds"][0]["cases"][0]["experimental"]["status"] == "AGENT_ERROR"
        assert "unit-test-key" not in report_path.read_text(encoding="utf-8")
    else:
        assert len(attempts) == 2 and report["complete"] is True
        assert report["rounds"][0]["summary"]["generated_query_count"] == 1
        assert report["rounds"][0]["summary"]["usage"]["total_tokens"] == 30
        assert comparison.recompute_report(report)["matches_recorded_summary"] is True


def test_pending_independent_data_can_be_validated_without_running_retrieval(case_set, monkeypatch):
    pending = case_set.model_copy(update={"split": "test", "annotation_status": "independent_ai_pending_user_review"})
    monkeypatch.setattr(retrieval_evaluation, "load_cases", lambda *args, **kwargs: pending)

    def must_not_run(*args, **kwargs):
        raise AssertionError("只校验数据时不应执行检索或要求标记为已审核")

    monkeypatch.setattr(retrieval_evaluation, "require_human_review", must_not_run)
    monkeypatch.setattr(retrieval_evaluation, "evaluate", must_not_run)
    monkeypatch.setattr("sys.argv", ["evaluate_policy_retrieval", "--validate-only"])
    assert retrieval_evaluation.main() == 0
