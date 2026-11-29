"""复用真实Agent采集检索查询，在同一BM25条件下配对评测；不包含改写提示词。"""

import argparse
import asyncio
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean, median, stdev
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from pydantic import ValidationError

from app.agent.aftersales_turn import AFTERSALES_TOOL
from app.agent.conversation import ConversationState
from app.agent.model_client import parse_model_response
from app.agent.prompts import ORDER_QUERY_SYSTEM_PROMPT
from app.agent.runtime import run_agent_turn
from app.agent.tools import SearchPolicyArgs, get_tool_definitions
from app.agent.tracing import TurnTrace
from app.config import Settings
from app.data.loader import PROJECT_ROOT, DemoData, load_demo_data
from app.data.project_rules import load_project_rules
from app.services.policy_search import BM25_B, BM25_K1, BM25_METHOD, POLICY_SEARCH_TOP_K
from scripts.evaluate_policy_retrieval import (
    CUTOFFS, CURRENT_CASE_FILE, METRIC_NAMES, METRIC_PROTOCOL_VERSION, RetrievalCase, RetrievalCaseSet,
    answerable_metrics, evaluate, file_sha256, load_cases, rejection_summary,
    require_human_review, score_at_k, validate_corpus_evidence,
)


FIXED_NOW = datetime.fromisoformat("2026-11-05T12:00:00+08:00")
FORMAL_RUNS = 3
CONTEXT = {
    "RETURN": "我想咨询退货相关政策。",
    "LOGISTICS_EXCEPTION": "我想咨询物流异常相关政策。",
}
SOURCE_FILES = (
    "app/agent/aftersales_turn.py", "app/agent/clarification.py", "app/agent/conversation.py",
    "app/agent/model_client.py", "app/agent/order_selection.py", "app/agent/prompts.py",
    "app/agent/runtime.py", "app/agent/tools.py", "app/agent/tracing.py", "app/config.py",
    "app/data/loader.py", "app/data/project_rules.py", "app/services/consultation_search.py",
    "app/services/policy_search.py", "app/services/eligibility.py", "app/services/proposal.py",
    "fixtures/users.json", "fixtures/orders.json", "fixtures/logistics.json", "fixtures/policies.json",
    "knowledge_base/project_rules.json", "evaluation/rag_dev_cases_v3.json",
    "evaluation/rag_dev_cases_v2.json", "evaluation/rag_evaluation_protocol.md",
    "evaluation/rag_e2e_cases.json", "requirements.txt", "scripts/check_policy_search.py",
    "evaluation/rag_test_schema.json", "evaluation/rag_independent_test_brief.md",
    "scripts/evaluate_policy_retrieval.py", "scripts/evaluate_rag_comparison.py",
)


def json_hash(value: Any) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def runtime_config(settings: Settings) -> dict[str, Any]:
    return {
        "requested_model": settings.model_name,
        "endpoint_host": urlsplit(str(settings.model_base_url)).hostname,
        "endpoint_sha256": sha256(str(settings.model_base_url).encode("utf-8")).hexdigest(),
        "max_model_calls": settings.max_model_calls, "max_tool_calls": settings.max_tool_calls,
        "max_turn_seconds": settings.max_turn_seconds,
        "sampling_parameters": {"temperature": "provider_default", "top_p": "provider_default", "seed": "not_set"},
        "thinking": {"type": "disabled"}, "tool_choice": "auto",
        "business_context": CONTEXT, "fixed_business_time": FIXED_NOW.isoformat(),
        "metric_protocol_version": METRIC_PROTOCOL_VERSION,
        "retrieval_config": {"top_k": POLICY_SEARCH_TOP_K, "k1": BM25_K1, "b": BM25_B,
                             "method": BM25_METHOD, "positive_score_only": True,
                             "tokenizer": "jieba.lcut + casefold + isalnum",
                             "query_terms_unique": True, "document_text": "title + content",
                             "tie_break": "candidate_source_order"},
        "system_prompt_sha256": sha256(ORDER_QUERY_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "tool_definitions_sha256": json_hash([*get_tool_definitions(), AFTERSALES_TOOL]),
        "runtime": {"python": platform.python_version(), "httpx": version("httpx"),
                    "bm25s": version("bm25s"), "jieba": version("jieba"),
                    "numpy": version("numpy"), "pydantic": version("pydantic")},
    }


def source_fingerprints() -> dict[str, str]:
    evidence_files = validate_corpus_evidence(load_project_rules())
    return {name: file_sha256(PROJECT_ROOT / name) for name in dict.fromkeys((*SOURCE_FILES, *evidence_files))}


def assert_frozen(manifest: dict[str, Any], settings: Settings) -> None:
    if manifest["sha256"] != source_fingerprints() or manifest["runtime_config"] != runtime_config(settings):
        raise ValueError("冻结后的代码、语料、协议或运行配置发生变化，禁止按同一正式实验运行。")


def validate_test_binding(case_set: RetrievalCaseSet, manifest_path: Path, manifest: dict[str, Any]) -> None:
    if (
        case_set.frozen_manifest_sha256 != file_sha256(manifest_path)
        or case_set.authoring_started_at is None
        or case_set.authoring_started_at < datetime.fromisoformat(manifest["frozen_at_utc"])
    ):
        raise ValueError("独立测试集未绑定出题前的冻结清单，不能临时更换冻结版本。")


class RecordingClient(httpx.AsyncClient):
    """原样发送真实HTTP请求；只留模型消息与响应，永不保存请求头和凭据。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.captures: list[dict[str, Any]] = []

    async def post(self, url: Any, **kwargs: Any) -> httpx.Response:
        payload = kwargs.get("json", {})
        record: dict[str, Any] = {
            "started_at_utc": datetime.now(UTC).isoformat(),
            "request": deepcopy({key: payload[key] for key in (
                "model", "messages", "stream", "thinking", "tool_choice", "temperature", "top_p", "seed",
            ) if key in payload}),
            "tools_sha256": json_hash(payload.get("tools", [])),
            "response": None,
        }
        self.captures.append(record)
        started = perf_counter()
        try:
            response = await super().post(url, **kwargs)
            record["http_status"] = response.status_code
            if response.is_success:
                try:
                    record["response"] = parse_model_response(response.json()).model_dump(mode="json")
                except (ValueError, TypeError) as error:
                    record["response_parse_error_type"] = type(error).__name__
            return response
        except Exception as error:
            record["transport_error_type"] = type(error).__name__
            raise
        finally:
            record["duration_ms"] = round((perf_counter() - started) * 1000, 3)
            record["_finished_clock"] = perf_counter()


def confirmed_history(business_type: str | None) -> list[dict[str, Any]]:
    if business_type is None:
        return []
    return [{"role": "user", "content": CONTEXT[business_type]},
            {"role": "assistant", "content": "请说明你想咨询的问题。"}]


async def run_recorded_agent(
    client: RecordingClient, settings: Settings, query: str,
    business_type: str | None, demo_data: DemoData,
) -> dict[str, Any]:
    conversation = ConversationState.create("user_a")
    conversation.messages.extend(confirmed_history(business_type))
    trace = TurnTrace.start(model_name=settings.model_name, system_prompt=ORDER_QUERY_SYSTEM_PROMPT)
    first_capture = len(client.captures)
    started = perf_counter()
    reply = None
    failure = None
    try:
        reply = await run_agent_turn(
            client, settings, query, current_user_id="user_a", demo_data=demo_data,
            conversation=conversation, trace=trace, now=FIXED_NOW,
        )
    except Exception as error:
        failure = type(error).__name__
        trace.finish(error)
    else:
        trace.finish()
    captures = deepcopy(client.captures[first_capture:])
    for capture in captures:
        capture["finished_after_turn_start_ms"] = round((capture.pop("_finished_clock") - started) * 1000, 3)
    calls = [call for capture in captures if capture["response"]
             for call in capture["response"]["tool_calls"]]
    call_names = {call["call_id"]: call["name"] for call in calls}
    results = {}
    messages = [message for capture in captures for message in capture["request"].get("messages", [])]
    for message in [*messages, *conversation.messages]:
        if message.get("role") == "tool":
            call_id = message["tool_call_id"]
            results[call_id] = {
                "call_id": call_id, "tool_name": call_names.get(call_id),
                "result": json.loads(message["content"]),
            }
    return {
        "status": "FAILED" if failure else "SUCCEEDED", "error_type": failure, "reply": reply,
        "history": confirmed_history(business_type), "duration_ms": trace.duration_ms,
        "trace": trace.model_dump(mode="json"), "model_calls": captures,
        "tool_results": list(results.values()),
    }


def first_rewrite(agent: dict[str, Any], fixed_business_type: str) -> dict[str, Any]:
    for capture in agent["model_calls"]:
        if not capture["response"]:
            continue
        for call in capture["response"]["tool_calls"]:
            if call["name"] != "search_policy":
                continue
            original_arguments = call["arguments"]
            try:
                params = SearchPolicyArgs.model_validate(original_arguments)
            except ValidationError:
                return {"status": "INVALID_ARGUMENTS", "arguments": original_arguments,
                        "query": None, "generation_duration_ms": capture["finished_after_turn_start_ms"]}
            return {
                "status": "GENERATED", "arguments": original_arguments, "query": params.query,
                "actual_model_query": original_arguments["query"],
                "generated_business_type": params.business_type,
                "matches_fixed_filter": params.business_type == fixed_business_type,
                "call_id": call["call_id"],
                "generation_duration_ms": capture["finished_after_turn_start_ms"],
                "semantic_review": "pending_ai_review",
            }
    return {"status": "AGENT_ERROR" if agent["error_type"] else "NO_SEARCH_CALL",
            "query": None, "generation_duration_ms": None}


def missing_query_record(baseline: dict[str, Any], status: str) -> dict[str, Any]:
    record = deepcopy(baseline)
    case = record["case"]
    record.update(
        ranked_ids=[], ranking=[], status=status, passed=False, actual_tool_result=None,
        retrieval_duration_ms=None, retrieval_executed=False,
        citations_match=True, return_scope_matches=True,
        metrics_at_k={str(k): score_at_k(
            case["relevant_clause_ids"], [], k,
            [group["acceptable_clause_ids"] for group in case["evidence_groups"]],
        ) for k in CUTOFFS} if case["answerable"] else None,
    )
    return record


async def retrieve(
    case_set: RetrievalCaseSet, case: RetrievalCase, demo_data: DemoData, query: str,
) -> dict[str, Any]:
    # 金标和业务过滤固定，仅替换发给同一个注册工具的query。
    replay = case.model_copy(update={"query": query})
    result = await evaluate(case_set.model_copy(update={"cases": [replay]}), demo_data)
    record = result["cases"][0]
    record["case"] = case.model_dump(mode="json")
    record["retrieval_query"] = query
    record["retrieval_executed"] = True
    return record


def usage_total(records: list[dict[str, Any]]) -> dict[str, int | None]:
    calls = [call for record in records for call in record["agent"]["model_calls"]]
    result = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        values = [(call.get("response") or {}).get("usage") or {} for call in calls]
        result[field] = sum(value[field] for value in values) if values and all(
            value.get(field) is not None for value in values
        ) else None
    return result


def side_summary(records: list[dict[str, Any]], side: str) -> dict[str, Any]:
    retrieved = [record[side] for record in records]
    return {
        "answerable": answerable_metrics(retrieved),
        "no_answer": rejection_summary(retrieved, "no_answer"),
        "business_type_boundary": rejection_summary(retrieved, "business_type_boundary"),
        "multiple_required_evidence": answerable_metrics([
            record for record in retrieved if len(record["case"]["evidence_groups"]) > 1
        ]),
        "partial_answer": answerable_metrics([
            record for record in retrieved if record["case"]["group"] == "partial_answer"
        ]),
        "retrieval_not_executed_count": sum(not record["retrieval_executed"] for record in retrieved),
        "no_search_call_case_ids": [record["case"]["id"] for record in retrieved
                                    if record["status"] == "NO_SEARCH_CALL"],
        "execution_failure_case_ids": [record["case"]["id"] for record in retrieved
                                       if record["status"] not in {"MATCH", "NO_POLICY_MATCH", "NO_SEARCH_CALL"}],
        "integrity_failure_case_ids": [record["case"]["id"] for record in retrieved
                                       if not record["citations_match"] or not record["return_scope_matches"]],
    }


def paired_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    changes = {}
    for k in CUTOFFS:
        changes[str(k)] = {}
        for name in METRIC_NAMES:
            buckets: dict[str, list[str]] = {"improved": [], "unchanged": [], "declined": []}
            for record in records:
                if not record["case"]["answerable"]:
                    continue
                delta = record["experimental"]["metrics_at_k"][str(k)][name] - record["baseline"]["metrics_at_k"][str(k)][name]
                category = "improved" if delta > 1e-12 else "declined" if delta < -1e-12 else "unchanged"
                buckets[category].append(record["case"]["id"])
            changes[str(k)][name] = buckets
    latencies = [record["rewrite"]["generation_duration_ms"] for record in records
                 if record["rewrite"]["generation_duration_ms"] is not None]
    return {
        "case_count": len(records), "baseline": side_summary(records, "baseline"),
        "experimental": side_summary(records, "experimental"), "paired_changes": changes,
        "generated_query_count": sum(record["rewrite"]["status"] == "GENERATED" for record in records),
        "agent_failure_case_ids": [record["case"]["id"] for record in records if record["agent"]["error_type"]],
        "different_filter_case_ids": [record["case"]["id"] for record in records
                                      if record["rewrite"].get("matches_fixed_filter") is False],
        "query_generation_median_ms": median(latencies) if latencies else None,
        "model_request_count": sum(len(record["agent"]["model_calls"]) for record in records),
        "usage": usage_total(records),
    }


def write_report(path: Path, report: dict[str, Any], *, create: bool = False) -> None:
    with path.open("x" if create else "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def aggregate_rounds(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for side in ("baseline", "experimental"):
        result[side] = {}
        for k in CUTOFFS:
            result[side][str(k)] = {}
            for name in METRIC_NAMES:
                values = [round_["summary"][side]["answerable"]["at_k"][str(k)][name] for round_ in rounds]
                result[side][str(k)][name] = {
                    "mean": mean(values) if values and all(value is not None for value in values) else None,
                    "sample_stddev": stdev(values) if len(values) > 1 and all(value is not None for value in values) else None,
                }
    return result


def recompute_report(report: dict[str, Any]) -> dict[str, Any]:
    if not report["complete"]:
        raise ValueError("不完整运行不能重算为完整量化结论。")
    rounds = [{"summary": paired_summary(round_["cases"])} for round_ in report["rounds"]]
    aggregate = aggregate_rounds(rounds)
    return {"llm_called": False, "aggregate": aggregate,
            "matches_recorded_summary": all(
                recomputed["summary"] == original["summary"]
                for recomputed, original in zip(rounds, report["rounds"], strict=True)
            ) and aggregate == report["aggregate"]}


async def compare(
    settings: Settings, case_set: RetrievalCaseSet, demo_data: DemoData,
    *, runs: int, output: Path, run_metadata: dict[str, Any],
) -> dict[str, Any]:
    report: dict[str, Any] = {"run": run_metadata, "complete": False, "rounds": []}
    write_report(output, report, create=True)
    async with RecordingClient() as client:
        for round_number in range(1, runs + 1):
            current: dict[str, Any] = {"round": round_number, "cases": []}
            report["rounds"].append(current)
            for index, case in enumerate(case_set.cases, 1):
                baseline = await retrieve(case_set, case, demo_data, case.query)
                agent = await run_recorded_agent(client, settings, case.query, case.business_type, demo_data)
                rewrite = first_rewrite(agent, case.business_type)
                if rewrite["query"] is not None:
                    experimental = await retrieve(case_set, case, demo_data, rewrite["query"])
                else:
                    experimental = missing_query_record(baseline, rewrite["status"])
                delta = {str(k): {
                    name: experimental["metrics_at_k"][str(k)][name] - baseline["metrics_at_k"][str(k)][name]
                    for name in METRIC_NAMES
                } for k in CUTOFFS} if case.answerable else None
                current["cases"].append({
                    "case": case.model_dump(mode="json"), "baseline": baseline,
                    "experimental": experimental, "rewrite": rewrite, "agent": agent,
                    "delta_at_k": delta,
                    "experimental_retrieval_path_ms": (
                        rewrite["generation_duration_ms"] + experimental["retrieval_duration_ms"]
                    ) if rewrite["query"] is not None else None,
                })
                report["run"]["llm_called"] = report["run"].get("llm_called", False) or any(
                    call["response"] is not None for call in agent["model_calls"]
                )
                write_report(output, report)
                print(f"Round {round_number}/{runs}: {index}/{len(case_set.cases)} {case.id} rewrite={rewrite['status']} agent={agent['status']}", flush=True)
                if agent["error_type"] in {"ModelAuthenticationError", "ModelRequestError"} or (
                    index == 1 and agent["error_type"] in {"ModelRetryableError", "ModelTimeoutError"}
                ):
                    report["stopped_reason"] = agent["error_type"]
                    report["unrun_case_ids"] = [remaining.id for remaining in case_set.cases[index:]]
                    write_report(output, report)
                    return report
            current["summary"] = paired_summary(current["cases"])
    report["complete"] = True
    report["aggregate"] = aggregate_rounds(report["rounds"])
    return report


async def add_e2e(
    report: dict[str, Any], settings: Settings, demo_data: DemoData,
) -> None:
    plan = json.loads((PROJECT_ROOT / "evaluation/rag_e2e_cases.json").read_text(encoding="utf-8"))
    development_records = {record["case"]["id"]: record for record in report["rounds"][0]["cases"]}
    results = []
    async with RecordingClient() as client:
        for case in plan["cases"]:
            if "development_case_id" in case:
                original = development_records[case["development_case_id"]]
                query, agent = original["case"]["query"], original["agent"]
            else:
                query = case["query"]
                agent = await run_recorded_agent(client, settings, query, case["business_type"], demo_data)
            results.append({"id": case["id"], "query": query, "checks": case["checks"],
                            "reused_development_record": "development_case_id" in case,
                            "development_case_id": case.get("development_case_id"),
                            "expected_clause_groups": case["expected_clause_groups"], "agent": agent,
                            "answer_review_status": "pending_ai_review"})
    report["end_to_end"] = {
        "split": "development_e2e", "case_count": len(results), "cases": results,
        "additional_model_request_count": sum(len(case["agent"]["model_calls"]) for case in results
                                              if not case["reused_development_record"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CURRENT_CASE_FILE)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--e2e", action="store_true", help="复用开发集完整Agent记录，并补跑固定代表场景。")
    parser.add_argument("--freeze", action="store_true", help="只冻结文件与配置，不调用LLM。")
    parser.add_argument("--formal", action="store_true", help="固定50题独立集、三轮及已冻结实现。")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--recompute", type=Path, help="只从留档结果重算指标，不加载模型凭据或调用LLM。")
    args = parser.parse_args()
    if args.recompute is not None:
        path = args.recompute.resolve()
        if not path.is_relative_to(PROJECT_ROOT):
            raise ValueError("留档报告必须位于当前项目内。")
        result = recompute_report(json.loads(path.read_text(encoding="utf-8")))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(not result["matches_recorded_summary"])
    if args.runs < 1:
        raise ValueError("运行轮数必须为正整数。")
    case_file = args.cases.resolve()
    if not case_file.is_relative_to(PROJECT_ROOT):
        raise ValueError("数据集必须位于当前项目内。")
    demo_data = load_demo_data()
    case_set = load_cases(demo_data, case_file)
    require_human_review(case_set, load_project_rules())
    settings = Settings()
    config, fingerprints = runtime_config(settings), source_fingerprints()
    started_at = datetime.now(UTC)
    if args.freeze:
        if case_set.split != "development" or args.formal:
            raise ValueError("必须在独立出题前从开发集冻结实现，不能用测试集重新冻结。")
        manifest_path = PROJECT_ROOT / "evaluation" / f"rag_freeze_{started_at:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.json"
        write_report(manifest_path, {"frozen_at_utc": started_at.isoformat(), "sha256": fingerprints,
                                     "runtime_config": config, "formal_runs": FORMAL_RUNS,
                                     "test_case_count": 50, "independent_test_created": False}, create=True)
        print(f"Manifest: {manifest_path.relative_to(PROJECT_ROOT).as_posix()}")
        return 0
    if args.formal:
        if case_set.split != "test" or len(case_set.cases) != 50 or args.runs != FORMAL_RUNS or args.manifest is None or args.e2e:
            raise ValueError("正式对照必须使用已审核的50题独立集、3轮、冻结清单，端到端另列。")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        assert_frozen(manifest, settings)
        validate_test_binding(case_set, args.manifest, manifest)
    elif case_set.split != "development":
        raise ValueError("独立测试集必须通过--formal和冻结清单运行。")
    output = PROJECT_ROOT / "evaluation" / f"rag_comparison_{started_at:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.json"
    metadata = {
        "started_at_utc": started_at.isoformat(), "kind": "formal_test" if args.formal else "development_trial",
        "llm_called": False, "dataset_version": case_set.dataset_version,
        "dataset_sha256": file_sha256(case_file), "case_file": case_file.relative_to(PROJECT_ROOT).as_posix(),
        "case_count": len(case_set.cases), "runs": args.runs, "sha256": fingerprints,
        "split": case_set.split, "annotation_status": case_set.annotation_status,
        "corpus_version": case_set.corpus_version, "policy_version": case_set.policy_version,
        "corpus_clause_count": len(demo_data.policies.clauses) + len(load_project_rules().rules),
        "runtime_config": config, "system_prompt": ORDER_QUERY_SYSTEM_PROMPT,
        "tool_definitions": [*get_tool_definitions(), AFTERSALES_TOOL],
        "manifest": args.manifest.as_posix() if args.manifest else None,
        "limitations": [
            "主对照固定业务过滤，仅重放真实Agent首次提出的search_policy查询；实际路由及完整回答另列。",
            "两组共享已确认业务类型的信息，Agent通过记录的普通对话历史获得该信息，未增加改写提示词。",
            "未生成查询的有依据题按零分保留，不能把未调用或故障当作正确无命中/正确拒答。",
            "条款Recall与证据组Recall的分母不同；完整覆盖可用证据不代表部分有答案题全部可回答。",
            "模型采样使用现有客户端的供应商默认值，服务没有返回固定版本时不可保证再次请求的文本一致。",
            "模型实际返回的文本、工具参数和用量留档；离线重算不调用LLM，不可冒充新的真实调用。",
            "端到端仅为开发代表场景，不能替代独立测试或数据库、页面验收。",
        ],
    }
    async def run() -> dict[str, Any]:
        report = await compare(settings, case_set, demo_data, runs=args.runs, output=output, run_metadata=metadata)
        if args.e2e and report["complete"]:
            await add_e2e(report, settings, demo_data)
        return report
    report = asyncio.run(run())
    report["run"]["llm_called"] = any(call["response"] is not None
        for round_ in report["rounds"] for case in round_["cases"] for call in case["agent"]["model_calls"])
    report["inputs_unchanged"] = (fingerprints == source_fingerprints()
                                  and metadata["dataset_sha256"] == file_sha256(case_file)
                                  and config == runtime_config(Settings()))
    write_report(output, report)
    print(f"Report: {output.relative_to(PROJECT_ROOT).as_posix()}")
    if report["complete"]:
        print(json.dumps({"complete": True, "inputs_unchanged": report["inputs_unchanged"],
                          "aggregate": report["aggregate"]}, ensure_ascii=False, indent=2))
    return int(not report["complete"] or not report["inputs_unchanged"])


if __name__ == "__main__":
    raise SystemExit(main())
