"""原始查询的BM25/向量/RRF对照；复用现有金标、计分和真实工具函数。"""

from time import perf_counter

IMPORT_STARTED = perf_counter()

import argparse
import asyncio
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import mean, stdev
from typing import Any
from uuid import uuid4

import jieba

from app.agent.tools import execute_tool
from app.config import Settings
from app.data.loader import PROJECT_ROOT, load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
from app.services.hybrid_search import (
    EMBEDDING_MODEL, EMBEDDING_MODEL_PATH, EMBEDDING_QUERY_PREFIX, EMBEDDING_REVISION,
    RetrievalConfig, _get_document_vectors, _get_embedding_model,
    rank_policy_candidates, rank_vector_candidates, reciprocal_rank_fusion,
)
from app.services.policy_search import BM25_B, BM25_K1, BM25_METHOD, POLICY_SEARCH_TOP_K
from scripts.evaluate_policy_retrieval import (
    CURRENT_CASE_FILE, CUTOFFS, METRIC_NAMES, METRIC_PROTOCOL_VERSION, answerable_metrics, evaluate,
    file_sha256, load_cases, rejection_summary, require_human_review, score_at_k,
)
from scripts.evaluate_rag_comparison import (
    RecordingClient, run_recorded_agent, runtime_config as old_runtime_config,
    source_fingerprints as old_source_fingerprints, write_report,
)

IMPORT_DURATION_MS = (perf_counter() - IMPORT_STARTED) * 1000
METHODS = ("bm25", "vector", "hybrid")
HOLDOUT = PROJECT_ROOT / "evaluation/holdout/rag_test_v1.json"
HUMAN_REVIEW = PROJECT_ROOT / "evaluation/holdout/rag_hybrid_human_review_20261129.json"
ORIGINAL_FREEZE = PROJECT_ROOT / "evaluation/rag_freeze_20261129T084051Z_82fe6f90.json"
EXTRA_SOURCES = (
    "app/services/hybrid_search.py", "app/agent/tracing.py",
    "scripts/evaluate_hybrid_retrieval.py", "scripts/test_hybrid_evaluation.py",
    "evaluation/rag_hybrid_protocol_v1.md",
)


def output_path(kind: str) -> Path:
    return PROJECT_ROOT / "evaluation" / f"rag_hybrid_{kind}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.json"


def timings(values: list[float]) -> dict[str, Any]:
    return {"sample_count": len(values), "mean_ms": mean(values) if values else None,
            "p95_ms": sorted(values)[ceil(.95 * len(values)) - 1] if values else None,
            "p95_method": "nearest_rank", "max_ms": max(values) if values else None}


def process_memory() -> dict[str, int] | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("无法取得进程内存计数。")
    return {"working_set_bytes": counters.WorkingSetSize,
            "peak_working_set_bytes": counters.PeakWorkingSetSize,
            "pagefile_bytes": counters.PagefileUsage}


def model_files() -> dict[str, Any]:
    names = ("model_optimized.onnx", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    return {"model": EMBEDDING_MODEL, "repository": "Qdrant/bge-small-zh-v1.5",
            "revision": EMBEDDING_REVISION, "path": EMBEDDING_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "files": {name: {"sha256": file_sha256(EMBEDDING_MODEL_PATH / name),
                             "bytes": (EMBEDDING_MODEL_PATH / name).stat().st_size} for name in names}}


def configuration(config: RetrievalConfig) -> dict[str, Any]:
    return {"retrieval": asdict(config), "final_top_k": config.final_top_k,
            "bm25": {"k1": BM25_K1, "b": BM25_B, "method": BM25_METHOD,
                     "positive_score_only": True, "query_terms_unique": True,
                     "tokenizer": "jieba.lcut + casefold + isalnum"},
            "metric_protocol_version": METRIC_PROTOCOL_VERSION,
            "methods": list(METHODS), "query_rewrite": False, "query_prefix": EMBEDDING_QUERY_PREFIX,
            "document_text": "title + content", "vector_metric": "cosine; normalized float32",
            "tie_break": "candidate_source_order", "providers": ["CPUExecutionProvider"],
            "threads": "onnxruntime_default", "query_vector_cache": False,
            "bm25_index": "process_lru_maxsize8_ordered_snapshot_and_index_configuration", "model": model_files(),
            "versions": {name: version(name) for name in (
                "fastembed", "onnxruntime", "numpy", "bm25s", "jieba", "pydantic", "httpx",
            )}, "python": platform.python_version()}


def fingerprints() -> dict[str, str]:
    return {**old_source_fingerprints(), **{
        name: file_sha256(PROJECT_ROOT / name) for name in EXTRA_SOURCES
    }}


def quality(records: list[dict[str, Any]], cutoffs: tuple[int, ...] = CUTOFFS) -> dict[str, Any]:
    def metrics(rows):
        return answerable_metrics(rows, cutoffs=cutoffs)

    return {
        "case_count": len(records), "answerable": metrics(records),
        "full_answer": metrics([r for r in records if r["case"]["group"] == "answerable"]),
        "partial_answer": metrics([r for r in records if r["case"]["group"] == "partial_answer"]),
        "no_answer": rejection_summary(records, "no_answer"),
        "business_type_boundary": rejection_summary(records, "business_type_boundary"),
        "by_category": {name: {"answerable": metrics([r for r in records if r["case"]["category"] == name]),
                               "no_answer": rejection_summary([r for r in records if r["case"]["category"] == name], "no_answer")}
                        for name in sorted({r["case"]["category"] for r in records})},
        "by_business_type": {name: {"answerable": metrics([r for r in records if r["case"]["business_type"] == name]),
                                    "no_answer": rejection_summary([r for r in records if r["case"]["business_type"] == name], "no_answer")}
                             for name in ("RETURN", "LOGISTICS_EXCEPTION")},
        "by_evidence": {
            "single": metrics([r for r in records if len(r["case"]["evidence_groups"]) == 1]),
            "multiple": metrics([r for r in records if len(r["case"]["evidence_groups"]) > 1]),
            "alternative": metrics([r for r in records if any(
                len(g["acceptable_clause_ids"]) > 1 for g in r["case"]["evidence_groups"])]),
        },
    }


def mean_tree(values: list[Any]) -> Any:
    if isinstance(values[0], dict):
        return {key: mean_tree([value[key] for value in values]) for key in values[0]}
    if all(value == values[0] for value in values):
        return values[0]
    return mean(values)


def integrity(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {"execution_failure_ids": [r["case"]["id"] for r in records if r["status"] not in {"MATCH", "NO_POLICY_MATCH"}],
            "source_failure_ids": [r["case"]["id"] for r in records if not r["citations_match"]],
            "scope_failure_ids": [r["case"]["id"] for r in records if not r["return_scope_matches"]]}


def aggregate(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for method in METHODS:
        batches = [round_["methods"][method]["cases"] for round_ in rounds]
        all_records = [record for batch in batches for record in batch]
        qualities = [quality(batch) for batch in batches]
        result[method] = {
            "quality": mean_tree(qualities),
            "quality_stddev_at_k": {str(k): {name: stdev([
                q["answerable"]["at_k"][str(k)][name] for q in qualities
            ]) if len(qualities) > 1 else None for name in METRIC_NAMES} for k in CUTOFFS},
            "latency": timings([r["retrieval_duration_ms"] for r in all_records]),
            "integrity": integrity(all_records),
            "rankings_identical_across_rounds": all(
                [(r["status"], r["ranked_ids"]) for r in batch] ==
                [(r["status"], r["ranked_ids"]) for r in batches[0]] for batch in batches
            ),
        }
    return result


def paired(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for method in ("vector", "hybrid"):
        result[method + "_minus_bm25"] = {str(k): {} for k in CUTOFFS}
        for k in CUTOFFS:
            for metric in METRIC_NAMES:
                differences = [b["metrics_at_k"][str(k)][metric] - a["metrics_at_k"][str(k)][metric]
                               for round_ in rounds for a, b in zip(
                                   round_["methods"]["bm25"]["cases"], round_["methods"][method]["cases"], strict=True)
                               if a["case"]["answerable"]]
                result[method + "_minus_bm25"][str(k)][metric] = {
                    "mean_delta": mean(differences), "paired_observations": len(differences),
                    "improved": sum(x > 1e-12 for x in differences),
                    "tied": sum(abs(x) <= 1e-12 for x in differences),
                    "declined": sum(x < -1e-12 for x in differences),
                    "counts_include_repeated_rounds": True,
                }
    return result


def prepare(data) -> dict[str, Any]:
    if _get_embedding_model.cache_info().currsize or _get_document_vectors.cache_info().currsize:
        raise ValueError("一次性成本必须在新进程中测量，不能使用已热缓存冒充首次加载。")
    memory_before = process_memory()
    start = perf_counter()
    jieba.initialize()
    tokenizer_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    _get_embedding_model(EMBEDDING_MODEL)
    model_load_ms = (perf_counter() - start) * 1000
    rules = load_project_rules()
    builds, selections = [], []
    for business in ("RETURN", "LOGISTICS_EXCEPTION"):
        selection = select_consultation_candidates(data.policies, rules, business_type=business)
        if selection.status != "READY":
            raise ValueError("知识候选校验失败。")
        selections.append(selection)
        texts = tuple(f"{c.title} {c.content}" for c in selection.candidates)
        start = perf_counter()
        vectors = _get_document_vectors(EMBEDDING_MODEL, texts)
        builds.append({"business_type": business, "document_count": len(texts),
                       "duration_ms": (perf_counter() - start) * 1000,
                       "shape": list(vectors.shape), "matrix_bytes": vectors.nbytes})
    start = perf_counter()
    for selection in selections:
        rank_policy_candidates("售后政策", selection.candidates)
        rank_vector_candidates("售后政策", selection.candidates)
    return {"module_import_ms": IMPORT_DURATION_MS, "jieba_initialization_ms": tokenizer_ms,
            "embedding_model_load_ms": model_load_ms, "download_performed": False,
            "document_vector_builds": builds, "warmup_ms": (perf_counter() - start) * 1000,
            "memory_before": memory_before, "memory_after_prepare": process_memory(),
            "logical_cpu_count": os.cpu_count(), "processor": platform.processor(),
            "timing_scope": "all preparation excluded from normal query latency"}


async def compare(case_set, data, config, runs, report, path) -> None:
    for index in range(runs):
        order = METHODS[index % len(METHODS):] + METHODS[:index % len(METHODS)]
        current = {"round": index + 1, "execution_order": list(order), "methods": {}}
        report["rounds"].append(current)
        for method in order:
            batch = await evaluate(case_set, data, retrieval_method=method, retrieval_config=config)
            current["methods"][method] = batch
            write_report(path, report)
            print(f"Round {index+1}/{runs}: {method} {len(batch['cases'])}/{len(case_set.cases)}", flush=True)
    report["aggregate"] = aggregate(report["rounds"])
    report["paired"] = paired(report["rounds"])
    report["fairness_check"] = all(
        all(record["case"] == rows[0]["case"] and record["candidate_ids"] == rows[0]["candidate_ids"]
            for record in rows)
        for round_ in report["rounds"] for rows in zip(*(
            round_["methods"][method]["cases"] for method in METHODS), strict=True)
    )
    # 默认混合配置必须与真正注册的在线工具逐题一致，不计入三组计时。
    parity = []
    if config == RetrievalConfig():
        for record in report["rounds"][0]["methods"]["hybrid"]["cases"]:
            result = await execute_tool("search_policy", {
                "business_type": record["case"]["business_type"], "query": record["case"]["query"],
            }, current_user_id="user_a", demo_data=data)
            parity.append({"id": record["case"]["id"], "matches": result == record["actual_tool_result"]})
    report["registered_tool_parity"] = parity


def sweep(case_set, data) -> dict[str, Any]:
    """仅开发集：实际计算两路得分，重排参数组合；这些不是在线耗时数据。"""
    if case_set.split != "development":
        raise ValueError("独立测试集禁止参数搜索。")
    rules = load_project_rules()
    components = []
    for case in case_set.cases:
        candidates = select_consultation_candidates(data.policies, rules, business_type=case.business_type).candidates
        bm25 = rank_policy_candidates(case.query, candidates)
        vectors = rank_vector_candidates(case.query, candidates, top_k=len(candidates))
        components.append((case, candidates, bm25, vectors))
    results = []
    for threshold in (None, .45, .55, .65):
        for depth in (5, 10, 20):
            for constant in (10, 60):
                config = RetrievalConfig(depth, constant, threshold)
                records = {method: [] for method in METHODS}
                for case, candidates, bm25, vectors in components:
                    vector = [c for c, score in vectors[:depth] if threshold is None or score >= threshold]
                    hybrid = reciprocal_rank_fusion(candidates, [bm25[:depth], vector], rank_constant=constant)
                    for method, ranking in zip(METHODS, (bm25, vector, hybrid), strict=True):
                        ids = [c.policy_clause_id for c in ranking[:POLICY_SEARCH_TOP_K]]
                        records[method].append({"case": case.model_dump(mode="json"), "ranked_ids": ids,
                                                "status": "MATCH" if ids else "NO_POLICY_MATCH"})
                results.append({"config": asdict(config), "quality": {m: quality(r) for m, r in records.items()}})
    return {"kind": "development_parameter_sweep", "llm_called": False,
            "latency_is_online_measurement": False, "configurations": results,
            "selection": select_configuration(results),
            "components": [{"case": case.model_dump(mode="json"),
                            "candidate_ids": [c.policy_clause_id for c in candidates],
                            "bm25_ids": [c.policy_clause_id for c in bm25],
                            "vector_ranking": [{"clause_id": c.policy_clause_id, "score": score} for c, score in vectors]}
                           for case, candidates, bm25, vectors in components]}


def select_configuration(results: list[dict[str, Any]]) -> dict[str, Any]:
    """执行实验前记录的选择顺序，不使用独立题结果。"""
    eligible = [row for row in results if row["quality"]["hybrid"]["no_answer"]["false_match_rate"]
                <= row["quality"]["bm25"]["no_answer"]["false_match_rate"]]
    if not eligible:
        raise ValueError("没有满足无答案误召回约束的开发配置，不能自动选择。")

    def key(row):
        quality_ = row["quality"]["hybrid"]["answerable"]["at_k"]
        config_ = row["config"]
        original = {"recall_top_k": 10, "rrf_k": 60, "vector_min_score": None}
        threshold = config_["vector_min_score"]
        return (quality_["3"]["complete_evidence"], quality_["3"]["evidence_recall"],
                quality_["3"]["mrr"], quality_["1"]["hit_rate"], config_ == original,
                -(threshold if threshold is not None else -1), -config_["recall_top_k"], config_["rrf_k"] == 60)

    selected = max(eligible, key=key)
    return {"config": selected["config"], "eligible_count": len(eligible),
            "selection_key": list(key(selected)),
            "protocol": "evaluation/rag_hybrid_protocol_v1.md section 公平条件与验收 item 6",
            "used_split": "development", "holdout_used": False}


def freeze(path: Path, config: RetrievalConfig) -> None:
    event = json.loads(HUMAN_REVIEW.read_text(encoding="utf-8"))
    original = json.loads(ORIGINAL_FREEZE.read_text(encoding="utf-8"))
    if (event["reviewed_sha256"] != file_sha256(HOLDOUT)
        or event["original_authoring_manifest_sha256"] != file_sha256(ORIGINAL_FREEZE)
        or not event["user_attested_not_used_for_tuning"] or event["questions_or_gold_changed"]):
        raise ValueError("独立集人工审核或原出题冻结链不一致。")
    for name in ("fixtures/policies.json", "knowledge_base/project_rules.json"):
        if file_sha256(PROJECT_ROOT / name) != original["sha256"][name]:
            raise ValueError("独立出题后语料改变，需要重新审核金标。")
    agent_config = old_runtime_config(Settings())
    agent_config.pop("retrieval_config")
    write_report(path, {"frozen_at_utc": datetime.now(UTC).isoformat(),
                        "kind": "raw_query_three_way_hybrid_v1", "sha256": fingerprints(),
                        "configuration": configuration(config), "agent_configuration": agent_config,
                        "test_dataset_sha256": file_sha256(HOLDOUT),
                        "test_review_sha256": file_sha256(HUMAN_REVIEW),
                        "original_authoring_manifest_sha256": file_sha256(ORIGINAL_FREEZE),
                        "test_case_count": 50, "formal_runs": 3,
                        "note": "旧出题链保持原样；主开发AI未读取测试题或金标，新清单只绑定审核后的文件指纹。"}, create=True)


def assert_frozen(manifest, config) -> None:
    if (manifest["kind"] != "raw_query_three_way_hybrid_v1" or manifest["sha256"] != fingerprints()
        or manifest["configuration"] != configuration(config)
        or manifest["test_dataset_sha256"] != file_sha256(HOLDOUT)
        or manifest["test_review_sha256"] != file_sha256(HUMAN_REVIEW)
        or manifest["original_authoring_manifest_sha256"] != file_sha256(ORIGINAL_FREEZE)):
        raise ValueError("冻结的代码、模型文件、配置、测试集或审核记录已改变。")


async def end_to_end(report, data, cases, path) -> None:
    plan = json.loads((PROJECT_ROOT / "evaluation/rag_e2e_cases.json").read_text(encoding="utf-8"))
    development = {c.id: c for c in cases.cases}
    settings = Settings()
    report["agent_configuration"] = old_runtime_config(settings)
    report["agent_configuration"].pop("retrieval_config")
    report["end_to_end"] = []
    async with RecordingClient() as client:
        for item in plan["cases"]:
            case = development.get(item.get("development_case_id"))
            query = case.query if case else item["query"]
            business = case.business_type if case else item["business_type"]
            agent = await run_recorded_agent(client, settings, query, business, data)
            proposed = {call["call_id"]: call["arguments"]
                        for capture in agent["model_calls"] if capture["response"]
                        for call in capture["response"]["tool_calls"] if call["name"] == "search_policy"}
            results = {result["call_id"]: result["result"] for result in agent["tool_results"]}
            original_hash = sha256(json.dumps(query, ensure_ascii=True).encode("ascii")).hexdigest()
            actual = []
            for call in agent["trace"]["tool_calls"]:
                if call["tool_name"] != "search_policy":
                    continue
                bound = call["arguments_summary"]["fields"].get("query", {}).get("sha256") == original_hash
                result = results.get(call["call_id"], {})
                actual.append({"call_id": call["call_id"], "proposed_arguments": proposed.get(call["call_id"]),
                               "effective_query": query if bound else None, "query_bound_to_original": bound,
                               "status": call["status"], "error_code": call["error_code"],
                               "returned_ids": [c["policy_clause_id"] for c in result.get("data", {}).get("matches", [])]})
            report["end_to_end"].append({**item, "query": query, "business_type": business,
                                        "search_calls": actual, "agent": agent,
                                        "review_status": "pending_development_ai_review"})
            report["run"]["llm_called"] = bool(client.captures)
            write_report(path, report)
            print(f"E2E {item['id']}: {agent['status']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CURRENT_CASE_FILE)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--e2e", action="store_true")
    parser.add_argument("--recompute", type=Path)
    args = parser.parse_args()
    if args.recompute:
        report = json.loads(args.recompute.read_text(encoding="utf-8"))
        if not report.get("complete") or not report.get("inputs_unchanged"):
            raise ValueError("不完整或输入变动的报告不能重算为完整结论。")
        matches = aggregate(report["rounds"]) == report["aggregate"] and paired(report["rounds"]) == report["paired"]
        print(json.dumps({"matches_recorded_summary": matches, "llm_called": False}))
        return int(not matches)
    if args.runs < 1 or sum((args.freeze, args.formal, args.sweep, args.e2e)) > 1:
        raise ValueError("模式互斥且轮数必须为正整数。")
    case_file = args.cases.resolve()
    if not case_file.is_relative_to(PROJECT_ROOT):
        raise ValueError("数据集必须位于项目内。")
    if not args.formal and case_file != CURRENT_CASE_FILE:
        raise ValueError("非正式模式只能使用固定40题开发集。")
    config = RetrievalConfig()
    if args.formal:
        if args.manifest is None or args.runs != 3 or case_file != HOLDOUT:
            raise ValueError("正式实验需要冻结清单、固定50题独立集及3轮。")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        # 先校验冻结指纹，再加载测试数据；保持开发调优阶段盲态。
        assert_frozen(manifest, config)
    data = load_demo_data()
    case_set = load_cases(data, case_file)
    require_human_review(case_set, load_project_rules())
    if args.formal:
        original = json.loads(ORIGINAL_FREEZE.read_text(encoding="utf-8"))
        if (case_set.split != "test" or len(case_set.cases) != 50
            or case_set.frozen_manifest_sha256 != manifest["original_authoring_manifest_sha256"]
            or case_set.authoring_started_at < datetime.fromisoformat(original["frozen_at_utc"])):
            raise ValueError("独立出题时间、原出题冻结链或测试规模不一致。")
    elif case_set.split != "development":
        raise ValueError("开发模式不能使用独立集。")
    kind = "freeze" if args.freeze else "formal" if args.formal else "sweep" if args.sweep else "e2e" if args.e2e else "development"
    path = output_path(kind)
    if args.freeze:
        freeze(path, config)
        print(f"Manifest: {path.relative_to(PROJECT_ROOT).as_posix()}")
        return 0
    sources, run_config = fingerprints(), configuration(config)
    report = {"complete": False, "inputs_unchanged": False, "rounds": [],
              "run": {"kind": kind, "started_at_utc": datetime.now(UTC).isoformat(),
                      "case_file": case_file.relative_to(PROJECT_ROOT).as_posix(),
                      "dataset_sha256": file_sha256(case_file), "split": case_set.split,
                      "annotation_status": case_set.annotation_status, "unique_question_count": len(case_set.cases),
                      "dataset_version": case_set.dataset_version,
                      "corpus_clause_count": len(data.policies.clauses) + len(load_project_rules().rules),
                      "runs": 1 if args.e2e or args.sweep else args.runs,
                      "llm_called": False, "configuration": run_config,
                      "sha256": sources, "manifest": str(args.manifest) if args.manifest else None}}
    write_report(path, report, create=True)
    print(f"Report: {path.relative_to(PROJECT_ROOT).as_posix()}", flush=True)
    try:
        report["preparation"] = prepare(data)
        if args.sweep:
            report["sweep"] = sweep(case_set, data)
        elif args.e2e:
            asyncio.run(end_to_end(report, data, case_set, path))
            report["run"]["llm_called"] = any(c["agent"]["model_calls"] for c in report["end_to_end"])
        else:
            asyncio.run(compare(case_set, data, config, args.runs, report, path))
        report["inputs_unchanged"] = (
            sources == fingerprints() and run_config == configuration(config)
            and report["run"]["dataset_sha256"] == file_sha256(case_file))
        report["memory_after_run"] = process_memory()
        report["complete"] = True
    except Exception as error:
        report["error_type"] = type(error).__name__
        write_report(path, report)
        raise
    write_report(path, report)
    if report["rounds"]:
        print(json.dumps({m: {"answerable": r["quality"]["answerable"],
                             "no_answer": r["quality"]["no_answer"], "latency": r["latency"]}
                          for m, r in report["aggregate"].items()}, ensure_ascii=False, indent=2))
    valid = report["inputs_unchanged"] and not any(
        any(r["integrity"].values()) for r in report.get("aggregate", {}).values())
    valid = valid and all(item["matches"] for item in report.get("registered_tool_parity", []))
    valid = valid and report.get("fairness_check", True)
    valid = valid and all(item["agent"]["status"] == "SUCCEEDED" for item in report.get("end_to_end", []))
    if args.formal:
        assert_frozen(manifest, config)
    return int(not valid)


if __name__ == "__main__":
    raise SystemExit(main())
