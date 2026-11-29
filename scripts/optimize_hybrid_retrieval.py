"""最后一轮检索优化：缓存消融、有限开发实验及冻结后的公平对照。"""

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
import importlib.util
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import app.agent.tools as tools
import app.services.hybrid_search as hybrid
import app.services.policy_search as policy
from app.data.loader import PROJECT_ROOT, load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
from scripts.evaluate_hybrid_retrieval import (
    configuration, fingerprints, integrity, mean_tree, output_path, prepare, process_memory, quality, timings,
)
from scripts.evaluate_policy_retrieval import (
    CURRENT_CASE_FILE, evaluate, file_sha256, load_cases, require_human_review, score_at_k,
)
from scripts.evaluate_rag_comparison import write_report


BASELINE = PROJECT_ROOT / "evaluation/baselines/rag_hybrid_v1_20261129"
SUPPLEMENTAL = PROJECT_ROOT / "evaluation/rag_optimization_extra_dev_v1.json"
CUTOFFS = (1, 3, 5)
INDEPENDENT_DIR = PROJECT_ROOT / "evaluation/holdout/rag_optimization_test_v2"


def baseline_modules():
    snapshot = json.loads((BASELINE / "snapshot.json").read_text(encoding="utf-8"))
    if any(file_sha256(BASELINE / name) != digest for name, digest in snapshot["files"].items()):
        raise ValueError("旧基线快照已改变。")
    modules = []
    for name in ("policy_search", "hybrid_search"):
        module_name = "_frozen_rag_" + name
        spec = importlib.util.spec_from_file_location(module_name, BASELINE / f"app/services/{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    old_policy, old_hybrid = modules
    old_hybrid.rank_policy_candidates = old_policy.rank_policy_candidates
    # Embedding实现与模型未调整，复用同一模型/文档矩阵，避免重复加载影响对照。
    old_hybrid._get_embedding_model = hybrid._get_embedding_model
    old_hybrid._get_document_vectors = hybrid._get_document_vectors
    return old_policy, old_hybrid


@contextmanager
def baseline_tools(modules):
    old_policy, old_hybrid = modules
    current = tools.rank_policy_candidates, tools.rank_hybrid_candidates
    tools.rank_policy_candidates = old_policy.rank_policy_candidates
    def frozen_hybrid(query, candidates, **kwargs):
        return old_hybrid.rank_hybrid_candidates(
            query, candidates, recall_top_k=10, rank_constant=60, vector_min_score=.55,
        )
    tools.rank_hybrid_candidates = frozen_hybrid
    try:
        yield
    finally:
        tools.rank_policy_candidates, tools.rank_hybrid_candidates = current


def inputs():
    return {**fingerprints(), **{
        name: file_sha256(PROJECT_ROOT / name) for name in (
            "scripts/optimize_hybrid_retrieval.py", "scripts/test_bm25_cache.py",
            "evaluation/rag_optimization_protocol_v1.json",
            "evaluation/rag_optimization_extra_dev_v1.json",
            "evaluation/rag_optimization_budget_addendum_v1.json",
            "scripts/test_rag_optimization.py",
            "evaluation/rag_optimization_pre_regression_decision_v1.json",
            "evaluation/rag_optimization_independent_test_brief_v2.md",
        )
    }}


def legacy_config():
    return hybrid.RetrievalConfig(10, 60, .55)


def config_key(config):
    return json.dumps(asdict(config), sort_keys=True)


def collect_components(case_sets, data):
    rules = load_project_rules()
    components = []
    for dataset, cases in case_sets.items():
        for case in cases.cases:
            selection = select_consultation_candidates(data.policies, rules, business_type=case.business_type)
            if selection.status != "READY":
                raise ValueError("开发候选筛选失败。")
            candidates = selection.candidates
            components.append({
                "dataset": dataset, "case": case, "candidates": candidates,
                "bm25": policy.rank_policy_candidates(case.query, candidates),
                "vector": hybrid.rank_vector_candidates(case.query, candidates, top_k=len(candidates)),
            })
    return components


def simulate(components, config):
    records = []
    for row in components:
        depth = config.recall_top_k or len(row["candidates"])
        bm25 = row["bm25"][:depth]
        vector = [c for c, score in row["vector"][:depth]
                  if config.vector_min_score is None or score >= config.vector_min_score]
        if config.candidate_min_score is not None:
            eligible = {c.policy_clause_id for c, score in row["vector"] if score >= config.candidate_min_score}
            bm25 = [c for c in bm25 if c.policy_clause_id in eligible]
            vector = [c for c in vector if c.policy_clause_id in eligible]
        ranked = hybrid.reciprocal_rank_fusion(
            row["candidates"], [bm25, vector], rank_constant=config.rrf_k,
            weights=(config.bm25_weight, config.vector_weight),
        )
        ids = [c.policy_clause_id for c in ranked[:5]]
        case = row["case"]
        records.append({"dataset": row["dataset"], "case": case.model_dump(mode="json"), "ranked_ids": ids,
                        "status": "MATCH" if ids else "NO_POLICY_MATCH",
                        "metrics_at_k": {str(k): score_at_k(
                            case.relevant_clause_ids, ids, k,
                            [g.acceptable_clause_ids for g in case.evidence_groups],
                        ) for k in CUTOFFS} if case.answerable else None})
    return records


def separate_quality(records):
    return {dataset: quality([r for r in records if r["dataset"] == dataset], CUTOFFS)
            for dataset in sorted({r["dataset"] for r in records})}


def selection_key(row):
    original = row["quality"]["original40"]["answerable"]["at_k"]
    extra = row["quality"]["supplemental18"]["answerable"]["at_k"]
    return (original["3"]["complete_evidence"], original["3"]["evidence_recall"],
            original["3"]["recall"], original["3"]["mrr"], original["1"]["hit_rate"],
            extra["3"]["complete_evidence"], extra["3"]["mrr"],
            row["config"] == asdict(legacy_config()))


def best_rows(rows, limit=2):
    baseline = next(r for r in rows if r["stage"] == "baseline")
    base = baseline["quality"]["original40"]
    eligible = [r for r in rows
                if r["quality"]["original40"]["no_answer"]["false_match_rate"] <= base["no_answer"]["false_match_rate"]
                and r["quality"]["original40"]["answerable"]["at_k"]["3"]["recall"] + 1e-12
                >= base["answerable"]["at_k"]["3"]["recall"]]
    result, seen = [], set()
    for row in sorted(eligible, key=selection_key, reverse=True):
        signature = tuple(tuple(r["ranked_ids"]) for r in row["records"])
        if signature not in seen:
            result.append(row)
            seen.add(signature)
        if len(result) == limit:
            break
    return result


def development_sweep(case_sets, data):
    components = collect_components(case_sets, data)
    rows, seen = [], set()

    def add(config, stage, counted=True):
        key = config_key(config)
        if key in seen:
            return
        seen.add(key)
        records = simulate(components, config)
        rows.append({"id": f"config_{len(rows):02d}", "stage": stage, "counts_toward_budget": counted,
                     "config": asdict(config), "quality": separate_quality(records), "records": records})
        if sum(r["counts_toward_budget"] for r in rows) > 16:
            raise ValueError("超过预先固定的16组配置上限。")

    add(legacy_config(), "baseline", False)
    for depth, constant in ((10, 10), (20, 10), (20, 60)):
        add(hybrid.RetrievalConfig(depth, constant, .55), "historical_reference", False)
    for depth in (10, 20, None):
        for constant in (5, 20):
            add(hybrid.RetrievalConfig(depth, constant, .55), "depth_rrf")
    for row in best_rows(rows):
        config = hybrid.RetrievalConfig(**row["config"])
        for bm25_weight, vector_weight in ((2., 1.), (1., 2.)):
            add(replace(config, bm25_weight=bm25_weight, vector_weight=vector_weight), "weights")
    for row in best_rows(rows):
        config = hybrid.RetrievalConfig(**row["config"])
        for threshold in (.4, .5):
            add(replace(config, vector_min_score=threshold), "threshold")

    selected = best_rows(rows, 1)[0]
    # 只有存在保留已命中证据、同时拒绝某个无答案问题的分数区间才试过滤。
    supported, unsupported = [], []
    for component, record in zip(components, selected["records"], strict=True):
        scores = {c.policy_clause_id: score for c, score in component["vector"]}
        case = component["case"]
        if case.answerable:
            for group in case.evidence_groups:
                if set(group.acceptable_clause_ids) & set(record["ranked_ids"][:3]):
                    supported.append(max(scores[i] for i in group.acceptable_clause_ids))
        elif record["ranked_ids"] and case.group == "no_answer":
            unsupported.append(max(scores.values()))
    safe_ceiling = min(supported)
    reject_floor = min(unsupported)
    filter_check = {"lowest_retained_evidence_group_max_cosine": safe_ceiling,
                    "lowest_current_false_match_max_cosine": reject_floor,
                    "separable_without_removing_retained_evidence": safe_ceiling > reject_floor}
    if safe_ceiling > reject_floor:
        config = hybrid.RetrievalConfig(**selected["config"])
        for threshold in (reject_floor + 1e-5, (safe_ceiling + reject_floor) / 2):
            add(replace(config, candidate_min_score=threshold), "filter")
        selected = best_rows(rows, 1)[0]
    else:
        filter_check["decision"] = "不增加过滤配置：会先删除已召回的必要依据，保留未解决的答案充分性限制。"
    return {
        "latency_is_online_measurement": False, "llm_called": False,
        "new_configuration_count": sum(r["counts_toward_budget"] for r in rows),
        "parameter_budget": 16, "configurations": rows, "filter_analysis": filter_check,
        "selected_config_id": selected["id"], "selected_config": selected["config"],
        "selection_uses": ["original40", "supplemental18"], "old50_used": False,
        "components": [{"dataset": c["dataset"], "case": c["case"].model_dump(mode="json"),
                        "candidate_ids": [x.policy_clause_id for x in c["candidates"]],
                        "bm25_ids": [x.policy_clause_id for x in c["bm25"]],
                        "vector_ranking": [{"clause_id": x.policy_clause_id, "cosine": score} for x, score in c["vector"]]}
                       for c in components],
    }


def finish_sweep(previous, case_sets, data):
    if previous["new_configuration_count"] != 14 or previous["old50_used"]:
        raise ValueError("只能从未使用旧50题的14组开发结果补完剩余两组。")
    rows = previous["configurations"]
    rules = load_project_rules()
    cases = {(dataset, c.id): c for dataset, cs in case_sets.items() for c in cs.cases}
    components = []
    for row in previous["components"]:
        case = cases[row["dataset"], row["case"]["id"]]
        if case.model_dump(mode="json") != row["case"]:
            raise ValueError("开发问题或金标已改变。")
        candidates = select_consultation_candidates(data.policies, rules, business_type=case.business_type).candidates
        by_id = {c.policy_clause_id: c for c in candidates}
        if list(by_id) != row["candidate_ids"]:
            raise ValueError("候选集合已改变。")
        components.append({"dataset": row["dataset"], "case": case, "candidates": candidates,
                           "bm25": [by_id[i] for i in row["bm25_ids"]],
                           "vector": [(by_id[x["clause_id"]], x["cosine"]) for x in row["vector_ranking"]]})
    selected = hybrid.RetrievalConfig(**previous["selected_config"])
    for depth in (20, None):
        config = replace(selected, recall_top_k=depth)
        if any(config_key(hybrid.RetrievalConfig(**r["config"])) == config_key(config) for r in rows):
            raise ValueError("剩余额度不得用于重复配置。")
        records = simulate(components, config)
        rows.append({"id": f"config_{len(rows):02d}", "stage": "depth_after_threshold",
                     "counts_toward_budget": True, "config": asdict(config),
                     "quality": separate_quality(records), "records": records})
    previous["new_configuration_count"] = sum(r["counts_toward_budget"] for r in rows)
    if previous["new_configuration_count"] != 16:
        raise ValueError("最终配置数必须符合16组预算。")
    winner = best_rows(rows, 1)[0]
    previous["selected_config_id"], previous["selected_config"] = winner["id"], winner["config"]
    previous["budget_addendum"] = "evaluation/rag_optimization_budget_addendum_v1.json"
    return previous


def summarize_rounds(rounds, cutoffs=CUTOFFS):
    summary = {}
    for variant in rounds[0]["variants"]:
        summary[variant] = {}
        for dataset in rounds[0]["variants"][variant]:
            batches = [r["variants"][variant][dataset]["cases"] for r in rounds]
            records = [row for batch in batches for row in batch]
            summary[variant][dataset] = {
                "quality": mean_tree([quality(batch, cutoffs) for batch in batches]),
                "latency": timings([r["retrieval_duration_ms"] for r in records]),
                "integrity": integrity(records),
                "rankings_identical_across_rounds": all(
                    [(r["status"], r["ranked_ids"]) for r in batch]
                    == [(r["status"], r["ranked_ids"]) for r in batches[0]] for batch in batches),
                "mean_returned_text_chars": sum(
                    sum(len(m["title"]) + len(m["content"]) for m in r["actual_tool_result"].get("data", {}).get("matches", []))
                    for r in records) / len(records),
            }
    return summary


@contextmanager
def reranker_tools(encoder, depth):
    current = tools.rank_hybrid_candidates

    def rerank(query, candidates, **kwargs):
        ranking = current(query, candidates, **kwargs)[:depth]
        if not ranking:
            return []
        try:
            scores = list(encoder.rerank(query, [f"{c.title} {c.content}" for c in ranking], batch_size=depth))
        except Exception as error:
            raise hybrid.VectorSearchError("重排推理失败。") from error
        if len(scores) != len(ranking) or any(not isfinite(s) for s in scores):
            raise hybrid.VectorSearchError("重排分数无效。")
        return [c for c, _ in sorted(zip(ranking, scores, strict=True), key=lambda x: x[1], reverse=True)]

    tools.rank_hybrid_candidates = rerank
    try:
        yield
    finally:
        tools.rank_hybrid_candidates = current


async def compare_variants(case_sets, data, variants, report, encoder=None, cutoffs=CUTOFFS):
    modules = baseline_modules()
    report["rounds"] = []
    names = list(variants)
    for index in range(3):
        order = names[index % len(names):] + names[:index % len(names)]
        current = {"round": index + 1, "execution_order": order, "variants": {}}
        report["rounds"].append(current)
        for variant in order:
            config, mode = variants[variant]
            batches = {}
            for dataset, cases in case_sets.items():
                if mode == "baseline":
                    with baseline_tools(modules):
                        batches[dataset] = await evaluate(cases, data, retrieval_method="hybrid", retrieval_config=config, cutoffs=cutoffs)
                elif isinstance(mode, int):
                    with reranker_tools(encoder, mode):
                        batches[dataset] = await evaluate(cases, data, retrieval_method="hybrid", retrieval_config=config, cutoffs=cutoffs)
                else:
                    batches[dataset] = await evaluate(cases, data, retrieval_method="hybrid", retrieval_config=config, cutoffs=cutoffs)
            current["variants"][variant] = batches
        print(f"Completed comparison round {index + 1}/3", flush=True)
    report["variants"] = {name: {"configuration": asdict(c), "mode": mode} for name, (c, mode) in variants.items()}
    report["cutoffs"] = list(cutoffs)
    report["summary"] = summarize_rounds(report["rounds"], cutoffs)
    if any(any(d["integrity"].values()) for v in report["summary"].values() for d in v.values()):
        raise ValueError("实际检索出现执行、来源或范围错误。")


def load_reranker():
    from fastembed.common.model_description import ModelSource
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    repo = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    revision = "1427fd652930e4ba29e8149678df786c240d8825"
    path = PROJECT_ROOT / ".cache/reranker/mmarco-int8" / revision
    download = json.loads((path / "download_manifest.json").read_text(encoding="utf-8"))
    if download["revision"] != revision or any(
        file_sha256(path / name) != info["sha256"] for name, info in download["files"].items()
    ):
        raise ValueError("重排模型文件与下载指纹不一致。")
    name = repo + "-int8-pilot"
    TextCrossEncoder.add_custom_model(
        model=name, sources=ModelSource(hf=repo), model_file="onnx/model_qint8_arm64.onnx",
        description="Single CPU INT8 development pilot", license="apache-2.0", size_in_gb=.136,
    )
    before = process_memory()
    start = perf_counter()
    encoder = TextCrossEncoder(
        model_name=name, specific_model_path=str(path), local_files_only=True,
        providers=["CPUExecutionProvider"], threads=4,
    )
    load_ms = (perf_counter() - start) * 1000
    list(encoder.rerank("售后申请", ["办理申请需要订单和用户提供的原因。"]))
    return encoder, {**download, "threads": 4, "providers": ["CPUExecutionProvider"],
                     "new_dependencies": [], "load_ms": load_ms,
                     "memory_before": before, "memory_after_warmup": process_memory(),
                     "model_and_tokenizer_bytes": sum(f["bytes"] for f in download["files"].values()),
                     "graph_note": "INT8 standard ONNX operators executed by CPUExecutionProvider on this host"}


def assert_optimization_frozen(manifest):
    if (manifest.get("kind") != "rag_optimization_freeze_v1"
        or manifest["source_sha256"] != inputs()
        or manifest["configuration"] != configuration(hybrid.RetrievalConfig())
        or manifest["baseline_snapshot_sha256"] != file_sha256(BASELINE / "snapshot.json")):
        raise ValueError("最终冻结的代码、开发题、配置、依赖、模型或旧基线已改变。")
    baseline_modules()


def freeze_final():
    if hybrid.RetrievalConfig() != legacy_config():
        raise ValueError("本轮最终决定是只保留缓存，默认排序不得改变。")
    path = output_path("optimization_freeze")
    record = {
        "kind": "rag_optimization_freeze_v1", "frozen_at_utc": datetime.now(UTC).isoformat(),
        "source_sha256": inputs(), "configuration": configuration(hybrid.RetrievalConfig()),
        "baseline_snapshot_sha256": file_sha256(BASELINE / "snapshot.json"),
        "baseline_configuration": asdict(legacy_config()), "formal_runs": 3,
        "formal_cutoffs": [1, 3], "final_decision": "cache_only_keep_frozen_ranking",
        "new_independent_test": "author_after_this_freeze_then_human_review_before_formal",
        "new_parameter_configurations": 16, "reranker_configurations": 2,
        "parameter_search_closed": True, "old50_role": "regression_only",
        "supplemental_annotation": "assistant_reviewed_pending_user_review",
    }
    write_report(path, record, create=True)
    assert_optimization_frozen(record)
    print(json.dumps({"freeze": path.relative_to(PROJECT_ROOT).as_posix(),
                      "sha256": file_sha256(path), "final_decision": record["final_decision"]}, ensure_ascii=False))


def validate_formal_inputs(case_path, manifest_path, review_path, data):
    if manifest_path is None or review_path is None or case_path is None:
        raise ValueError("正式评测需要冻结清单、独立测试题和人工审核事件。")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert_optimization_frozen(manifest)
    if not case_path.resolve().is_relative_to(INDEPENDENT_DIR.resolve()):
        raise ValueError("正式评测只能使用本轮新独立目录，不能复用旧50题。")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    # 在读取题目、金标之前检查人工审核事件；不能自动把AI自审升级为人工审核。
    if (review.get("status") != "user_reviewed" or not review.get("reviewed_by")
        or not review.get("reviewed_at") or not review.get("user_attested_not_used_for_tuning")
        or review.get("dataset_sha256") != file_sha256(case_path)):
        raise ValueError("新独立集尚未获得有效人工审核，禁止正式运行。")
    author_path = INDEPENDENT_DIR / "authoring_record_v2.json"
    author = json.loads(author_path.read_text(encoding="utf-8"))
    if (review.get("authoring_record_sha256") != file_sha256(author_path)
        or author.get("frozen_manifest_sha256") != file_sha256(manifest_path)):
        raise ValueError("独立出题记录与冻结或人工审核绑定不一致。")
    cases = load_cases(data, case_path)
    require_human_review(cases, load_project_rules())
    if (cases.split != "test" or len(cases.cases) != 50 or cases.dataset_version != "rag-optimization-test-v2"
        or cases.frozen_manifest_sha256 != file_sha256(manifest_path)
        or cases.authoring_started_at < datetime.fromisoformat(manifest["frozen_at_utc"])
        or cases.independent_author != author.get("independent_author")
        or cases.authoring_started_at != datetime.fromisoformat(author["authoring_started_at"])
        or any(c.origin != "independent_ai" for c in cases.cases)):
        raise ValueError("新独立测试规模、出题时间或来源不符合协议。")
    from hashlib import sha256
    gold_hash = sha256(json.dumps(
        json.loads(case_path.read_text(encoding="utf-8"))["cases"], ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if gold_hash != author.get("cases_sha256"):
        raise ValueError("人工审核后问题或金标改变，不能进入本次冻结正式评测。")
    return manifest, cases


def run_formal(args):
    data = load_demo_data()
    manifest, cases = validate_formal_inputs(args.cases, args.manifest, args.review, data)
    before = inputs()
    path = output_path("optimization_formal")
    report = {"kind": "optimization_formal", "complete": False, "llm_called": False,
              "source_sha256": before, "manifest_sha256": file_sha256(args.manifest),
              "dataset_sha256": file_sha256(args.cases), "review_sha256": file_sha256(args.review),
              "unique_question_count": 50, "used_for_tuning": False}
    write_report(path, report, create=True)
    report["preparation"] = prepare(data)
    asyncio.run(compare_variants(
        {"new50_independent": cases}, data,
        {"baseline_top3": (legacy_config(), "baseline"),
         "final_cache_only": (hybrid.RetrievalConfig(), "current")}, report, cutoffs=(1, 3),
    ))
    report["all_tool_results_identical"] = all(
        a["actual_tool_result"] == b["actual_tool_result"]
        for r in report["rounds"]
        for a, b in zip(r["variants"]["baseline_top3"]["new50_independent"]["cases"],
                        r["variants"]["final_cache_only"]["new50_independent"]["cases"], strict=True))
    assert_optimization_frozen(manifest)
    report["inputs_unchanged"] = before == inputs()
    report["complete"] = report["inputs_unchanged"]
    write_report(path, report)
    print(json.dumps({"report": path.relative_to(PROJECT_ROOT).as_posix(),
                      "all_tool_results_identical": report["all_tool_results_identical"]}, ensure_ascii=False))
    return int(not report["complete"] or not report["all_tool_results_identical"])


def recompute(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("complete") or not report.get("inputs_unchanged"):
        raise ValueError("不完整或输入变化的报告不能重算为完整结果。")
    if "sweep" in report:
        rows = report["sweep"]["configurations"]
        matches = all(separate_quality(r["records"]) == r["quality"] for r in rows)
        matches = matches and sum(r["counts_toward_budget"] for r in rows) == report["sweep"]["new_configuration_count"] <= 16
    elif "uncached" in report["rounds"][0]["variants"]:
        expected = {}
        for method in ("bm25", "hybrid"):
            pairs = [(r["variants"]["uncached"][method]["cases"], r["variants"]["cached"][method]["cases"])
                     for r in report["rounds"]]
            expected[method] = {
                "all_tool_results_identical": all(a["actual_tool_result"] == b["actual_tool_result"]
                                                  for x, y in pairs for a, b in zip(x, y, strict=True)),
                "uncached": timings([r["retrieval_duration_ms"] for before, _ in pairs for r in before]),
                "cached": timings([r["retrieval_duration_ms"] for _, after in pairs for r in after]),
                "integrity": integrity([r for _, after in pairs for r in after]),
            }
        matches = expected == report["summary"]
    else:
        matches = summarize_rounds(report["rounds"], tuple(report.get("cutoffs", CUTOFFS))) == report["summary"]
    print(json.dumps({"matches_recorded_summary": matches, "llm_called": False}))
    return int(not matches)


async def cache_check(data, cases, report):
    modules = baseline_modules()
    report["rounds"] = []
    for index in range(3):
        variants = ("uncached", "cached") if index % 2 == 0 else ("cached", "uncached")
        current = {"round": index + 1, "execution_order": list(variants), "variants": {}}
        report["rounds"].append(current)
        for variant in variants:
            batches = {}
            for method in ("bm25", "hybrid"):
                if variant == "uncached":
                    with baseline_tools(modules):
                        batches[method] = await evaluate(cases, data, retrieval_method=method, retrieval_config=legacy_config())
                else:
                    batches[method] = await evaluate(cases, data, retrieval_method=method, retrieval_config=legacy_config())
            current["variants"][variant] = batches
    summary = {}
    for method in ("bm25", "hybrid"):
        pairs = [(r["variants"]["uncached"][method]["cases"], r["variants"]["cached"][method]["cases"])
                 for r in report["rounds"]]
        summary[method] = {
            "all_tool_results_identical": all(
                a["actual_tool_result"] == b["actual_tool_result"]
                for before, after in pairs for a, b in zip(before, after, strict=True)),
            "uncached": timings([x["retrieval_duration_ms"] for before, _ in pairs for x in before]),
            "cached": timings([x["retrieval_duration_ms"] for _, after in pairs for x in after]),
            "integrity": integrity([x for _, after in pairs for x in after]),
        }
    report["summary"] = summary
    report["cache_info"] = policy._get_bm25_index.cache_info()._asdict()
    if not all(x["all_tool_results_identical"] and not any(x["integrity"].values()) for x in summary.values()):
        raise ValueError("缓存前后结果或来源不一致。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-check", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--reranker", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--finish-sweep", action="store_true")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--final-check", action="store_true")
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--recompute", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if sum((args.cache_check, args.sweep, args.reranker, args.compare, args.finish_sweep, args.regression,
            args.final_check, args.freeze, args.formal, bool(args.recompute))) != 1:
        parser.error("请选择一种运行模式")
    if args.recompute:
        return recompute(args.recompute)
    if args.freeze:
        freeze_final()
        return 0
    if args.formal:
        return run_formal(args)
    data = load_demo_data()
    cases = load_cases(data, CURRENT_CASE_FILE)
    require_human_review(cases, load_project_rules())
    before = inputs()
    kind = "cache" if args.cache_check else "sweep" if args.sweep else "final_sweep" if args.finish_sweep else "reranker" if args.reranker else "regression" if args.regression else "final_check" if args.final_check else "comparison"
    path = output_path("optimization_" + kind)
    report = {"complete": False, "kind": "optimization_" + kind, "started_at_utc": datetime.now(UTC).isoformat(),
              "source_sha256": before, "configuration": configuration(hybrid.RetrievalConfig()),
              "dataset_sha256": file_sha256(CURRENT_CASE_FILE), "llm_called": False}
    write_report(path, report, create=True)
    report["preparation"] = prepare(data)
    policy._get_bm25_index.cache_clear()
    builds = []
    rules = load_project_rules()
    for business in ("RETURN", "LOGISTICS_EXCEPTION"):
        candidates = select_consultation_candidates(data.policies, rules, business_type=business).candidates
        start = perf_counter()
        policy.rank_policy_candidates("售后政策", candidates)
        builds.append({"business_type": business, "first_query_including_index_build_ms": (perf_counter() - start) * 1000})
    report["bm25_preparation"] = builds
    if args.cache_check:
        asyncio.run(cache_check(data, cases, report))
    elif args.sweep or args.finish_sweep:
        extra = load_cases(data, SUPPLEMENTAL, supplemental=True)
        report["supplemental_annotation_status"] = extra.annotation_status
        sets = {"original40": cases, "supplemental18": extra}
        if args.finish_sweep:
            if args.selection is None:
                raise ValueError("需要指定首阶段14组结果。")
            previous = json.loads(args.selection.read_text(encoding="utf-8"))
            if not previous.get("complete"):
                raise ValueError("首阶段报告不完整。")
            report["parent_report"] = args.selection.as_posix()
            report["parent_report_sha256"] = file_sha256(args.selection)
            report["sweep"] = finish_sweep(previous["sweep"], sets, data)
        else:
            report["sweep"] = development_sweep(sets, data)
    elif args.final_check:
        if hybrid.RetrievalConfig() != legacy_config():
            raise ValueError("已决定保留原排序，默认配置必须与旧配置一致。")
        extra = load_cases(data, SUPPLEMENTAL, supplemental=True)
        old_path = PROJECT_ROOT / "evaluation/holdout/rag_test_v1.json"
        if file_sha256(old_path) != file_sha256(BASELINE / "evaluation/holdout/rag_test_v1.json"):
            raise ValueError("旧50题已改变。")
        old = load_cases(data, old_path)
        require_human_review(old, load_project_rules())
        awaitable = compare_variants(
            {"original40": cases, "supplemental18": extra, "old50_regression": old}, data,
            {"baseline_top3": (legacy_config(), "baseline"), "final_cache_only": (legacy_config(), "current")}, report,
        )
        asyncio.run(awaitable)
        report["all_tool_results_identical"] = all(
            a["actual_tool_result"] == b["actual_tool_result"]
            for r in report["rounds"] for dataset in r["variants"]["baseline_top3"]
            for a, b in zip(r["variants"]["baseline_top3"][dataset]["cases"],
                            r["variants"]["final_cache_only"][dataset]["cases"], strict=True)
        )
        if not report["all_tool_results_identical"]:
            raise ValueError("最终缓存方案与旧基线返回不一致。")
    else:
        if args.selection is None:
            raise ValueError("需要指定已留档的开发参数结果。")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if not selection.get("complete") or selection["sweep"]["old50_used"]:
            raise ValueError("参数结果不完整或使用了回归题。")
        selected = hybrid.RetrievalConfig(**selection["sweep"]["selected_config"])
        extra = load_cases(data, SUPPLEMENTAL, supplemental=True)
        report["selection_report"] = args.selection.as_posix()
        report["selection_report_sha256"] = file_sha256(args.selection)
        variants = {
            "baseline_top3": (legacy_config(), "baseline"),
            "cache_only_top3": (legacy_config(), "current"),
            "cache_only_top5": (replace(legacy_config(), final_top_k=5), "current"),
            "tuned_top3": (selected, "current"),
            "tuned_top5": (replace(selected, final_top_k=5), "current"),
        }
        encoder = None
        sets = {"original40": cases, "supplemental18": extra}
        if args.regression:
            if args.decision is None:
                raise ValueError("旧50题回归前必须先固定候选与回退规则。")
            decision = json.loads(args.decision.read_text(encoding="utf-8"))
            if decision["candidate"] != asdict(replace(selected, final_top_k=5)):
                raise ValueError("候选与回归前决策不一致。")
            old_path = PROJECT_ROOT / "evaluation/holdout/rag_test_v1.json"
            if file_sha256(old_path) != file_sha256(BASELINE / "evaluation/holdout/rag_test_v1.json"):
                raise ValueError("旧50题被修改，不能继续回归。")
            old = load_cases(data, old_path)
            require_human_review(old, load_project_rules())
            sets = {"old50_regression": old}
            variants = {
                "baseline_top3": (legacy_config(), "baseline"),
                "baseline_top5": (replace(legacy_config(), final_top_k=5), "baseline"),
                "candidate_top3": (selected, "current"),
                "candidate_top5": (replace(selected, final_top_k=5), "current"),
            }
            report["pre_regression_decision_sha256"] = file_sha256(args.decision)
            report["used_for_tuning"] = False
        if args.reranker:
            encoder, report["reranker_model"] = load_reranker()
            variants = {
                "tuned_top5": variants["tuned_top5"],
                "reranker_10": (replace(selected, final_top_k=5), 10),
                "reranker_20": (replace(selected, final_top_k=5), 20),
            }
        asyncio.run(compare_variants(sets, data, variants, report, encoder))
        if args.regression:
            summary = report["summary"]
            report["candidate_gate"] = {
                str(k): summary[f"candidate_top{k}"]["old50_regression"]["quality"]["answerable"]["at_k"][str(k)]["complete_evidence"]
                >= summary[f"baseline_top{k}"]["old50_regression"]["quality"]["answerable"]["at_k"][str(k)]["complete_evidence"]
                for k in (3, 5)
            }
            report["candidate_gate"]["passed"] = all(report["candidate_gate"].values())
            report["candidate_gate"]["action"] = "retain_candidate" if report["candidate_gate"]["passed"] else "rollback_ranking_keep_cache_no_more_tuning"
    report["inputs_unchanged"] = before == inputs()
    report["complete"] = report["inputs_unchanged"]
    write_report(path, report)
    summary = report.get("summary")
    if args.sweep or args.finish_sweep:
        sweep = report["sweep"]
        selected = next(r for r in sweep["configurations"] if r["id"] == sweep["selected_config_id"])
        summary = {k: sweep[k] for k in ("new_configuration_count", "selected_config", "filter_analysis")}
        summary["selected_quality"] = {
            name: {k: q[k] for k in ("answerable", "no_answer")} for name, q in selected["quality"].items()
        }
    elif not args.cache_check:
        summary = {name: {dataset: {
            "complete_at_3": d["quality"]["answerable"]["at_k"]["3"]["complete_evidence"],
            "complete_at_5": d["quality"]["answerable"]["at_k"]["5"]["complete_evidence"],
            "hit_at_1": d["quality"]["answerable"]["at_k"]["1"]["hit_rate"],
            "mrr_at_3": d["quality"]["answerable"]["at_k"]["3"]["mrr"],
            "latency": d["latency"],
        } for dataset, d in datasets.items()} for name, datasets in report["summary"].items()}
    print(json.dumps({"report": path.relative_to(PROJECT_ROOT).as_posix(), "summary": summary}, ensure_ascii=False, indent=2))
    return int(not report["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
