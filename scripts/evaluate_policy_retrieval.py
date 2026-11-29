"""对固定开发样本运行真实政策检索工具，保留失败并分组统计。"""

import argparse
import ast
import asyncio
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.agent.tools import execute_tool, search_policy
from app.data.loader import POLICIES_FILE, PROJECT_ROOT, DemoData, load_demo_data
from app.data.project_rules import PROJECT_RULES_FILE, ProjectRuleFixture, load_project_rules
from app.services.consultation_search import select_consultation_candidates
from app.services.policy_search import BM25_B, BM25_K1, BM25_METHOD, POLICY_SEARCH_TOP_K
from scripts.check_policy_search import POLICY_CASES
from app.services.hybrid_search import (
    RetrievalConfig,
    EMBEDDING_MODEL,
    EMBEDDING_QUERY_PREFIX,
    RECALL_TOP_K,
    RRF_K,
    VECTOR_MIN_SCORE,
)


CASE_FILE = PROJECT_ROOT / "evaluation" / "rag_dev_cases.json"
CURRENT_CASE_FILE = PROJECT_ROOT / "evaluation" / "rag_dev_cases_v3.json"
CUTOFFS = (1, POLICY_SEARCH_TOP_K)
METRIC_NAMES = ("precision", "recall", "hit_rate", "mrr", "evidence_recall", "complete_evidence")
METRIC_PROTOCOL_VERSION = "rag-retrieval-v2"


class EvidenceGroup(BaseModel):
    """组内是可替代依据；要完整回答，必须覆盖所有组。"""
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    requirement: str = Field(min_length=1)
    acceptable_clause_ids: list[str] = Field(min_length=1)


class RetrievalCase(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    origin: Literal["existing_policy_case", "new_source_review", "independent_ai"]
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"]
    query: str = Field(min_length=1)
    group: Literal["answerable", "partial_answer", "no_answer", "business_type_boundary"]
    category: str = Field(min_length=1)
    answerable: bool
    relevant_clause_ids: list[str]
    evidence_quotes: dict[str, str]
    rationale: str = Field(min_length=1)
    answerability: Literal["full", "partial", "none"] | None = None
    evidence_groups: list[EvidenceGroup] = Field(default_factory=list)
    unanswerable_parts: list[str] = Field(default_factory=list)
    gold_change_reason: str | None = Field(default=None, min_length=1)


class RetrievalCaseSet(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    dataset_version: str = Field(min_length=1)
    split: Literal["development", "test"]
    annotation_status: Literal[
        "assistant_reviewed_pending_user_review", "independent_ai_pending_user_review", "user_reviewed",
    ]
    data_version: str
    policy_version: int
    corpus_sha256: str
    project_rules_sha256: str | None = None
    corpus_version: int | None = None
    parent_dataset_version: str | None = None
    parent_case_file: str | None = None
    annotation_guideline: str | None = None
    metric_protocol_version: Literal["rag-retrieval-v1", "rag-retrieval-v2"] = "rag-retrieval-v1"
    reviewed_by: str | None = Field(default=None, min_length=1)
    reviewed_at: AwareDatetime | None = None
    frozen_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    independent_author: str | None = Field(default=None, min_length=1)
    authoring_started_at: AwareDatetime | None = None
    cases: list[RetrievalCase] = Field(min_length=1)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_corpus_evidence(rules: ProjectRuleFixture) -> dict[str, str]:
    """定位规则的代码/文档摘录；仅证明可追溯，语义仍需人工复核。"""
    source_texts: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for rule in rules.rules:
        for evidence in rule.evidence:
            path = (PROJECT_ROOT / evidence.path).resolve()
            if not path.is_relative_to(PROJECT_ROOT) or path.suffix not in {".py", ".md", ".json"}:
                raise ValueError(f"不支持的规则依据路径：{rule.id}")
            if evidence.path not in source_texts:
                source_texts[evidence.path] = path.read_text(encoding="utf-8")
                hashes[evidence.path] = file_sha256(path)
            text = source_texts[evidence.path]
            if evidence.symbol:
                if path.suffix != ".py":
                    raise ValueError(f"具名依据必须来自Python定义：{rule.id}")
                nodes = [node for node in ast.walk(ast.parse(text))
                         if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                         and node.name == evidence.symbol]
                if len(nodes) != 1:
                    raise ValueError(f"依据定义无法唯一定位：{rule.id}/{evidence.symbol}")
                node = nodes[0]
                text = "\n".join(text.splitlines()[node.lineno - 1:node.end_lineno])
            if evidence.quote not in text:
                raise ValueError(f"规则依据摘录已失效：{rule.id}/{evidence.path}")
    return hashes


def load_cases(
    demo_data: DemoData, case_file: Path = CASE_FILE, *, supplemental: bool = False,
) -> RetrievalCaseSet:
    """先检查金标、原文证据及语料指纹，再运行任何检索。"""
    case_set = RetrievalCaseSet.model_validate_json(case_file.read_text(encoding="utf-8"))
    if supplemental and (
        case_set.split != "development" or case_set.parent_dataset_version is not None
        or any(case.origin != "new_source_review" for case in case_set.cases)
    ):
        raise ValueError("补充开发集必须单独标注，不能继承原题或伪装独立测试。")
    current_protocol = case_set.metric_protocol_version == METRIC_PROTOCOL_VERSION
    if case_set.split == "test" and (
        not current_protocol
        or case_set.parent_dataset_version is not None
        or any(case.origin != "independent_ai" for case in case_set.cases)
        or case_set.annotation_status == "assistant_reviewed_pending_user_review"
        or case_set.frozen_manifest_sha256 is None
        or case_set.independent_author is None
        or case_set.authoring_started_at is None
    ):
        raise ValueError("独立测试集必须单独编写，不能继承或改名复用开发集。")
    if case_set.annotation_status == "user_reviewed" and (
        not case_set.reviewed_by or case_set.reviewed_at is None
    ):
        raise ValueError("人工审核状态缺少审核人或带时区的审核时间。")
    if (
        case_set.data_version != demo_data.data_version
        or case_set.policy_version != demo_data.policies.policy_version
        or case_set.corpus_sha256 != file_sha256(POLICIES_FILE)
    ):
        raise ValueError("语料已变化：先重新审核标注并更新数据集版本，不能沿用旧金标。")

    clauses = {
        clause.id: (clause.content, [clause.business_type])
        for clause in demo_data.policies.clauses
    }
    if case_set.project_rules_sha256 is not None:
        project_rules = load_project_rules()
        if (
            case_set.project_rules_sha256 != file_sha256(PROJECT_RULES_FILE)
            or case_set.corpus_version != project_rules.corpus_version
            or project_rules.data_version != case_set.data_version
        ):
            raise ValueError("流程语料或版本已变化，必须重新审核金标。")
        for rule in project_rules.rules:
            if rule.id in clauses:
                raise ValueError(f"跨来源编号重复：{rule.id}")
            clauses[rule.id] = (rule.content, rule.business_types)
    elif case_set.corpus_version is not None:
        raise ValueError("流程版本缺少对应语料指纹。")
    original_cases = {
        case_id: (business_type, query, expected if isinstance(expected, list) else [])
        for case_id, business_type, query, expected in POLICY_CASES
    }
    seen_ids: set[str] = set()
    seen_queries: set[tuple[str, str]] = set()
    inherited_ids: set[str] = set()
    for case in case_set.cases:
        if case.id in seen_ids or (case.business_type, case.query) in seen_queries:
            raise ValueError(f"重复样本：{case.id}")
        seen_ids.add(case.id)
        seen_queries.add((case.business_type, case.query))
        gold = set(case.relevant_clause_ids)
        if (
            len(gold) != len(case.relevant_clause_ids)
            or case.answerable != bool(gold)
            or case.answerable != (case.group in {"answerable", "partial_answer"})
            or set(case.evidence_quotes) != gold
        ):
            raise ValueError(f"金标、分组或证据不一致：{case.id}")
        if current_protocol:
            expected_answerability = (
                "partial" if case.group == "partial_answer" else "full" if gold else "none"
            )
            grouped_ids = [item for group in case.evidence_groups for item in group.acceptable_clause_ids]
            if (
                case.answerability != expected_answerability
                or set(grouped_ids) != gold
                or len({group.id for group in case.evidence_groups}) != len(case.evidence_groups)
                or any(len(set(group.acceptable_clause_ids)) != len(group.acceptable_clause_ids)
                       for group in case.evidence_groups)
                or bool(case.unanswerable_parts) != (case.answerability == "partial")
                or any(not part.strip() for part in case.unanswerable_parts)
            ):
                raise ValueError(f"证据组或部分答案标注不一致：{case.id}")
        for clause_id in gold:
            clause = clauses.get(clause_id)
            quote = case.evidence_quotes[clause_id]
            if (
                clause is None
                or case.business_type not in clause[1]
                or not quote.strip()
                or quote not in clause[0]
            ):
                raise ValueError(f"金标缺少适用的原文证据：{case.id}/{clause_id}")
        if case.origin == "existing_policy_case":
            original = original_cases.get(case.id)
            if (
                original is None
                or original[:2] != (case.business_type, case.query)
            ):
                raise ValueError(f"原有用例问题或业务类型发生变化：{case.id}")
            if (
                (not set(original[2]) <= gold or bool(original[2]) != case.answerable)
                and not case.gold_change_reason
            ):
                raise ValueError(f"原有金标修订缺少原因：{case.id}")
            inherited_ids.add(case.id)
    if case_set.split == "development" and not supplemental and inherited_ids != set(original_cases):
        raise ValueError("原有检索用例未完整保留。")
    if case_set.parent_dataset_version is not None:
        parent_path = PROJECT_ROOT / case_set.parent_case_file if case_set.parent_case_file else CASE_FILE
        if not parent_path.resolve().is_relative_to(PROJECT_ROOT):
            raise ValueError("父数据集必须位于当前项目内。")
        parent = RetrievalCaseSet.model_validate_json(parent_path.read_text(encoding="utf-8"))
        if parent.dataset_version != case_set.parent_dataset_version:
            raise ValueError("父数据集版本不一致。")
        current = {case.id: case for case in case_set.cases}
        for previous in parent.cases:
            case = current.get(previous.id)
            if (
                case is None
                or (case.query, case.business_type, case.origin)
                != (previous.query, previous.business_type, previous.origin)
            ):
                raise ValueError(f"旧样本被删除或改变题目：{previous.id}")
            if (
                (case.group, case.answerable, set(case.relevant_clause_ids))
                != (previous.group, previous.answerable, set(previous.relevant_clause_ids))
                and not case.gold_change_reason
            ):
                raise ValueError(f"金标修订缺少原因：{previous.id}")
    return case_set


def require_human_review(case_set: RetrievalCaseSet, rules: ProjectRuleFixture) -> None:
    """真实对照/正式评测前使用；开发自检不能冒充人工审核。"""
    if (
        case_set.annotation_status != "user_reviewed"
        or case_set.metric_protocol_version != METRIC_PROTOCOL_VERSION
        or case_set.project_rules_sha256 is None
        or not case_set.reviewed_by
        or case_set.reviewed_at is None
        or rules.review_status != "user_reviewed"
    ):
        raise ValueError("知识库与金标尚未完成人工审核，不能进入真实对照或正式评测。")


def score_at_k(
    gold: list[str], ranked: list[str], k: int,
    evidence_groups: list[list[str]] | None = None,
) -> dict[str, float]:
    """无答案题没有召回率分母，必须由调用方单独统计。"""
    if not gold or k < 1:
        raise ValueError("指标要求非空相关条款集及正整数 K。")
    relevant = set(gold)
    top = ranked[:k]
    groups = evidence_groups if evidence_groups is not None else [[item] for item in gold]
    if (
        not groups or any(not group for group in groups)
        or {item for group in groups for item in group} != relevant
    ):
        raise ValueError("证据组必须非空并完整对应相关条款集。")
    covered = sum(bool(set(group).intersection(top)) for group in groups)
    first_rank = next((rank for rank, item in enumerate(top, 1) if item in relevant), None)
    return {
        "precision": len(relevant.intersection(top)) / k,
        "recall": len(relevant.intersection(top)) / len(relevant),
        "hit_rate": float(first_rank is not None),
        "mrr": 1 / first_rank if first_rank is not None else 0.0,
        "evidence_recall": covered / len(groups),
        "complete_evidence": float(covered == len(groups)),
    }


def answerable_metrics(
    records: list[dict[str, Any]], cutoffs: tuple[int, ...] = CUTOFFS,
) -> dict[str, Any]:
    """按问题等权平均；检索未命中的有答案题仍保留在分母中。"""
    answerable = [record for record in records if record["case"]["answerable"]]
    by_k = {}
    for k in cutoffs:
        scores = [
            score_at_k(
                record["case"]["relevant_clause_ids"], record["ranked_ids"], k,
                [group["acceptable_clause_ids"] for group in record["case"]["evidence_groups"]]
                if record["case"].get("evidence_groups") else None,
            )
            for record in answerable
        ]
        by_k[str(k)] = {
            name: sum(score[name] for score in scores) / len(scores) if scores else None
            for name in METRIC_NAMES
        }
    return {"case_count": len(answerable), "at_k": by_k}


def rejection_summary(records: list[dict[str, Any]], group: str) -> dict[str, Any]:
    selected = [record for record in records if record["case"]["group"] == group]
    false_matches = sum(bool(record["ranked_ids"]) for record in selected)
    return {
        "case_count": len(selected),
        "correct_no_match_count": sum(
            record["status"] == "NO_POLICY_MATCH" and not record["ranked_ids"] for record in selected
        ),
        "false_match_count": false_matches,
        "false_match_rate": false_matches / len(selected) if selected else None,
        "unexpected_status_count": sum(
            record["status"] not in {"MATCH", "NO_POLICY_MATCH"} for record in selected
        ),
    }


def expected_sources(demo_data: DemoData, rules: ProjectRuleFixture) -> dict:
    """独立按原文及其数组位置核对出处，不复用检索片段构造函数。"""
    sources = {}
    for index, clause in enumerate(demo_data.policies.clauses):
        sources[(clause.id, clause.business_type)] = {
            "policy_clause_id": clause.id, "policy_version": demo_data.policies.policy_version,
            "title": clause.title, "business_type": clause.business_type, "content": clause.content,
            "source_title": demo_data.policies.source_title,
            "source_location": f"fixtures/policies.json#clauses[{index}].content",
            "document_type": "APPLICATION_POLICY", "document_version": demo_data.policies.policy_version,
        }
    for index, rule in enumerate(rules.rules):
        for business_type in rule.business_types:
            sources[(rule.id, business_type)] = {
                "policy_clause_id": rule.id, "policy_version": None,
                "title": rule.title, "business_type": business_type, "content": rule.content,
                "source_title": rules.source_title,
                "source_location": f"knowledge_base/project_rules.json#rules[{index}].content",
                "document_type": "WORKFLOW_RULE", "document_version": rules.corpus_version,
            }
    return sources


async def evaluate(
    case_set: RetrievalCaseSet, demo_data: DemoData, *,
    retrieval_method: Literal["bm25", "vector", "hybrid"] | None = None,
    retrieval_config: RetrievalConfig | None = None,
    cutoffs: tuple[int, ...] = CUTOFFS,
) -> dict[str, Any]:
    if case_set.project_rules_sha256 is None or case_set.metric_protocol_version != METRIC_PROTOCOL_VERSION:
        raise ValueError("旧金标/指标口径不能直接评测当前咨询语料，请使用新数据集版本。")
    project_rules = load_project_rules()
    sources = expected_sources(demo_data, project_rules)
    records = []
    for case in case_set.cases:
        selection = select_consultation_candidates(
            demo_data.policies, project_rules, business_type=case.business_type,
        )
        # 经过 Agent 使用的注册表入口，不改写查询，也不绕开业务过滤。
        started_clock = perf_counter()
        try:
            arguments = {"business_type": case.business_type, "query": case.query}
            if retrieval_method is None:
                result = await execute_tool(
                    "search_policy", arguments, current_user_id="user_a", demo_data=demo_data,
                )
            else:
                # 同一工具函数完成校验、过滤、排序和序列化；模式不是模型可控参数。
                result = search_policy(
                    arguments, current_user_id="user_a", demo_data=demo_data,
                    retrieval_method=retrieval_method, retrieval_config=retrieval_config,
                )
        except Exception as error:
            # 保留失败样本；只记录异常类型，避免把环境信息写入评测报告。
            result = {"ok": False, "error": {
                "code": "TOOL_EXECUTION_FAILED", "message": "检索执行异常。",
                "type": type(error).__name__,
            }}
        retrieval_duration_ms = round((perf_counter() - started_clock) * 1000, 3)
        matches = result["data"]["matches"] if result["ok"] else []
        ranked_ids = [match["policy_clause_id"] for match in matches]
        status = "MATCH" if matches else (
            "EMPTY_SUCCESS" if result["ok"] else result["error"]["code"]
        )
        citations_match = len(ranked_ids) == len(set(ranked_ids))
        return_scope_matches = len(matches) <= (retrieval_config or RetrievalConfig()).final_top_k and (
            not result["ok"] or (
                result["data"]["business_type"] == case.business_type
                and result["data"]["corpus_version"] == project_rules.corpus_version
            )
        )
        for match in matches:
            source = sources.get((match["policy_clause_id"], case.business_type))
            citations_match = citations_match and source is not None and match == source
        expected_status = "MATCH" if case.answerable else "NO_POLICY_MATCH"
        records.append({
            "case": case.model_dump(),
            "candidate_ids": [chunk.policy_clause_id for chunk in selection.candidates],
            "ranked_ids": ranked_ids,
            "ranking": [{"rank": rank, "clause_id": clause_id}
                        for rank, clause_id in enumerate(ranked_ids, 1)],
            "retrieval_duration_ms": retrieval_duration_ms,
            "metrics_at_k": {
                str(k): score_at_k(
                    case.relevant_clause_ids, ranked_ids, k,
                    [group.acceptable_clause_ids for group in case.evidence_groups],
                ) for k in cutoffs
            } if case.answerable else None,
            "status": status,
            "citations_match": citations_match,
            "return_scope_matches": return_scope_matches,
            "passed": (
                status == expected_status
                and set(ranked_ids) == set(case.relevant_clause_ids)
                and citations_match
                and return_scope_matches
            ),
            "actual_tool_result": result,
        })

    counts = [len(record["candidate_ids"]) for record in records]
    return {
        "summary": {
            "case_count": len(records),
            "strict_result_set_match_count": sum(record["passed"] for record in records),
            "failed_case_ids": [record["case"]["id"] for record in records if not record["passed"]],
            "answerable": answerable_metrics(records),
            "answerable_single_evidence": answerable_metrics([
                record for record in records if len(record["case"]["evidence_groups"]) == 1
            ]),
            "answerable_multiple_evidence": answerable_metrics([
                record for record in records if len(record["case"]["evidence_groups"]) > 1
            ]),
            "answerable_alternative_evidence": answerable_metrics([
                record for record in records
                if any(len(group["acceptable_clause_ids"]) > 1 for group in record["case"]["evidence_groups"])
            ]),
            "partial_answer": answerable_metrics([
                record for record in records if record["case"]["group"] == "partial_answer"
            ]),
            "answerable_by_business_type": {
                business_type: answerable_metrics([
                    record for record in records
                    if record["case"]["business_type"] == business_type
                ])
                for business_type in ("RETURN", "LOGISTICS_EXCEPTION")
            },
            "no_answer": rejection_summary(records, "no_answer"),
            "business_type_boundary": rejection_summary(records, "business_type_boundary"),
            "citation_failure_case_ids": [
                record["case"]["id"] for record in records if not record["citations_match"]
            ],
            "return_scope_failure_case_ids": [
                record["case"]["id"] for record in records if not record["return_scope_matches"]
            ],
            "execution_failure_case_ids": [
                record["case"]["id"] for record in records
                if record["status"] not in {"MATCH", "NO_POLICY_MATCH"}
            ],
            "min_candidate_count": min(counts),
            "max_candidate_count": max(counts),
            "ranking_discrimination_supported": max(counts) > 1,
            "answerable_missed_at_1": [
                record["case"]["id"] for record in records
                if record["case"]["answerable"]
                and not set(record["ranked_ids"][:1]).intersection(record["case"]["relevant_clause_ids"])
            ],
            "answerable_missed_at_3": [
                record["case"]["id"] for record in records
                if record["case"]["answerable"]
                and not set(record["ranked_ids"][:POLICY_SEARCH_TOP_K]).intersection(record["case"]["relevant_clause_ids"])
            ],
        },
        "cases": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="运行当前咨询语料的固定开发集基线。")
    parser.add_argument("--cases", type=Path, default=CURRENT_CASE_FILE)
    parser.add_argument("--validate-only", action="store_true", help="只检查语料和金标，不运行检索。")
    parser.add_argument("--require-reviewed", action="store_true", help="要求知识库与金标已完成人工审核。")
    args = parser.parse_args()
    case_file = args.cases.resolve()
    if not case_file.is_relative_to(PROJECT_ROOT):
        raise ValueError("评测数据集必须位于当前项目内。")
    demo_data = load_demo_data()
    case_set = load_cases(demo_data, case_file)
    rules = load_project_rules()
    evidence_hashes = validate_corpus_evidence(rules)
    if args.require_reviewed or (case_set.split == "test" and not args.validate_only):
        require_human_review(case_set, rules)
    if args.validate_only:
        print(json.dumps({
            "dataset_version": case_set.dataset_version, "case_count": len(case_set.cases),
            "annotation_status": case_set.annotation_status, "corpus_review_status": rules.review_status,
            "corpus_clause_count": len(demo_data.policies.clauses) + len(rules.rules),
            "metric_protocol_version": case_set.metric_protocol_version,
        }, ensure_ascii=False, indent=2))
        return 0
    started_at = datetime.now(UTC)
    source_files = (
        "fixtures/policies.json", "knowledge_base/project_rules.json",
        case_file.relative_to(PROJECT_ROOT).as_posix(),
        "app/data/loader.py", "app/agent/tools.py", "app/services/policy_search.py",
        "app/data/project_rules.py", "app/services/consultation_search.py",
        "scripts/check_policy_search.py", "scripts/evaluate_policy_retrieval.py",
        "requirements.txt",
        "evaluation/rag_evaluation_protocol.md",
        "app/services/hybrid_search.py",
    )
    if case_set.parent_case_file:
        source_files += (case_set.parent_case_file,)
    source_files = tuple(dict.fromkeys((*source_files, *evidence_hashes)))
    source_hashes = {name: file_sha256(PROJECT_ROOT / name) for name in source_files}
    report = asyncio.run(evaluate(case_set, demo_data))
    git_result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
        capture_output=True, text=True, check=True,
    )
    report["run"] = {
        "started_at_utc": started_at.isoformat(),
        "dataset_version": case_set.dataset_version,
        "split": case_set.split,
        "annotation_status": case_set.annotation_status,
        "corpus_review_status": rules.review_status,
        "evaluation_kind": "raw_query_retrieval_trial",
        "llm_called": False,
        "metric_protocol_version": case_set.metric_protocol_version,
        "data_version": demo_data.data_version,
        "policy_version": demo_data.policies.policy_version,
        "corpus_version": case_set.corpus_version,
        "corpus_clause_count": len(demo_data.policies.clauses) + len(load_project_rules().rules),
        "cutoffs": list(CUTOFFS),
        "retrieval_config": {
            "top_k": POLICY_SEARCH_TOP_K, "positive_score_only": True,
            "bm25": {"k1": BM25_K1, "b": BM25_B, "method": BM25_METHOD},
            "query_token_deduplication": True, "document_text": "title + content",
            "tokenizer": "jieba.lcut + casefold + isalnum",
            "tie_break": "candidate_source_order", "aggregation": "macro_average_by_question",
            "precision_denominator": "K; missing positions count as non-relevant",
            "recall_denominator": "all relevant clause IDs; alternatives remain in document recall",
            "evidence_recall_denominator": "required evidence groups; any clause within a group suffices",
        },
        "git_head": git_result.stdout.strip(),
        "sha256": source_hashes,
        "runtime": {
            "python": platform.python_version(),
            "bm25s": version("bm25s"), "jieba": version("jieba"),
        },
        "limitations": [
            f"数据划分={case_set.split}，人工审核状态={case_set.annotation_status}；不可超出该范围解释结果。",
            "语料主要是本项目两类业务的申请流程，不代表真实商家全量政策或生产效果。",
            "语料、金标、指标与返回范围已有版本变化，不能把新旧分数直接解释为算法提升。",
            "严格结果集匹配要求召全金标且不返回额外条款，仅为诊断，不是完整Agent通过率。",
            "负例采用能够回答具体问题的相关性口径；仅主题相近不算有答案。",
            "指标只检查检索条款，不证明模型回答、订单资格判断、数据库或完整办理流程正确。",
            "本脚本不调用LLM，不能据此声称查询改写收益；部分有答案题只评估有依据的部分。",
        ],
    }
    retrieval_config = report["run"]["retrieval_config"]
    retrieval_config["bm25_positive_score_only"] = (
        retrieval_config.pop("positive_score_only")
    )
    retrieval_config.update({
        "method": "bm25_vector_rrf",
        "recall_top_k": RECALL_TOP_K,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_query_prefix": EMBEDDING_QUERY_PREFIX,
        "vector_metric": "cosine",
        "vector_min_score": VECTOR_MIN_SCORE,
        "rrf_k": RRF_K,
    })
    report["run"]["runtime"].update({
        "fastembed": version("fastembed"),
        "numpy": version("numpy"),
        "onnxruntime": version("onnxruntime"),
    })
    if (
        file_sha256(PROJECT_RULES_FILE) != case_set.project_rules_sha256
        or file_sha256(POLICIES_FILE) != case_set.corpus_sha256
        or load_cases(demo_data, case_file) != case_set
        or any(file_sha256(PROJECT_ROOT / name) != digest for name, digest in source_hashes.items())
    ):
        raise ValueError("评测期间语料、样本或代码发生变化，本次结果不可作为固定基线。")
    report_path = PROJECT_ROOT / "evaluation" / (
        f"rag_baseline_{started_at:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.json"
    )
    with report_path.open("x", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2, allow_nan=False)
        report_file.write("\n")
    print(json.dumps(report["summary"], ensure_ascii=True, indent=2))
    print(f"Report: {report_path.relative_to(PROJECT_ROOT).as_posix()}")
    # 相关性失误是实验结果；执行、出处或返回约定损坏才是脚本失败。
    return int(any(report["summary"][name] for name in (
        "citation_failure_case_ids", "return_scope_failure_case_ids", "execution_failure_case_ids",
    )))


if __name__ == "__main__":
    raise SystemExit(main())
