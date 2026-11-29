"""合并办理政策与流程说明，仅用于咨询检索。"""

from dataclasses import asdict, dataclass
from typing import Literal

from app.data.loader import PROJECT_ROOT, PolicyFixture
from app.data.project_rules import PROJECT_RULES_FILE, ProjectRuleFixture
from app.services.policy_search import select_policy_candidates


@dataclass(frozen=True)
class ConsultationChunk:
    policy_clause_id: str
    policy_version: int | None
    title: str
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"]
    content: str
    source_title: str
    source_location: str
    document_type: Literal["APPLICATION_POLICY", "WORKFLOW_RULE"]
    document_version: int


@dataclass(frozen=True)
class ConsultationCandidateResult:
    status: Literal[
        "READY", "POLICY_SOURCE_UNAVAILABLE", "POLICY_VERSION_CONFLICT",
        "NO_APPLICABLE_POLICY", "KNOWLEDGE_SOURCE_UNAVAILABLE",
        "KNOWLEDGE_VERSION_CONFLICT", "KNOWLEDGE_SOURCE_INVALID",
    ]
    candidates: list[ConsultationChunk]


def select_consultation_candidates(
    policies: PolicyFixture | None,
    project_rules: ProjectRuleFixture | None,
    *,
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"],
    expected_policy_version: int | None = None,
) -> ConsultationCandidateResult:
    selection = select_policy_candidates(
        policies,
        business_type=business_type,
        expected_policy_version=expected_policy_version,
    )
    if selection.status != "READY":
        return ConsultationCandidateResult(status=selection.status, candidates=[])
    if project_rules is None:
        return ConsultationCandidateResult(status="KNOWLEDGE_SOURCE_UNAVAILABLE", candidates=[])
    if policies is None or project_rules.data_version != policies.data_version:
        return ConsultationCandidateResult(status="KNOWLEDGE_VERSION_CONFLICT", candidates=[])

    # 编号跨来源唯一，否则金标和引用都无法确定究竟命中了哪份原文。
    all_ids = [clause.id for clause in policies.clauses] + [rule.id for rule in project_rules.rules]
    if len(all_ids) != len(set(all_ids)):
        return ConsultationCandidateResult(status="KNOWLEDGE_SOURCE_INVALID", candidates=[])

    candidates = [
        ConsultationChunk(
            **asdict(chunk),
            document_type="APPLICATION_POLICY",
            document_version=chunk.policy_version,
        )
        for chunk in selection.candidates
    ]
    source_path = PROJECT_RULES_FILE.relative_to(PROJECT_ROOT).as_posix()
    for index, rule in enumerate(project_rules.rules):
        if business_type not in rule.business_types:
            continue
        candidates.append(ConsultationChunk(
            policy_clause_id=rule.id,
            # 流程资料不是正式办理政策，资料版本单独返回。
            policy_version=None,
            title=rule.title,
            business_type=business_type,
            content=rule.content,
            source_title=project_rules.source_title,
            source_location=f"{source_path}#rules[{index}].content",
            document_type="WORKFLOW_RULE",
            document_version=project_rules.corpus_version,
        ))
    return ConsultationCandidateResult(status="READY", candidates=candidates)
