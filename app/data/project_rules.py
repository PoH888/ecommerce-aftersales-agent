"""加载项目流程说明；与正式办理政策及数据库种子资料分开。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.data.loader import PROJECT_ROOT


PROJECT_RULES_FILE = PROJECT_ROOT / "knowledge_base" / "project_rules.json"


class RuleEvidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    path: str = Field(min_length=1)
    symbol: str | None
    quote: str = Field(min_length=1)


class ProjectRule(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    business_types: list[str] = Field(min_length=1)
    content: str = Field(min_length=1)
    evidence: list[RuleEvidence] = Field(min_length=1)


class ProjectRuleFixture(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    data_version: str = Field(min_length=1)
    corpus_version: int = Field(ge=1)
    source_title: str = Field(min_length=1)
    review_status: Literal["pending_user_review", "user_reviewed"] | None = None
    rules: list[ProjectRule] = Field(min_length=1)


def load_project_rules() -> ProjectRuleFixture:
    """只读取固定项目资料；无效来源不会退化成空规则或无命中。"""
    try:
        fixture = ProjectRuleFixture.model_validate_json(
            PROJECT_RULES_FILE.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as error:
        raise ValueError("项目流程资料不可用或内容无效。") from error

    seen_ids: set[str] = set()
    for rule in fixture.rules:
        if rule.id in seen_ids:
            raise ValueError(f"流程资料编号重复：{rule.id}")
        if (
            len(rule.business_types) != len(set(rule.business_types))
            or not set(rule.business_types) <= {"RETURN", "LOGISTICS_EXCEPTION"}
        ):
            raise ValueError(f"流程资料适用类型无效：{rule.id}")
        seen_ids.add(rule.id)
    return fixture
