import json
import re
from asyncio import get_running_loop
from typing import Any, Literal, Self

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from app.agent.model_client import (
    ModelResponse,
    ModelResponseError,
    ModelTimeoutError,
    request_model_async,
)
from app.agent.prompts import EVIDENCE_ASSESSMENT_SYSTEM_PROMPT
from app.config import Settings
from app.services.consultation_search import ConsultationChunk


EvidenceStatus = Literal["FULL", "PARTIAL", "NONE"]
_QUESTION_MARKER = re.compile(
    r"[？?]|请问|多久|多长|多少|何时|是否|能否|能不能|可不可以|怎么|如何|什么|"
    r"几(?:天|小时|周|个月)|哪(?:里|个|种|些|笔)|[吗么呢]\s*[。！.!]?$"
)


class EvidenceCitation(BaseModel):
    """保存一条回答使用的原文引用。

    Attributes:
        clause_id: 本次召回条款的编号。
        quote: 能直接支持回答的正文连续摘录。
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True
    )

    clause_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class AnswerPoint(BaseModel):
    """记录用户一个咨询问点的回答及依据。

    Attributes:
        question: 用户本轮原文中的咨询问点。
        has_sufficient_evidence: 是否已有直接证据支持该问点的确定结论。
        answer: 有直接依据的回答；资料不足时为None。
        citations: 支持该回答的引用，资料不足时为空列表。
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True
    )

    question: str = Field(min_length=1)
    has_sufficient_evidence: bool = Field(
        description="是否有直接证据支持该问点的确定结论；解释无法确认或补充通用规则不算充分证据。"
    )
    answer: str | None = Field(default=None, min_length=1)
    citations: list[EvidenceCitation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_support(self) -> Self:
        """校验回答与引用是否同时存在。

        Returns:
            通过结构校验的当前对象。

        Raises:
            ValueError: 有回答却没有引用，或没有回答却携带支持引用。
        """
        if (
            self.has_sufficient_evidence != (self.answer is not None)
            or self.has_sufficient_evidence != bool(self.citations)
        ):
            raise ValueError("有依据的回答必须附引用；资料不足时二者均留空。")
        return self


class EvidenceAssessment(BaseModel):
    """保存逐问点判断，不表示业务申请已经执行。

    Attributes:
        points: 本轮全部咨询问点，包括暂时无法回答的问点。
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True
    )

    points: list[AnswerPoint] = Field(min_length=1)

    @property
    def status(self) -> EvidenceStatus:
        """根据各问点的支持情况汇总回答充分性。

        Returns:
            全部有回答为FULL；部分有回答为PARTIAL；均无法回答为NONE。
        """
        # 总状态由程序汇总，避免模型额外返回一个相互矛盾的标签
        supported = sum(point.answer is not None for point in self.points)
        if supported == 0:
            return "NONE"
        if supported == len(self.points):
            return "FULL"
        return "PARTIAL"


def validate_evidence_assessment(
    assessment: EvidenceAssessment,
    user_message: str,
    matches: list[ConsultationChunk],
) -> None:
    """核对问点来自本轮原话，引用来自本次召回正文。

    Args:
        assessment: 已通过结构校验的模型判断结果。
        user_message: 用户本轮完整原文。
        matches: 已经过来源、版本和业务范围校验的本次召回条款。

    Raises:
        ModelResponseError: 问点没有原文依据、重复问点、条款未被召回，
            或引用摘录不属于相应条款正文。
    """
    chunks = {chunk.policy_clause_id: chunk for chunk in matches}
    seen_questions: set[str] = set()

    for point in assessment.points:
        if point.question not in user_message:
            raise ModelResponseError("咨询问点必须来自本轮用户原文。")
        if point.question in seen_questions:
            raise ModelResponseError("同一咨询问点不能重复提交。")
        seen_questions.add(point.question)

        for citation in point.citations:
            chunk = chunks.get(citation.clause_id)
            if chunk is None:
                raise ModelResponseError("回答引用了本次未召回的条款。")
            if citation.quote not in chunk.content:
                raise ModelResponseError("回答引用的摘录不属于条款正文。")


EVIDENCE_TOOL_NAME = "assess_evidence"
EVIDENCE_TOOL = {
    "type": "function",
    "function": {
        "name": EVIDENCE_TOOL_NAME,
        "description": "逐问点返回有直接依据的回答及引用，不执行业务操作。",
        "parameters": EvidenceAssessment.model_json_schema(),
    },
}


async def assess_evidence(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    matches: list[ConsultationChunk],
    *,
    action_text: str | None = None,
    deadline: float,
) -> tuple[EvidenceAssessment, ModelResponse | None]:
    """判断召回条款是否能回答咨询，并校验模型引用。

    Args:
        client: 由调用方管理的异步HTTP客户端。
        settings: 现有模型服务配置。
        user_message: 用户本轮完整原文，不改写。
        matches: 已通过来源、版本和业务范围校验的召回条款。
            明确未命中时可为空；检索故障应由外层单独处理。
        action_text: 混合请求中的业务动作原文，纯咨询时为None。
        deadline: 外层传入的整轮截止点，使用事件循环时钟。

    Returns:
        二元组(assessment, response)。没有召回条款时直接返回NONE判断，
        response为None；其他情况保留模型回复供外层记录调用和用量。

    Raises:
        ValueError: 用户消息为空，或动作片段不属于本轮原文。
        ModelRequestError: 模型请求失败或超过截止时间。
        ModelResponseError: 模型输出结构无效，或问点、引用校验失败。
    """
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")
    if action_text is not None and (
        not action_text.strip() or action_text not in user_message
    ):
        raise ValueError("业务动作片段必须来自本轮用户原文。")
    if get_running_loop().time() >= deadline:
        raise ModelTimeoutError("本轮处理时间已用尽。")

    # 空召回没有可供检查的证据，直接说明不足，不额外请求模型
    if not matches:
        assessment = EvidenceAssessment(
            points=[AnswerPoint(question=user_message, has_sufficient_evidence=False)]
        )
        return assessment, None

    payload: dict[str, Any] = {
        "current_message": user_message,
        "business_action_text": action_text,
        "clauses": [
            {
                "clause_id": chunk.policy_clause_id,
                "title": chunk.title,
                "document_type": chunk.document_type,
                "content": chunk.content,
            }
            for chunk in matches
        ],
    }
    response = await request_model_async(
        client,
        settings,
        [
            {"role": "system", "content": EVIDENCE_ASSESSMENT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        [EVIDENCE_TOOL],
        deadline=deadline,
        tool_choice="required",
    )

    if (
        len(response.tool_calls) != 1
        or response.tool_calls[0].name != EVIDENCE_TOOL_NAME
    ):
        raise ModelResponseError("证据判断必须返回一次assess_evidence调用。")

    try:
        assessment = EvidenceAssessment.model_validate(
            response.tool_calls[0].arguments
        )
    except ValidationError as error:
        raise ModelResponseError("证据判断结果结构无效。") from error

    validate_evidence_assessment(assessment, user_message, matches)

    # 两次模型调用可能截取办理语句的不同长度。保留真正的提问和已核实的回答。
    action = (action_text or "").strip("。！.! \t\r\n")
    if action and len(assessment.points) > 1:
        points = []
        for point in assessment.points:
            question = point.question.strip("。！.! \t\r\n")
            if (
                not point.has_sufficient_evidence
                and not _QUESTION_MARKER.search(point.question)
                and (question in action or action in question)
            ):
                continue
            points.append(point)
        if points:
            assessment = EvidenceAssessment(points=points)
    return assessment, response


def render_evidence_reply(
    assessment: EvidenceAssessment,
    user_message: str,
    matches: list[ConsultationChunk],
) -> str:
    """将逐问点判断及真实出处组装成用户答复。

    Args:
        assessment: 已通过结构校验的证据判断。
        user_message: 用户本轮完整原文，供展示前复核问点。
        matches: 本次实际召回条款，提供真实标题、版本和出处。

    Returns:
        有依据部分的回答、引用，以及无法确定部分的明确说明。

    Raises:
        ModelResponseError: 问点或引用不属于本轮原文及召回条款。
    """
    # 展示前复核，避免直接构造的判断对象绕过引用校验
    validate_evidence_assessment(assessment, user_message, matches)
    if assessment.status == "NONE":
        return "本次召回的资料不足以回答你的咨询问题，暂时无法给出确定结论。"

    chunks = {chunk.policy_clause_id: chunk for chunk in matches}
    sections: list[str] = []
    for point in assessment.points:
        if point.answer is None:
            sections.append(
                f"关于“{point.question}”：本次召回资料没有足够依据，无法确定。"
            )
            continue

        lines = [f"关于“{point.question}”：{point.answer}"]
        for citation in point.citations:
            chunk = chunks[citation.clause_id]
            lines.append(
                f"依据：《{chunk.source_title}》·{chunk.title}"
                f"（{chunk.policy_clause_id}，版本{chunk.document_version}，"
                f"出处：{chunk.source_location}）\n"
                f"原文：{citation.quote}"
            )
        sections.append("\n".join(lines))

    return "\n\n".join(sections)
