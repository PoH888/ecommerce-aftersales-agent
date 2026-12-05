import httpx

from asyncio import timeout_at
from time import perf_counter
from uuid import uuid4

from app.agent.conversation import AfterSalesIntent
from app.agent.execution_budget import TurnBudget, TurnLimitError
from app.agent.tools import execute_tool
from app.agent.tracing import (
    CitedSource,
    ModelCallTrace,
    ToolCallTrace,
    TurnTrace,
    summarize_tool_arguments,
)
from app.data.loader import DemoData
from app.services.consultation_search import ConsultationChunk
from app.agent.evidence_assessment import (
    EvidenceAssessment,
    assess_evidence,
    render_evidence_reply,
)
from app.agent.question_routing import RoutingDecision
from app.config import Settings


class ConsultationSearchError(RuntimeError):
    """表示咨询检索发生故障，不能当成普通的没有命中。

    Attributes:
        code: 现有检索工具返回的错误码。
    """

    def __init__(self, code: str, message: str) -> None:
        """保存检索错误码及说明。

        Args:
            code: 检索工具返回的错误码。
            message: 检索工具返回的错误说明。
        """
        super().__init__(message)
        self.code = code


async def retrieve_consultation_chunks(
    user_message: str,
    *,
    business_type: AfterSalesIntent | None,
    current_user_id: str,
    demo_data: DemoData | None,
    budget: TurnBudget,
    trace: TurnTrace | None = None,
) -> list[ConsultationChunk]:
    """使用用户原文检索咨询资料，不执行申请变更。

    Args:
        user_message: 用户本轮完整原文，不改写为其他查询。
        business_type: 咨询资料范围；None表示分别查询现有两类资料。
            仅用于筛选资料，不能据此修改会话的申请类型。
        current_user_id: 调用方已核对的当前用户编号。
        demo_data: 现有政策快照；不可用时由检索工具返回明确错误。
        budget: 意图识别、咨询和业务流程共用的整轮预算。
        trace: 本轮执行记录；None表示不记录工具事件。

    Returns:
        按查询范围和原有排名保序、按条款编号去重的资料列表。
        所查询范围均未命中时返回空列表。

    Raises:
        ValueError: 用户问题或用户编号为空白。
        TurnLimitError: 整轮超时，或剩余工具次数不足。
        ConsultationSearchError: 检索工具返回非NO_POLICY_MATCH的错误。
        TimeoutError: 工具自身发生其他超时。
        CancelledError: 调用方取消任务。
    """
    if not user_message.strip():
        raise ValueError("用户问题不能为空。")
    if not current_user_id.strip():
        raise ValueError("用户编号不能为空。")

    scopes = (
        ["RETURN", "LOGISTICS_EXCEPTION"]
        if business_type is None else [business_type]
    )
    budget.check_deadline()
    # 通用咨询需要查询两个范围，提前检查，避免额度只够查询一半
    if budget.remaining_tool_calls < len(scopes):
        raise TurnLimitError("本轮剩余工具次数不足以完成咨询检索。")

    matches: list[ConsultationChunk] = []
    seen_ids: set[str] = set()

    for scope in scopes:
        arguments = {"business_type": scope, "query": user_message}
        arguments_summary = (
            summarize_tool_arguments("search_policy", arguments)
            if trace is not None else {}
        )
        call_number = budget.take_tool_call()
        event: ToolCallTrace | None = None
        if trace is not None:
            event = ToolCallTrace(
                call_number=call_number,
                # 本次检索由程序调度，不属于模型提出的工具调用
                model_call_number=None,
                call_id=f"consultation_{uuid4().hex}",
                tool_name="search_policy",
                arguments_summary=arguments_summary,
            )
            trace.tool_calls.append(event)

        started_clock = perf_counter()
        search_timeout = timeout_at(budget.deadline)
        try:
            async with search_timeout:
                result = await execute_tool(
                    "search_policy",
                    arguments,
                    current_user_id=current_user_id,
                    demo_data=demo_data,
                )
            # 同步检索期间不能被事件循环中断，返回后仍须复核时限
            budget.check_deadline()
            scope_matches = (
                [ConsultationChunk(**row) for row in result["data"]["matches"]]
                if result["ok"] else []
            )
            if event is not None:
                event.status = "SUCCEEDED" if result["ok"] else "BUSINESS_ERROR"
                event.error_code = (
                    None if result["ok"] else result["error"]["code"]
                )
        except BaseException as error:
            turn_timed_out = (
                isinstance(error, TimeoutError) and search_timeout.expired()
            )
            if event is not None:
                event.status = "FAILED"
                event.error_stage = "EXECUTE"
                event.error_type = (
                    "TurnLimitError" if turn_timed_out else type(error).__name__
                )
            if turn_timed_out:
                raise TurnLimitError("本轮处理时间已用尽。") from error
            raise
        finally:
            if event is not None:
                event.duration_ms = round(
                    (perf_counter() - started_clock) * 1000, 3
                )

        # 只有明确未命中才允许继续；来源、版本或服务故障不能冒充资料不足
        if not result["ok"] and result["error"]["code"] != "NO_POLICY_MATCH":
            raise ConsultationSearchError(
                result["error"]["code"], result["error"]["message"]
            )

        for chunk in scope_matches:
            if chunk.policy_clause_id not in seen_ids:
                seen_ids.add(chunk.policy_clause_id)
                matches.append(chunk)

    return matches

async def answer_consultation(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    decision: RoutingDecision,
    current_user_id: str,
    demo_data: DemoData | None,
    budget: TurnBudget,
    trace: TurnTrace | None = None,
) -> tuple[EvidenceAssessment, str]:
    """检索并回答本轮咨询，不执行混合请求中的业务动作。

    Args:
        client: 由调用方管理的异步HTTP客户端。
        settings: 现有模型服务配置。
        user_message: 用户本轮完整原文，同时用于检索和问点校验。
        decision: 已校验的咨询或混合请求分流结果。
        current_user_id: 调用方已核对的当前用户编号。
        demo_data: 现有政策快照。
        budget: 与分类及后续业务流程共用的整轮预算。
        trace: 本轮执行记录；None表示不记录执行事件。

    Returns:
        二元组(assessment, reply)。assessment保存逐问点判断，
        reply包含有依据的回答、真实出处及资料不足的说明。
        判断结果仅表示本次证据的支持情况，不代表办理资格。

    Raises:
        ValueError: 问题或用户编号为空白、路线无需检索，
            或业务动作片段不属于本轮原文。
        TurnLimitError: 整轮超时，或模型、工具次数不足。
        ConsultationSearchError: 检索发生来源、版本或服务故障。
        ModelRequestError: 证据判断的模型请求失败或超时。
        ModelResponseError: 判断结构、问点或引用无效。
        TimeoutError: 检索工具自身发生其他超时。
        CancelledError: 调用方取消任务。
    """
    if not decision.needs_retrieval:
        raise ValueError("只有咨询或混合请求可以进入咨询答复流程。")
    if (
        decision.action_text is not None
        and decision.action_text not in user_message
    ):
        raise ValueError("业务动作片段必须来自本轮用户原文。")

    matches = await retrieve_consultation_chunks(
        user_message,
        business_type=decision.business_type,
        current_user_id=current_user_id,
        demo_data=demo_data,
        budget=budget,
        trace=trace,
    )
    budget.check_deadline()

    # 空召回会直接返回NONE，不占用模型次数；有资料时在请求前计数
    model_call_number = budget.take_model_call() if matches else None
    started_clock = perf_counter()
    try:
        assessment, response = await assess_evidence(
            client,
            settings,
            user_message,
            matches,
            action_text=decision.action_text,
            deadline=budget.deadline,
        )
    except BaseException as error:
        if trace is not None and model_call_number is not None:
            trace.model_calls.append(
                ModelCallTrace(
                    call_number=model_call_number,
                    status="FAILED",
                    duration_ms=round(
                        (perf_counter() - started_clock) * 1000, 3
                    ),
                    error_type=type(error).__name__,
                )
            )
        raise

    if (
        trace is not None
        and model_call_number is not None
        and response is not None
    ):
        trace.model_calls.append(
            ModelCallTrace(
                call_number=model_call_number,
                status="SUCCEEDED",
                duration_ms=round(
                    (perf_counter() - started_clock) * 1000, 3
                ),
                model=response.model,
                model_version=response.model_version,
                tool_call_count=len(response.tool_calls),
                usage=(
                    response.usage.model_copy()
                    if response.usage is not None else None
                ),
            )
        )

    budget.check_deadline()
    reply = render_evidence_reply(assessment, user_message, matches)
    budget.check_deadline()
    if trace is not None:
        trace.evidence_status = assessment.status
        # 展示校验已通过，记录真正引用的条款和原文版本，保留首次出现的顺序。
        versions = {chunk.policy_clause_id: chunk.document_version for chunk in matches}
        cited_ids = dict.fromkeys(
            citation.clause_id
            for point in assessment.points
            for citation in point.citations
        )
        trace.cited_sources = [
            CitedSource(source_id=source_id, version=versions[source_id])
            for source_id in cited_ids
        ]
    return assessment, reply
