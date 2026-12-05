from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel

from app.api.dependencies import CurrentUser, ResourceId
from app.data.loader import PROJECT_ROOT
from app.data.project_rules import PROJECT_RULES_FILE, load_project_rules
from app.services.policy_search import build_policy_chunks
from app.services.ticket_query_service import (
    SubmissionLookupResult,
    TicketInfo,
    get_submission_result,
    get_user_ticket,
    list_user_tickets,
)


router = APIRouter(prefix="/api")


class PolicySource(BaseModel):
    """返回一条政策或流程说明的原文。

    Attributes:
        source_id: 答复或方案引用的条款编号。
        version: 本条原文的资料版本。
        document_type: 区分办理政策和项目流程说明。
        title: 条款标题。
        source_title: 条款所在资料的标题。
        source_location: 原文在固定资料中的项目相对位置。
        content: 可直接查验的完整条款原文。
    """

    source_id: str
    version: int
    document_type: Literal["APPLICATION_POLICY", "WORKFLOW_RULE"]
    title: str
    source_title: str
    source_location: str
    content: str


@router.get("/tickets")
async def get_tickets(request: Request, current_user: CurrentUser) -> list[TicketInfo]:
    """查询当前账号自己的已提交工单。

    Args:
        request: 提供数据库会话工厂的请求。
        current_user: 已经登录的可信账号。

    Returns:
        按创建时间倒序排列的工单列表。
    """
    return await list_user_tickets(request.app.state.session_factory, current_user_id=current_user.id)


@router.get("/tickets/{ticket_id}")
async def get_ticket(
    ticket_id: ResourceId, request: Request, current_user: CurrentUser,
) -> TicketInfo:
    """读取当前账号的一张工单及当时保存的依据。

    Args:
        ticket_id: 要查询的正式工单编号。
        request: 提供数据库会话工厂的请求。
        current_user: 已经登录的可信账号。

    Returns:
        已提交工单的完整展示信息。
    """
    ticket = await get_user_ticket(
        request.app.state.session_factory, current_user_id=current_user.id, ticket_id=ticket_id,
    )
    # 缺失与其他账号的工单统一处理，不暴露归属。
    if ticket is None:
        raise HTTPException(status_code=404, detail="找不到可访问的工单。")
    return ticket


@router.get("/proposals/{proposal_id}/submission")
async def find_submission(
    proposal_id: ResourceId, request: Request, response: Response, current_user: CurrentUser,
) -> SubmissionLookupResult:
    """按原方案查询已提交的实际结果，供确认请求超时后核实。

    Args:
        proposal_id: 原确认操作使用的方案编号。
        request: 提供数据库会话工厂的请求。
        response: 用于区分暂未找到结果和数据库故障。
        current_user: 已经登录的可信账号。

    Returns:
        已查询到的工单，或当前尚不能确认提交成功的说明。
    """
    result = await get_submission_result(
        request.app.state.session_factory, current_user_id=current_user.id, proposal_id=proposal_id,
    )
    if result.status == "NOT_FOUND":
        response.status_code = 404
    elif result.status == "QUERY_FAILED":
        response.status_code = 503
    return result


@router.get("/policy-sources/{source_id}")
def get_policy_source(
    source_id: ResourceId,
    request: Request,
    current_user: CurrentUser,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> PolicySource:
    """按条款和版本读取服务端固定的政策或流程资料。

    Args:
        source_id: 要复核的原文条款编号。
        request: 提供应用已校验的演示资料。
        current_user: 已经登录的账号。演示政策对各账号开放。
        version: 答复引用的版本。省略时读取当前版本。

    Returns:
        匹配的原始资料内容和来源位置。
    """
    demo_data = request.app.state.demo_data
    for source in build_policy_chunks(demo_data.policies):
        if source.policy_clause_id == source_id:
            if version is not None and version != source.policy_version:
                raise HTTPException(status_code=404, detail="找不到对应版本的来源。")
            return PolicySource(
                source_id=source_id, version=source.policy_version, document_type="APPLICATION_POLICY",
                title=source.title, source_title=source.source_title,
                source_location=source.source_location, content=source.content,
            )

    # 办理政策之外，只查询项目固定的流程资料，版本或来源异常时明确报错。
    try:
        rules = load_project_rules()
    except ValueError:
        raise HTTPException(status_code=503, detail="流程资料暂不可用。") from None
    if rules.data_version != demo_data.data_version:
        raise HTTPException(status_code=503, detail="当前流程资料版本不匹配。")
    for index, rule in enumerate(rules.rules):
        if rule.id == source_id and (version is None or version == rules.corpus_version):
            path = PROJECT_RULES_FILE.relative_to(PROJECT_ROOT).as_posix()
            return PolicySource(
                source_id=source_id, version=rules.corpus_version, document_type="WORKFLOW_RULE",
                title=rule.title, source_title=rules.source_title,
                source_location=f"{path}#rules[{index}].content", content=rule.content,
            )
    raise HTTPException(status_code=404, detail="找不到对应版本的来源。")
