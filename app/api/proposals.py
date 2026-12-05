from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict

from app.api.dependencies import CurrentUser, ResourceId
from app.services.proposal_service import cancel_proposal
from app.services.submit_service import SubmissionResult, submit_proposal


router = APIRouter(prefix="/api/proposals")


class ProposalActionBody(BaseModel):
    """校验可省略的空请求体，方案及内容由服务端按路径编号读取。"""

    model_config = ConfigDict(extra="forbid")


class CancellationResult(BaseModel):
    """返回取消请求生效情况。

    Attributes:
        proposal_id: 用户点击取消的原方案编号。
        status: 取消已提交为 CANCELLED，方案已变化或繁忙时为 REJECTED。
        message: 可直接显示给用户的处理说明。
    """

    proposal_id: str
    status: Literal["CANCELLED", "REJECTED"]
    message: str


@router.post("/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: ResourceId,
    request: Request,
    response: Response,
    current_user: CurrentUser,
    body: ProposalActionBody | None = None,
) -> SubmissionResult:
    """把当前用户明确确认的原方案交给确定性的提交服务。

    Args:
        proposal_id: 确认卡片绑定的方案编号。
        request: 提供数据库会话工厂的请求。
        response: 未能提交时设置 HTTP 409。
        current_user: 当前经过登录验证的账号。
        body: 可省略的空对象，出现申请字段时由请求校验拒绝。

    Returns:
        数据库已经确认的工单结果，或本次提交被拒绝的说明。
    """
    try:
        # 只传服务端身份及原方案编号，提交内容由锁内读到的方案决定。
        result = await submit_proposal(
            request.app.state.session_factory,
            current_user_id=current_user.id,
            proposal_id=proposal_id,
        )
    except LookupError:
        raise HTTPException(status_code=404, detail="找不到可访问的方案。") from None
    if result.status == "REJECTED":
        response.status_code = 409
    return result


@router.post("/{proposal_id}/cancel")
async def cancel_pending_proposal(
    proposal_id: ResourceId,
    request: Request,
    response: Response,
    current_user: CurrentUser,
    body: ProposalActionBody | None = None,
) -> CancellationResult:
    """取消当前用户明确操作的待确认方案。

    Args:
        proposal_id: 用户点击取消的原方案编号。
        request: 提供数据库会话工厂的请求。
        response: 方案没有被取消时设置 HTTP 409。
        current_user: 当前经过登录验证的账号。
        body: 可省略的空对象，避免用额外字段改变操作对象。

    Returns:
        已确认的取消结果，或本次被拒绝的说明。
    """
    try:
        accepted = await cancel_proposal(
            request.app.state.session_factory,
            current_user_id=current_user.id,
            proposal_id=proposal_id,
        )
    except LookupError:
        raise HTTPException(status_code=404, detail="找不到可访问的方案。") from None
    if accepted:
        return CancellationResult(proposal_id=proposal_id, status="CANCELLED", message="申请已取消。")

    # 过期卡片或正在处理的会话不执行取消，页面可重读当前状态。
    response.status_code = 409
    return CancellationResult(
        proposal_id=proposal_id, status="REJECTED", message="当前方案不能取消，请刷新会话。",
    )
