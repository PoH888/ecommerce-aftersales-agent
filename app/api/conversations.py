from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from app.agent.conversation import (
    AfterSalesIntent,
    ConversationState,
    ConversationStatus,
)
from app.agent.conversation_store import ConversationNotFoundError
from app.agent.order_selection import OrderCandidateBatch
from app.api.dependencies import ResourceId, require_current_user
from app.data.loader import DemoData, DemoUser
from app.services.conversation_service import (
    create_conversation,
    load_conversation,
)
from app.services.policy_search import PolicyChunk


# 将创建和查询接口放在同一个会话路径下，供页面统一调用。
router = APIRouter(prefix="/api/conversations")


class ConversationMessageResponse(BaseModel):
    """表示页面消息区的一条文本消息。

    Attributes:
        role: 消息发送方。user 表示用户，assistant 表示 Agent。
        content: 消息正文，供页面以纯文本展示。
    """

    role: Literal["user", "assistant"]
    content: str


class ProposalPreview(BaseModel):
    """保存待确认卡片需要展示的已核查信息。

    Attributes:
        proposal_id: 页面确认、取消或查询结果时使用的原方案编号。
        order_id: 实际申请针对的订单编号。
        business_type: 实际申请类型。
        reason: 提交时使用的原申请原因。
        eligibility_reason: 程序判断通过资格检查的依据。
        expires_at: 方案有效期的终点。
        policy: 生成此方案时保存的政策原文和来源。
    """

    proposal_id: str
    order_id: str
    business_type: AfterSalesIntent
    reason: str
    eligibility_reason: str
    expires_at: datetime
    policy: PolicyChunk


class ConversationResponse(BaseModel):
    """表示页面创建或查询会话后获得的快照。

    Attributes:
        conversation_id: 会话编号，供页面发送消息或再次查询。
        status: 已保存的处理状态，供页面恢复当前进度。
        intent: 已识别的售后类型。尚未明确时为 None。
        selected_order_id: 用户已选中的订单编号。尚未选中时为 None。
        missing_fields: 仍需用户补充的字段，供页面提示下一步。
        messages: 已保存且可展示的文本消息，保持原有顺序。
        candidate_batch: 当前可选的候选批次，没有待选订单时为空。
        proposal: 当前可供确认的方案，没有有效方案时为空。
    """

    conversation_id: str
    status: ConversationStatus
    intent: AfterSalesIntent | None
    selected_order_id: str | None
    missing_fields: list[str]
    messages: list[ConversationMessageResponse]
    candidate_batch: OrderCandidateBatch | None = None
    proposal: ProposalPreview | None = None


def _to_conversation_response(
    conversation: ConversationState,
    *,
    demo_data: DemoData,
) -> ConversationResponse:
    """将业务会话转换为页面使用的快照。

    Args:
        conversation: 已创建或已按当前用户归属查询出的会话。
        demo_data: 当前订单资料，用于检查候选是否仍属于这个账号。

    Returns:
        包含会话状态和可展示消息的响应。消息保留原顺序，
        系统、工具及非文本消息跳过。
    """
    # 按原顺序收集可展示的消息，供页面恢复聊天记录。
    messages: list[ConversationMessageResponse] = []
    for message in conversation.messages:
        # 读取这条消息的发送方和正文，作为展示检查的依据。
        role = message.get("role")
        content = message.get("content")

        # 检查是否是用户或助手发出的文本。其他记录跳过。
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue

        # 将通过检查的记录转换为页面消息，只保留发送方和正文。
        messages.append(ConversationMessageResponse(role=role, content=content))

    # 候选必须仍属于当前账号。只在等待选单时发送可以点击的批次。
    candidate_batch = None
    batch = conversation.displayed_order_batch
    if (
        conversation.status == "WAITING_FOR_INPUT"
        and conversation.missing_fields == ["selected_order_id"]
        and batch is not None
    ):
        allowed_order_ids = {order.id for order in demo_data.orders if order.user_id == conversation.user_id}
        orders = tuple(order for order in batch.orders if order.order_id in allowed_order_ids)
        if orders:
            candidate_batch = OrderCandidateBatch(batch_id=batch.batch_id, orders=orders)

    # 确认卡片只使用已复核的原方案信息，页面操作只传方案编号。
    preview = None
    proposal = conversation.proposal
    if conversation.status == "WAITING_FOR_CONFIRMATION" and proposal is not None:
        preview = ProposalPreview(
            proposal_id=proposal.proposal_id,
            order_id=proposal.order_id,
            business_type=proposal.business_type,
            reason=proposal.reason,
            eligibility_reason=proposal.eligibility_reason,
            expires_at=proposal.expires_at,
            policy=proposal.policy,
        )

    # 按公开字段组装快照，页面凭会话编号继续操作，凭状态恢复进度。
    return ConversationResponse(
        conversation_id=conversation.conversation_id,
        status=conversation.status,
        intent=conversation.intent,
        selected_order_id=conversation.selected_order_id,
        missing_fields=conversation.missing_fields,
        messages=messages,
        candidate_batch=candidate_batch,
        proposal=preview,
    )


@router.post("", status_code=201, response_model=ConversationResponse)
async def create_conversation_endpoint(
    request: Request,
    current_user: Annotated[DemoUser, Depends(require_current_user)],
) -> ConversationResponse:
    """为当前登录账号创建一段空会话。

    Args:
        request: 当前 HTTP 请求，用于取得应用的数据库会话工厂。
        current_user: 身份依赖从 Cookie 查出的演示账号。

    Returns:
        已经保存的空会话快照，状态为 IDLE，消息列表为空。

    Raises:
        SQLAlchemyError: 创建或提交失败，由统一异常处理返回 503。
    """
    # 为当前账号创建会话。会话归属只取自已核验的登录账号。
    conversation = await create_conversation(
        request.app.state.session_factory,
        current_user_id=current_user.id,
    )

    # 创建服务提交成功后，才把新会话编号和初始状态交给页面。
    return _to_conversation_response(conversation, demo_data=request.app.state.demo_data)


@router.get("/{conversation_id}", response_model=ConversationResponse)
async def get_conversation_endpoint(
    conversation_id: ResourceId,
    request: Request,
    current_user: Annotated[DemoUser, Depends(require_current_user)],
) -> ConversationResponse:
    """读取当前登录账号名下的一段会话。

    Args:
        conversation_id: URL 中的会话编号，用于定位要查询的记录。
        request: 当前 HTTP 请求，用于取得应用的数据库会话工厂。
        current_user: 身份依赖从 Cookie 查出的演示账号。

    Returns:
        当前账号有权查看的会话快照。

    Raises:
        HTTPException: 会话不存在或属于其他账号时，统一返回 404。
        SQLAlchemyError: 数据库查询失败，由统一异常处理返回 503。
    """
    try:
        # 同时核对会话和账号。查看时复核方案，过期方案隐藏但不写入作废状态。
        conversation = await load_conversation(
            request.app.state.session_factory,
            conversation_id=conversation_id,
            current_user_id=current_user.id,
            demo_data=request.app.state.demo_data,
            read_only=True,
        )
    except ConversationNotFoundError as error:
        # 当前账号查不到时统一返回 404，避免透露其他账号的会话是否存在。
        raise HTTPException(
            status_code=404,
            detail="找不到可访问的会话。",
        ) from error

    # 归属检查已通过，将存储状态和可展示消息交给页面。
    return _to_conversation_response(conversation, demo_data=request.app.state.demo_data)
