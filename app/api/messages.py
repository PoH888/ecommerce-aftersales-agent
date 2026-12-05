from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.consultation_turn import ConsultationSearchError
from app.agent.conversation_store import ConversationNotFoundError, InMemoryConversationStore
from app.agent.execution_budget import TurnLimitError
from app.agent.model_client import ModelRequestError, ModelResponseError
from app.agent.order_selection import OrderCandidateChoice
from app.agent.persistent_turn import run_persistent_conversation_turn
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.runtime import ConversationBusyError
from app.agent.tracing import CitedSource, TurnTrace
from app.api.dependencies import CurrentUser, ResourceId
from app.config import Settings
from app.services.conversation_service import load_conversation
from app.services.conversation_turn_service import (
    CandidateSelectionUnavailableError,
    DuplicateClientMessageError,
)
from app.storage import AfterSalesStore


router = APIRouter(prefix="/api/conversations")


class MessageRequest(BaseModel):
    """定义网页发来的一条普通消息。

    Attributes:
        client_message_id: 浏览器为本条消息生成的 UUID，重试沿用原值。
        message: 用户原文，清理外侧空白后交给 Agent。
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    client_message_id: UUID
    message: str = Field(min_length=1, max_length=4000, pattern=r"^[^\x00]+$")


class CandidateSelectionRequest(BaseModel):
    """定义用户点选候选订单时发来的请求。

    Attributes:
        client_message_id: 本次点击的消息 UUID，供重复请求去重。
        batch_id: 页面上所选订单所在的候选批次。
        order_id: 用户明确选择的订单编号。
    """

    model_config = ConfigDict(extra="forbid")

    client_message_id: UUID
    batch_id: UUID
    order_id: str = Field(max_length=128, pattern=r"^order_[A-Za-z0-9_-]+$")


class MessageStatus(BaseModel):
    """提供已保存的本条消息处理进度。

    Attributes:
        client_message_id: 页面重试和恢复处理状态所用的编号。
        turn_id: 服务端首次登记的轮次编号。
        status: 轮次正在处理、成功、失败或中断的实际状态。
        model_calls: 本轮已保存的模型调用次数。
        tool_calls: 本轮已保存的工具调用次数。
        sources: 成功答复中核对通过的政策或流程引用。
    """

    client_message_id: UUID
    turn_id: str
    status: Literal["RUNNING", "SUCCEEDED", "FAILED", "INTERRUPTED"]
    model_calls: int
    tool_calls: int
    sources: list[CitedSource]


class MessageResult(MessageStatus):
    """保存一次网页消息请求返回的进度和可用答复。

    Attributes:
        duplicate: True 表示本请求查回了已有轮次。
        reply: 本请求实际执行成功后的答复，重试时可从会话历史恢复。
        message: 本次出错时可展示的说明。
    """

    duplicate: bool = False
    reply: str | None = None
    message: str | None = None


@router.get("/{conversation_id}/messages/{client_message_id}")
async def get_message_status(
    conversation_id: ResourceId,
    client_message_id: UUID,
    request: Request,
    current_user: CurrentUser,
) -> MessageStatus:
    """根据客户端消息标识查询当前账号的已保存轮次。

    Args:
        conversation_id: 消息所属的会话编号。
        client_message_id: 页面首次发消息时保存的 UUID。
        request: 当前请求，提供数据库会话工厂。
        current_user: 已校验的页面登录账号。

    Returns:
        已保存的轮次状态及展示摘要。

    Raises:
        HTTPException: 没有可访问的匹配记录时返回 404。
    """
    async with request.app.state.session_factory() as session:
        # 查找时同时限制归属和会话，无权限与未登记统一返回未找到。
        store = AfterSalesStore(session, current_user_id=current_user.id)
        record = await store.get_client_message_execution(
            conversation_id=conversation_id, client_message_id=client_message_id.hex,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="找不到可访问的消息轮次。")

        # 只投影页面需要的摘要，原始模型与工具参数留在服务端。
        return MessageStatus(
            client_message_id=client_message_id,
            turn_id=record.execution_id,
            status=record.status,
            model_calls=len(record.summary.get("model_calls", [])),
            tool_calls=len(record.summary.get("tool_calls", [])),
            sources=record.summary.get("cited_sources", []) if record.status == "SUCCEEDED" else [],
        )


async def _run_message(
    conversation_id: str,
    client_message_id: UUID,
    request: Request,
    response: Response,
    current_user: CurrentUser,
    *,
    user_message: str | None = None,
    candidate_choice: OrderCandidateChoice | None = None,
) -> MessageResult:
    """运行一条网页消息，或查回已登记的原轮次。

    Args:
        conversation_id: 要运行的会话编号。
        client_message_id: 本条消息重试时保持不变的 UUID。
        request: 提供经服务端准备的演示资料和数据库资源。
        response: 用于反馈正在处理或上游模型故障的 HTTP 状态码。
        current_user: 登录核验后取得的账号。
        user_message: 用户的普通消息。
        candidate_choice: 用户点选的具体候选批次和订单。

    Returns:
        原轮次或新轮次已经保存的状态以及本次可用的答复。
    """
    state = request.app.state
    duplicate = False
    reply = None
    message = None
    try:
        # 网页请求只恢复当前账号已有会话，每次使用独立的内存快照。
        conversation = await load_conversation(
            state.session_factory, conversation_id=conversation_id, current_user_id=current_user.id,
        )
        conversations = InMemoryConversationStore()
        conversations.remember(conversation, current_user_id=current_user.id)
        try:
            # 查询接口不依赖模型配置，只有发消息时才加载模型配置。
            settings = Settings()
        except ValidationError:
            raise HTTPException(status_code=503, detail="模型配置不可用，请联系演示程序的维护者。") from None

        reply = await run_persistent_conversation_turn(
            state.model_client, settings, user_message,
            session_factory=state.session_factory, store=conversations,
            conversation_id=conversation_id, current_user_id=current_user.id,
            demo_data=state.demo_data, client_message_id=client_message_id,
            candidate_choice=candidate_choice,
        )
    except ConversationNotFoundError:
        raise HTTPException(status_code=404, detail="找不到可访问的会话。") from None
    except DuplicateClientMessageError:
        # 已经登记的消息不占用新轮次，下面继续读取原轮次状态。
        duplicate = True
    except ConversationBusyError:
        raise HTTPException(
            status_code=409, detail={"code": "CONVERSATION_BUSY", "message": "会话正在处理，请稍后重试。"},
        ) from None
    except CandidateSelectionUnavailableError:
        raise HTTPException(
            status_code=409, detail={"code": "CANDIDATE_UNAVAILABLE", "message": "候选已变化，请刷新会话。"},
        ) from None
    except TurnLimitError:
        response.status_code = 504
        message = "本轮超出处理限额，请查看消息状态。"
    except (ModelRequestError, ModelResponseError, ConsultationSearchError):
        response.status_code = 502
        message = "本轮暂未取得可用答复，请查看消息状态。"

    # 以数据库状态为准。服务故障后的收尾若尚未完成，页面可继续查询原消息。
    progress = await get_message_status(conversation_id, client_message_id, request, current_user)
    if duplicate and progress.status == "RUNNING":
        response.status_code = 202
    return MessageResult(**progress.model_dump(), duplicate=duplicate, reply=reply, message=message)


@router.post("/{conversation_id}/messages")
async def send_message(
    conversation_id: ResourceId,
    body: MessageRequest,
    request: Request,
    response: Response,
    current_user: CurrentUser,
) -> MessageResult:
    """通过已有 Agent 处理用户的普通对话。

    Args:
        conversation_id: 浏览器已经创建或恢复的会话编号。
        body: 客户端消息标识和用户原文。
        request: 提供后端应用资源的当前请求。
        response: 本次 HTTP 响应，由执行入口设置状态。
        current_user: 当前登录账号。

    Returns:
        本条消息的已保存执行状态及可用答复。
    """
    return await _run_message(
        conversation_id, body.client_message_id, request, response, current_user,
        user_message=body.message,
    )


@router.post("/{conversation_id}/selection")
async def select_candidate(
    conversation_id: ResourceId,
    body: CandidateSelectionRequest,
    request: Request,
    response: Response,
    current_user: CurrentUser,
) -> MessageResult:
    """选择确实来自当前会话候选批次的一笔订单。

    Args:
        conversation_id: 页面正在使用的会话编号。
        body: 本次点击的消息编号、批次和订单。
        request: 提供后端应用资源的当前请求。
        response: 本次 HTTP 响应，由执行入口设置状态。
        current_user: 当前登录账号。

    Returns:
        本轮选单后的实际执行状态及可用答复。
    """
    return await _run_message(
        conversation_id, body.client_message_id, request, response, current_user,
        candidate_choice=OrderCandidateChoice(batch_id=body.batch_id.hex, order_id=body.order_id),
    )
