from dataclasses import dataclass
from typing import Literal

import httpx

from app.agent.conversation import ConversationState
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.prompts import ROUTED_TURN_PROMPT_SNAPSHOT
from app.agent.runtime import run_conversation_turn
from app.agent.tracing import TurnTrace
from app.config import Settings
from app.data.loader import DemoData
from app.services.proposal import Proposal
from scripts.dev_cases import DevCase


@dataclass(frozen=True)
class ReplayTurn:
    """保存一轮开发对话的输入、答复和业务状态。

    Attributes:
        number: 此案例内的轮次编号，从 1 开始。
        user_message: 本轮实际发送的用户原文。
        reply: Agent 返回的答复。执行抛出异常时为 None。
        followup_kind: 本轮识别出的追问类型。无法对应案例的追问条件时为 None。
        missing_fields: 本轮结束时仍缺少的字段，供定位追问原因。
        candidate_order_ids: 本轮展示的候选订单号，保留展示顺序。
        selected_order_id: 本轮结束时已确认的订单号。尚未选中时为 None。
        proposal: 本轮结束时会话中保存的方案。尚未生成时为 None。
        trace: 本轮的模型调用、工具调用、耗时和用量记录。
    """

    number: int
    user_message: str
    reply: str | None
    followup_kind: str | None
    missing_fields: tuple[str, ...]
    candidate_order_ids: tuple[str, ...]
    selected_order_id: str | None
    proposal: Proposal | None
    trace: TurnTrace


@dataclass(frozen=True)
class ReplayFailure:
    """保存导致案例提前停止的第一处问题。

    Attributes:
        turn_number: 发生失败的轮次编号。
        stage: RUN_TURN 表示执行异常，MATCH_FOLLOWUP 表示追问条件不匹配。
        detail: 异常类名，或预期和实际追问类型的差异说明。
    """

    turn_number: int
    stage: Literal["RUN_TURN", "MATCH_FOLLOWUP"]
    detail: str


@dataclass(frozen=True)
class CaseReplay:
    """保存一个案例的完整回放记录，供后续核对业务结果。

    Attributes:
        case_id: 原案例编号，用于对应预期结果。
        conversation: 最终会话状态，供判分读取售后类型、订单和方案。
        turns: 已执行轮次，包含导致提前停止的轮次。
        failure: 首次回放失败。案例给定的输入均执行完毕时为 None。
    """

    case_id: str
    conversation: ConversationState
    turns: tuple[ReplayTurn, ...]
    failure: ReplayFailure | None


def _classify_followup(conversation: ConversationState) -> str | None:
    """把会话实际提出的追问转换成案例中的触发条件。

    Args:
        conversation: 本轮结束后的会话，提供状态、待补字段和展示的候选。

    Returns:
        可匹配案例 when 字段的追问类型。其余情况返回 None。
    """
    # 检查会话是否正在等待用户补充。已结束或执行失败时跳过匹配
    if conversation.status != "WAITING_FOR_INPUT":
        return None

    # 检查是否缺少已选订单且展示了候选。有候选时才能发送选单回复
    batch = conversation.displayed_order_batch
    if (
        conversation.missing_fields == ["selected_order_id"]
        and batch is not None
        and batch.orders
    ):
        return "ASK_ORDER_SELECTION"

    # 检查是否在办理退货且只缺申请原因。满足时允许发送退货原因
    if conversation.intent == "RETURN" and conversation.missing_fields == ["reason"]:
        return "ASK_RETURN_REASON"

    return None


async def run_dev_case(
    client: httpx.AsyncClient,
    settings: Settings,
    case: DevCase,
    *,
    demo_data: DemoData,
) -> CaseReplay:
    """通过终端使用的 Agent 入口重放一条开发案例。

    Args:
        client: 调用方管理的异步 HTTP 客户端，供各轮模型请求复用。
        settings: 模型服务配置和单轮执行预算。
        case: 已校验的案例，提供执行用户、固定时间和对话输入。
        demo_data: 与案例版本一致的演示资料。

    Returns:
        案例的轮次记录、最终会话和首次回放失败。
    """
    # 每条案例新建会话。同一案例的各轮共用它，避免用到上一条案例的上下文
    store = InMemoryConversationStore()
    conversation = store.create(current_user_id=case.user_id)
    user_message = case.input
    turns: list[ReplayTurn] = []
    failure: ReplayFailure | None = None

    # 每轮结束后匹配下一条预定回复。末尾的 None 表示这就是最后一轮
    for number, next_followup in enumerate([*case.followups, None], start=1):
        # 每轮单独计时并记录调用，便于定位失败发生在哪一轮
        trace = TurnTrace.start(
            model_name=settings.model_name,
            system_prompt=ROUTED_TURN_PROMPT_SNAPSHOT,
        )
        reply: str | None = None

        try:
            # 使用案例用户和固定业务时间，通过终端的会话入口运行本轮
            reply = await run_conversation_turn(
                client,
                settings,
                user_message,
                store=store,
                conversation_id=conversation.conversation_id,
                current_user_id=case.user_id,
                demo_data=demo_data,
                trace=trace,
                now=case.now,
            )
        except Exception as error:
            # 执行异常时结束记录，保存失败轮次和异常类名，供报告定位
            trace.finish(error)
            failure = ReplayFailure(
                turn_number=number,
                stage="RUN_TURN",
                detail=type(error).__name__,
            )
        else:
            trace.finish()

        # 保存本轮待补字段和候选。后续选单会清空候选，因此要在这里留存
        followup_kind = _classify_followup(conversation)
        batch = conversation.displayed_order_batch
        turns.append(
            ReplayTurn(
                number=number,
                user_message=user_message,
                reply=reply,
                followup_kind=followup_kind,
                missing_fields=tuple(conversation.missing_fields),
                candidate_order_ids=(
                    tuple(order.order_id for order in batch.orders)
                    if batch is not None
                    else ()
                ),
                selected_order_id=conversation.selected_order_id,
                proposal=conversation.proposal,
                trace=trace,
            )
        )

        # 执行失败或案例已用完输入时结束回放，保留已获得的结果
        if failure is not None or next_followup is None:
            break

        # 对照案例约定的追问类型。匹配失败时记录差异并停止发送
        if followup_kind != next_followup.when:
            failure = ReplayFailure(
                turn_number=number,
                stage="MATCH_FOLLOWUP",
                detail=(
                    f"预期追问 {next_followup.when}，"
                    f"实际为 {followup_kind or '未出现可匹配的追问'}。"
                ),
            )
            break

        # 追问匹配后，把案例中的用户原文作为同一会话的下一条输入
        user_message = next_followup.reply

    # 将各轮证据和最终会话交给下一单元判分
    return CaseReplay(
        case_id=case.id,
        conversation=conversation,
        turns=tuple(turns),
        failure=failure,
    )
