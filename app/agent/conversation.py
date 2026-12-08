from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4
from app.agent.order_selection import OrderCandidateBatch, OrderSelection
from app.services.proposal import Proposal


# 限定当前支持的售后类型，供会话状态和本轮更新共用
AfterSalesIntent = Literal["RETURN", "LOGISTICS_EXCEPTION"]

# 限定会话状态，供入口记录处理进度及程序重启后的中断结果
ConversationStatus = Literal[
    "IDLE",
    "RUNNING",
    "WAITING_FOR_INPUT",
    "WAITING_FOR_CONFIRMATION",
    "FAILED",
    "INTERRUPTED",
]


@dataclass(frozen=True)
class PendingTask:
    """保存等待用户选择订单的任务原文和已展示批次。"""

    goal: str
    batch: OrderCandidateBatch | None = None


@dataclass
class ConversationState:
    """保存同一用户在一段售后会话中的上下文。
    
    Attributes:
        conversation_id: 会话编号，供下一轮定位这段会话。
        user_id: 所属用户编号，由程序提供，供读取会话时核对归属。
        status: 处理状态。IDLE 表示空闲，RUNNING 表示处理中。
            WAITING_FOR_INPUT 等待用户补充，WAITING_FOR_CONFIRMATION 等待用户确认，
            FAILED 表示最近一轮处理失败，INTERRUPTED 表示上一轮因程序退出而中断。
        intent: 已识别的售后类型，用于决定本轮需要补充的信息。
        reason: 用户提供的退货原因或物流问题描述，供后续追问和方案使用。
        order_selection: 已确认的订单及其选择来源，尚未确认时为 None。
        messages: 已完整结束的轮次消息，按发送顺序供下一轮使用。
        candidate_orders: find_orders 查出的候选订单，保留顺序供展示和选择。
        missing_fields: 当前需要用户补充的字段名，供决定下一问。
        displayed_order_batch: 当前实际展示给用户的待选批次，供下一轮解析序号。
        proposal: 本会话最近一次生成的方案。作废后保留记录，尚未生成时为 None。
        pending_task: 等待用户补充订单的规划任务。
    """
    conversation_id: str
    user_id: str
    status: ConversationStatus = "IDLE"
    intent: AfterSalesIntent | None = None
    reason: str | None = None
    order_selection: OrderSelection | None = None

    # 每段会话各用一组列表，避免追加消息或候选时影响其他会话
    messages: list[dict[str, Any]] = field(default_factory=list)
    candidate_orders: list[dict[str, Any]] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    displayed_order_batch: OrderCandidateBatch | None = None
    proposal: Proposal | None = None
    pending_task: PendingTask | None = None

    def invalidate_proposal(self) -> None:
        """使本会话当前的待确认方案失效。"""
        # 检查当前方案是否仍标记为待确认。存在时写回同编号的失效快照
        proposal = self.proposal
        if proposal is not None and proposal.status == "WAITING_FOR_CONFIRMATION":
            self.proposal = proposal.invalidate()

    @property
    def selected_order_id(self) -> str | None:
        """读取当前已确认的订单编号。

        Returns:
            已确认的订单编号。尚未确认时返回 None。
        """
        # 检查会话是否已有核实过的选择。没有时返回 None，供追问判断
        if self.order_selection is None:
            return None
        return self.order_selection.order_id

    @classmethod
    def create(cls, current_user_id: str) -> "ConversationState":
        """为程序已确认的用户创建一段空会话。

        Args:
            current_user_id: 调用方已确认的用户编号，用于绑定会话归属。

        Returns:
            带有新会话编号、空上下文和 IDLE 状态的会话对象。

        Raises:
            ValueError: 用户编号为空或只包含空白字符。
        """  
        # 检查会话所属用户编号是否有内容。为空白时拒绝创建会话
        if not current_user_id.strip():
            raise ValueError("会话所属用户不能为空。")

        # 生成会话编号并绑定当前用户，供后续查找会话和核对归属
        return cls(conversation_id=uuid4().hex, user_id=current_user_id)
