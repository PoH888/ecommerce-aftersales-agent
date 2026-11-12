from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4


# 限定会话状态，供后续入口记录处理进度
ConversationStatus = Literal[
    "IDLE",
    "RUNNING",
    "WAITING_FOR_INPUT",
    "WAITING_FOR_CONFIRMATION",
    "FAILED",
]

@dataclass
class ConversationState:
    """保存同一用户在一段售后会话中的上下文。
    
    Attributes:
        conversation_id: 会话编号，供下一轮定位这段会话。
        user_id: 所属用户编号，由程序提供，供读取会话时核对归属。
        status: 处理状态。IDLE 表示空闲，RUNNING 表示处理中。
            WAITING_FOR_INPUT 等待用户补充，WAITING_FOR_CONFIRMATION 等待用户确认，
            FAILED 表示最近一轮处理失败。
        intent: 售后申请类型，识别出退货或物流异常后填写。
        reason: 用户给出的申请原因，供追问和生成申请方案时使用。
        selected_order_id: 用户已明确的订单编号，尚未确定时为 None。
        messages: 已完整结束的轮次消息，按发送顺序供下一轮使用。
        candidate_orders: find_orders 查出的候选订单，保留顺序供展示和选择。
        missing_fields: 当前需要用户补充的字段名，供决定下一问。
    """
    conversation_id: str
    user_id: str
    status: ConversationStatus = "IDLE"
    intent: Literal["RETURN", "LOGISTICS_EXCEPTION"] | None = None
    reason: str | None = None
    selected_order_id: str | None = None

    # 每段会话各用一组列表，避免追加消息或候选时影响其他会话
    messages: list[dict[str, Any]] = field(default_factory=list)
    candidate_orders: list[dict[str, Any]] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)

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