from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Literal
from uuid import uuid4

from app.services.policy_search import PolicyChunk


# 从方案创建时刻起计算有效期
PROPOSAL_TTL = timedelta(minutes=15)


@dataclass(frozen=True)
class Proposal:
    """保存一笔售后申请在等待确认时的内容和核查依据。

    Attributes:
        proposal_id: 方案编号，用于区分同一会话先后生成的方案。
        user_id: 申请人编号，用于核对方案归属。
        conversation_id: 生成方案的会话编号，用于定位申请上下文。
        order_id: 用户已选定的订单编号，用于展示和复核。
        business_type: 申请类型。RETURN 表示退货，LOGISTICS_EXCEPTION 表示物流异常。
        reason: 用户给出的退货原因或物流问题描述，用于确认申请内容。
        eligibility_reason: 程序判断符合资格的理由，用于解释核查结论。
        facts: 核查时用到的事实，包含订单事实版本，用于复核。
        data_version: 核查时使用的演示资料版本。
        rule_version: 核查时使用的程序资格规则版本。
        policy: 命中的政策条款，包含原文、出处和政策版本。
        created_at: 方案创建时间，以 UTC 保存。
        expires_at: 方案到期时间。到达该时刻即失效。
        status: 记录状态。WAITING_FOR_CONFIRMATION 表示待确认，INVALIDATED 表示已作废。
    """

    proposal_id: str
    user_id: str
    conversation_id: str
    order_id: str
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"]
    reason: str
    eligibility_reason: str
    facts: Mapping[str, str | int | bool | None]
    data_version: str
    rule_version: int
    policy: PolicyChunk
    created_at: datetime
    expires_at: datetime
    status: Literal["WAITING_FOR_CONFIRMATION", "INVALIDATED"]

    def is_active(self, *, now: datetime) -> bool:
        """判断这份方案在指定时间是否仍处于有效待确认状态。

        Args:
            now: 调用方提供的带时区检查时间。

        Returns:
            状态为等待确认且时间落在有效期内时返回 True，否则返回 False。

        Raises:
            ValueError: 检查时间缺少时区。
        """
        # 检查调用方的时间是否带时区。缺少时区时拒绝判断
        if now.utcoffset() is None:
            raise ValueError("方案检查时间必须带时区。")

        # 检查方案状态和时间。创建时刻有效，到期时刻失效
        return (
            self.status == "WAITING_FOR_CONFIRMATION"
            and self.created_at <= now < self.expires_at
        )

    def invalidate(self) -> "Proposal":
        """将当前方案标记为失效。

        Returns:
            编号和内容相同的失效快照，供调用方写回会话。
        """
        # 保留用户看过的申请内容，只更新方案状态。
        return replace(self, status="INVALIDATED")


def create_proposal(
    *,
    user_id: str,
    conversation_id: str,
    order_id: str,
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"],
    reason: str,
    eligibility_reason: str,
    facts: Mapping[str, str | int | bool | None],
    data_version: str,
    rule_version: int,
    policy: PolicyChunk,
    now: datetime,
) -> Proposal:
    """将调用方已核查的申请信息封存为待确认方案。

    Args:
        user_id: 执行环境确认的申请人编号。
        conversation_id: 当前申请所属的会话编号。
        order_id: 用户已选定且通过归属核对的订单编号。
        business_type: 已确认的退货或物流异常类型。
        reason: 用户给出的申请原因或问题描述。
        eligibility_reason: 资格规则返回的符合理由。
        facts: 资格核查用到的订单和物流事实，值为标量或 None。
        data_version: 资格核查使用的演示资料版本。
        rule_version: 资格核查使用的程序规则版本。
        policy: 与申请类型匹配的当前政策条款。
        now: 调用方提供的带时区创建时间。

    Returns:
        带有独立编号、核查依据和到期时间的待确认方案。

    Raises:
        ValueError: 创建时间缺少时区。
    """
    # 检查创建时间是否带时区。缺少时区时停止创建
    if now.utcoffset() is None:
        raise ValueError("方案创建时间必须带时区。")

    # 将创建时间转成 UTC，按实际经过的 15 分钟计算到期时间
    created_at = now.astimezone(UTC)
    expires_at = created_at + PROPOSAL_TTL

    # 复制核查事实，再设为只读。原字典后续变化时，方案仍保留原值
    facts_snapshot = MappingProxyType(dict(facts))

    # 为这份申请分配独立编号，供会话保存并展示给用户确认
    return Proposal(
        proposal_id=uuid4().hex,
        user_id=user_id,
        conversation_id=conversation_id,
        order_id=order_id,
        business_type=business_type,
        reason=reason,
        eligibility_reason=eligibility_reason,
        facts=facts_snapshot,
        data_version=data_version,
        rule_version=rule_version,
        policy=policy,
        created_at=created_at,
        expires_at=expires_at,
        status="WAITING_FOR_CONFIRMATION",
    )