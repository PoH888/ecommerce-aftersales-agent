from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from app.data.loader import DemoLogisticsEvent, DemoOrder


# 退货时限包含送达后的第 168 小时
RETURN_WINDOW = timedelta(hours=168)

# 物流异常申请要求最后一次更新距今严格超过 72 小时
LOGISTICS_UPDATE_THRESHOLD = timedelta(hours=72)

# 标记代码中的资格规则版本，供后续复核
ELIGIBILITY_RULE_VERSION = 1


@dataclass(frozen=True)
class EligibilityResult:
    """记录一次资格判断的结论和依据。

    Attributes:
        status: 资格结论，分为符合、不符合、无法判断。
        reason: 本次得出该结论的具体理由，供调用方展示。
        facts: 本次核对使用的事实和判断时间，供后续复核。
        rule_version: 本次使用的程序规则版本。
    """

    status: Literal["ELIGIBLE", "INELIGIBLE", "UNDETERMINED"]
    reason: str
    facts: dict[str, str | int | bool | None]
    rule_version: int = ELIGIBILITY_RULE_VERSION


def evaluate_return_eligibility(
    order: DemoOrder,
    *,
    now: datetime,
) -> EligibilityResult:
    """根据可信订单资料判断是否满足退货资格。

    Args:
        order: 已核对归属的订单，提供订单状态、可退标记和送达时间。
        now: 调用方提供的带时区判断时间。测试时可传入固定时间。

    Returns:
        EligibilityResult: 包含资格结论、具体理由、所用事实和规则版本。

    Raises:
        ValueError: 调用方提供的判断时间没有时区。
    """
    # 检查调用方的判断时间是否带时区。缺少时区时终止，避免按本机时区猜测
    if now.utcoffset() is None:
        raise ValueError("判断时间必须带时区。")

    # 取订单实际送达时间，用于记录事实和计算退货时限
    delivered_at = order.delivered_at
    facts: dict[str, str | int | bool | None] = {
        # 保存订单编号和事实版本，供后续定位本次核查的订单
        "order_id": order.id,
        "order_version": order.version,
        # 保存订单状态和商品可退标记，供后续复核业务条件
        "order_status": order.status,
        "returnable": order.returnable,
        # 将时间转成保留时区的字符串。缺少送达时间时保留 None
        "delivered_at": delivered_at.isoformat() if delivered_at is not None else None,
        "checked_at": now.isoformat(),
    }

    # 检查订单是否已送达。其他订单状态不满足退货条件
    if order.status != "DELIVERED":
        return EligibilityResult("INELIGIBLE", "退货要求订单已送达。", facts)

    # 已送达的订单需要实际送达时间。没有时间时无法核对退货时限
    if delivered_at is None:
        return EligibilityResult("UNDETERMINED", "订单缺少送达时间。", facts)

    # 将两个时间转成 UTC 再相减，按实际经过的时长计算
    elapsed = now.astimezone(UTC) - delivered_at.astimezone(UTC)

    # 检查送达时间是否晚于判断时间。时长为负时无法判断资格
    if elapsed < timedelta(0):
        return EligibilityResult("UNDETERMINED", "送达时间晚于判断时间。", facts)

    # 检查商品是否标记为可退。商品不可退时返回不符合
    if not order.returnable:
        return EligibilityResult("INELIGIBLE", "该商品标记为不可退。", facts)

    # 只有严格超过 168 小时才算超期，恰好 168 小时仍在时限内
    if elapsed > RETURN_WINDOW:
        return EligibilityResult("INELIGIBLE", "距送达已超过 168 小时。", facts)

    # 订单状态、商品可退标记和退货时限均满足时返回符合
    return EligibilityResult("ELIGIBLE", "订单已送达，商品可退，且在退货期限内。", facts)

def evaluate_logistics_exception_eligibility(
    order: DemoOrder,
    latest_event: DemoLogisticsEvent | None,
    *,
    now: datetime,
) -> EligibilityResult:
    """根据订单和最后一条物流事件判断物流异常申请资格。

    Args:
        order: 已核对归属的订单，提供订单状态和事实版本。
        latest_event: 同一订单中序号最大的物流事件。None 表示暂无记录。
        now: 调用方提供的带时区判断时间。测试时可传入固定时间。

    Returns:
        EligibilityResult: 包含资格结论、具体理由、所用事实和规则版本。

    Raises:
        ValueError: 调用方提供的判断时间没有时区。
    """
    # 检查判断时间是否带时区。缺少时区时终止，避免按本机时区猜测
    if now.utcoffset() is None:
        raise ValueError("判断时间必须带时区。")

    # 取最后一条事件的发生时间。没有事件时保留 None
    occurred_at = latest_event.occurred_at if latest_event is not None else None
    facts: dict[str, str | int | bool | None] = {
        "order_id": order.id,              # 保存订单编号和事实版本，供后续定位本次核查的订单
        "order_version": order.version,
        "order_status": order.status,      # 保存订单状态，供后续核对订单是否已发货且尚未送达
        "latest_event_sequence_no": (      # 保存用于判断的事件序号。没有事件时保留 None
            latest_event.sequence_no if latest_event is not None else None
        ),
        # 将事件时间和判断时间转成带时区的字符串。缺失的事件时间保留 None
        "latest_event_occurred_at": (
            occurred_at.isoformat() if occurred_at is not None else None
        ),
        "checked_at": now.isoformat(),
    }

    # 检查订单是否已发货且尚未送达。其他订单状态不符合申请条件
    if order.status != "SHIPPED":
        return EligibilityResult(
            "INELIGIBLE", "物流异常申请要求订单已发货且尚未送达。", facts
        )

    # 没有物流事件时，缺少计算未更新时长的依据
    if latest_event is None:
        return EligibilityResult("UNDETERMINED", "该订单暂无物流记录。", facts)

    # 最后一条事件没有时间时，无法计算时长
    if occurred_at is None:
        return EligibilityResult("UNDETERMINED", "最后一条物流事件缺少发生时间。", facts)

    # 将两个时间转成 UTC 再相减，得到实际经过的时长
    elapsed = now.astimezone(UTC) - occurred_at.astimezone(UTC)

    # 检查事件时间是否晚于判断时间。时长为负时无法判断资格
    if elapsed < timedelta(0):
        return EligibilityResult("UNDETERMINED", "最后一条物流事件晚于判断时间。", facts)

    # 检查未更新时长是否超过 72 小时。恰好 72 小时也不符合
    if elapsed <= LOGISTICS_UPDATE_THRESHOLD:
        return EligibilityResult("INELIGIBLE", "距最后一次物流更新未超过 72 小时。", facts)

    # 订单已发货且物流超过 72 小时未更新，返回符合
    return EligibilityResult("ELIGIBLE", "物流已超过 72 小时未更新。", facts)