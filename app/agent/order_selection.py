import re
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.agent.tools import get_order
from app.data.loader import DemoData


# 使用演示订单号的格式提取完整编号，避免把编号的一部分当作另一笔订单
_ORDER_ID = r"order_[A-Za-z0-9_-]+"
_ORDER_ID_TOKEN = re.compile(rf"(?<![A-Za-z0-9_-]){_ORDER_ID}")
_ORDER_ID_REPLY = re.compile(
    rf"(?:(?:选择|改选|改成|就是|选)\s*)?({_ORDER_ID})(?:\s*(?:这笔订单|这单))?"
)

# 只匹配整条序号回复，避免把商品名或数量中的数字当成选单序号
_CHINESE_ORDER_NUMBERS = "一二三四五六七八九十"
_ORDER_NUMBER_REPLY = re.compile(
    r"(?:(?:就是|选择|改选|改成|选)\s*)?"
    r"(?:(?P<number>[1-9][0-9]*)|"
    rf"第\s*(?P<ordinal>[1-9][0-9]*|[{_CHINESE_ORDER_NUMBERS}])\s*(?:笔|个|双|单)?)"
)


@dataclass(frozen=True)
class OrderCandidate:
    """保存一笔候选订单需要展示的信息。

    Attributes:
        order_id: 完整订单编号，供用户辨认和后续校验选择。
        product_name: 商品名称，帮助用户认出买的是哪件商品。
        purchased_at: 带时区的购买时间，用于区分同名商品的订单。
    """
    order_id: str
    product_name: str
    purchased_at: str

@dataclass(frozen=True)
class OrderCandidateBatch:
    """保存一次选单使用的候选批次。

    Attributes:
        batch_id: 本批候选的编号，供后续记录用户选自哪一批。
        orders: 按工具返回顺序保存的候选订单，展示和解析序号时共用。
    """
    batch_id: str
    orders: tuple[OrderCandidate, ...]


def build_order_candidate_batch(
    orders: list[dict[str, Any]],
) -> OrderCandidateBatch | None:
    """把订单工具的候选结果转换为固定顺序的批次。

    Args:
        orders: find_orders 返回的候选订单列表，按工具原顺序传入。

    Returns:
        带有唯一编号的候选批次。列表为空时返回 None。

    Raises:
        KeyError: 候选缺少订单号、商品名称或购买时间。
    """
    # 检查本次是否有候选订单。列表为空时返回 None，跳过选单提示
    if not orders:
        return None

    # 按原顺序复制展示字段，避免原列表变化影响序号
    candidates = tuple(
        OrderCandidate(
            order_id=order["order_id"],
            product_name=order["product_name"],
            purchased_at=order["purchased_at"],
        )
        for order in orders
    )

    # 为这批候选分配编号，供用户选单后追溯来源
    return OrderCandidateBatch(batch_id=uuid4().hex, orders=candidates)


def format_order_selection_prompt(batch: OrderCandidateBatch) -> str:
    """把候选批次转换为用户可以直接回复的选单提示。

    Args:
        batch: 本次要展示的非空候选批次。

    Returns:
        一条选单提示，包含回复方式和逐行列出的候选订单。
    """
    # 按批次原顺序从 1 编号，使显示序号与后续选单校验一致
    # 保留购买时间的原始时区，方便用户区分同名订单
    lines = [
        f"{number}. {order.product_name} | 订单号：{order.order_id}"
        f" | 购买时间：{order.purchased_at}"
        for number, order in enumerate(batch.orders, start=1)
    ]

    # 把回复方式放在首行，让用户知道如何选中一笔订单。
    return "\n".join(["请回复序号或完整订单号，选择一笔订单：", *lines])

@dataclass(frozen=True)
class OrderSelection:
    """保存通过归属核对的订单选择及其来源。

    Attributes:
        order_id: 用户确认的订单编号，供后续查询和售后判断使用。
        source_batch: 用户选自的已展示批次。直接提供其他订单号时为 None。
        user_message_index: 本轮用户消息在会话历史中的下标，供回查原文。
    """

    order_id: str
    source_batch: OrderCandidateBatch | None
    user_message_index: int


def _order_id_from_number(
    reply: str,
    displayed_batch: OrderCandidateBatch | None,
) -> str | None:
    """按已展示的候选顺序，将序号回复转换为订单编号。

    Args:
        reply: 已去掉首尾空白和句末标点的用户回复。
        displayed_batch: 当前等待用户选择的候选批次。

    Returns:
        序号对应的订单编号。没有批次、格式不符或序号越界时返回 None。
    """
    # 检查是否有已展示的批次。没有批次时，序号没有可对应的订单
    if displayed_batch is None:
        return None

    # 检查整条回复是否在表达一个序号。格式不符时交给订单号分支处理
    match = _ORDER_NUMBER_REPLY.fullmatch(reply)
    if match is None:
        return None

    # 把「第二」中的「二」转换成数字文本「2」，统一与展示序号比较
    number_text = match.group("number") or match.group("ordinal")
    if number_text in _CHINESE_ORDER_NUMBERS:
        number_text = str(_CHINESE_ORDER_NUMBERS.index(number_text) + 1)

    # 按展示顺序从 1 匹配。找不到对应项时返回 None，保留待选状态
    for number, order in enumerate(displayed_batch.orders, start=1):
        if str(number) == number_text:
            return order.order_id
    return None


def resolve_order_selection(
    user_message: str,
    *,
    user_message_index: int,
    displayed_batch: OrderCandidateBatch | None,
    current_user_id: str,
    demo_data: DemoData,
    proposed_order_id: str | None = None,
) -> OrderSelection | None:
    """核对用户指定的订单，并记录选择来自哪里。

    Args:
        user_message: 本轮用户输入的原文，用于核对序号或完整订单号。
        user_message_index: 本轮用户消息写入会话历史时使用的下标。
        displayed_batch: 当前等待用户选择的已展示批次。无需选单时为 None。
        current_user_id: 程序确认的用户编号，用于核对订单归属。
        demo_data: 已加载的订单资料快照。
        proposed_order_id: 调用方从长句中提取的用户明确指定的订单号。
            未提取时为 None。

    Returns:
        通过核对的订单选择。输入未指明订单或订单不可查询时返回 None。
    """
    # 去掉首尾空白和句末的句号、感叹号，让简短回复可以统一匹配
    reply = user_message.strip().rstrip("。！.!").rstrip()

    # 优先解释用户回复的序号，直接使用已展示批次中对应的编号
    order_id = _order_id_from_number(reply, displayed_batch)
    if order_id is None:
        # 检查回复是否直接指定了一笔订单。匹配时取用户写出的完整编号
        match = _ORDER_ID_REPLY.fullmatch(reply)
        if match is not None:
            order_id = match.group(1)
        elif displayed_batch is None and proposed_order_id is not None:
            # 核对长句里出现的完整编号。只有唯一编号与提取值一致时才采用
            mentioned_ids = set(_ORDER_ID_TOKEN.findall(reply))
            if mentioned_ids == {proposed_order_id}:
                order_id = proposed_order_id

    # 没有足够依据确定订单时返回 None，交给会话层继续追问
    if order_id is None:
        return None

    # 检查指定订单是否属于当前用户。查询失败时不生成选择记录
    result = get_order(
        {"order_id": order_id},
        current_user_id=current_user_id,
        demo_data=demo_data,
    )
    if not result["ok"]:
        return None

    # 检查确认的订单是否出现在已展示批次中。命中时保留当时的批次
    source_batch = None
    if displayed_batch is not None and any(
        order.order_id == order_id for order in displayed_batch.orders
    ):
        source_batch = displayed_batch

    # 保存确认的编号、候选批次和消息下标，供后续更新会话和回查来源
    return OrderSelection(
        order_id=order_id,
        source_batch=source_batch,
        user_message_index=user_message_index,
    )