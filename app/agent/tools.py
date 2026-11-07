from collections.abc import Callable
from dataclasses import dataclass

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.data.loader import DemoData


class GetOrderArgs(BaseModel):
    """定义 get_order 接收的模型参数。"""
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    # 去掉订单编号首尾的空白后，检查编号仍有内容
    order_id: str = Field(min_length=1, description="已明确的完整订单编号")

def _tool_error(code: str, message: str) -> dict[str, Any]:
    """构造统一的工具失败结果。

    Args:
        code: 供调用方区分失败原因的错误码。
        message: 可以展示给用户的失败说明。

    Returns:
        dict[str, Any]: ok 为 False，error 包含错误码和失败说明。
    """
    return {"ok": False, "error": {"code": code, "message": message}}

def get_order(
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
) -> dict[str, Any]:
    """按完整订单编号读取当前用户的一笔订单。

    Args:
        arguments: 模型提交的待校验参数。
        current_user_id: 执行环境注入的用户编号，用于核对订单归属。
        demo_data: 已加载的演示数据快照。None 表示资料不可用

    Returns:
        dict[str, Any]: ok 表示查询是否成功。成功时 data 包含允许返回的订单详情。失败时 error 包含错误码和失败说明
    """
    # 检查模型提交的字段，取得可用于精确匹配的订单编号
    try:
        params = GetOrderArgs.model_validate(arguments)
    except ValidationError:
        return _tool_error("INVALID_ARGUMENTS", "请提供有效的订单编号。")

    # 检查执行环境是否提供了可用快照，缺失时返回资料错误
    if demo_data is None:
        return _tool_error("DATA_UNAVAILABLE", "订单资料暂不可用，请稍后再试。")

    # 检查每笔订单的归属和完整编号，取同时满足条件的第一笔。
    order = next(
        (
            candidate
            for candidate in demo_data.orders           # 遍历时正在检查的一笔订单 
            if (
                candidate.user_id == current_user_id    # 是否属于当前用户
                and candidate.id == params.order_id     # 编号是否与查询编号完全一致
            )
        ),
        None,
    )

    # 无归属匹配或编号不存在时，统一返回订单不可查询
    if order is None:
        return _tool_error("ORDER_UNAVAILABLE", "订单不可查询，请核对订单编号。")

    # 将允许返回的字段转换为 JSON 兼容值
    # 时间转为带时区的字符串，缺失的送达时间保留为 None
    details = order.model_dump(
        mode="json",
        include={
            # 商品名称和购买时间用于区分同款订单
            "product_name",
            "purchased_at",
            # 订单状态用于说明当前进度
            "status",
            # 送达时间和可退标记供后续资格判断使用
            "delivered_at",
            "returnable",
            # 订单事实版本供后续复核使用
            "version",
        },
    )

    # 返回订单详情，用 order_id 标明结果对应哪笔订单
    return {"ok": True, "data": {"order_id": order.id, **details}}

class FindOrdersArgs(BaseModel):
    """定义 find_orders 接收的模型参数。"""
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    # 未提供编号时跳过编号筛选，提供时必须是非空字符串
    order_id: str | None = Field(
        default=None, min_length=1, description="明确提供的完整订单编号"
    )

    # 商品关键词用于匹配名称，商品名中的数字仍按名称内容处理
    product_name: str | None = Field(
        default=None, min_length=1, description="商品名称关键词"
    )

    # 起点用于保留该时间及之后购买的订单
    purchased_from: str | None = Field(
        default=None,
        min_length=1,
        description="购买时间起点，含边界，使用带时区的 ISO 8601 字符串",
    )

    # 终点用于保留该时间之前购买的订单
    purchased_to: str | None = Field(
        default=None,
        min_length=1,
        description="购买时间终点，不含边界，使用带时区的 ISO 8601 字符串",
    )

def _parse_purchase_time(value: str | None) -> datetime | None:
    """将购买时间条件转换为可比较的带时区时间。
    
    Args:
        value: ISO 8601 时间字符串。None 表示未提供该侧边界。

    Returns:
        datetime | None: 带时区的时间对象，或未指定边界时的 None。

    Raises:
        ValueError: 时间格式无效，或时间缺少时区。
    """
    # 允许只提供一侧时间边界，未提供时保留 None
    if value is None:
        return None

    # 将字符串转化为时间对象
    parsed_time = datetime.fromisoformat(value)

    # 检查时间是否包含时区，缺失时拒绝，避免猜测用户的时区
    if parsed_time.utcoffset() is None:
        raise ValueError("购买时间必须包含时区。")

    return parsed_time

def find_orders(
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
) -> dict[str, Any]:
    """根据线索查找当前用户的全部候选订单。
    
    Args:
        arguments: 模型提交的查询条件。空字典表示查询当前用户全部订单。
        current_user_id: 执行环境注入的用户编号，用于限制订单归属。
        demo_data: 已加载的演示数据快照。None 表示资料不可用。

    Returns:
        dict[str, Any]: 成功时 ok 为 True，data.orders 包含全部候选。
            每笔候选包含订单编号、商品名、状态和购买时间。
            失败时 ok 为 False，error 包含错误码和可展示的说明。
    """
    # 检查模型提交的字段和类型
    try:
        params = FindOrdersArgs.model_validate(arguments)
    except ValidationError:
        return _tool_error("INVALID_ARGUMENTS", "查询参数无效，请检查字段及类型。")

    # 将两侧时间条件转换为带时区的时间对象，便于比较购买时间
    try:
        purchased_from = _parse_purchase_time(params.purchased_from)
        purchased_to = _parse_purchase_time(params.purchased_to)
    except ValueError:
        return _tool_error(
            "INVALID_ARGUMENTS",
            "购买时间必须采用带时区的 ISO 8601 格式。",
        )

    # 检查起点是否早于终点
    if (
        purchased_from is not None
        and purchased_to is not None
        and purchased_from >= purchased_to
    ):
        return _tool_error("INVALID_ARGUMENTS", "购买时间起点必须早于终点。")

    # 检查快照是否可用，缺失时返回资料错误
    if demo_data is None:
        return _tool_error("DATA_UNAVAILABLE", "订单资料暂不可用，请稍后再试。")

    # 将商品关键词转换为统一大小写，便于匹配英文商品名称
    product_keyword = (
        params.product_name.casefold()
        if params.product_name is not None
        else None
    )

    # 保存全部匹配候选，供后续展示并让用户选择
    candidates: list[dict[str, Any]] = []

    for order in demo_data.orders:
        # 限定订单归属，属于其他用户时跳过这笔订单
        if order.user_id != current_user_id:
            continue
        # 已提供订单号时检查完整编号，不匹配则跳过
        if params.order_id is not None and order.id != params.order_id:
            continue
        # 已提供商品关键词时检查名称是否包含它，不包含则跳过
        if (
            product_keyword is not None
            and product_keyword not in order.product_name.casefold()
        ):
            continue
        # 起点包含边界，购买时间早于起点时跳过
        if purchased_from is not None and order.purchased_at < purchased_from:
            continue
        # 终点排除边界，购买时间等于或晚于终点时跳过
        if purchased_to is not None and order.purchased_at >= purchased_to:
            continue

        # 将候选的展示字段转换为 JSON 兼容值，购买时间保留时区
        summary = order.model_dump(
            mode="json",
            include={
                # 商品名称供用户辨认商品
                "product_name",
                # 订单状态供用户区分订单进度
                "status",
                # 购买时间供用户区分同款订单
                "purchased_at",
            },
        )

        # 将内部 id 映射为 order_id，供用户选择和后续详情查询
        candidates.append({"order_id": order.id, **summary})

    # 检查是否找到候选
    if not candidates:
        return _tool_error("NO_MATCH", "没有找到符合线索的订单。")
    
    # 返回完整候选列表，ok 表示成功，data.orders 承载候选
    return {"ok": True, "data": {"orders": candidates}} 


@dataclass(frozen=True) # 给 ToolSpec 自动生成构造方法，并固定实例的字段。
class ToolSpec:
    """保存一个已注册工具的定义。"""
    description: str                          # 说明工具的用途，供模型判断何时调用
    args_model: type[BaseModel]               # 工具参数的 Pydantic 模型类，用于生成参数结构
    handler: Callable[..., dict[str, Any]]    # 执行查询的函数，接收模型参数和可信上下文

# 以工具名为键，将模型看到的参数规则和实际执行函数登记在一起
_TOOL_REGISTRY: dict[str, ToolSpec] = {
    "find_orders": ToolSpec(
        description=(
            "按完整订单号、商品名称关键词或购买时间查找当前用户的候选订单。"
            "商品名中的数字随名称一起放入 product_name。"
            "空参数列出当前用户的全部订单。匹配多笔时请用户明确选择。"
        ),
        args_model=FindOrdersArgs,
        handler=find_orders,
    ),
    "get_order": ToolSpec(
        description=(
            "读取当前用户一笔已明确的订单详情。"
            "使用用户明确提供的完整订单号，或用户选中的候选订单号。"
        ),
        args_model=GetOrderArgs,
        handler=get_order,
    ),
}

def get_tool_definitions() -> list[dict[str, Any]]:
    """生成可以传给模型客户端的工具清单。
    
    Returns:
        list[dict[str, Any]]: 每项包含工具类型、名称、用途和参数结构。
    """
    # 将登记信息转换为客户端 tools 参数所需要的函数工具格式
    return [
        {
            # 标明这是一个可调用的函数工具
            "type": "function",
            "function": {
                # 模型用此名称请求调用，程序据此查找注册表
                "name": tool_name,
                # 告诉模型这个工具适合处理什么查询
                "description": spec.description,
                # 从参数模型生成字段类型、必填规则和额外字段限制
                "parameters": spec.args_model.model_json_schema(),
            },
        }
        for tool_name, spec in _TOOL_REGISTRY.items()
    ]

def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
) -> dict[str, Any]:
    """按注册表执行一次工具调用。
    
    Args:
        tool_name: 模型请求调用的工具名，用于查找注册项。
        arguments: 模型提交的参数字典，由查询函数校验。
        current_user_id: 执行环境注入的用户编号，用于核对订单归属。
        demo_data: 已加载的演示数据快照。None 表示资料不可用。

    Returns:
        dict[str, Any]: 已注册工具的查询结果，或未知工具的统一错误结果。
    """
    # 检查模型请求的名称是否已登记，找不到时结束分派
    spec = _TOOL_REGISTRY.get(tool_name)
    if spec is None:
        return _tool_error("UNKNOWN_TOOL", "该工具不可用。")

    # 将模型参数作为独立字典传入，用户身份和快照由执行环境单独注入
    return spec.handler(
        arguments,
        current_user_id=current_user_id,
        demo_data=demo_data,
    )