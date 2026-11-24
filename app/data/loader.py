from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 用户资料
USERS_FILE = PROJECT_ROOT / "fixtures" / "users.json"
# 订单资料
ORDERS_FILE = PROJECT_ROOT / "fixtures" / "orders.json"
# 物流资料
LOGISTICS_FILE = PROJECT_ROOT / "fixtures" / "logistics.json"
# 政策资料
POLICIES_FILE = PROJECT_ROOT / "fixtures" / "policies.json"


class DemoUser(BaseModel):
    """定义一名演示用户的资料。

    Attributes:
        id: 订单需要明确的归属编号
        display_name: 展示用户时需要可读名称
    """
    # 检查字段的原始类型，并去掉字符串首尾空白，避免空白内容通过检查
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)

class UserFixture(BaseModel):
    """定义一份完整的用户演示资料。
    
    Attributes:
        data_version: 资料版本
        users: 演示至少需要两个用户；此处检查数量，加载时再检查编号重复
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    data_version: str = Field(min_length=1)
    users: list[DemoUser] = Field(min_length=2)

class DemoOrder(BaseModel):
    """定义一笔演示订单的业务资料。
    
    Attributes:
        id: 订单编号
        user_id: 订单所属用户编号
        product_name: 商品名称
        status: 订单状态：待发货、已发货、已送达、已取消
        purchased_at: 购买时间（带时区）
        delivered_at: 送达时间（带时区）
        returnable: 可退标记
        version: 订单事实版本
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    status: Literal["PENDING_SHIPMENT", "SHIPPED", "DELIVERED", "CANCELLED"]
    purchased_at: AwareDatetime
    delivered_at: AwareDatetime | None
    returnable: bool
    version: int = Field(ge=1)

class OrderFixture(BaseModel):
    """定义一份完整的订单演示资料。
    
    Attributes:
        data_version: 版本
        orders: 当前演示需要可查询的订单
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    data_version: str = Field(min_length=1)
    orders: list[DemoOrder] = Field(min_length=1)

class DemoLogisticsEvent(BaseModel):
    """定义一条演示物流事件。
    
    Attributes:
        order_id: 所属订单编号
        sequence_no: 订单内的事件序号，最大序号为最后一条物流事件
        occurred_at: 事件发生时间
        description: 物流事件描述
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    order_id: str = Field(min_length=1)
    sequence_no: int = Field(ge=1)
    occurred_at: AwareDatetime | None
    description: str = Field(min_length=1)

class LogisticsFixture(BaseModel):
    """定义一份完整的物流演示资料。
    
    Attributes:
        data_version: 资料版本
        events: 物流事件（允许空列表）
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    data_version: str = Field(min_length=1)
    events: list[DemoLogisticsEvent]

class DemoPolicyClause(BaseModel):
    """定义一条可检索和引用的演示政策条款。
    
    Attributes:
        id: 条款编号
        title: 条款标题
        business_type: 适用业务类型
        content: 条款原文
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"]
    content: str = Field(min_length=1)

class PolicyFixture(BaseModel):
    """定义一份当前政策及其条款。
    
    Attributes:
        data_version: 资料版本
        policy_version: 政策版本
        source_title: 来源标题
        clauses: 条款（允许没有条款）
    """
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    data_version: str = Field(min_length=1)
    policy_version: int = Field(ge=1)
    source_title: str = Field(min_length=1)
    clauses: list[DemoPolicyClause]

class DemoData(BaseModel):
    """汇总一次加载得到的完整演示资料。
    
    Attributes:
        data_version: 资料版本
        users: 用户列表
        orders: 订单列表
        logistics_events: 物流事件列表
        policies: 完整政策资料
    
    """
    model_config = ConfigDict(strict=True)

    data_version: str = Field(min_length=1)
    users: list[DemoUser]
    orders: list[DemoOrder]
    logistics_events: list[DemoLogisticsEvent]
    policies: PolicyFixture


def load_users() -> UserFixture:
    """读取并校验固定的用户演示资料。
    
    Returns:
        UserFixture: 校验通过的资料版本和用户列表，供后续查询复用。

    Raises:
        ValueError: 文件读取失败、JSON 或字段无效，或者用户编号重复。
    """
    # 读取固定资料的 UTF-8 文本
    try:
        raw_text = USERS_FILE.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            f"读取用户资料失败：{USERS_FILE}；{exc}"
        ) from exc

    # 将 JSON 文本转换为 UserFixture，内部用户转换为 DemoUser
    try:
        fixture = UserFixture.model_validate_json(raw_text)
    except ValidationError as exc:
        raise ValueError(
            f"用户资料内容无效：{USERS_FILE}；{exc}"
        ) from exc

    # 保存已经检查过的用户编号，用于发现重复归属标识
    seen_user_ids: set[str] = set()

    # index 对应 JSON 数组中的位置，user 是当前待检查的用户
    for index, user in enumerate(fixture.users):
        # 同一编号不能代表两个用户
        if user.id in seen_user_ids:
            raise ValueError(
                f"{USERS_FILE}：users[{index}].id 重复：{user.id}"
            )

        # 首次出现，记录
        seen_user_ids.add(user.id)

    # 所有检查通过后返回完整资料
    return fixture

def load_orders(users_fixture: UserFixture) -> OrderFixture:
    """读取订单资料，并检查版本、编号和用户归属引用。
    
    Args: 
        users_fixture: 已加载的用户资料，用于核对资料版本和订单所属用户。

    Returns:
        OrderFixture: 校验通过的资料版本和完整订单列表，供查询服务复用。

    Raises:
        ValueError: 文件或字段无效、资料版本不一致、订单编号重复，或者订单引用了不存在的用户。
    """
    try:
        raw_text = ORDERS_FILE.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            f"读取订单资料失败：{ORDERS_FILE}；{exc}"
        ) from exc

    # 将 JSON 文本转换为 OrderFixture，内部每笔订单转换为 DemoOrder
    try:
        fixture = OrderFixture.model_validate_json(raw_text)
    except ValidationError as exc:
        raise ValueError(
            f"订单资料内容无效：{ORDERS_FILE}；{exc}"
        ) from exc

    # 用户和订单需要来自同一批资料
    if fixture.data_version != users_fixture.data_version:
        raise ValueError(
            f"{ORDERS_FILE}：data_version 为 {fixture.data_version}，"
            f"与用户资料版本 {users_fixture.data_version} 不一致"
        )

    # 收集已有用户编号，用于检查订单的归属引用是否有效
    known_user_ids = {user.id for user in users_fixture.users}

    # 保存已经检查过的订单编号，用于发现重复订单
    seen_order_ids: set[str] = set()

    # index 对应 JSON 数组中的位置，order 是当前待检查的订单
    for index, order in enumerate(fixture.orders):
        # 同一编号不能代表两笔订单
        if order.id in seen_order_ids:
            raise ValueError(
                f"{ORDERS_FILE}：orders[{index}].id 重复：{order.id}"
            )

        # 检查订单所属用户是否存在
        if order.user_id not in known_user_ids:
            raise ValueError(
                f"{ORDERS_FILE}：orders[{index}].user_id "
                f"引用了不存在的用户：{order.user_id}"
            )

        # 当前订单编号和归属引用有效，记录编号后继续检查下一笔
        seen_order_ids.add(order.id)

    return fixture

def load_logistics(orders_fixture: OrderFixture) -> LogisticsFixture:
    """
    读取物流资料，并检查版本、订单引用和事件序号。
    
    Args: 
        orders_fixture: 已加载的订单资料，用于核对资料版本和事件所属订单。

    Returns:
        LogisticsFixture: 校验通过的资料版本和完整物流事件列表，供后续查询服务复用。

    Raises:
        ValueError: 文件或字段无效、资料版本不一致、关联订单不存在，或者同一订单内的事件序号重复。
    """
    try:
        raw_text = LOGISTICS_FILE.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            f"读取物流资料失败：{LOGISTICS_FILE}；{exc}"
        ) from exc

    # 将 JSON 文本转换为 LogisticsFixture，内部每条事件同时转换为 DemoLogisticsEvent
    try:
        fixture = LogisticsFixture.model_validate_json(raw_text)
    except ValidationError as exc:
        raise ValueError(
            f"物流资料内容无效：{LOGISTICS_FILE}；{exc}"
        ) from exc

    # 物流和订单需要来自同一批资料
    if fixture.data_version != orders_fixture.data_version:
        raise ValueError(
            f"{LOGISTICS_FILE}：data_version 为 {fixture.data_version}，"
            f"与订单资料版本 {orders_fixture.data_version} 不一致"
        )

    # 收集已有订单编号，用于检查事件是否关联了真实存在的演示订单
    known_order_ids = {order.id for order in orders_fixture.orders}

    # 保存已经检查过的订单与序号组合，允许不同订单使用相同序号
    seen_event_keys: set[tuple[str, int]] = set()

    # index 对应 JSON 数组中的位置，event 是当前待检查的物流事件
    for index, event in enumerate(fixture.events):
        # 检查事件所属订单是否存在
        if event.order_id not in known_order_ids:
            raise ValueError(
                f"{LOGISTICS_FILE}：events[{index}].order_id "
                f"引用了不存在的订单：{event.order_id}"
            )

        # 将订单编号和事件序号组合为唯一标识，避免不同订单之间相互冲突
        event_key = (event.order_id, event.sequence_no)

        # 同一订单的序号必须唯一
        if event_key in seen_event_keys:
            raise ValueError(
                f"{LOGISTICS_FILE}：events[{index}].sequence_no "
                f"在订单 {event.order_id} 中重复：{event.sequence_no}"
            )

        # 当前事件的订单引用和序号有效，记录组合后继续检查下一条
        seen_event_keys.add(event_key)

    return fixture

def load_policies(expected_data_version: str) -> PolicyFixture:
    """读取政策原文，并检查资料版本和条款编号。
    
    Args: 
        expected_data_version: 已加载的批次版本，用于检查政策是否来自同一批资料。

    Returns:
        PolicyFixture: 校验通过的政策版本、来源标题和条款列表，供后续检索服务复用。

    Raises:
        ValueError: 文件读取失败、JSON 或字段无效、资料版本不一致，或者条款编号重复。
    """
    try:
        raw_text = POLICIES_FILE.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(
            f"读取政策资料失败：{POLICIES_FILE}；{exc}"
        ) from exc

    try:
        fixture = PolicyFixture.model_validate_json(raw_text)
    except ValidationError as exc:
        raise ValueError(
            f"政策资料内容无效：{POLICIES_FILE}；{exc}"
        ) from exc

    # 政策需要与其他演示资料来自同一批次
    if fixture.data_version != expected_data_version:
        raise ValueError(
            f"{POLICIES_FILE}：data_version 为 {fixture.data_version}，"
            f"与期望资料版本 {expected_data_version} 不一致"
        )

    # 保存已经检查过的条款编号
    seen_clause_ids: set[str] = set()

    # index 对应 JSON 数组中的位置，clause 是当前待检查的政策条款
    for index, clause in enumerate(fixture.clauses):
        # 同一份政策内的条款编号必须唯一
        if clause.id in seen_clause_ids:
            raise ValueError(
                f"{POLICIES_FILE}：clauses[{index}].id 重复：{clause.id}"
            )

        # 当前编号首次出现，记录后继续检查下一条
        seen_clause_ids.add(clause.id)

    return fixture

def load_demo_data() -> DemoData:
    """按依赖顺序加载并汇总完整演示资料。
    
    Returns:
        DemoData: 全部加载成功且资料版本一致的用户、订单、物流和政策资料，供调用方保存并交给后续查询服务使用。

    Raises:
        ValueError: 任一加载步骤失败，包括文件或字段无效、资料版本不一致、 编号重复或关联对象不存在；保留原加载函数的错误信息。
    """

    # 用户是订单归属检查的基础
    users_fixture = load_users()
    # 使用同一份用户资料检查订单归属和资料版本，成功后取得订单资料
    orders_fixture = load_orders(users_fixture)
    # 使用已校验的订单检查物流事件引用，成功后取得物流资料
    logistics_fixture = load_logistics(orders_fixture)
    # 使用用户资料的批次版本检查政策，保证四类资料属于同一批次
    policies_fixture = load_policies(users_fixture.data_version)
    
    # 四类资料全部加载成功后组装结果，提取业务列表并保留完整政策资料
    return DemoData(
        data_version=users_fixture.data_version,
        users=users_fixture.users,
        orders=orders_fixture.orders,
        logistics_events=logistics_fixture.events,
        policies=policies_fixture,
    )