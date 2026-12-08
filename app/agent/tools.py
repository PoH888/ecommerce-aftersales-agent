"""
find_orders、get_order、get_logistics、check_eligibility、search_policy
"""


import json
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from inspect import isawaitable

from datetime import UTC, datetime
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.telemetry import mark_span_error, start_agent_span
from app.agent.tracing import summarize_tool_arguments
from app.data.loader import DemoData, DemoLogisticsEvent, DemoOrder
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
from app.services.eligibility import (
    EligibilityResult,
    evaluate_logistics_exception_eligibility,
    evaluate_return_eligibility,
)
from app.services.policy_search import (
    POLICY_SEARCH_TOP_K,
    rank_policy_candidates,
    select_application_policy,
    select_policy_candidates,
)
from app.services.proposal import Proposal, create_proposal
from app.services.ticket_query_service import get_existing_ticket
from app.services.hybrid_search import (
    RetrievalConfig,
    VectorSearchError,
    rank_hybrid_candidates,
    rank_vector_candidates,
)

# 只为类型检查导入会话，避免会话、选单和工具在运行时互相导入
if TYPE_CHECKING:
    from app.agent.conversation import ConversationState

# 订单号或归属核对失败时，统一提示用户补充查单线索。
_ORDER_UNAVAILABLE_MESSAGE = (
    "订单不可查询。请核对完整订单号，或补充商品名称和大致购买时间。"
)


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

def _find_owned_order(
    order_id: str,
    *,
    current_user_id: str,
    demo_data: DemoData,
) -> DemoOrder | None:
    """按完整编号查找当前用户的一笔订单。

    Args:
        order_id: 要精确匹配的完整订单编号。
        current_user_id: 执行环境提供的用户编号，用于核对订单归属。
        demo_data: 已加载的演示资料快照，提供订单记录。

    Returns:
        DemoOrder | None: 编号和归属均匹配时返回订单，否则返回 None。
    """
    # 逐笔核对订单编号和所属用户，两项都匹配时返回该订单
    for order in demo_data.orders:
        if order.id == order_id and order.user_id == current_user_id:
            return order

    # 查不到当前用户的这笔订单时，由调用方返回统一错误
    return None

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

    # 使用完整订单号和可信用户编号，查找当前用户的订单
    order = _find_owned_order(
        params.order_id,
        current_user_id=current_user_id,
        demo_data=demo_data,
    )

    # 无归属匹配或编号不存在时，统一返回订单不可查询
    if order is None:
        return _tool_error("ORDER_UNAVAILABLE", _ORDER_UNAVAILABLE_MESSAGE)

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

def _list_logistics_events(
    order_id: str,
    *,
    demo_data: DemoData,
) -> list[DemoLogisticsEvent]:
    """读取已通过归属检查的订单的物流轨迹。

    Args:
        order_id: 已通过归属检查的完整订单编号。
        demo_data: 已加载的演示资料快照，提供物流事件。

    Returns:
        list[DemoLogisticsEvent]: 按事件序号升序排列的记录。暂无事件时返回空列表。
    """
    # 核对每条事件的所属订单，只保留这笔订单的记录
    matching_events = (
        event for event in demo_data.logistics_events if event.order_id == order_id
    )

    # 按事件序号还原轨迹。最大序号对应最后一条事件，即使该事件缺少时间
    return sorted(matching_events, key=attrgetter("sequence_no"))

def get_logistics(
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
) -> dict[str, Any]:
    """查询当前用户一笔订单的物流轨迹。

    Args:
        arguments: 模型提交的待校验参数，只允许传入订单编号。
        current_user_id: 执行环境提供的用户编号，用于核对订单归属。
        demo_data: 已加载的演示资料快照。None 表示资料不可用。

    Returns:
        dict[str, Any]: 成功时 ok 为 True，data 包含订单编号和物流事件。
            失败时 ok 为 False，error 包含错误码和可展示的说明。
    """
    # 检查模型参数是否只包含有效的非空订单号
    try:
        params = GetOrderArgs.model_validate(arguments)
    except ValidationError:
        # 参数无效时结束查询，提示调用方修正订单编号
        return _tool_error("INVALID_ARGUMENTS", "请提供有效的订单编号。")

    # 检查物流资料快照是否可用。快照缺失时返回资料错误
    if demo_data is None:
        return _tool_error("DATA_UNAVAILABLE", "物流资料暂不可用，请稍后再试。")

    # 核对订单编号和归属，通过后才读取这笔订单的物流记录
    order = _find_owned_order(
        params.order_id,
        current_user_id=current_user_id,
        demo_data=demo_data,
    )
    if order is None:
        # 订单不存在或归属不符时返回同一个错误，避免暴露他人订单是否存在
        return _tool_error("ORDER_UNAVAILABLE", _ORDER_UNAVAILABLE_MESSAGE)

    # 转成可序列化的事件字典。时间保留时区，缺失时保留 None
    events = [
        event.model_dump(
            mode="json",
            include={
                # 订单内的事件顺序，供调用方定位最后一条事件
                "sequence_no",
                # 物流事件实际发生的时间
                "occurred_at",
                # 可向用户展示的物流节点描述
                "description",
            },
        )
        for event in _list_logistics_events(order.id, demo_data=demo_data)
    ]

    # 用 ok 标明读取成功。order_id 标明轨迹所属订单，events 为空表示暂无记录
    return {"ok": True, "data": {"order_id": order.id, "events": events}}


class CheckEligibilityArgs(GetOrderArgs):
    """定义资格工具允许模型提交的参数。

    Attributes:
        order_id: 已明确的完整订单编号，用于查找订单。
        business_type: 要核查的售后类型，用于选择对应的规则。
    """
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"] = Field(
        description="售后类型。RETURN 为退货，LOGISTICS_EXCEPTION 为物流异常。"
    )


def check_eligibility(
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """使用可信资料核查指定订单的售后资格。

    Args:
        arguments: 模型提交的订单编号和售后类型。
        current_user_id: 执行环境提供的用户编号，用于核对订单归属。
        demo_data: 已加载的演示资料快照。None 表示资料不可用。
        now: Python 调用方提供的带时区判断时间。默认使用当前 UTC 时间。

    Returns:
        dict[str, Any]: ok 为 True 时，data 包含资格结论、理由、事实和版本。
            请求参数无效或订单不可查询时，ok 为 False，error 包含错误信息。

    Raises:
        ValueError: 执行规则时，调用方提供的判断时间缺少时区。
    """
    # 检查模型是否只提交了有效的订单编号和售后类型
    try:
        params = CheckEligibilityArgs.model_validate(arguments)
    except ValidationError:
        # 字段缺失、类型错误或带有额外字段时，结束本次请求
        return _tool_error("INVALID_ARGUMENTS", "请提供有效的订单编号和售后类型。")

    # 资料不可用时，返回无法判断。此时没有可供复核的订单事实
    if demo_data is None:
        result = EligibilityResult(
            "UNDETERMINED", "售后资料暂不可用，请稍后再试。", {}
        )
    else:
        # 按完整订单号和可信用户编号找订单。归属核对通过后才读取业务事实
        order = _find_owned_order(
            params.order_id,
            current_user_id=current_user_id,
            demo_data=demo_data,
        )
        if order is None:
            # 查不到或不属于当前用户时统一返回错误，避免暴露他人订单
            return _tool_error("ORDER_UNAVAILABLE", _ORDER_UNAVAILABLE_MESSAGE)

        # 固定本次判断使用的时间。调用方未提供时取当前 UTC 时间
        checked_at = datetime.now(UTC) if now is None else now

        # 根据已校验的售后类型选择规则，规则使用程序读取的订单事实
        if params.business_type == "RETURN":
            result = evaluate_return_eligibility(order, now=checked_at)
        else:
            # 物流事件按序号升序排列。用最后一条判断，无事件时传入 None
            events = _list_logistics_events(order.id, demo_data=demo_data)
            latest_event = events[-1] if events else None
            result = evaluate_logistics_exception_eligibility(
                order, latest_event, now=checked_at
            )

    # 用 ok 表示工具已给出结果，具体资格结论由 data.status 表示
    return {
        "ok": True,
        "data": {
            "business_type": params.business_type, # 标明本次判断的售后类型和资料批次，供调用方定位依据
            "data_version": demo_data.data_version if demo_data is not None else None,
            **asdict(result), # 将结果对象转换为可编码成 JSON 的字典
        },
    }


class SearchPolicyArgs(BaseModel):
    """定义政策检索工具接收的参数。

    Attributes:
        business_type: 售后类型，用于限定条款的适用范围。
        query: 要查询的政策问题，用于匹配条款的标题和正文。
    """
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"] = Field(
        description="售后类型。RETURN 为退货，LOGISTICS_EXCEPTION 为物流异常。"
    )
    query: str = Field(min_length=1, description="要查询的政策问题。")


def _policy_search_error(status: str) -> dict[str, Any]:
    messages = {
        "POLICY_SOURCE_UNAVAILABLE": "政策资料暂不可用。",
        "POLICY_VERSION_CONFLICT": "政策版本或资料批次不一致，请重新核对当前政策。",
        "NO_APPLICABLE_POLICY": "当前没有适用于该售后类型的政策条款。",
        "KNOWLEDGE_SOURCE_UNAVAILABLE": "项目流程资料暂不可用，不能完成本次咨询检索。",
        "KNOWLEDGE_VERSION_CONFLICT": "流程资料与政策的资料批次不一致。",
        "KNOWLEDGE_SOURCE_INVALID": "检索资料编号冲突，不能确定可靠来源。",
    }
    return _tool_error(status, messages[status])


def search_policy(
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    expected_policy_version: int | None = None,
    retrieval_method: Literal["bm25", "vector", "hybrid"] = "hybrid",
    retrieval_config: RetrievalConfig | None = None,
) -> dict[str, Any]:
    """检索当前办理政策和项目流程说明，返回原文、类型、版本和出处。

    Args:
        arguments: 待校验的售后类型和查询文本。
        current_user_id: 工具分派器传入的用户编号。统一政策无需按用户筛选。
        demo_data: 程序加载的演示快照，提供当前政策原文。
        expected_policy_version: Python 调用方要复核的版本。None 表示使用当前版本。

    Returns:
        dict[str, Any]: 命中时 ok 为 True，data.matches 是按相关度排列的片段。
            参数无效、筛选失败或没有命中时，error 包含错误码和说明。
    """
    # 检查售后类型、查询文本和额外字段。参数无效时结束查询
    try:
        params = SearchPolicyArgs.model_validate(arguments)
    except ValidationError:
        return _tool_error("INVALID_ARGUMENTS", "请提供有效的售后类型和政策查询。")

    with start_agent_span("rag.retrieve") as span:
        span.set_attribute("langfuse.observation.type", "retriever")
        span.set_attribute("rag.query_length", len(params.query))
        span.set_attribute("rag.business_type", params.business_type)
        span.set_attribute("rag.method", retrieval_method)
        with start_agent_span("rag.select"):
            # 从程序的快照取得政策。按业务类型和预期版本筛出可用条款
            selection = select_policy_candidates(
                demo_data.policies if demo_data is not None else None,
                business_type=params.business_type,
                expected_policy_version=expected_policy_version,
            )

            if selection.status != "READY":
                return _policy_search_error(selection.status)
            if demo_data.policies.data_version != demo_data.data_version:
                return _policy_search_error("POLICY_VERSION_CONFLICT")
            try:
                project_rules = load_project_rules()
            except ValueError:
                return _policy_search_error("KNOWLEDGE_SOURCE_UNAVAILABLE")
            consultation = select_consultation_candidates(
                demo_data.policies, project_rules,
                business_type=params.business_type,
                expected_policy_version=expected_policy_version,
            )
            if consultation.status != "READY":
                return _policy_search_error(consultation.status)

        span.set_attribute("rag.candidate_count", len(consultation.candidates))
        if span.is_recording():
            span.set_attribute(
                "rag.candidate_ids",
                tuple(chunk.policy_clause_id for chunk in consultation.candidates[:32]),
            )

        # 排序方式仅供Python评测入口选择，模型工具参数仍只有业务类型和原始问题。
        config = retrieval_config or RetrievalConfig()
        try:
            if retrieval_method == "bm25":
                with start_agent_span("rag.bm25"):
                    ranked = rank_policy_candidates(params.query, consultation.candidates)
            elif retrieval_method == "vector":
                with start_agent_span("rag.vector"):
                    ranked = [chunk for chunk, _ in rank_vector_candidates(
                        params.query, consultation.candidates,
                        top_k=config.recall_top_k or len(consultation.candidates), min_score=config.vector_min_score,
                    )]
            elif retrieval_method == "hybrid":
                ranked = rank_hybrid_candidates(
                    params.query, consultation.candidates,
                    vector_min_score=config.vector_min_score,
                    recall_top_k=config.recall_top_k, rank_constant=config.rrf_k,
                    bm25_weight=config.bm25_weight, vector_weight=config.vector_weight,
                    candidate_min_score=config.candidate_min_score,
                )
            else:
                raise ValueError("未知检索方式。")
            matches = ranked[:config.final_top_k]
        except VectorSearchError as error:
            mark_span_error(span, error)
            return _tool_error(
                "POLICY_SEARCH_FAILED",
                "政策检索暂不可用，请稍后重试。",
            )
        span.set_attribute("rag.hit_count", len(matches))
        if span.is_recording():
            span.set_attribute("rag.hit_ids", tuple(chunk.policy_clause_id for chunk in matches))
        if not matches:
            return _tool_error("NO_POLICY_MATCH", "没有找到与问题匹配的政策条款。")

        # 将命中的片段转换为可编码成 JSON 的字典，保留原文、版本和出处
        return {
            "ok": True,
            "data": {
                "business_type": params.business_type,
                "corpus_version": project_rules.corpus_version,
                "matches": [asdict(chunk) for chunk in matches],
            },
        }


async def prepare_proposal(
    conversation: "ConversationState",
    *,
    demo_data: DemoData | None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    now: datetime | None = None,
) -> tuple[Proposal | None, dict[str, Any]]:
    """复核会话中的一笔售后申请，生成待确认方案。

    Args:
        conversation: 已核对归属的会话，提供申请人、选定订单、类型和原因。
        demo_data: 程序加载的订单、物流和政策快照。None 表示资料不可用。
        session_factory: 持久化流程使用的数据库会话工厂。
            None 表示沿用早期纯内存演示，不执行数据库查重。
        now: 带时区的判断时间。省略时使用当前 UTC 时间。

    Returns:
        二元组 (proposal, result)。
        新方案生成成功时，proposal 保存待确认方案。
        查到已有工单时，proposal 为 None，data.existing_ticket 保存原工单。
        上述两种正常结果的 ok 均为 True。
        核查失败时，proposal 为 None，ok 为 False，error 保存失败说明。
        data 还可包含资格和政策核查详情。

    Raises:
        ValueError: 资格核查时提供的判断时间缺少时区。
    """
    # 读取会话里确认的申请内容。去掉订单号和原因的首尾空白
    order_id = (conversation.selected_order_id or "").strip()
    business_type = conversation.intent
    reason = (conversation.reason or "").strip()

    # 固定本次时间，让资格判断与方案创建使用同一时刻
    checked_at = datetime.now(UTC) if now is None else now
    # 有明确订单和类型就可以核查，用户原因只在生成新方案时必需。
    if order_id and business_type is not None:
        target = {"order_id": order_id, "business_type": business_type}
        if session_factory is not None:
            with start_agent_span("db.ticket.lookup") as span:
                existing_result = await find_existing_ticket(
                    target, current_user_id=conversation.user_id, session_factory=session_factory,
                )
                span.set_attribute("db.query_ok", existing_result["ok"])
                if existing_result["ok"]:
                    span.set_attribute("db.ticket_found", existing_result["data"]["found"])
            # 失败时停止生成，不能假定没有工单。
            if not existing_result["ok"]:
                return None, existing_result
            if existing_result["data"]["found"]:
                return None, {"ok": True, "data": {"existing_ticket": existing_result["data"]["ticket"]}}

        if demo_data is None:
            return None, _tool_error("DATA_UNAVAILABLE", "售后资料暂不可用，请稍后再试。")

        with start_agent_span("aftersales.check_eligibility") as span:
            eligibility_result = check_eligibility(
                target, current_user_id=conversation.user_id, demo_data=demo_data, now=checked_at,
            )
            if eligibility_result["ok"]:
                span.set_attribute("agent.eligibility_status", eligibility_result["data"]["status"])
            else:
                span.set_attribute("agent.tool.error_code", eligibility_result["error"]["code"])
        if not eligibility_result["ok"]:
            return None, eligibility_result
        eligibility = eligibility_result["data"]
        if eligibility["status"] != "ELIGIBLE":
            return None, {
                **_tool_error(eligibility["status"], eligibility["reason"]),
                "data": {"eligibility": eligibility},
            }

        # 正式办理依据按条款 ID 确定，独立于咨询检索的召回与排名。
        if demo_data.policies.data_version != demo_data.data_version:
            policy_result = _policy_search_error("POLICY_VERSION_CONFLICT")
        else:
            selection = select_application_policy(demo_data.policies, business_type=business_type)
            if selection.status != "READY":
                policy_result = _policy_search_error(selection.status)
            else:
                policy = selection.candidates[0]
                policy_result = {"ok": True, "data": {
                    "business_type": business_type,
                    "matches": [asdict(chunk) for chunk in selection.candidates],
                }}

        data = {"eligibility": eligibility, "policy_search": policy_result}
        if not policy_result["ok"]:
            return None, {**policy_result, "data": data}

    if not order_id or business_type is None or not reason:
        return None, _tool_error(
            "INCOMPLETE_APPLICATION", "请先确认申请类型、订单和申请原因。"
        )

    # 全部核查通过后，封存用户的申请内容和程序核实的事实
    proposal = create_proposal(
        user_id=conversation.user_id,
        conversation_id=conversation.conversation_id,
        order_id=order_id,
        business_type=business_type,
        reason=reason,
        eligibility_reason=eligibility["reason"],
        facts=eligibility["facts"],
        data_version=eligibility["data_version"],
        rule_version=eligibility["rule_version"],
        policy=policy,
        now=checked_at,
    )

    # 方案对象供会话保存，核查结果供工具通道和答复使用
    return proposal, {"ok": True, "data": data}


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
        return _tool_error(
            "INVALID_ARGUMENTS",
            "查询条件格式有误。请核对订单号、商品名称和购买时间，填写的查询条件应为文本。",
        )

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
        return _tool_error(
            "NO_MATCH",
            "没有找到符合线索的订单。请提供完整订单号、商品名称或大致购买时间。",
        )
    
    # 返回完整候选列表，ok 表示成功，data.orders 承载候选
    return {"ok": True, "data": {"orders": candidates}} 


class FindExistingTicketArgs(GetOrderArgs):
    """定义查询已有工单时允许模型提交的参数。

    Attributes:
        order_id: 已明确的完整订单编号，继承非空和去除首尾空白规则。
        business_type: 要查询的售后类型，用于查找同类工单。
    """

    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"] = Field(
        description="要查询的售后类型。RETURN 为退货，LOGISTICS_EXCEPTION 为物流异常。"
    )

async def find_existing_ticket(
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    session_factory: async_sessionmaker[AsyncSession] | None,
) -> dict[str, Any]:
    """查询当前用户在指定订单下是否已有同类工单。

    Args:
        arguments: 模型提供的订单编号和售后类型，不允许包含用户身份。
        current_user_id: 执行环境注入的可信用户编号。
        session_factory: 执行环境提供的数据库会话工厂。
            None 表示本次没有接入数据库。

    Returns:
        查询正常完成时，ok 为 True。
        data.order_id 和 data.business_type 标明本次查询对象。
        data.found 表示是否查到原工单。
        data.ticket 保存原工单信息，未找到时为 None。
        参数错误或查询失败时，ok 为 False，error 保存错误码和说明。

    Raises:
        ValueError: 执行环境提供的当前用户编号为空白。
    """
    # 为限制模型只能指定查询对象，检查订单编号、类型和额外字段
    try:
        params = FindExistingTicketArgs.model_validate(arguments)
    except ValidationError:
        return _tool_error(
            "INVALID_ARGUMENTS",
            "请提供有效的订单编号和售后类型。",
        )

    # 为确认本次具备查询条件，检查程序是否提供数据库会话工厂
    if session_factory is None:
        return _tool_error(
            "QUERY_FAILED",
            "工单查询暂不可用，请稍后重试查询。",
        )

    try:
        # 为查询当前用户的历史申请，调用统一的工单查询服务
        # ticket 保存原工单信息，未匹配时为 None
        ticket = await get_existing_ticket(
            session_factory,
            current_user_id=current_user_id,
            order_id=params.order_id,
            business_type=params.business_type,
        )
    except (SQLAlchemyError, TimeoutError):
        # 为区分查询故障和未找到，数据库错误或查询超时返回 QUERY_FAILED
        # 不向模型返回数据库异常原文，用户可以稍后继续查询
        return _tool_error(
            "QUERY_FAILED",
            "工单查询暂不可用，请稍后重试查询。",
        )

    # 为让工具结果能够编码成 JSON，将工单对象转换为字典
    # ticket_data 保存可回填给模型的工单内容
    if ticket is None:
        ticket_data = None
    else:
        ticket_data = asdict(ticket)
        # 为保留创建时间和时区，将 datetime 转换为 ISO 格式字符串
        ticket_data["created_at"] = ticket.created_at.isoformat()

    # 查询完成时返回成功状态，是否找到工单由 found 单独说明
    return {
        "ok": True,
        "data": {
            # 标明本次查询的订单和类型，供模型对应用户的问题
            "order_id": params.order_id,
            "business_type": params.business_type,
            # found 为 False 仅表示本次未查到匹配工单
            "found": ticket is not None,
            # 找到时包含原编号、提交状态和历史内容
            "ticket": ticket_data,
        },
    }


@dataclass(frozen=True) # 给 ToolSpec 自动生成构造方法，并固定实例的字段。
class ToolSpec:
    """保存一个已注册工具的定义。"""
    description: str                          # 说明工具的用途，供模型判断何时调用
    args_model: type[BaseModel]               # 工具参数的 Pydantic 模型类，用于生成参数结构
    handler: Callable[..., dict[str, Any] | Awaitable[dict[str, Any]]]    # 执行查询的函数，接收模型参数和可信上下文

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
    "get_logistics": ToolSpec(
        description=(
            "查询当前用户一笔已明确订单的物流轨迹。"
            "使用用户明确提供的完整订单号，或用户选中的候选订单号。"
            "事件按订单内序号升序返回。"
        ),
        args_model=GetOrderArgs,
        handler=get_logistics,
    ),
    "check_eligibility": ToolSpec(
        description=(
            "判断当前用户一笔已明确订单的退货或物流异常申请资格。"
            "使用用户明确提供的完整订单号，或用户选中的候选订单号。"
            "根据返回的资格结论和理由说明办理条件。"
        ),
        args_model=CheckEligibilityArgs,
        handler=check_eligibility,
    ),
    "search_policy": ToolSpec(
        description=(
            "按售后类型查询办理政策和项目流程说明，返回原文、document_type、document_version和出处。"
            "APPLICATION_POLICY是办理政策；WORKFLOW_RULE是流程说明，policy_version为空，使用document_version。"
        ),
        args_model=SearchPolicyArgs,
        handler=search_policy,
    ),
    "find_existing_ticket": ToolSpec(
        description=(
            "按明确的订单编号和售后类型查询当前用户已有的同类工单。"
            "找到时优先返回原工单编号和提交状态。"
            "未找到与查询失败必须区分，不能根据查询失败判断没有工单。"
        ),
        args_model=FindExistingTicketArgs,
        handler=find_existing_ticket,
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
                "name": tool_name, # 模型用此名称请求调用，程序据此查找注册表
                "description": spec.description, # 告诉模型这个工具适合处理什么查询
                "parameters": spec.args_model.model_json_schema(), # 从参数模型生成字段类型、必填规则和额外字段限制
            },
        }
        for tool_name, spec in _TOOL_REGISTRY.items()
    ]

async def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    current_user_id: str,
    demo_data: DemoData | None,
    now: datetime | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    offload_sync: bool = False,
) -> dict[str, Any]:
    """通过统一注册表执行同步或异步工具。

    Args:
        tool_name: 模型请求的工具名称，用于查找统一注册项。
        arguments: 模型提交的参数，由对应工具校验。
        current_user_id: 执行环境提供的可信用户编号。
        demo_data: 订单和政策工具使用的资料快照。
        now: 资格判断使用的带时区固定时间，None 表示使用当前时间。
        session_factory: 已有工单工具使用的数据库会话工厂。
            None 表示本次未接入数据库。
        offload_sync: 为并行计划在工作线程中执行同步的只读工具。

    Returns:
        对应工具的成功数据或统一错误结果。

    Raises:
        ValueError: 当前用户编号为空白，或资格判断时间缺少时区。
    """
    # 为限制模型只能调用已开放工具，先按名称查找注册项
    spec = _TOOL_REGISTRY.get(tool_name)
    safe_name = tool_name if spec is not None else "unknown"
    with start_agent_span(f"tool.{safe_name}") as span:
        span.set_attribute("langfuse.observation.type", "tool")
        span.set_attribute("gen_ai.tool.name", safe_name)
        if spec is None:
            span.set_attribute("agent.tool.error_code", "UNKNOWN_TOOL")
            return _tool_error("UNKNOWN_TOOL", "该工具不可用。")

        if span.is_recording():
            summary = summarize_tool_arguments(tool_name, arguments)
            # 低熵的编号可被枚举，导出只保留参数结构，不附带原值或指纹。
            for field in summary["fields"].values():
                field.pop("sha256", None)
            span.set_attribute("langfuse.observation.input", json.dumps(summary))

        # 为给数据库工具提供可信连接，只由程序注入会话工厂
        # result 可能是普通字典，也可能是尚待执行的协程
        if tool_name == "find_existing_ticket":
            result = spec.handler(
                arguments,
                current_user_id=current_user_id,
                session_factory=session_factory,
            )
        else:
            context: dict[str, Any] = {
                "current_user_id": current_user_id,
                "demo_data": demo_data,
            }
            if tool_name == "check_eligibility" and now is not None:
                context["now"] = now
            if offload_sync:
                # 这些快照查询为同步函数，交给线程才能与同批只读步骤重叠执行。
                result = await to_thread(spec.handler, arguments, **context)
            else:
                result = spec.handler(arguments, **context)

        # 为真正取得数据库查询结果，可等待的返回值必须先 await
        if isawaitable(result):
            result = await result
        if span.is_recording():
            summary = {"ok": result["ok"]}
            if result["ok"]:
                tool_data = result.get("data", {})
                for key in ("matches", "orders", "events"):
                    items = tool_data.get(key)
                    if isinstance(items, list):
                        summary[f"{key}_count"] = len(items)
                if "found" in tool_data:
                    summary["found"] = tool_data["found"]
            else:
                summary["error_code"] = result["error"]["code"]
                span.set_attribute("agent.tool.error_code", result["error"]["code"])
            span.set_attribute("langfuse.observation.output", json.dumps(summary))
        return result
