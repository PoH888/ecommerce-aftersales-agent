from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db_models import TicketRecord
from app.storage import AfterSalesStore


@dataclass(frozen=True)
class TicketInfo:
    """保存可交给调用方展示的历史工单信息。

    Attributes:
        ticket_id: 正式工单编号，供后续查询详情。
        order_id: 工单对应的订单编号。
        business_type: 申请类型，区分退货和物流异常。
        status: 固定为 SUBMITTED，表示申请已经正式提交。
            不表示已经审核、退款或处理完成。
        reason: 原工单保存的申请原因。
        evidence: 提交时保存的事实、规则和政策依据快照。
        created_at: 原工单的带时区创建时间。
    """

    ticket_id: str
    order_id: str
    business_type: str
    status: Literal["SUBMITTED"]
    reason: str
    evidence: dict[str, Any]
    created_at: datetime


@dataclass(frozen=True)
class SubmissionLookupResult:
    """保存按原方案核查提交结果的业务结论。

    Attributes:
        status: SUBMITTED 表示查到成功工单。
            NOT_FOUND 表示暂未查到成功结果。
            QUERY_FAILED 表示查询服务发生故障。
        proposal_id: 本次核查的原方案编号，供调用方继续查询。
        ticket: 查到的原工单信息，未找到或查询失败时为空。
        message: 可以展示给用户的结果说明。
    """

    status: Literal["SUBMITTED", "NOT_FOUND", "QUERY_FAILED"]
    proposal_id: str
    ticket: TicketInfo | None
    message: str


def _to_ticket_info(record: TicketRecord) -> TicketInfo:
    """将数据库工单记录转换为独立的展示结果。

    Args:
        record: 已通过当前用户归属条件查询出的正式工单。

    Returns:
        保留原工单编号、内容和创建时间的查询结果。
        依据快照单独复制，不与 ORM 对象共享可变内容。
    """
    # 为让调用方使用统一结构，将数据库记录转换为 TicketInfo。
    # 正式工单已经入库，因此提交状态固定为 SUBMITTED。
    return TicketInfo(
        ticket_id=record.ticket_id,
        order_id=record.order_id,
        business_type=record.business_type,
        status="SUBMITTED",
        reason=record.reason,
        # 为保护 ORM 对象中的原始快照，复制包含嵌套字段的依据内容
        evidence=deepcopy(record.evidence),
        created_at=record.created_at,
    )


async def list_user_tickets(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
) -> list[TicketInfo]:
    """查询当前用户的历史工单列表。

    Args:
        session_factory: 为本次查询创建独立数据库会话和事务的工厂。
        current_user_id: 程序确认的当前用户编号，用于限制查询归属。

    Returns:
        按创建时间从新到旧排列的工单信息列表。
        创建时间相同时，按工单编号倒序排列。
        当前用户没有工单时返回空列表。

    Raises:
        ValueError: 当前用户编号为空或只有空白字符。
        SQLAlchemyError: 数据库连接、查询或事务结束失败。
    """
    # 为独立管理本次查询，创建一个数据库会话和事务
    async with session_factory.begin() as session:
        # 为限制查询归属，将数据库会话与可信用户编号绑定
        # store 只负责当前用户在本次事务中的记录访问
        store = AfterSalesStore(
            session,
            current_user_id=current_user_id,
        )

        # 为取得当前用户的历史申请，读取按时间排序的正式工单
        # records 保存数据库记录，尚未转换为展示结果
        records = await store.list_tickets()

        # 为避免调用方依赖数据库对象，在会话内完成结果转换
        # tickets 保存可在数据库会话结束后继续使用的工单信息
        tickets = [_to_ticket_info(record) for record in records]

    # 只有事务正常结束后才返回列表；查询失败不会返回空列表
    return tickets


async def get_user_ticket(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    ticket_id: str,
) -> TicketInfo | None:
    """查询当前用户的一张正式工单。

    Args:
        session_factory: 为本次查询创建独立数据库会话和事务的工厂。
        current_user_id: 程序确认的当前用户编号，用于限制查询归属。
        ticket_id: 调用方需要查看的正式工单编号。

    Returns:
        编号和用户归属均匹配时，返回工单信息。
        工单不存在或属于其他用户时，统一返回 None。

    Raises:
        ValueError: 工单编号或当前用户编号为空白。
        SQLAlchemyError: 数据库连接、查询或事务结束失败。
    """
    # 为拒绝没有查询目标的请求，检查工单编号是否为空白
    if not ticket_id.strip():
        raise ValueError("工单编号不能为空。")

    # 为独立管理本次详情查询，创建数据库会话和事务
    async with session_factory.begin() as session:
        # 为保护工单归属，将本次查询绑定到可信当前用户
        # store 会在查询条件中同时核对工单编号和用户编号
        store = AfterSalesStore(
            session,
            current_user_id=current_user_id,
        )

        # 为读取指定申请，复用已有的工单详情查询
        # record 为 None 时，表示没有当前用户可访问的匹配记录
        record = await store.get_ticket(ticket_id)

        # 为统一处理不存在和无权访问的情况，未匹配时返回 None
        # 匹配成功时，转换为包含原始内容的独立展示结果
        ticket = None if record is None else _to_ticket_info(record)

    # 只有事务正常结束后才返回详情，供调用方展示查询结果
    return ticket

async def get_submission_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    proposal_id: str,
) -> SubmissionLookupResult:
    """按原方案查询当前用户的成功提交结果。

    Args:
        session_factory: 为本次核查创建独立数据库会话和事务的工厂。
        current_user_id: 程序确认的当前用户编号，用于限制查询归属。
        proposal_id: 用户原先确认的方案编号，用于定位成功关联。

    Returns:
        查到原工单时返回 SUBMITTED，并携带原工单信息。
        没有匹配的成功关联时返回 NOT_FOUND。
        数据库查询或事务结束失败时返回 QUERY_FAILED。

    Raises:
        ValueError: 当前用户编号或方案编号为空白。
    """
    # 为拒绝缺少可信身份的查询，先检查当前用户编号
    if not current_user_id.strip():
        raise ValueError("当前用户编号不能为空。")

    # 为明确核查目标，检查用户原先确认的方案编号
    if not proposal_id.strip():
        raise ValueError("方案编号不能为空。")

    try:
        # 为独立管理本次结果核查，创建数据库会话和事务
        async with session_factory.begin() as session:
            # 为限制方案和工单的归属，将查询绑定到可信当前用户
            # store 负责本次事务中的数据库记录访问
            store = AfterSalesStore(
                session,
                current_user_id=current_user_id,
            )

            # 为追溯原方案的实际结果，读取它明确关联的成功工单
            # record 为 None 时，只能说明本次没有查到匹配结果
            record = await store.get_ticket_by_proposal(proposal_id)

            if record is None:
                # 为避免将暂未查到解释为提交失败，返回 NOT_FOUND
                # result 保存本次核查的业务结论。
                result = SubmissionLookupResult(
                    status="NOT_FOUND",
                    proposal_id=proposal_id,
                    ticket=None,
                    message="暂未查到该方案的成功提交结果，请稍后继续核查。",
                )
            else:
                # 为展示已经发生的成功结果，返回原工单的信息。沿用原编号和依据快照，不重新检查当前政策或申请资格
                result = SubmissionLookupResult(
                    status="SUBMITTED",
                    proposal_id=proposal_id,
                    ticket=_to_ticket_info(record),
                    message="申请已提交，已查回原工单。",
                )
    except SQLAlchemyError:
        # 为区分查询故障和未找到结果，将数据库异常转换为 QUERY_FAILED
        # 提示继续查询原方案，不能据此引导用户重新申请
        return SubmissionLookupResult(
            status="QUERY_FAILED",
            proposal_id=proposal_id,
            ticket=None,
            message="结果查询暂不可用，请稍后按原方案重试查询。",
        )

    # 执行到这里表示事务已经正常结束，可以返回本次核查结论
    return result

async def get_existing_ticket(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    order_id: str,
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"],
) -> TicketInfo | None:
    """按订单和售后类型查询当前用户的原工单。

    Args:
        session_factory: 为本次查询创建独立会话和事务的工厂。
        current_user_id: 程序确认的当前用户编号，用于限制查询归属。
        order_id: 已明确的订单编号，用于定位申请对象。
        business_type: 要查询的售后类型，区分退货和物流异常。

    Returns:
        当前用户已有同订单、同类型工单时，返回原工单信息。
        没有匹配工单时返回 None。

    Raises:
        ValueError: 用户编号或订单编号为空白，或售后类型不受支持。
        SQLAlchemyError: 数据库连接、查询或事务结束失败。
    """
    # 为明确查询对象，检查订单编号是否为空白
    if not order_id.strip():
        raise ValueError("订单编号不能为空。")

    # 为保证查询的是项目支持的申请类型，检查售后类型
    if business_type not in ("RETURN", "LOGISTICS_EXCEPTION"):
        raise ValueError("售后类型不受支持。")

    # 为独立管理本次查询，创建数据库会话和事务
    async with session_factory.begin() as session:
        # 为限制记录归属，将本次查询绑定到可信当前用户
        store = AfterSalesStore(
            session,
            current_user_id=current_user_id,
        )

        # 为查找同一笔售后申请，同时匹配用户、订单和类型
        # record 保存原工单，不能用后续申请的原因覆盖它
        record = await store.get_ticket_by_order_type(
            order_id=order_id,
            business_type=business_type,
        )

        # 为向调用方返回独立结果，将匹配记录转换为工单信息
        # ticket 为空时，表示本次没有查到匹配工单
        ticket = None if record is None else _to_ticket_info(record)

    # 事务正常结束后返回结果，不重新检查当前政策
    return ticket