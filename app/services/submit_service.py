from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from opentelemetry.trace import get_current_span
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.exc import IntegrityError

from app.agent.telemetry import proposal_trace_ref, start_agent_span
from app.data.loader import load_demo_data
from app.db_models import (
    ConversationRecord,
    ExecutionRecord,
    ProposalRecord,
    TicketRecord,
)
from app.services.proposal import Proposal
from app.services.proposal_service import matches_current_basis
from app.services.proposal_storage import proposal_from_record
from app.storage import AfterSalesStore


@dataclass(frozen=True)
class SubmissionResult:
    """保存正式提交服务已经确认的处理结果。

    Attributes:
        status: SUBMITTED 表示已有成功工单，REJECTED 表示本次提交未被接受。
            这是服务处理结果，不是方案表中的状态。
        proposal_id: 本次处理的方案编号，供调用方关联确认内容。
        ticket_id: 成功工单编号；本次未提交时为 None。
        message: 供调用方展示的简短处理说明。
    """

    status: Literal["SUBMITTED", "REJECTED"]
    proposal_id: str
    ticket_id: str | None
    message: str

async def _lock_submission_context(
    session: AsyncSession,
    *,
    current_user_id: str,
    proposal_id: str,
) -> tuple[ConversationRecord, ProposalRecord]:
    """定位当前用户的提交对象，并按会话、方案的顺序加锁。

    调用方必须提供本次请求独立使用的数据库会话，并提前开启事务。
    本函数不提交或回滚事务，取得的锁由外层事务结束时释放。

    Args:
        session: 调用方已经开启事务的数据库会话。
        current_user_id: 后端确认的当前用户编号，用于限制记录归属。
        proposal_id: 用户确认的已保存方案编号，用于定位提交对象。

    Returns:
        按聊天会话、申请方案的顺序返回两条已锁定的数据库记录。
        返回记录只表示归属核对和加锁完成，不表示方案允许提交。

    Raises:
        ValueError: 调用方尚未开启事务，或用户编号、方案编号为空白。
        LookupError: 找不到当前用户有权访问的方案或所属会话。
        SQLAlchemyError: 数据库查询或加锁失败，异常交给外层事务处理。
    """
    # 为让后续核查和写入共用一个事务，检查调用方是否已开启事务
    if not session.in_transaction():
        raise ValueError("提交检查必须在调用方的事务中执行。")

    # 为定位用户确认的目标方案，检查方案编号是否为空白
    if not proposal_id.strip():
        raise ValueError("方案编号不能为空。")

    # 将可信当前用户绑定到存储对象，后续查询都按该用户限制归属
    store = AfterSalesStore(session, current_user_id=current_user_id)

    # 为找到方案所属的聊天会话，先按方案编号和当前用户查询
    # located_proposal 只用于定位会话，不用于决定方案能否提交
    located_proposal = await store.get_proposal(proposal_id)

    # 检查目标方案是否属于当前用户
    if located_proposal is None:
        raise LookupError("找不到可访问的方案。")

    # 为与修改、取消保持相同处理顺序，先锁住方案所属的聊天会话
    # conversation 保存已锁定的会话，供后续核对当前申请内容
    conversation = await store.lock_conversation(
        located_proposal.conversation_id,
    )

    # 检查当前用户是否仍能访问方案所属的会话
    if conversation is None:
        raise LookupError("找不到可访问的方案。")

    # 为避免使用等待会话锁之前的旧状态，重新读取并锁住目标方案
    # 同时限定已锁定的会话和当前用户，防止处理其他会话的方案
    # proposal 保存刷新后的方案，供后续检查提交状态和有效期
    proposal = await store.lock_proposal(
        proposal_id,
        conversation_id=conversation.conversation_id,
    )

    # 检查重新读取的方案是否仍满足编号、会话和用户归属条件
    if proposal is None:
        raise LookupError("找不到可访问的方案。")

    # 返回顺序固定为聊天会话、申请方案，供后续单元继续处理
    # 此处保留数据库中的原状态，是否允许提交由下一单元判断
    return conversation, proposal

async def _get_submitted_ticket(
    store: AfterSalesStore,
    record: ProposalRecord,
) -> TicketRecord | None:
    """读取已提交方案关联的原工单。

    调用方须先在同一事务中锁住会话和方案。
    本函数只读取历史结果，不修改方案，也不重新检查当前资格。

    Args:
        store: 已绑定可信当前用户、使用本次事务的存储对象。
        record: 已锁定并刷新状态的方案数据库记录。

    Returns:
        已提交方案关联的当前用户工单。
        方案尚未提交时返回 None，供调用方继续检查待确认方案。

    Raises:
        RuntimeError: 方案显示已提交，但缺少可访问的工单结果。
        SQLAlchemyError: 工单查询失败，异常交给外层事务处理。
    """
    # 为区分历史成功和首次提交，检查方案是否已经提交
    if record.status != "SUBMITTED":
        return None

    # 为定位已成功创建的工单，检查已提交方案是否保存了工单编号
    if record.ticket_id is None:
        raise RuntimeError("已提交方案缺少工单编号。")

    # 按原工单编号和可信当前用户读取历史结果
    # ticket 保存原工单，供调用方返回原编号和原申请内容
    ticket = await store.get_ticket(record.ticket_id)

    # 检查原工单是否存在且属于当前用户
    if ticket is None:
        raise RuntimeError("已提交方案缺少可访问的工单结果。")

    # 返回数据库中原有的成功工单，后续有效期检查不再参与本次处理
    return ticket

def _check_waiting_proposal(
    conversation: ConversationRecord,
    record: ProposalRecord,
    *,
    now: datetime,
) -> Proposal | None:
    """检查未提交方案的状态、有效期和当前申请内容。

    调用方须先在同一事务中锁住会话和方案，并优先处理已提交结果。
    本函数产生的状态修改，由外层事务统一保存。

    Args:
        conversation: 已锁定的聊天会话，提供当前申请内容和处理状态。
        record: 同一会话下已锁定的方案数据库记录。
        now: 取得会话和方案锁之后确定的带时区检查时间。

    Returns:
        通过本单元检查的方案快照，供下一步复核业务依据。
        状态不允许、时间失效或申请内容不一致时返回 None。
        时间失效或内容不一致时，同时将方案作废并将会话恢复为空闲。

    Raises:
        ValueError: 检查待确认方案时，检查时间缺少时区。
        TypeError: 已保存的政策快照缺少必填字段或包含多余字段。
    """
    # 为防止重新使用已作废或已提交的方案，检查方案当前状态
    # 只有待确认方案继续检查，其他状态返回 None 并保留原记录
    if record.status != "WAITING_FOR_CONFIRMATION":
        return None

    # 为避免在会话仍处理中或已退出确认状态时提交，检查会话状态
    if conversation.status != "WAITING_FOR_CONFIRMATION":
        return None

    # 将数据库记录还原为业务方案，保留原内容、依据和有效期
    # proposal 供有效期检查，不重新生成方案编号
    proposal = proposal_from_record(record)

    # 检查方案是否处于创建时刻至到期时刻之前的有效区间
    is_active = proposal.is_active(now=now)

    # 为确保用户确认的仍是当前申请，核对订单、申请类型和原因
    # context_matches 为 True 表示三项内容都与原方案一致
    context_matches = (
        conversation.selected_order_id == proposal.order_id
        and conversation.intent == proposal.business_type
        and conversation.reason == proposal.reason
    )

    # 时间和申请内容都通过时，返回原方案继续复核业务依据
    if is_active and context_matches:
        return proposal

    # 为阻止继续提交到期或内容已变化的方案，将原方案标记为作废
    # 保留原申请内容和依据，供后续查看历史
    record.status = "INVALIDATED"

    # 当前等待确认的方案已经失效，将对应会话恢复为空闲
    conversation.status = "IDLE"

    # 返回 None，让外层正常结束事务并保存作废状态
    return None

def _recheck_submission_basis(
    conversation: ConversationRecord,
    record: ProposalRecord,
    proposal: Proposal,
    *,
    now: datetime,
) -> bool:
    """重新读取当前业务资料，并复核方案依据和申请资格。

    调用方须在同一事务中持有会话锁和方案锁。
    只有第二单元返回有效方案后，才能调用本函数。
    本函数产生的状态修改，由外层事务统一保存。

    Args:
        conversation: 已锁定且正在等待确认的聊天会话。
        record: 已锁定且通过第二单元检查的方案数据库记录。
        proposal: 第二单元还原的方案快照，提供原申请内容和核查依据。
        now: 与第二单元共用的带时区检查时间，用于重新判断资格。

    Returns:
        True 表示当前依据与原方案一致，且仍符合申请资格。
        False 表示核查不通过，方案和会话已标记为失效后的状态，
        实际保存由外层事务决定。

    Raises:
        ValueError: 当前业务资料加载或校验失败，
            或执行资格判断时检查时间缺少时区。
    """
    # 为取得提交时的当前事实和政策，重新读取并校验整套业务资料
    # current_data 是本次复核使用的资料快照，不沿用生成方案时的旧对象
    current_data = load_demo_data()

    # 为确认旧依据仍可用于提交，核对资料批次、规则版本、事实和政策。同时重新判断当前资格，避免只比较版本却忽略时间导致的资格变化
    # basis_matches 表示所有核查是否通过，供下面决定继续提交或作废
    basis_matches = matches_current_basis(
        proposal,
        demo_data=current_data,
        now=now,
    )

    # 当前依据一致且仍符合资格时，允许进入下一单元的事务写入
    if basis_matches:
        return True

    # 为阻止使用已变化或已不适用的依据提交，将原方案标记为作废
    # 保留原事实和政策快照，不用新资料覆盖用户之前确认的内容
    record.status = "INVALIDATED"

    # 该方案已经不能继续确认，将对应聊天会话恢复为空闲
    conversation.status = "IDLE"

    # 返回 False，让外层结束提交路径并保存作废状态
    return False

async def _write_submission(
    store: AfterSalesStore,
    conversation: ConversationRecord,
    record: ProposalRecord,
    proposal: Proposal,
    *,
    checked_at: datetime,
    finished_at: datetime | None = None,
    existing_ticket: TicketRecord | None = None,
) -> TicketRecord:
    """创建或复用工单，并保存当前方案的成功结果。

    调用方须先锁住会话和方案，并检查方案状态、有效期和当前申请。
    创建新工单前还须复核当前依据。
    传入已有工单时，调用方须已核对用户、订单和工单类型一致。
    本函数不自行提交事务。

    Args:
        store: 绑定可信当前用户和本次事务的存储对象。
        conversation: 已锁定的聊天会话，成功后恢复为空闲。
        record: 已锁定的方案记录，用于保存工单关联。
        proposal: 已通过方案检查的业务快照，提供申请内容。
        checked_at: 本次检查时间，用于工单创建和执行开始时间。
        finished_at: 测试指定的执行结束时间。
            None 表示写入时读取当前 UTC 时间。
        existing_ticket: 已查到的同用户、同订单、同类型工单。
            None 表示需要创建新工单。

    Returns:
        本次创建或复用的工单。
        方案关联和成功记录已执行写入，事务仍由外层提交。

    Raises:
        SQLAlchemyError: 写入或约束检查失败，由外层事务统一回滚。
    """
    # 为复用已成功的申请，优先使用调用方查到的原工单
    # ticket 表示本次最终要返回并关联到方案的工单
    ticket = existing_ticket

    # 只有没有原工单时才创建，防止重复申请产生第二张工单。已有工单直接跳过此段，保留原原因、依据和创建时间
    if ticket is None:
        # 为保存正式申请依据，将方案内容整理成工单依据快照
        # evidence 保留原方案来源，并单独记录本次复核时间
        evidence = {
            # 标明工单最初由哪份方案创建
            "proposal_id": proposal.proposal_id,
            # 保存创建工单时使用的资格解释和业务事实
            "eligibility_reason": proposal.eligibility_reason,
            "facts": dict(proposal.facts),
            # 保存资料批次、规则版本和政策快照
            "data_version": proposal.data_version,
            "rule_version": proposal.rule_version,
            "policy": asdict(proposal.policy),
            # 将带时区时间转换为可保存在 JSON 中的字符串
            "rechecked_at": checked_at.isoformat(),
        }

        # 为形成正式申请，从已保存且通过复核的方案创建工单。原因和类型均取自方案，工单编号单独生成
        ticket = TicketRecord(
            ticket_id=uuid4().hex,
            user_id=proposal.user_id,
            order_id=proposal.order_id,
            business_type=proposal.business_type,
            reason=proposal.reason,
            evidence=evidence,
            created_at=checked_at,
        )

        # 先写工单并检查约束，成功后才允许方案引用它
        await store.insert(ticket)

    # 为让当前方案可以查回结果，同时保存成功状态和工单编号
    record.status = "SUBMITTED"
    record.ticket_id = ticket.ticket_id

    # 当前方案已经取得成功结果，将所属会话恢复为空闲
    conversation.status = "IDLE"

    # 为记录本次确认何时结束，优先使用测试指定时间
    completed_at = datetime.now(UTC) if finished_at is None else finished_at

    # 为追踪当前方案的确认结果，记录所属会话和实际工单编号
    execution = ExecutionRecord(
        execution_id=uuid4().hex,
        conversation_id=proposal.conversation_id,
        user_id=proposal.user_id,
        phase="SUBMIT",
        status="SUCCEEDED",
        proposal_id=proposal.proposal_id,
        started_at=checked_at,
        finished_at=completed_at,
        summary={
            # 通过这些字段定位本次确认得到的实际工单
            "ticket_id": ticket.ticket_id,
            "order_id": ticket.order_id,
            "business_type": ticket.business_type,
        },
    )

    # 一并同步成功记录、方案关联和会话状态
    await store.insert(execution)

    # 返回实际工单，由外层提交事务后再向调用方返回成功
    return ticket

def _is_ticket_unique_conflict(error: IntegrityError) -> bool:
    """判断错误是否来自同类工单的唯一约束。

    Args:
        error: SQLAlchemy 抛出的数据库完整性异常。

    Returns:
        错误码为唯一冲突，且约束名属于同类工单去重时返回 True。
        其他错误或缺少必要错误信息时返回 False。
    """
    # 为识别数据库实际错误，取出 SQLAlchemy 保存的适配层异常
    # adapter_error 提供数据库错误码，不能只根据异常文字判断
    adapter_error = error.orig

    # 为确定具体违反了哪个约束，继续读取 asyncpg 的原始异常
    driver_error = getattr(adapter_error, "__cause__", None)

    # 为区分唯一冲突和外键等错误，读取 PostgreSQL 错误码
    sqlstate = getattr(adapter_error, "sqlstate", None)

    # 为区分工单去重和其他唯一约束，读取实际冲突的约束名
    constraint_name = getattr(driver_error, "constraint_name", None)

    # 只有错误类型和具体约束同时匹配，才允许进入结果恢复
    return (
        sqlstate == "23505"
        and constraint_name == "uq_tickets_user_order_type"
    )

async def _submit_proposal_once(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    proposal_id: str,
    now: datetime | None = None,
) -> SubmissionResult:
    """核查当前用户的方案，并在一个事务中完成正式提交。

    本服务供后端确认入口调用，申请内容从已保存方案中读取。
    数据库事务提交成功后，才向调用方返回处理结果。

    Args:
        session_factory: 为本次提交创建独立数据库会话和事务的工厂。
        current_user_id: 后端确认的当前用户编号，用于限制记录归属。
        proposal_id: 用户明确确认的已保存方案编号。
        now: 程序内部用于验证的带时区固定时间。
            None 表示取得锁后读取当前 UTC 时间。

    Returns:
        数据库事务已经成功结束的处理结果。
        已有或新建工单返回 SUBMITTED，本次不能提交时返回 REJECTED。
        对失效方案的作废修改也会先保存，再返回拒绝结果。

    Raises:
        LookupError: 找不到当前用户有权访问的方案或所属会话。
        ValueError: 用户或方案编号为空白、检查时间缺少时区，
            或当前业务资料加载及校验失败。
        TypeError: 已保存的政策快照缺少必填字段或包含多余字段。
        RuntimeError: 已提交方案缺少可访问的原工单结果。
        SQLAlchemyError: 数据库查询、写入或提交失败，
            本次事务中的修改会回滚。
    """
    # 为让工单、方案结果和成功记录共同生效，开启一个独立事务
    async with session_factory.begin() as session:
        # 按可信用户定位方案，再按会话、方案的顺序取得锁
        conversation, record = await _lock_submission_context(
            session,
            current_user_id=current_user_id,
            proposal_id=proposal_id,
        )

        # 绑定当前事务和可信用户，供工单查询及正式写入使用
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 优先查回历史成功结果，避免因后来到期或政策变化否定原工单
        # ticket 为 None 时，才继续首次提交的检查
        ticket = await _get_submitted_ticket(store, record)

        # 为向调用方说明结果来源，标记是否正在返回已有工单
        # 同方案已经成功时为 True，后面也会检查跨方案的已有结果
        reused_ticket = ticket is not None

        if ticket is None:
            # 为计入等待锁的耗时，取得锁后再确定检查时间。
            checked_at = datetime.now(UTC) if now is None else now

            # 为防止提交已失效或已修改的方案，检查方案和当前申请。
            # 返回 None 时停止处理，由外层保存必要的作废状态。
            proposal = _check_waiting_proposal(
                conversation,
                record,
                now=checked_at,
            )

            # 只有当前有效的待确认方案，才能继续关联或创建工单
            if proposal is not None:
                # 为识别跨方案的重复申请，查询同用户、同订单和同类型工单
                ticket = await store.get_ticket_by_order_type(
                    order_id=proposal.order_id,
                    business_type=proposal.business_type,
                )

                # 查到原工单时标记为复用，供最终返回消息使用
                reused_ticket = ticket is not None

                # 已有工单直接复用；没有工单时才复核创建资格
                if ticket is not None or _recheck_submission_basis(
                    conversation,
                    record,
                    proposal,
                    now=checked_at,
                ):
                    ticket = await _write_submission(
                        store,
                        conversation,
                        record,
                        proposal,
                        checked_at=checked_at,
                        finished_at=now,
                        existing_ticket=ticket,
                    )

        # 根据事务内取得的实际工单构造结果，尚不向调用方返回
        # 没有工单时表示本次未提交，不能据此宣称数据库中没有其他工单
        if ticket is None:
            result = SubmissionResult(
                status="REJECTED",
                proposal_id=record.proposal_id,
                ticket_id=None,
                message="当前方案不能提交，请返回会话查看。",
            )
        else:
            result = SubmissionResult(
                status="SUBMITTED",
                proposal_id=record.proposal_id,
                ticket_id=ticket.ticket_id,
                # 已有结果说明返回的是原工单，避免用户误以为新建了申请
                message=(
                    "该订单已有同类工单，已返回原工单。"
                    if reused_ticket
                    else "申请已提交。"
                ),
            )

    # 事务提交后再记录实际结果，区分新建和幂等查回。
    span = get_current_span()
    span.set_attribute("agent.confirmation_outcome", result.status)
    if result.status == "REJECTED":
        span.set_attribute("db.ticket_outcome", "REJECTED")
    else:
        span.set_attribute("db.ticket_outcome", "REUSED" if reused_ticket else "CREATED")
    span.set_attribute(
        "langfuse.observation.metadata.proposal_ref",
        proposal_trace_ref(result.proposal_id),
    )
    return result

async def submit_proposal(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    proposal_id: str,
    now: datetime | None = None,
) -> SubmissionResult:
    """提交当前用户的方案，并在同类工单冲突后最多重试一次。

    每次尝试使用独立的数据库会话和事务。
    首次尝试失败时，须先完成回滚，再重新核查并查询已有结果。

    Args:
        session_factory: 为每次尝试创建独立会话和事务的工厂。
        current_user_id: 后端确认的当前用户编号，用于限制记录归属。
        proposal_id: 用户明确确认的已保存方案编号。
        now: 程序内部用于验证的带时区固定时间。
            None 表示每次尝试取得锁后读取当前 UTC 时间。

    Returns:
        数据库事务已经成功结束的处理结果。
        新建或复用工单时返回 SUBMITTED。
        方案不允许继续提交时返回 REJECTED。

    Raises:
        LookupError: 找不到当前用户有权访问的方案或所属会话。
        ValueError: 编号为空白、检查时间缺少时区，
            或当前业务资料加载及校验失败。
        TypeError: 已保存的政策快照字段不符合要求。
        RuntimeError: 已提交方案缺少可访问的原工单结果。
        SQLAlchemyError: 发生其他数据库错误，或第二次尝试仍失败。
    """
    with start_agent_span("proposal.confirm") as span:
        # 为保留正常提交行为，先使用一个独立事务执行原提交流程
        try:
            return await _submit_proposal_once(
                session_factory,
                current_user_id=current_user_id,
                proposal_id=proposal_id,
                now=now,
            )
        except IntegrityError as error:
            # 执行到这里时，首次尝试的事务已经退出并完成回滚
            # 只有同类工单唯一冲突才恢复，其他完整性错误继续上抛
            if not _is_ticket_unique_conflict(error):
                raise

            span.add_event("db.ticket.retry", {"error.type": type(error).__name__})
            # 为查回竞争请求已经保存的结果，使用新会话重新执行提交流程。重新取得会话和方案锁，并查询原工单，不复用回滚前的对象
            return await _submit_proposal_once(
                session_factory,
                current_user_id=current_user_id,
                proposal_id=proposal_id,
                now=now,
            )
