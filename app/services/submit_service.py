from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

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
) -> TicketRecord:
    """在调用方的事务中写入工单、方案结果和成功执行记录。

    调用前必须完成前三个单元的检查，并继续持有会话锁和方案锁。
    本函数执行必要的写入和约束检查，不自行提交事务。

    Args:
        store: 已绑定可信当前用户、使用本次事务的存储对象。
        conversation: 已锁定的聊天会话，提交后恢复为空闲。
        record: 已锁定的方案记录，提交后关联正式工单。
        proposal: 已通过当前依据复核的方案快照，提供正式申请内容。
        checked_at: 本次核查时间，作为工单创建和提交执行开始时间。
        finished_at: 测试指定的执行结束时间。
            None 表示写入过程中读取当前 UTC 时间。

    Returns:
        已执行写入并通过数据库约束检查的工单记录。
        此时事务尚未提交，由外层服务完成最终提交。

    Raises:
        SQLAlchemyError: 数据库写入或约束检查失败，
            异常交给外层事务统一回滚。
    """
    # 为保留本次正式申请的依据，复制已经复核一致的事实和政策
    # evidence 供后续查询和排查使用，不覆盖原方案中的历史快照
    evidence = {
        # 记录工单来自哪份已保存方案
        "proposal_id": proposal.proposal_id,
        # 保留原资格解释，以及本次已确认仍然一致的业务事实
        "eligibility_reason": proposal.eligibility_reason,
        "facts": dict(proposal.facts),
        # 保留已经核对一致的资料批次、规则版本和政策条款
        "data_version": proposal.data_version,
        "rule_version": proposal.rule_version,
        "policy": asdict(proposal.policy),
        # 单独记录本次复核时间，原 facts 中的检查时间继续保留
        "rechecked_at": checked_at.isoformat(),
    }

    # 从已保存且通过复核的方案构造正式工单
    # ticket 使用独立编号，原因和申请类型均取自原方案
    ticket = TicketRecord(
        ticket_id=uuid4().hex,
        user_id=proposal.user_id,
        order_id=proposal.order_id,
        business_type=proposal.business_type,
        reason=proposal.reason,
        evidence=evidence,
        created_at=checked_at,
    )

    # 先写入工单并检查约束，随后才能让方案引用该工单
    await store.insert(ticket)

    # 为保存方案的成功结果，同时设置已提交状态和工单编号
    record.status = "SUBMITTED"
    record.ticket_id = ticket.ticket_id

    # 当前申请已经完成正式提交，将聊天会话恢复为空闲
    # 原申请内容和历史消息继续保留，供后续查看
    conversation.status = "IDLE"

    # 确定本次提交执行的结束时间
    completed_at = datetime.now(UTC) if finished_at is None else finished_at

    # 为记录本次成功提交，保存执行编号、所属会话和原方案
    # summary 保存工单定位信息，便于从执行记录查回业务结果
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
            "ticket_id": ticket.ticket_id,
            "order_id": ticket.order_id,
            "business_type": ticket.business_type,
        },
    )

    # 写入成功记录，并同步前面修改过的方案和会话
    await store.insert(execution)

    # 返回事务内已经写入的工单，供外层在提交成功后生成对外结果
    return ticket

async def submit_proposal(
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

        if ticket is None:
            # 取得全部锁后再确定检查时间，避免忽略等待锁的耗时
            checked_at = datetime.now(UTC) if now is None else now

            # 检查方案状态、有效期，以及会话中的当前申请内容
            # 返回 None 时停止创建工单，由事务保存必要的作废状态
            proposal = _check_waiting_proposal(
                conversation,
                record,
                now=checked_at,
            )

            # 先确认方案可以继续检查，再读取当前资料复核资格和依据
            if proposal is not None and _recheck_submission_basis(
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
                message="申请已提交。",
            )

    # 执行到这里表示事务已经提交成功，现在才返回已确认的结果
    return result