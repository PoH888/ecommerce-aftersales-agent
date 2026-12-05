from datetime import UTC, datetime

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.conversation import ConversationState
from app.agent.conversation_storage import conversation_to_record
from app.services.proposal import Proposal
from app.services.proposal_storage import proposal_from_record, proposal_to_record
from app.storage import AfterSalesStore
from app.data.loader import DemoData
from app.services.eligibility import (
    evaluate_logistics_exception_eligibility,
    evaluate_return_eligibility,
)
from app.services.policy_search import build_policy_chunks
from app.db_models import ConversationRecord

async def save_proposal(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    expected_turn_id: str,
    proposal: Proposal,
    conversation_state: ConversationState | None = None,
    now: datetime | None = None,
) -> Proposal:
    """在同一个事务中作废旧方案并保存本轮新方案。

    Args:
        session_factory: 为本次操作创建独立数据库会话和事务的工厂。
        current_user_id: 由程序确认的当前用户编号，用于核对方案归属。
        expected_turn_id: 生成方案的本轮编号，用于拒绝迟到的旧轮次结果。
        proposal: 已通过业务核查的新方案，提供申请内容和依据快照。
        conversation_state: 生成方案时的会话快照，用于一起保存消息和选单来源。
            None 表示沿用现有调用方式，只同步申请字段。
        now: 带时区的检查时间，供验证使用。
            None 表示取得会话锁后读取当前 UTC 时间。

    Returns:
        数据库事务已成功提交的方案快照，供调用方展示。

    Raises:
        PermissionError: 新方案或会话快照不属于当前用户。
        LookupError: 找不到当前用户有权访问的会话。
        ValueError: 轮次编号为空、会话不再由本轮处理，
            或方案不是当前有效的待确认方案、快照申请内容不一致、检查时间缺少时区。
        SQLAlchemyError: 数据库连接、写入或提交失败，事务中的变更会回滚。
    """
    # 为防止替其他用户保存申请，先核对新方案的申请人。与可信当前用户不一致时直接拒绝，避免进入数据库写入流程
    if proposal.user_id != current_user_id:
        raise PermissionError("只能保存当前用户的方案。")

    # 为识别这份结果属于哪一轮，要求调用方提供非空轮次编号。缺少编号时拒绝保存，避免无法区分新结果和迟到结果
    if not expected_turn_id.strip():
        raise ValueError("保存方案时必须提供本轮编号。")

    # 检查恢复快照是否对应本方案；归属或申请内容不一致时停止保存
    snapshot = None
    if conversation_state is not None:
        if conversation_state.user_id != current_user_id:
            raise PermissionError("只能保存当前用户的会话快照。")
        if (
            conversation_state.conversation_id != proposal.conversation_id
            or conversation_state.selected_order_id != proposal.order_id
            or conversation_state.intent != proposal.business_type
            or conversation_state.reason != proposal.reason
        ):
            raise ValueError("会话快照必须与待保存方案的申请内容一致。")
        snapshot = conversation_to_record(
            conversation_state, current_turn_id=expected_turn_id,
        )
        # 方案编号以本次实际保存的方案为准，供重启后定位并重新核查
        snapshot.context["proposal_id"] = proposal.proposal_id

    # 为使旧方案作废和新方案保存共同成功，使用一个独立会话和事务。正常退出时提交，执行或提交失败时回滚并释放会话锁
    async with session_factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 为确定同一会话的修改顺序，先锁住当前用户的会话
        conversation = await store.lock_conversation(proposal.conversation_id)
        if conversation is None:
            raise LookupError("找不到可访问的会话。")

        # 为防止迟到的结果覆盖当前申请，检查处理状态和当前轮次
        if (
            conversation.status != "RUNNING"
            or conversation.current_turn_id != expected_turn_id
        ):
            raise ValueError("本轮已结束或被替换，不能保存方案。")

        # 为避免等锁期间方案已经过期，取得锁后再确定检查时间。指定 now 时沿用测试时间，否则使用此刻的 UTC 时间
        checked_at = datetime.now(UTC) if now is None else now

        # 检查新方案的状态、创建时间和到期时间。只有当前有效的待确认方案才能替换旧方案，失败时保留旧记录
        if not proposal.is_active(now=checked_at):
            raise ValueError("只能保存当前有效的待确认方案。")

        # 为满足同一会话只有一条待确认方案的约束，先作废旧方案。这次更新仍处于事务中，后续写入失败时会一起撤销
        await store.invalidate_waiting_proposals(proposal.conversation_id)

        # 将新方案转换为数据库记录，再执行插入和约束检查。
        record = proposal_to_record(proposal)
        await store.insert(record)

        # 将本轮已核查的申请内容同步到会话，供后续确认时核对
        conversation.intent = proposal.business_type
        conversation.reason = proposal.reason
        conversation.selected_order_id = proposal.order_id

        # 消息和选单来源一起保存，避免退出后订单号已变化而选择来源仍是旧值
        if snapshot is not None:
            conversation.messages = snapshot.messages
            conversation.context = snapshot.context

        # 从待提交记录生成独立快照，供事务成功后返回。此处保留原编号、依据和有效期，不重新生成方案
        saved_proposal = proposal_from_record(record)

    # 执行到这里表示事务已提交成功，调用方可以展示这份已保存方案
    return saved_proposal

def matches_current_basis(
    proposal: Proposal,
    *,
    demo_data: DemoData,
    now: datetime,
) -> bool:
    """检查方案依据与当前业务资料是否一致且仍符合资格。

    Args:
        proposal: 从数据库还原的方案，提供原事实、版本和政策引用。
        demo_data: 本次运行使用的已校验资料快照，检查期间保持内容不变。
        now: 带时区的当前检查时间，供现有资格规则使用。

    Returns:
        资料批次、规则版本、事实和政策均匹配，且当前仍符合资格时返回 True。
        任一检查不通过时返回 False。

    Raises:
        ValueError: 执行资格规则时，检查时间缺少时区。
    """
    # 为确保订单和政策来自同一批资料，核对方案批次和当前政策批次
    if (
        proposal.data_version != demo_data.data_version
        or demo_data.policies.data_version != demo_data.data_version
    ):
        return False

    # 为重新取得可信订单事实，同时检查订单编号和所属用户
    order = next(
        (
            order
            for order in demo_data.orders
            if order.id == proposal.order_id
            and order.user_id == proposal.user_id
        ),
        None,
    )
    if order is None:
        return False

    # 根据原申请类型复用现有规则，取得当前资格、事实和规则版本
    if proposal.business_type == "RETURN":
        current_result = evaluate_return_eligibility(order, now=now)
    else:
        # 物流申请使用同一订单中序号最大的事件，不能按列表位置猜测 
        latest_event = max(
            (
                event
                for event in demo_data.logistics_events
                if event.order_id == order.id
            ),
            key=lambda event: event.sequence_no,
            default=None,
        )
        current_result = evaluate_logistics_exception_eligibility(
            order,
            latest_event,
            now=now,
        )

    # 为防止继续使用旧规则或已不符合资格的申请，检查规则版本和当前资格
    if (
        current_result.rule_version != proposal.rule_version
        or current_result.status != "ELIGIBLE"
    ):
        return False

    # 为比较真正的业务事实，分别复制原事实和当前事实，并排除检查时间。checked_at 每次查询都会变化，保留它会把正常查看误判为事实变化
    saved_facts = {
        key: value
        for key, value in proposal.facts.items()
        if key != "checked_at"
    }
    current_facts = {
        key: value
        for key, value in current_result.facts.items()
        if key != "checked_at"
    }
    if saved_facts != current_facts:
        return False

    # 为确认原引用仍然适用，检查当前政策中是否存在完全相同的对应类型条款
    return any(
        chunk.business_type == proposal.business_type
        and chunk == proposal.policy
        for chunk in build_policy_chunks(demo_data.policies)
    )


async def get_active_proposal(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    proposal_id: str,
    demo_data: DemoData,
    expected_conversation_id: str | None = None,
    now: datetime | None = None,
    read_only: bool = False,
) -> Proposal | None:
    """查询当前用户的有效待确认方案，按调用方用途处理作废状态。

    Args:
        session_factory: 为本次查询和状态更新创建独立事务的工厂。
        current_user_id: 程序确认的当前用户编号，用于约束查询归属。
        proposal_id: 用户需要查看的已保存方案编号。
        demo_data: 当前已校验的业务资料快照，检查期间保持内容不变。
        expected_conversation_id: 恢复会话时要求方案属于此会话，防止使用错误的查询线索。
        now: 带时区的检查时间。None 表示取得锁后读取当前 UTC 时间。
        read_only: True 时仅展示仍可确认的方案，供网页 GET 查询。

    Returns:
        当前仍有效的待确认方案。
        查不到、所属会话不符、状态不是待确认或检查发现失效时返回 None。
        处理流程会保存作废结果，网页查询只隐藏失效方案。

    Raises:
        ValueError: 检查待确认方案时，传入时间缺少时区。
        TypeError: 已保存的政策快照缺少必填字段或包含多余字段。
        SQLAlchemyError: 数据库查询、更新或提交失败，事务中的变更会回滚。
    """
    # 本次查询可能需要保存作废状态，因此使用能够统一提交或回滚的事务
    async with session_factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 先按用户归属查找方案，只用这次结果定位所属会话。
        record = await store.get_proposal(proposal_id)
        if record is None or (
            expected_conversation_id is not None
            and record.conversation_id != expected_conversation_id
        ):
            return None

        # 为与创建、替换和后续确认保持相同顺序，先锁住所属会话。
        conversation = await store.lock_conversation(record.conversation_id)
        if conversation is None:
            return None

        # 页面只展示此刻仍待确认的当前方案。忙碌或切换后不显示旧卡片。
        if read_only and (
            conversation.status != "WAITING_FOR_CONFIRMATION"
            or conversation.context.get("proposal_id") != proposal_id
        ):
            return None

        # 等待会话锁期间方案可能已被替换，因此重新锁定并刷新方案。同时限定所属会话，确保后续修改处于已经取得的会话锁保护范围内
        record = await store.lock_proposal(
            proposal_id,
            conversation_id=conversation.conversation_id,
        )

        # 只检查仍然待确认的方案，已作废或已提交的记录保持原状态。正式提交结果由后续工单查询入口处理
        if record is None or record.status != "WAITING_FOR_CONFIRMATION":
            return None

        # 还原原申请内容，取得锁后再确定本次检查时间，避免忽略等锁耗时
        proposal = proposal_from_record(record)
        checked_at = datetime.now(UTC) if now is None else now

        # 为确保用户确认的仍是当前申请，比较订单、类型和原因。任一项不同，都说明会话内容已不能直接使用这份旧方案
        context_matches = (
            conversation.selected_order_id == proposal.order_id
            and conversation.intent == proposal.business_type
            and conversation.reason == proposal.reason
        )

        # 先检查时间，再检查会话内容和当前依据。时间检查始终执行，缺少时区时会报错并由外层回滚
        if (
            proposal.is_active(now=checked_at)
            and context_matches
            and matches_current_basis(
                proposal,
                demo_data=demo_data,
                now=checked_at,
            )
        ):
            return proposal
        if read_only:
            return None

        # 处理入口核对发现过期或依据变化时，保存作废状态，保留原方案内容。
        record.status = "INVALIDATED"
        if conversation.status == "WAITING_FOR_CONFIRMATION":
            conversation.status = "IDLE"

    # 事务已提交作废结果，页面没有可用的待确认方案。
    return None


async def _clear_current_application(
    store: AfterSalesStore,
    conversation: ConversationRecord,
    *,
    keep_running: bool,
) -> None:
    """在会话锁内作废待确认方案并清空申请。

    Args:
        store: 已绑定当前账号和本次事务的存储对象。
        conversation: 已锁定的当前会话。
        keep_running: 已登记轮次负责收尾时保留 RUNNING 状态。
    """
    # 只作废待确认方案，已提交记录和会话历史继续用于查询。
    await store.invalidate_waiting_proposals(conversation.conversation_id)
    conversation.intent = None
    conversation.reason = None
    conversation.selected_order_id = None
    conversation.context = {}

    # 网页直接取消没有待收尾的轮次，立即把会话恢复为空闲。
    if not keep_running:
        conversation.current_turn_id = None
        conversation.status = "IDLE"


async def cancel_proposal(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    proposal_id: str,
) -> bool:
    """取消网页明确指向的当前待确认方案。

    Args:
        session_factory: 提供本次取消所需的独立数据库事务。
        current_user_id: 已核验的当前账号，用于过滤记录归属。
        proposal_id: 页面上被点击取消的方案编号。

    Returns:
        事务已提交取消时为 True。会话忙碌或方案已变化时为 False。

    Raises:
        LookupError: 方案或会话不存在，或当前账号无权访问。
    """
    async with session_factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=current_user_id)
        # 初次读取只负责定位会话，随后按会话、方案的顺序取得锁。
        located = await store.get_proposal(proposal_id)
        if located is None:
            raise LookupError("找不到可访问的方案。")
        conversation = await store.lock_conversation(located.conversation_id)
        if conversation is None:
            raise LookupError("找不到可访问的方案。")
        proposal = await store.lock_proposal(proposal_id, conversation_id=conversation.conversation_id)
        if proposal is None:
            raise LookupError("找不到可访问的方案。")

        # 旧页面可能还在展示被替换的方案。只接受当前待确认方案的取消请求。
        if (
            conversation.status != "WAITING_FOR_CONFIRMATION"
            or conversation.context.get("proposal_id") != proposal_id
            or proposal.status != "WAITING_FOR_CONFIRMATION"
        ):
            return False
        await _clear_current_application(store, conversation, keep_running=False)

    return True


async def cancel_application(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    conversation_id: str,
    expected_turn_id: str | None = None,
) -> bool:
    """作废待确认方案并清空当前申请上下文。

    Args:
        session_factory: 为本次取消提供独立数据库事务的工厂。
        current_user_id: 程序确认的业务用户编号，用于核对会话归属。
        conversation_id: 要取消申请的会话编号。
        expected_turn_id: 已登记的本轮编号，用于拒绝迟到的取消请求。
            None 表示使用原来的直接取消流程。

    Returns:
        True 表示取消已经提交。
        False 表示其他轮次正在处理，或指定轮次已经结束或被替换。
        指定轮次时保留 RUNNING，等待通用收尾保存本轮执行结果。

    Raises:
        LookupError: 会话不存在或不属于当前用户。
        ValueError: 当前用户编号为空，或传入的轮次编号为空白。
        SQLAlchemyError: 操作或提交失败，本次修改会一起回滚。
    """
    # 检查调用方提供的轮次编号；传了空白编号时拒绝取消，不把它当作直接取消
    if expected_turn_id is not None and not expected_turn_id.strip():
        raise ValueError("取消申请时的轮次编号不能为空。")

    # 方案作废和申请清空共用事务，任何一步失败都一起撤销
    async with session_factory.begin() as session:
        # 绑定可信用户，后续操作只访问当前用户的记录
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 锁住目标会话，保证检查轮次和执行取消之间不会被其他操作插入
        conversation = await store.lock_conversation(conversation_id)
        if conversation is None:
            raise LookupError("找不到可访问的会话。")

        # 检查直接取消是否遇到正在处理的会话；忙碌时保留原申请并返回 False
        if expected_turn_id is None:
            if conversation.status == "RUNNING":
                return False
        else:
            # 检查已登记请求是否仍属于本轮；状态或编号不符时拒绝取消
            if (
                conversation.status != "RUNNING"
                or conversation.current_turn_id != expected_turn_id
            ):
                return False

        await _clear_current_application(
            store, conversation, keep_running=expected_turn_id is not None,
        )

    # 事务已提交，调用方可以同步内存中的取消结果
    return True

async def begin_application_change(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    conversation_id: str,
    turn_id: str,
    turn_registered: bool = False,
) -> bool:
    """作废旧待确认方案，并为本轮申请修改保留处理资格。

    Args:
        session_factory: 为本次申请修改提供独立数据库事务的工厂。
        current_user_id: 程序确认的业务用户编号，用于核对会话归属。
        conversation_id: 要继续补充或修改申请的会话编号。
        turn_id: 本轮编号，后续保存方案和结束轮次时沿用。
        turn_registered: True 表示通用入口已经登记本轮，只核对轮次并作废旧方案。
            False 表示由本函数登记新轮次，供现有调用方式使用。

    Returns:
        True 表示旧方案作废已经提交，本轮可以继续修改申请。
        False 表示其他轮次正在处理，或已登记的本轮已经结束或被替换。

    Raises:
        LookupError: 会话不存在或不属于当前用户。
        ValueError: 当前用户或轮次编号为空，或直接登记时复用了当前轮次编号。
        SQLAlchemyError: 操作或提交失败，本次修改会一起回滚。
    """
    # 检查本轮编号是否有内容；空白编号无法核对处理归属，拒绝修改
    if not turn_id.strip():
        raise ValueError("开始修改申请时必须提供新轮次编号。")

    # 轮次核对和旧方案作废共用事务，失败时一起撤销
    async with session_factory.begin() as session:
        # 绑定可信用户，后续查询和更新只处理当前用户的申请
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 锁住当前用户的会话，保证轮次核对与方案作废按顺序完成
        conversation = await store.lock_conversation(conversation_id)
        if conversation is None:
            raise LookupError("找不到可访问的会话。")

        if turn_registered:
            # 检查已登记会话是否仍由本轮处理；状态或编号不符时拒绝修改
            if (
                conversation.status != "RUNNING"
                or conversation.current_turn_id != turn_id
            ):
                return False
        else:
            # 检查直接登记是否遇到正在处理的会话；忙碌时不启动新轮次
            if conversation.status == "RUNNING":
                return False

            # 检查新轮次是否复用当前编号；重复时要求调用方重新生成编号
            if conversation.current_turn_id == turn_id:
                raise ValueError("新一轮必须使用新的轮次编号。")

        # 用户已明确修改申请，先作废旧待确认方案，后续处理失败也不会恢复旧方案
        await store.invalidate_waiting_proposals(conversation_id)

        # 沿用或登记本轮占用，保留申请上下文供后续合并用户的新信息
        conversation.current_turn_id = turn_id
        conversation.status = "RUNNING"

    # 事务已提交，本轮可以继续处理申请修改
    return True

async def ensure_application_conversation(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    conversation_id: str,
    conversation_state: ConversationState | None = None,
) -> None:
    """创建必要的会话记录，并核对已有记录的归属。

    Args:
        session_factory: 为本次会话登记创建独立事务的工厂。
        current_user_id: 程序确认的当前用户编号，作为会话归属。
        conversation_id: 程序生成的会话编号，供后续方案服务定位和加锁。
        conversation_state: 首次登记时保存的上下文快照，None 表示创建空会话。

    Raises:
        PermissionError: 首次快照不属于当前用户。
        ValueError: 当前用户或会话编号为空，或首次快照的编号、状态不合法。
        LookupError: 已有会话不属于当前用户。
        SQLAlchemyError: 数据库登记或提交失败，本次写入会回滚。
    """
    # 为保证后续能够定位同一会话，检查会话编号是否为空白
    if not conversation_id.strip():
        raise ValueError("会话编号不能为空。")

    # 检查首次快照属于谁；必须与调用方指定的会话和可信用户完全一致
    initial_state = conversation_state or ConversationState(
        conversation_id=conversation_id, user_id=current_user_id,
    )
    if initial_state.user_id != current_user_id:
        raise PermissionError("只能登记当前用户的会话。")
    if initial_state.conversation_id != conversation_id or initial_state.status == "RUNNING":
        raise ValueError("首次登记需要同编号且尚未开始处理的会话快照。")
    initial_record = conversation_to_record(initial_state, current_turn_id=None)

    # 会话创建和归属核对共同成功后才提交，失败时撤销本次写入
    async with session_factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 为首次处理准备会话行，已经存在同编号时保留其原始状态和内容
        # 只跳过会话主键冲突，其他数据库错误继续交给外层事务处理
        statement = (
            pg_insert(ConversationRecord)
            .values(
                # 保存会话编号和可信用户，作为归属核对与加锁的依据
                conversation_id=conversation_id,
                user_id=current_user_id,
                # 保留首次快照的处理进度，本轮执行尚未接管会话
                status=initial_record.status,
                current_turn_id=None,
                # 沿用首次快照的申请信息，避免首次入库时丢失已有上下文
                intent=initial_record.intent,
                reason=initial_record.reason,
                selected_order_id=initial_record.selected_order_id,
                # 消息和选单来源使用同一快照，保证恢复后仍能核对用户选择
                messages=initial_record.messages,
                context=initial_record.context,
            )
            .on_conflict_do_nothing(index_elements=["conversation_id"])
        )
        await session.execute(statement)

        # 编号冲突也可能来自其他用户，因此仍须按当前用户重新查询
        # 无权访问时抛出统一错误，避免把他人的会话当成登记成功
        conversation = await store.get_conversation(conversation_id)
        if conversation is None:
            raise LookupError("找不到可访问的会话。")


async def finish_application_turn(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    conversation_id: str,
    expected_turn_id: str,
    status: str,
) -> bool:
    """结束当前处理轮次，并在失败时作废待确认方案。

    Args:
        session_factory: 为本次轮末收尾创建独立事务的工厂。
        current_user_id: 程序确认的当前用户编号，用于核对会话归属。
        conversation_id: 本轮处理所属的会话编号。
        expected_turn_id: 正在收尾的轮次编号，用于拒绝迟到的旧轮次结果。
        status: 本轮结束状态，只接受 IDLE、WAITING_FOR_INPUT、
            WAITING_FOR_CONFIRMATION 或 FAILED。

    Returns:
        True 表示本轮结束状态已经提交。
        False 表示会话已不再由本轮处理，本次收尾未修改数据。

    Raises:
        ValueError: 当前用户或轮次编号为空，或者结束状态不受支持。
        LookupError: 找不到当前用户有权访问的会话。
        SQLAlchemyError: 数据库操作失败，状态与方案修改会一起回滚。
    """
    # 为识别正在结束的是哪一轮，检查轮次编号是否为空白
    if not expected_turn_id.strip():
        raise ValueError("结束处理时必须提供本轮编号。")

    # 为确保一轮结束后退出处理中状态，只接受明确的结束状态
    # 不支持的状态直接报错，避免会话继续停留在 RUNNING
    if status not in {
        "IDLE",
        "WAITING_FOR_INPUT",
        "WAITING_FOR_CONFIRMATION",
        "FAILED",
    }:
        raise ValueError("轮末状态必须是空闲、等待补充、等待确认或失败。")

    # 方案失效与会话状态更新共用一个事务，任何一步失败都一起撤销
    async with session_factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=current_user_id)

        # 先锁住当前用户的会话，与前面的方案变更使用相同保护顺序
        # 会话不存在或归属不符时，拒绝本次收尾
        conversation = await store.lock_conversation(conversation_id)
        if conversation is None:
            raise LookupError("找不到可访问的会话。")

        # 检查会话是否仍由本轮处理，且尚未完成收尾
        # 旧轮次迟到或本轮已经结束时返回 False，保留数据库中的当前状态
        if (
            conversation.current_turn_id != expected_turn_id
            or conversation.status != "RUNNING"
        ):
            return False

        # 本轮失败时，作废本会话仍待确认的方案
        # 防止处理已经失败，却留下能够继续使用的方案；已提交记录保持原样
        if status == "FAILED":
            await store.invalidate_waiting_proposals(conversation_id)

        # 当前轮次核对通过后，写入调用方确定的结束状态
        # 保留轮次编号，供后续识别迟到结果和排查本轮处理
        conversation.status = status

    # 事务已提交，调用方可以确认本轮收尾完成
    return True
