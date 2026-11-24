from dataclasses import asdict
from types import MappingProxyType
from typing import Literal, cast

from app.db_models import ProposalRecord
from app.services.policy_search import PolicyChunk
from app.services.proposal import Proposal


def proposal_to_record(proposal: Proposal) -> ProposalRecord:
    """将业务方案转换为可交给数据库保存的记录对象。

    Args:
        proposal: 已生成的方案，包含申请内容、核查依据和有效期。

    Returns:
        尚未加入数据库会话的方案记录。调用方负责插入记录，
        并由外层事务统一提交。
    """
    # 为保存当时的核查事实，按值复制一层，转换为普通字典后可交给 JSONB 保存，原方案中的只读事实不受影响
    facts_snapshot = dict(proposal.facts)

    # 为保存当时引用的政策，将 PolicyChunk 转换为普通字典。保留条款编号、版本、原文和出处，后续读取时可以还原原依据
    policy_snapshot = asdict(proposal.policy)

    # 将业务字段逐项映射到数据库字段，供存储层执行插入
    return ProposalRecord(
        proposal_id=proposal.proposal_id,
        conversation_id=proposal.conversation_id,
        user_id=proposal.user_id,
        order_id=proposal.order_id,
        business_type=proposal.business_type,
        reason=proposal.reason,
        eligibility_reason=proposal.eligibility_reason,
        facts=facts_snapshot,
        data_version=proposal.data_version,
        rule_version=proposal.rule_version,
        policy=policy_snapshot,
        created_at=proposal.created_at,
        expires_at=proposal.expires_at,
        status=proposal.status,
        # 当前方案尚未形成正式工单，因此没有成功工单编号。
        ticket_id=None,
    )

def proposal_from_record(record: ProposalRecord) -> Proposal:
    """将数据库记录还原为原内容的业务方案。

    Args:
        record: 从数据库读取的待确认或已作废方案记录。

    Returns:
        保留原编号、申请内容、依据、时间和状态的方案快照。
        核查事实恢复为只读映射，供业务代码展示或检查。

    Raises:
        ValueError: 记录状态不属于待确认或已作废。
        TypeError: 政策快照缺少 PolicyChunk 必填字段或包含多余字段。
    """
    # 为避免把正式提交结果当成待确认方案，只接受待确认和已作废状态。遇到已提交或其他状态时直接报错，交给对应的业务入口处理
    if record.status not in {"WAITING_FOR_CONFIRMATION", "INVALIDATED"}:
        raise ValueError("只能还原待确认或已作废的方案记录。")

    # 为还原用户当时看到的依据，使用记录中保存的政策字段构造对象。缺少字段时让异常传给调用方，避免用当前政策替代缺失的历史依据
    policy_snapshot = PolicyChunk(**record.policy)

    # 为保护已保存的核查事实，先复制数据库字典，再包装为只读映射。后续修改记录中的字典时，已经还原的方案仍保留自己的事实快照
    facts_snapshot = MappingProxyType(dict(record.facts))

    # 数据库约束已限定申请类型，前面的判断已限定可还原的状态。cast 只向类型检查器说明允许的取值，不修改数据，也不执行业务校验
    business_type = cast(
        Literal["RETURN", "LOGISTICS_EXCEPTION"],
        record.business_type,
    )
    proposal_status = cast(
        Literal["WAITING_FOR_CONFIRMATION", "INVALIDATED"],
        record.status,
    )

    # 将已保存字段逐项还原为业务方案，供上层继续使用
    return Proposal(
        # 沿用原方案编号和归属，确保读回的是同一份申请
        proposal_id=record.proposal_id,
        user_id=record.user_id,
        conversation_id=record.conversation_id,
        # 还原用户确认前看到的订单、申请类型和原因
        order_id=record.order_id,
        business_type=business_type,
        reason=record.reason,
        # 还原资格解释、事实和版本，供后续有效性检查使用
        eligibility_reason=record.eligibility_reason,
        facts=facts_snapshot,
        data_version=record.data_version,
        rule_version=record.rule_version,
        # 使用已还原的政策对象，保留生成方案时的原文和来源
        policy=policy_snapshot,
        # 沿用原时间，重新读取不会重新计算十五分钟有效期
        created_at=record.created_at,
        expires_at=record.expires_at,
        # 沿用保存时的状态，已作废方案读取后仍然作废
        status=proposal_status,
    )