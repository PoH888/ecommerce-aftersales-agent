import asyncio
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Literal
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import DatabaseSettings
from app.data.loader import (
    DemoData,
    DemoLogisticsEvent,
    DemoOrder,
    DemoUser,
    load_demo_data,
)
from app.db import create_db_engine, create_session_factory
from app.db_models import (
    ConversationRecord,
    ExecutionRecord,
    ProposalRecord,
    TicketRecord,
)
from app.services.eligibility import (
    evaluate_logistics_exception_eligibility,
    evaluate_return_eligibility,
)
from app.services.policy_search import build_policy_chunks
from app.services.proposal import Proposal, create_proposal
from app.services.proposal_storage import proposal_to_record
from app.services.submit_service import submit_proposal
from app.storage import AfterSalesStore, StorageRecord
from scripts.storage_test_support import cleanup_test_records


async def _prepare_case(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    current_user_id: str,
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"],
    source_data: DemoData,
) -> tuple[Proposal, DemoData, datetime]:
    """创建一份可提交的测试方案及其业务资料。

    Args:
        session_factory: 连接测试库的数据库会话工厂。
        current_user_id: 本次测试专用用户，供数据隔离和最终清理使用。
        business_type: 当前场景需要验证的申请类型。
        source_data: 项目已校验的资料，提供当前政策和资料版本。

    Returns:
        按方案、测试资料、检查时间的顺序返回三个对象。
        方案已经保存，资料用于替换测试期间的业务资料加载结果。
    """
    # 为避免不同场景共享订单和会话，为每个场景生成独立编号
    # checked_at 是创建方案和执行提交共同使用的固定时间
    checked_at = datetime.now(UTC)
    order_id = uuid4().hex
    conversation_id = uuid4().hex

    # 构造符合当前申请类型的订单，归属固定为本次测试用户
    # 退货订单设为一天前送达，物流订单设为已发货未送达
    order = DemoOrder(
        id=order_id,
        user_id=current_user_id,
        product_name="T20专项验收商品",
        status="DELIVERED" if business_type == "RETURN" else "SHIPPED",
        purchased_at=checked_at - timedelta(days=10),
        delivered_at=(
            checked_at - timedelta(days=1)
            if business_type == "RETURN"
            else None
        ),
        returnable=True,
        version=1,
    )

    # 物流申请需要最后一条事件；退货场景保留空物流列表
    events: list[DemoLogisticsEvent] = []
    if business_type == "RETURN":
        eligibility = evaluate_return_eligibility(order, now=checked_at)
    else:
        # 设置为73小时前更新，使物流申请满足超过72小时的规则
        events.append(
            DemoLogisticsEvent(
                order_id=order_id,
                sequence_no=1,
                occurred_at=checked_at - timedelta(hours=73),
                description="运输途中",
            )
        )
        eligibility = evaluate_logistics_exception_eligibility(
            order,
            events[0],
            now=checked_at,
        )

    # 检查测试前提，避免把无效测试资料误认为提交服务错误
    assert eligibility.status == "ELIGIBLE", "测试订单不符合申请资格。"

    # 组装本场景的资料快照，政策沿用项目当前已校验内容
    # 第二个用户用于越权场景，临时资料不会写回项目 fixtures
    current_data = DemoData(
        data_version=source_data.data_version,
        users=[
            DemoUser(id=current_user_id, display_name="本次测试用户"),
            DemoUser(
                id=f"{current_user_id}-other",
                display_name="其他测试用户",
            ),
        ],
        orders=[order],
        logistics_events=events,
        policies=source_data.policies.model_copy(deep=True),
    )

    # 选择与申请类型对应的政策，作为用户确认方案中的依据
    policy = next(
        chunk
        for chunk in build_policy_chunks(current_data.policies)
        if chunk.business_type == business_type
    )
    proposal = create_proposal(
        user_id=current_user_id,
        conversation_id=conversation_id,
        order_id=order_id,
        business_type=business_type,
        reason="T20专项验收申请",
        eligibility_reason=eligibility.reason,
        facts=eligibility.facts,
        data_version=current_data.data_version,
        rule_version=eligibility.rule_version,
        policy=policy,
        now=checked_at,
    )

    # 先保存所属会话，再保存待确认方案，满足数据库关联约束
    async with session_factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=current_user_id)
        await store.insert(
            ConversationRecord(
                conversation_id=conversation_id,
                user_id=current_user_id,
                status="WAITING_FOR_CONFIRMATION",
                current_turn_id=uuid4().hex,
                intent=business_type,
                reason=proposal.reason,
                selected_order_id=order_id,
                messages=[],
                context={},
            )
        )
        await store.insert(proposal_to_record(proposal))

    return proposal, current_data, checked_at


async def _check_saved_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    proposal: Proposal,
    proposal_status: str,
    conversation_status: str,
    ticket_id: str | None,
) -> None:
    """使用独立数据库事务核对提交后实际保存的结果。

    Args:
        session_factory: 连接测试库的数据库会话工厂。
        proposal: 提交前保存的方案，用于核对归属、内容和关联记录。
        proposal_status: 本场景预期保存的方案状态。
        conversation_status: 本场景预期保存的会话状态。
        ticket_id: 成功场景返回的工单编号，未提交场景为 None。

    Raises:
        AssertionError: 数据库实际结果与场景预期不一致。
    """
    # 重新查询数据库，避免只检查提交函数内存中的返回对象
    async with session_factory.begin() as session:
        record = await session.get(ProposalRecord, proposal.proposal_id)
        conversation = await session.get(
            ConversationRecord,
            proposal.conversation_id,
        )
        tickets = list(
            await session.scalars(
                select(TicketRecord).where(
                    TicketRecord.user_id == proposal.user_id,
                    TicketRecord.order_id == proposal.order_id,
                    TicketRecord.business_type == proposal.business_type,
                )
            )
        )
        executions = list(
            await session.scalars(
                select(ExecutionRecord).where(
                    ExecutionRecord.user_id == proposal.user_id,
                    ExecutionRecord.proposal_id == proposal.proposal_id,
                    ExecutionRecord.phase == "SUBMIT",
                )
            )
        )

        # 核对方案和会话的实际状态，先确认基础记录仍然存在
        assert record is not None, "方案记录丢失。"
        assert conversation is not None, "会话记录丢失。"
        assert record.status == proposal_status, "方案状态不符合预期。"
        assert conversation.status == conversation_status, "会话状态不符合预期。"

        # 未提交场景不能留下工单、工单关联或成功执行记录
        if ticket_id is None:
            assert record.ticket_id is None, "未提交方案留下了工单关联。"
            assert not tickets, "未提交场景留下了工单。"
            assert not executions, "未提交场景留下了执行记录。"
            return

        # 成功场景必须同时存在一张工单和一条提交执行记录
        assert len(tickets) == 1, "成功场景的工单数量不正确。"
        assert len(executions) == 1, "成功场景的执行记录数量不正确。"
        ticket = tickets[0]
        execution = executions[0]

        # 核对返回编号、方案关联和正式工单指向同一结果
        assert ticket.ticket_id == record.ticket_id == ticket_id
        assert ticket.reason == proposal.reason, "工单原因与确认内容不一致。"
        assert ticket.evidence["facts"] == dict(proposal.facts)

        # 核对成功记录关联正确，并已保存最终成功状态
        assert execution.status == "SUCCEEDED"
        assert execution.conversation_id == proposal.conversation_id
        assert execution.summary["ticket_id"] == ticket_id


async def run_checks() -> list[str]:
    """在测试库执行正式提交的六个关键验收场景。

    Returns:
        全部通过的场景名称，供命令行入口生成验收报告。

    Raises:
        PermissionError: 实际数据库或角色不是指定测试环境。
        AssertionError: 提交结果或保存状态不符合预期。
        SQLAlchemyError: 数据库连接、操作或测试清理失败。
    """
    # 沿用项目测试用户格式，使清理函数只删除本批数据
    run_id = uuid4()
    current_user_id = f"t18-test-{run_id.hex}"
    checks: list[str] = []

    # 固定连接测试库，随后还要检查数据库实际返回的身份
    engine = create_db_engine(DatabaseSettings(), target="test")
    session_factory = create_session_factory(engine)
    identity_verified = False

    try:
        async with session_factory.begin() as session:
            identity = await session.execute(
                text("SELECT current_database(), current_user")
            )
            if tuple(identity.one()) != (
                "aftersales_test",
                "aftersales_test",
            ):
                raise PermissionError("专项验收只允许连接测试库。")
            identity_verified = True

        # 读取当前政策，所有场景使用独立的订单和方案
        source_data = load_demo_data()
        original_insert = AfterSalesStore.insert

        async def insert_with_failure(
            store: AfterSalesStore,
            record: StorageRecord,
        ) -> None:
            """在成功记录写入前模拟故障。

            Args:
                store: 正式提交正在使用的事务存储对象。
                record: 本次准备插入的数据库记录。

            Raises:
                RuntimeError: 正式提交准备保存成功执行记录。
            """
            # 工单已经经过正常插入，轮到成功记录时再制造失败
            # 其他插入继续调用原方法，使前面的SQL确实发送给数据库
            if isinstance(record, ExecutionRecord) and record.phase == "SUBMIT":
                raise RuntimeError("模拟成功记录写入失败。")
            await original_insert(store, record)

        scenarios = (
            "RETURN",
            "LOGISTICS_EXCEPTION",
            "FORBIDDEN",
            "EXPIRED",
            "STALE",
            "WRITE_FAILURE",
        )
        for scenario in scenarios:
            # 物流场景使用物流申请，其余场景使用退货申请
            business_type = (
                "LOGISTICS_EXCEPTION"
                if scenario == "LOGISTICS_EXCEPTION"
                else "RETURN"
            )
            proposal, current_data, checked_at = await _prepare_case(
                session_factory,
                current_user_id=current_user_id,
                business_type=business_type,
                source_data=source_data,
            )

            # 默认预期为拒绝或回滚后保留原状态，成功和作废分支再调整
            proposal_status = "WAITING_FOR_CONFIRMATION"
            conversation_status = "WAITING_FOR_CONFIRMATION"
            ticket_id = None

            # 模拟方案保存之后，当前订单事实版本发生变化
            if scenario == "STALE":
                current_data.orders[0].version += 1

            # 仅在本场景运行期间替换资料加载结果，退出后自动恢复
            with patch(
                "app.services.submit_service.load_demo_data",
                return_value=current_data,
            ):
                if scenario == "FORBIDDEN":
                    try:
                        await submit_proposal(
                            session_factory,
                            current_user_id=f"{current_user_id}-other",
                            proposal_id=proposal.proposal_id,
                            now=checked_at,
                        )
                    except LookupError as error:
                        assert str(error) == "找不到可访问的方案。"
                    else:
                        raise AssertionError("越权提交未被拒绝。")

                elif scenario == "WRITE_FAILURE":
                    # 临时注入写入故障，退出此代码块后恢复原存储方法
                    with patch.object(
                        AfterSalesStore,
                        "insert",
                        insert_with_failure,
                    ):
                        try:
                            await submit_proposal(
                                session_factory,
                                current_user_id=current_user_id,
                                proposal_id=proposal.proposal_id,
                                now=checked_at,
                            )
                        except RuntimeError as error:
                            assert str(error) == "模拟成功记录写入失败。"
                        else:
                            raise AssertionError("写入失败后仍然返回了结果。")

                else:
                    # 到期场景恰好使用到期时刻，其他场景使用创建时刻
                    result = await submit_proposal(
                        session_factory,
                        current_user_id=current_user_id,
                        proposal_id=proposal.proposal_id,
                        now=(
                            proposal.expires_at
                            if scenario == "EXPIRED"
                            else checked_at
                        ),
                    )

                    if scenario in {"EXPIRED", "STALE"}:
                        # 拒绝结果必须没有工单编号，同时保存方案作废状态
                        assert result.status == "REJECTED"
                        assert result.ticket_id is None
                        proposal_status = "INVALIDATED"
                        conversation_status = "IDLE"
                    else:
                        # 正常申请必须返回真实工单编号，供独立查询核对
                        assert result.status == "SUBMITTED"
                        assert result.ticket_id is not None
                        ticket_id = result.ticket_id
                        proposal_status = "SUBMITTED"
                        conversation_status = "IDLE"

            await _check_saved_result(
                session_factory,
                proposal=proposal,
                proposal_status=proposal_status,
                conversation_status=conversation_status,
                ticket_id=ticket_id,
            )
            checks.append(scenario)

    finally:
        # 成功和失败都清理本批数据，清理失败也必须继续释放连接
        try:
            if identity_verified:
                async with session_factory.begin() as session:
                    await cleanup_test_records(session, run_id=run_id)
        finally:
            await engine.dispose()

    return checks


def main() -> int:
    """运行专项验收，并将结果保存为JSON报告。

    Returns:
        全部通过时返回0，检查失败时返回1，供终端判断执行结果。

    Raises:
        OSError: 验收报告目录创建或文件写入失败。
    """
    # 默认记录失败，只有全部检查和清理成功后才改为通过
    report: dict[str, object] = {
        "checked_at": datetime.now(UTC).isoformat(),
        "database": "aftersales_test",
        "status": "FAIL",
        "checks": [],
    }
    try:
        report["checks"] = asyncio.run(run_checks())
        report["status"] = "PASS"
    except Exception as error:
        # 保存错误类型用于排查，不把数据库连接信息写入报告
        report["error_type"] = type(error).__name__
        if isinstance(error, AssertionError):
            report["error"] = str(error)

    # 每次执行更新同一份报告，避免失败后仍展示上一次的通过结果
    report_path = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "m4_t20_checks.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())