"""在真实 PostgreSQL 中验收 T23，会话处理使用模拟模型响应。"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from argparse import SUPPRESS, ArgumentParser
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import func, select, text

from app.agent import persistent_turn
from app.agent.conversation import ConversationState
from app.agent.conversation_storage import conversation_to_record
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.order_selection import OrderSelection
from app.agent.persistent_turn import run_persistent_conversation_turn
from app.agent.trace_store import save_turn_trace
from app.agent.tracing import TurnTrace
from app.config import DatabaseSettings, Settings
from app.data.loader import DemoUser, load_demo_data
from app.db import create_db_engine, create_session_factory
from app.db_models import ConversationRecord, ExecutionRecord, ProposalRecord, TicketRecord
from app.services.conversation_recovery import (
    ConversationRuntimeBusyError,
    exclusive_conversation_runtime,
    recover_interrupted_conversations,
)
from app.services.conversation_service import create_conversation, load_conversation
from app.services.conversation_turn_service import begin_conversation_turn, finish_conversation_turn
from app.services.eligibility import evaluate_return_eligibility
from app.services.proposal import create_proposal
from app.services.proposal_service import begin_application_change, save_proposal
from app.storage import AfterSalesStore
from scripts import run_agent
from scripts.check_submit_service import _prepare_case
from scripts.storage_test_support import cleanup_test_records


async def _verify_test_database(factory) -> None:
    """检查实际数据库和登录角色，避免测试写入演示库。

    Args:
        factory: 本次测试使用的数据库会话工厂。

    Raises:
        PermissionError: 数据库或角色不是 aftersales_test。
    """
    async with factory() as session:
        identity = tuple((await session.execute(
            text("SELECT current_database(), current_user")
        )).one())
        if identity != ("aftersales_test", "aftersales_test"):
            raise PermissionError("只允许在 aftersales_test 验收。")


def _settings() -> Settings:
    """生成只供模拟响应使用的配置，不读取真实模型凭据。

    Returns:
        指向不可访问示例域名的模型配置。
    """
    return Settings(
        _env_file=None, model_name="t23-offline-check",
        model_base_url="https://example.invalid/v1", model_api_key="placeholder",
    )


def _reply(name: str, arguments: dict) -> httpx.Response:
    """生成现有模型客户端可以解析的函数调用响应。

    Args:
        name: 本次模拟返回的工具函数名。
        arguments: 本次模拟提取出的业务字段。

    Returns:
        不经过网络的 HTTP 成功响应。
    """
    return httpx.Response(200, json={
        "model": "t23-offline-check",
        "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": name + "_1", "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments, ensure_ascii=False),
            }}],
        }}],
    })


async def _prepare_context(factory, user_id: str, source_data):
    """创建带完整恢复上下文的待确认方案夹具。

    Args:
        factory: 已核对身份的测试库工厂。
        user_id: 本批测试专属用户。
        source_data: 当前项目的有效政策资料。

    Returns:
        待确认方案、业务资料及固定检查时间。
    """
    proposal, data, checked_at = await _prepare_case(
        factory, current_user_id=user_id, business_type="RETURN", source_data=source_data,
    )
    state = ConversationState(
        conversation_id=proposal.conversation_id, user_id=user_id,
        status="WAITING_FOR_CONFIRMATION", intent="RETURN", reason=proposal.reason,
        order_selection=OrderSelection(proposal.order_id, None, 0),
        messages=[
            {"role": "user", "content": proposal.reason},
            {"role": "assistant", "content": "原方案等待确认。"},
        ],
        proposal=proposal,
    )
    snapshot = conversation_to_record(state, current_turn_id=None)
    async with factory.begin() as session:
        row = await session.get(ConversationRecord, proposal.conversation_id)
        row.messages = snapshot.messages
        row.context = snapshot.context
    return proposal, data, checked_at


async def _check_continuation(factory, user_id: str, source_data) -> dict:
    """验证清空本地缓存后仍能继续追问和保存执行摘要。

    Args:
        factory: 测试库工厂。
        user_id: 本批测试用户。
        source_data: 当前演示资料。

    Returns:
        本场景通过结果。
    """
    conversation = await create_conversation(factory, current_user_id=user_id)
    cache = InMemoryConversationStore()
    cache.remember(conversation, current_user_id=user_id)
    current_message = "我要退货"

    async def model(request):
        """模拟两轮申请信息提取。

        Args:
            request: HTTP 客户端发出的分类或业务请求。

        Returns:
            与当前用户原文对应的模拟响应。
        """
        payload = json.loads(request.content)
        names = [tool["function"]["name"] for tool in payload["tools"]]
        if names == ["route_question"]:
            return _reply("route_question", {
                "route": "BUSINESS_ACTION", "action": "UPDATE_APPLICATION",
                "business_type": "RETURN", "action_text": current_message, "reply": None,
            })
        assert names == ["collect_aftersales_input"]
        content = payload["messages"][-1]["content"]
        return _reply("collect_aftersales_input", {
            "intent": "RETURN", "reason": "尺码不合适" if "尺码不合适" in content else None,
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
        await run_persistent_conversation_turn(
            client, _settings(), "我要退货", session_factory=factory, store=cache,
            conversation_id=conversation.conversation_id, current_user_id=user_id,
            demo_data=source_data,
        )
        # 尚未选定订单时先追问订单，沿用现有业务的补充顺序
        assert conversation.status == "WAITING_FOR_INPUT" and conversation.missing_fields
        restored = await load_conversation(
            factory, conversation_id=conversation.conversation_id, current_user_id=user_id,
        )
        assert restored.messages == conversation.messages and len(restored.messages) == 2

        # 换一份空缓存，第二轮只能依赖数据库恢复的历史
        cache = InMemoryConversationStore()
        cache.remember(restored, current_user_id=user_id)
        current_message = "原因是尺码不合适"
        await run_persistent_conversation_turn(
            client, _settings(), "原因是尺码不合适", session_factory=factory, store=cache,
            conversation_id=restored.conversation_id, current_user_id=user_id,
            demo_data=source_data,
        )
    assert restored.reason == "尺码不合适" and "reason" not in restored.missing_fields
    assert len(restored.messages) == 4
    async with factory() as session:
        executions = list(await session.scalars(select(ExecutionRecord).where(
            ExecutionRecord.conversation_id == restored.conversation_id,
        )))
        assert len(executions) == 2
        assert all(row.status == "SUCCEEDED" and row.finished_at is not None for row in executions)
        assert all(len(row.summary["model_calls"]) == 2 for row in executions)
    return {"case": "continue_after_cache_loss", "passed": True}


async def _check_proposal_checkpoint(engine, factory, user_id: str, source_data) -> dict:
    """验证方案保存后中断仍有一致的选单来源，恢复时重新核查资格。

    Args:
        engine: 可主动断开连接池的测试库引擎。
        factory: 测试库工厂。
        user_id: 本批测试用户。
        source_data: 当前政策资料。

    Returns:
        本场景通过结果。
    """
    old, data, checked_at = await _prepare_context(factory, user_id, source_data)
    trace = TurnTrace.start("t23-offline-check", "checkpoint")
    state = await begin_conversation_turn(
        factory, conversation_id=old.conversation_id, current_user_id=user_id, trace=trace,
    )
    assert await begin_application_change(
        factory, current_user_id=user_id, conversation_id=old.conversation_id,
        turn_id=trace.turn_id, turn_registered=True,
    )

    # 改为另一笔合格订单，专门检查订单号与恢复的选择来源是否一起变化
    order = data.orders[0].model_copy(update={"id": uuid4().hex})
    data.orders.append(order)
    eligibility = evaluate_return_eligibility(order, now=checked_at)
    proposal = create_proposal(
        user_id=user_id, conversation_id=old.conversation_id, order_id=order.id,
        business_type="RETURN", reason="尺码不合适", eligibility_reason=eligibility.reason,
        facts=eligibility.facts, data_version=data.data_version,
        rule_version=eligibility.rule_version, policy=old.policy, now=checked_at,
    )
    state.intent = "RETURN"
    state.reason = proposal.reason
    state.order_selection = OrderSelection(order.id, None, 2)
    state.proposal = proposal
    state.messages.extend([
        {"role": "user", "content": "改选另一笔，原因是尺码不合适"},
        {"role": "assistant", "content": "新方案已生成，等待确认。"},
    ])
    await save_proposal(
        factory, current_user_id=user_id, expected_turn_id=trace.turn_id,
        proposal=proposal, conversation_state=state, now=checked_at,
    )
    await engine.dispose()
    recovered = await recover_interrupted_conversations(factory, current_user_id=user_id)
    assert recovered == {"conversations": 1, "executions": 1}
    restored = await load_conversation(
        factory, conversation_id=old.conversation_id, current_user_id=user_id,
        demo_data=data, now=checked_at,
    )
    assert restored.status == "INTERRUPTED"
    assert restored.selected_order_id == order.id
    assert restored.order_selection.user_message_index == 2 and len(restored.messages) == 4
    assert restored.proposal.proposal_id == proposal.proposal_id

    # 新轮次开始后，恢复前的旧结果仍不能写回，也不能把中断执行改成成功
    next_trace = TurnTrace.start("t23-offline-check", "new round")
    next_state = await begin_conversation_turn(
        factory, conversation_id=old.conversation_id, current_user_id=user_id, trace=next_trace,
    )
    state.status = "WAITING_FOR_CONFIRMATION"
    trace.finish()
    assert not await finish_conversation_turn(
        factory, conversation=state, current_user_id=user_id, trace=trace,
    )
    next_state.proposal = restored.proposal
    next_state.status = "WAITING_FOR_CONFIRMATION"
    next_trace.finish()
    assert await finish_conversation_turn(
        factory, conversation=next_state, current_user_id=user_id, trace=next_trace,
    )
    async with factory() as session:
        assert (await session.get(ExecutionRecord, trace.turn_id)).status == "INTERRUPTED"
        assert await session.scalar(select(func.count()).select_from(TicketRecord).where(
            TicketRecord.user_id == user_id,
        )) == 0

    # 当前事实变化后必须作废旧资格，不能因为上一次保存成功而直接恢复资格
    data.orders[-1] = order.model_copy(update={"version": order.version + 1})
    changed = await load_conversation(
        factory, conversation_id=old.conversation_id, current_user_id=user_id,
        demo_data=data, now=checked_at,
    )
    assert changed.proposal is None
    async with factory() as session:
        assert (await session.get(ProposalRecord, proposal.proposal_id)).status == "INVALIDATED"

    # 同属一个用户的其他会话也不能被错误方案线索串用
    foreign, foreign_data, foreign_time = await _prepare_context(factory, user_id, source_data)
    async with factory.begin() as session:
        row = await session.get(ConversationRecord, old.conversation_id)
        row.context = {**row.context, "proposal_id": foreign.proposal_id}
    result = await load_conversation(
        factory, conversation_id=old.conversation_id, current_user_id=user_id,
        demo_data=foreign_data, now=foreign_time,
    )
    assert result.proposal is None
    async with factory() as session:
        assert (await session.get(ProposalRecord, foreign.proposal_id)).status == "WAITING_FOR_CONFIRMATION"

    expired = await load_conversation(
        factory, conversation_id=foreign.conversation_id, current_user_id=user_id,
        demo_data=foreign_data, now=foreign_time + timedelta(minutes=16),
    )
    assert expired.proposal is None
    return {"case": "proposal_checkpoint_recheck_and_stale_result", "passed": True}


async def _check_success_preserved(factory, user_id: str, other_user_id: str, source_data) -> dict:
    """验证恢复保留成功工单和提交审计，并限制用户范围。

    Args:
        factory: 测试库工厂。
        user_id: 本批恢复目标用户。
        other_user_id: 本批另一个隔离用户。
        source_data: 当前政策资料。

    Returns:
        本场景通过结果。
    """
    proposal, _, checked_at = await _prepare_context(factory, user_id, source_data)
    ticket_id, submit_id, orphan_id = uuid4().hex, uuid4().hex, uuid4().hex
    # 构造已提交的历史夹具，只检查恢复不会改变这些记录，不重做 T22 查询验收
    async with factory.begin() as session:
        store = AfterSalesStore(session, current_user_id=user_id)
        await store.insert(TicketRecord(
            ticket_id=ticket_id, user_id=user_id, order_id=proposal.order_id,
            business_type="RETURN", reason=proposal.reason, created_at=checked_at,
            evidence={"facts": dict(proposal.facts), "policy": asdict(proposal.policy)},
        ))
        row = await session.get(ProposalRecord, proposal.proposal_id)
        row.status, row.ticket_id = "SUBMITTED", ticket_id
        conversation = await session.get(ConversationRecord, proposal.conversation_id)
        conversation.status = "IDLE"
        await session.flush()
        await store.insert(ExecutionRecord(
            execution_id=submit_id, conversation_id=proposal.conversation_id,
            user_id=user_id, phase="SUBMIT", status="SUCCEEDED",
            proposal_id=proposal.proposal_id, started_at=checked_at,
            finished_at=checked_at, summary={"ticket_id": ticket_id},
        ))
        await store.insert(ExecutionRecord(
            execution_id=orphan_id, conversation_id=proposal.conversation_id,
            user_id=user_id, phase="AGENT_TURN", status="RUNNING",
            proposal_id=None, started_at=checked_at, finished_at=None,
            summary={"status": "RUNNING", "requested_model": "original"},
        ))
    other = await create_conversation(factory, current_user_id=other_user_id)
    other_trace = TurnTrace.start("t23-offline-check", "other user")
    await begin_conversation_turn(
        factory, conversation_id=other.conversation_id,
        current_user_id=other_user_id, trace=other_trace,
    )
    async with factory() as session:
        before = {}
        for model, key in (
            (TicketRecord, ticket_id), (ProposalRecord, proposal.proposal_id),
            (ExecutionRecord, submit_id), (ConversationRecord, proposal.conversation_id),
        ):
            row = await session.get(model, key)
            before[model] = {column.name: getattr(row, column.name) for column in model.__table__.columns}
    result = await recover_interrupted_conversations(factory, current_user_id=user_id)
    assert result == {"conversations": 0, "executions": 1}
    async with factory() as session:
        for model, key in (
            (TicketRecord, ticket_id), (ProposalRecord, proposal.proposal_id),
            (ExecutionRecord, submit_id), (ConversationRecord, proposal.conversation_id),
        ):
            row = await session.get(model, key)
            assert before[model] == {
                column.name: getattr(row, column.name) for column in model.__table__.columns
            }
        assert (await session.get(ExecutionRecord, orphan_id)).status == "INTERRUPTED"
        assert (await session.get(ConversationRecord, other.conversation_id)).status == "RUNNING"
        assert (await session.get(ExecutionRecord, other_trace.turn_id)).status == "RUNNING"
    await recover_interrupted_conversations(factory, current_user_id=other_user_id)
    return {"case": "successful_records_preserved_and_user_isolation", "passed": True}


async def _spawn_probe(*args):
    """启动本测试专属的隐藏子进程。

    Args:
        args: 子进程的测试模式及本批记录编号。

    Returns:
        仅由当前测试管理的子进程。
    """
    # 使用标准匿名管道，避免受限 Windows 环境拒绝 Proactor 的命名管道
    return subprocess.Popen(
        [sys.executable, "-X", "utf8", "-B", "-m",
         "scripts.check_conversation_persistence", *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


async def _finish_probe(process) -> tuple[bytes, bytes]:
    """等待本测试的探针结束，超时则清理该探针。

    Args:
        process: 当前测试创建的子进程。

    Returns:
        探针的标准输出和标准错误。

    Raises:
        TimeoutError: 探针未在限定时间内结束。
    """
    try:
        return await asyncio.wait_for(asyncio.to_thread(process.communicate), timeout=15)
    except TimeoutError:
        process.kill()
        await asyncio.to_thread(process.wait)
        raise


async def _check_process_restart(factory, user_id: str) -> dict:
    """验证真实进程被终止后，CLI 启动能恢复历史并标记中断。

    Args:
        factory: 测试库工厂。
        user_id: 本批测试用户。

    Returns:
        本场景通过结果。
    """
    worker = await _spawn_probe("--worker", user_id)
    try:
        line = await asyncio.wait_for(asyncio.to_thread(worker.stdout.readline), timeout=15)
        assert line, "工作进程没有登记轮次。"
        identity = json.loads(line)
        conversation_id, turn_id = identity["conversation_id"], identity["turn_id"]

        # 活跃终端持有运行资格时，另一个启动不能把它误标为中断
        blocked = await _spawn_probe("--history-probe", user_id, conversation_id)
        stdout, stderr = await _finish_probe(blocked)
        assert blocked.returncode == 2 and b"BUSY" in stderr
        async with factory() as session:
            assert (await session.get(ConversationRecord, conversation_id)).status == "RUNNING"

        # 只终止本测试创建的工作进程，模拟来不及执行 finally 的程序退出
        worker.kill()
        await asyncio.wait_for(asyncio.to_thread(worker.wait), timeout=10)
        restarted = await _spawn_probe("--history-probe", user_id, conversation_id)
        stdout, stderr = await _finish_probe(restarted)
        assert restarted.returncode == 0, stderr.decode("utf-8", errors="replace")
        assert "上一轮中断" in stdout.decode("utf-8")
        async with factory() as session:
            row = await session.get(ConversationRecord, conversation_id)
            execution = await session.get(ExecutionRecord, turn_id)
            assert row.status == "INTERRUPTED" and row.current_turn_id == turn_id
            assert row.messages == [{"role": "user", "content": "进程退出前已保存的历史"}]
            assert execution.status == "INTERRUPTED" and execution.finished_at is not None
            assert execution.summary["status"] == "INTERRUPTED"
            assert await session.scalar(select(func.count()).select_from(ExecutionRecord).where(
                ExecutionRecord.conversation_id == conversation_id,
            )) == 1
    finally:
        if worker.poll() is None:
            worker.kill()
        await asyncio.to_thread(worker.communicate)
    return {"case": "killed_process_restart_cli_history_and_runtime_lock", "passed": True}


async def _check_cli(engine, factory, user_id: str, other_user_id: str, source_data) -> dict:
    """验证 CLI 的对话、新建、恢复、历史及用户切换均使用持久化会话。

    Args:
        engine: 已核对身份的测试库引擎，替代 CLI 的演示库引擎。
        factory: 测试库工厂。
        user_id: 本批主用户。
        other_user_id: 本批第二用户。
        source_data: 当前项目资料。

    Returns:
        本场景通过结果。
    """
    existing = await create_conversation(factory, current_user_id=user_id)
    async with factory() as session:
        other_before = await session.scalar(select(func.count()).select_from(ConversationRecord).where(
            ConversationRecord.user_id == other_user_id,
        ))
    data = source_data.model_copy(update={"users": [
        DemoUser(id=user_id, display_name="测试用户"),
        DemoUser(id=other_user_id, display_name="隔离用户"),
    ]})
    calls = []

    async def model(request):
        """模拟命令行中的无关问题答复。

        Args:
            request: 本轮分类请求。

        Returns:
            不触发业务写入的无关问题路线。
        """
        calls.append(json.loads(request.content))
        return _reply("route_question", {
            "route": "OUT_OF_SCOPE", "action": "NONE",
            "business_type": None, "action_text": None, "reply": "仅提供售后服务。",
        })

    async def offline_run(settings, message, demo_data, **kwargs):
        """使用模拟客户端运行真实持久化入口。

        Args:
            settings: 测试模型配置。
            message: 本轮用户原文。
            demo_data: 测试业务资料。
            **kwargs: 命令行传入的会话、用户、工厂和执行记录。

        Returns:
            已完成数据库保存的答复。
        """
        async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
            return await run_persistent_conversation_turn(
                client, settings, message, demo_data=demo_data, **kwargs,
            )

    output, errors = StringIO(), StringIO()
    commands = [
        "你好", "/history", "/new", f"/resume {existing.conversation_id}",
        f"/user {other_user_id}", "/exit",
    ]
    # 临时日志放在明确可写的项目缓存中，避免 Windows 临时目录的额外权限限制
    cache_root = Path(__file__).resolve().parents[1] / ".cache" / "t23-checks"
    cache_root.mkdir(parents=True, exist_ok=True)
    with _trace_directory(cache_root) as directory:
        # 自动递归清理前确认目录仍在本项目缓存中
        assert Path(directory).resolve().is_relative_to(cache_root.resolve())
        def save_trace(trace):
            """把本轮日志保存到本次专属缓存目录。

            Args:
                trace: 已结束的执行记录。

            Returns:
                实际保存的日志文件路径。
            """
            return save_turn_trace(trace, directory=Path(directory))

        with (
            patch.object(run_agent, "create_db_engine", return_value=engine),
            patch.object(run_agent, "_run_once", side_effect=offline_run),
            patch.object(run_agent, "save_turn_trace", side_effect=save_trace),
            patch("builtins.input", side_effect=commands),
            redirect_stdout(output), redirect_stderr(errors),
        ):
            async with asyncio.timeout(20):
                code = await run_agent._run_cli(
                    _settings(), data, current_user_id=user_id, conversation_id=None,
                    multi_turn=True, history=False, user_message=None,
                )
        assert code == 0 and len(calls) == 1, errors.getvalue()
        traces = list(Path(directory).glob("*.json"))
        assert len(traces) == 1
        saved_trace = json.loads(traces[0].read_text(encoding="utf-8"))
        assert saved_trace["status"] == "SUCCEEDED"
        async with factory() as session:
            execution = await session.get(ExecutionRecord, saved_trace["turn_id"])
            assert execution.summary == saved_trace
            other_count = await session.scalar(select(func.count()).select_from(ConversationRecord).where(
                ConversationRecord.user_id == other_user_id,
            ))
            assert other_count == other_before + 1
    assert "用户：你好" in output.getvalue()
    assert existing.conversation_id in output.getvalue()
    return {"case": "cli_persistent_chat_new_resume_history_and_user_switch", "passed": True}


@contextmanager
def _trace_directory(cache_root: Path) -> Iterator[Path]:
    """在项目缓存中创建并清理本次专属日志目录。

    Args:
        cache_root: 当前项目明确可写的测试缓存目录。

    Yields:
        使用继承权限创建的本次唯一目录。
    """
    # 普通 mkdir 继承项目权限，避免 Python 3.13 的临时目录 ACL 拒绝受限令牌写入
    directory = cache_root / ("t23-trace-" + uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        # 递归删除前校验绝对路径边界，只清理本次创建的缓存目录
        if not directory.resolve().is_relative_to(cache_root.resolve()):
            raise PermissionError("测试日志目录超出了缓存范围。")
        shutil.rmtree(directory)


async def _check_cancellation_boundaries(factory, user_id: str, source_data) -> dict:
    """验证写事务提交与返回之间取消请求时的状态一致性。

    Args:
        factory: 已核对身份的测试库工厂。
        user_id: 本批测试用户。
        source_data: 当前政策资料。

    Returns:
        登记、取消申请和成功收尾三个边界的通过结果。
    """
    for boundary in ("begin", "cancel", "finish"):
        if boundary == "cancel":
            proposal, data, checked_at = await _prepare_context(factory, user_id, source_data)
            state = await load_conversation(
                factory, conversation_id=proposal.conversation_id, current_user_id=user_id,
            )
            message = "取消申请"
        else:
            state = await create_conversation(factory, current_user_id=user_id)
            data, checked_at, message = source_data, None, "你好"
        cache = InMemoryConversationStore()
        cache.remember(state, current_user_id=user_id)
        trace = TurnTrace.start("t23-offline-check", "cancellation boundary")
        committed, release = asyncio.Event(), asyncio.Event()
        name = {
            "begin": "begin_conversation_turn", "cancel": "cancel_application",
            "finish": "finish_conversation_turn",
        }[boundary]
        original = getattr(persistent_turn, name)

        async def delayed(*args, **kwargs):
            """在真实事务提交后暂停，构造取消与返回竞争。

            Args:
                *args: 原业务函数的位置参数。
                **kwargs: 原业务函数的用户、会话和轮次参数。

            Returns:
                释放暂停后返回的原操作结果。
            """
            result = await original(*args, **kwargs)
            committed.set()
            await release.wait()
            return result

        async def model(request):
            """为当前取消边界返回固定业务路线。

            Args:
                request: 当前场景的分类请求。

            Returns:
                取消申请或无关问题的模拟响应。
            """
            return _reply("route_question", {
                "route": "BUSINESS_ACTION" if boundary == "cancel" else "OUT_OF_SCOPE",
                "action": "CANCEL_APPLICATION" if boundary == "cancel" else "NONE",
                "business_type": None,
                "action_text": message if boundary == "cancel" else None,
                "reply": None if boundary == "cancel" else "仅提供售后服务。",
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
            with patch.object(persistent_turn, name, new=delayed):
                task = asyncio.create_task(run_persistent_conversation_turn(
                    client, _settings(), message, session_factory=factory, store=cache,
                    conversation_id=state.conversation_id, current_user_id=user_id,
                    demo_data=data, trace=trace, now=checked_at,
                ))
                try:
                    await asyncio.wait_for(committed.wait(), timeout=5)
                    task.cancel()
                    release.set()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    else:
                        raise AssertionError("取消请求没有传回调用方。")
                finally:
                    release.set()
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

        async with factory() as session:
            row = await session.get(ConversationRecord, state.conversation_id)
            execution = await session.get(ExecutionRecord, trace.turn_id)
            if boundary == "finish":
                assert row.status == state.status == "IDLE"
                assert execution.status == trace.status == "SUCCEEDED"
                assert len(row.messages) == 2
            else:
                assert row.status == state.status == "FAILED"
                assert execution.status == trace.status == "FAILED"
                assert execution.summary["error_type"] == "CancelledError"
                if boundary == "cancel":
                    assert row.intent is None and row.reason is None and row.selected_order_id is None
                    assert (await session.get(ProposalRecord, proposal.proposal_id)).status == "INVALIDATED"
            assert execution.summary == trace.model_dump(mode="json")
    return {"case": "cancellation_at_three_commit_boundaries", "passed": True}


async def _worker(user_id: str) -> int:
    """在测试库登记处理中轮次，等待父进程终止自身。

    Args:
        user_id: 父进程提供的本批专属测试用户。

    Returns:
        正常结束时返回 0，实际由父进程模拟异常终止。
    """
    engine = create_db_engine(DatabaseSettings(), target="test")
    try:
        factory = create_session_factory(engine)
        await _verify_test_database(factory)
        async with exclusive_conversation_runtime(engine):
            state = await create_conversation(factory, current_user_id=user_id)
            async with factory.begin() as session:
                row = await session.get(ConversationRecord, state.conversation_id)
                row.messages = [{"role": "user", "content": "进程退出前已保存的历史"}]
            trace = TurnTrace.start("t23-offline-check", "worker")
            await begin_conversation_turn(
                factory, conversation_id=state.conversation_id,
                current_user_id=user_id, trace=trace,
            )
            print(json.dumps({
                "conversation_id": state.conversation_id, "turn_id": trace.turn_id,
            }), flush=True)
            await asyncio.Event().wait()
    finally:
        await engine.dispose()
    return 0


async def _history_probe(user_id: str, conversation_id: str) -> int:
    """让新进程调用真实 CLI 启动与历史入口，固定使用测试库。

    Args:
        user_id: 本批测试用户。
        conversation_id: 工作进程创建的会话编号。

    Returns:
        成功返回 0，已有活跃终端时返回 2。
    """
    engine = create_db_engine(DatabaseSettings(), target="test")
    try:
        await _verify_test_database(create_session_factory(engine))
        # 引擎已核对测试库身份后才注入 CLI，整个探针不会连接演示库
        with patch.object(run_agent, "create_db_engine", return_value=engine):
            return await run_agent._run_cli(
                None, load_demo_data(), current_user_id=user_id,
                conversation_id=conversation_id, multi_turn=False,
                history=True, user_message=None,
            )
    except ConversationRuntimeBusyError:
        print("BUSY", file=sys.stderr)
        return 2
    finally:
        await engine.dispose()


async def run_checks() -> dict:
    """执行 T23 新增行为验收，并清理本批专属记录。

    Returns:
        验收时间、通过场景、实际验证范围和清理结果。

    Raises:
        AssertionError: 任一业务结果不符合预期。
        PermissionError: 实际连接的数据库不是测试库。
    """
    run_ids = [uuid4(), uuid4()]
    user_id, other_user_id = [f"t18-test-{run_id.hex}" for run_id in run_ids]
    engine = create_db_engine(DatabaseSettings(), target="test")
    factory = create_session_factory(engine)
    verified = False
    results = []
    try:
        await _verify_test_database(factory)
        verified = True
        data = load_demo_data()
        checks = [
            lambda: _check_continuation(factory, user_id, data),
            lambda: _check_proposal_checkpoint(engine, factory, user_id, data),
            lambda: _check_success_preserved(factory, user_id, other_user_id, data),
            lambda: _check_cancellation_boundaries(factory, user_id, data),
            lambda: _check_process_restart(factory, user_id),
            lambda: _check_cli(engine, factory, user_id, other_user_id, data),
        ]
        # 顺序执行场景，避免共享的 CLI 运行锁与测试注入互相影响
        for check in checks:
            result = await check()
            results.append(result)
            print("PASS:", result["case"], flush=True)
    finally:
        try:
            if verified:
                async with factory.begin() as session:
                    for run_id in run_ids:
                        await cleanup_test_records(session, run_id=run_id)
                async with factory() as session:
                    for model in (ExecutionRecord, ProposalRecord, TicketRecord, ConversationRecord):
                        remaining = await session.scalar(select(func.count()).select_from(model).where(
                            model.user_id.in_([user_id, other_user_id]),
                        ))
                        assert remaining == 0
                print("CLEANUP: verified", flush=True)
        finally:
            await engine.dispose()
    return {
        "checked_at": datetime.now(UTC).isoformat(),
        "database": "aftersales_test", "real_database": True, "real_model": False,
        "cases": results, "cleanup_verified": True,
    }


def main() -> int:
    """运行验收或父进程指定的隔离探针。

    Returns:
        全部通过返回 0，验收失败返回 1，运行资格被占用返回 2。
    """
    parser = ArgumentParser(description="验证 M4-T23 的持久化与重启恢复。")
    parser.add_argument("--output", default="evaluation/m4_t23_persistence_checks.json")
    parser.add_argument("--worker", help=SUPPRESS)
    parser.add_argument("--history-probe", nargs=2, help=SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            return asyncio.run(_worker(args.worker))
        if args.history_probe:
            return asyncio.run(_history_probe(*args.history_probe))
        report = asyncio.run(run_checks())
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"REPORT: {path.resolve()}")
        return 0
    except Exception as error:
        # 失败只输出异常类型和断言说明，不打印可能携带连接配置的原始异常
        print(f"CHECK FAILED: {type(error).__name__}", file=sys.stderr)
        if isinstance(error, AssertionError):
            print(str(error), file=sys.stderr)
        import traceback
        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(f"LOCATION: {frame.filename}:{frame.lineno}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
