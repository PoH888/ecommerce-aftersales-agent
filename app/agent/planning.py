import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import httpx
from opentelemetry.trace import get_current_span
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.aftersales_turn import logistics_delay_reason
from app.agent.conversation import AfterSalesIntent, PendingTask
from app.agent.execution_budget import TurnBudget, TurnLimitError
from app.agent.model_client import (
    ModelResponseError, ModelRetryableError, ModelUsage, request_model_async,
)
from app.agent.order_selection import (
    OrderCandidateBatch,
    OrderSelection,
    build_order_candidate_batch,
    format_order_selection_prompt,
    is_order_number_reply,
    mentioned_order_ids,
    order_id_from_reply,
)
from app.agent.prompts import TASK_PLANNING_SYSTEM_PROMPT
from app.agent.tools import get_tool_definitions
from app.agent.tracing import ModelCallTrace, TurnTrace
from app.config import Settings


MAX_PLANNING_CALLS = 3
MAX_PLANNING_OUTPUT_TOKENS = 768
PLANNING_TOKEN_BUDGET = 20_000
RETRYABLE_TOOL_ERRORS = {"QUERY_FAILED", "DATA_UNAVAILABLE", "TOOL_TIMEOUT"}
CONDITIONAL_PROPOSAL = re.compile(
    r"如果\s*(?P<target>order_[A-Za-z0-9_-]+|这单|这笔订单)?\s*符合"
    r"(?P<kind>退货|物流异常)(?:申请)?(?:资格|条件)[，,]?\s*"
    r"就(?:帮我|请)?生成(?P=kind)(?:待确认)?方案"
    r"(?:[，,]\s*原因(?:是|为|[：:])(?P<reason>[^，,。！？!?；;\r\n]{1,200}))?"
    r"(?:[，,]\s*否则告诉我原因)?[。！!]?"
)
CONTINUE_TASK = re.compile(r"继续任务\s+(.+)")
_STOP_REPLIES = {"取消", "算了", "算了吧", "不用了", "不查了", "不用查了", "先不查了", "先不用了", "不需要了"}
_ORDER_STATUS_LABELS = {
    "PENDING_SHIPMENT": "待发货",
    "SHIPPED": "已发货",
    "DELIVERED": "已送达",
    "CANCELLED": "已取消",
}


class PlanStep(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,23}$")
    tool: Literal["find_orders", "get_order", "get_logistics",
                  "check_eligibility", "find_existing_ticket"]
    depends_on: list[str] = Field(default_factory=list, max_length=4)
    product_name: str | None = Field(default=None, min_length=1, max_length=80)
    business_type: AfterSalesIntent | None = None


class TaskPlan(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    goal: str = Field(min_length=1, max_length=160)
    steps: list[PlanStep] = Field(max_length=4)
    replan_after: bool = False


@dataclass(frozen=True)
class Observation:
    step: PlanStep
    result: dict[str, Any]

    @property
    def succeeded(self) -> bool:
        return self.result["ok"]


@dataclass(frozen=True)
class PlannedApplication:
    intent: AfterSalesIntent
    selection: OrderSelection
    reason: str | None


@dataclass(frozen=True)
class PlanOutcome:
    reply: str
    pending: PendingTask | None = None
    application: PlannedApplication | None = None


_PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "plan_task",
        "description": "为当前任务生成或修订剩余的只读步骤。",
        "parameters": TaskPlan.model_json_schema(),
    },
}
type ExecuteRead = Callable[[str, dict[str, str], int | None], Awaitable[dict[str, Any]]]
type OrderLookup = Literal["get_order", "get_logistics"]


def _stops_task(text: str, pending: PendingTask | None) -> bool:
    return text == "取消任务" or (pending is not None and text in _STOP_REPLIES)


def _order_follow_up(text: str, pending: PendingTask | None) -> str | None:
    previous_command = CONTINUE_TASK.fullmatch(text)
    if previous_command is not None:
        return previous_command[1]
    if pending is not None and (
        order_id_from_reply(text, None) is not None or is_order_number_reply(text)
    ):
        return text
    return None


def is_task_follow_up(message: str, pending: PendingTask | None) -> bool:
    """等待选单时识别直接补充的订单、序号或停止回复。"""
    text = message.strip().rstrip("。！？.!?").rstrip()
    return _stops_task(text, pending) or _order_follow_up(text, pending) is not None


def is_planning_command(message: str, pending: PendingTask | None) -> bool:
    return (
        is_task_follow_up(message, pending)
        or CONDITIONAL_PROPOSAL.fullmatch(message.strip()) is not None
    )


def direct_order_lookup(goal: str) -> OrderLookup | None:
    """为只有一个明确目标的查询选定工具，避免由模型反复猜测意图。"""
    if logistics_delay_reason(goal) is not None:
        return "get_logistics"
    if order_id_from_reply(goal, None) is not None:
        return "get_order"
    return None


def _step_arguments(
    step: PlanStep, goal: str, order_id: str | None
) -> dict[str, str]:
    if step.tool == "find_orders":
        if (
            order_id is not None or step.business_type is not None
            or step.product_name is None or step.product_name not in goal
        ):
            raise ModelResponseError("查单步骤需要用户原文中的商品名。")
        return {"product_name": step.product_name}

    requires_type = step.tool in {"check_eligibility", "find_existing_ticket"}
    if (
        order_id is None or step.product_name is not None
        or requires_type != (step.business_type is not None)
    ):
        raise ModelResponseError("步骤缺少明确的订单或使用了无效参数。")
    arguments = {"order_id": order_id}
    if step.business_type is not None:
        arguments["business_type"] = step.business_type
    return arguments


def _validate_plan(
    plan: TaskPlan,
    goal: str,
    order_id: str | None,
    gate: AfterSalesIntent | None,
    observations: dict[str, Observation],
) -> dict[str, dict[str, str]]:
    registered = {item["function"]["name"] for item in get_tool_definitions()}
    arguments = {}
    seen_calls = {
        (item.step.tool, item.step.product_name, item.step.business_type)
        for item in observations.values()
    }
    for step in plan.steps:
        call = (step.tool, step.product_name, step.business_type)
        if (
            step.id in arguments or step.id in observations
            or step.tool not in registered or call in seen_calls
        ):
            raise ModelResponseError("计划包含重复步骤或不可用的工具。")
        if len(set(step.depends_on)) != len(step.depends_on):
            raise ModelResponseError("步骤依赖存在重复项。")
        arguments[step.id] = _step_arguments(step, goal, order_id)
        seen_calls.add(call)

    if order_id is None and len(plan.steps) > 1:
        raise ModelResponseError("订单未确认时，请先执行一个候选查询步骤。")

    if plan.replan_after and not plan.steps:
        raise ModelResponseError("持续规划至少需要一个新步骤。")

    # 先检查整张图，避免执行部分合法步骤后才发现有环。
    available = {key for key, value in observations.items() if value.succeeded}
    remaining = list(plan.steps)
    while remaining:
        ready = [step for step in remaining if set(step.depends_on) <= available]
        if not ready:
            raise ModelResponseError("步骤存在循环依赖或引用了不可用的依赖。")
        available.update(step.id for step in ready)
        remaining = [step for step in remaining if step.id not in available]

    if gate is not None and order_id is not None and not plan.replan_after and not any(
        step.tool == "check_eligibility" and step.business_type == gate
        for step in [*plan.steps, *(item.step for item in observations.values())]
    ):
        raise ModelResponseError("条件申请必须先检查对应售后类型的资格。")
    return arguments


def _describe(item: Observation) -> str:
    tool = item.step.tool
    if not item.succeeded:
        return item.result["error"]["message"]

    data = item.result["data"]
    if tool == "get_order":
        status = _ORDER_STATUS_LABELS.get(data["status"], data["status"])
        return f"订单 {data['order_id']}，商品是{data['product_name']}，当前{status}。"
    if tool == "get_logistics":
        events = data["events"]
        if not events:
            return f"订单 {data['order_id']} 暂无物流轨迹。"
        latest = events[-1]
        when = latest["occurred_at"] or "时间未提供"
        return f"订单 {data['order_id']} 的最新物流是「{latest['description']}」（{when}）。"
    if tool == "check_eligibility":
        return data["reason"]
    if tool == "find_existing_ticket":
        ticket = data["ticket"]
        if ticket is not None:
            return f"已有工单 {ticket['ticket_id']}，状态 {ticket['status']}。"
        return "本次未查到该订单的同类工单。"
    return ""


def _observations_for_model(observations: dict[str, Observation]) -> list[dict[str, Any]]:
    return [
        {
            "id": item.step.id,
            "tool": item.step.tool,
            "business_type": item.step.business_type,
            "status": "SUCCEEDED" if item.succeeded else "FAILED",
            "error_code": item.result.get("error", {}).get("code"),
            "eligibility_status": (
                item.result.get("data", {}).get("status")
                if item.step.tool == "check_eligibility" else None
            ),
            "summary": _describe(item)[:240],
        }
        for item in observations.values()
    ]


async def _request_plan(
    client: httpx.AsyncClient,
    settings: Settings,
    messages: list[dict[str, Any]],
    budget: TurnBudget,
    trace: TurnTrace | None,
) -> tuple[TaskPlan, int, ModelUsage | None]:
    number = budget.take_model_call()
    started = perf_counter()
    response = None
    error_type = None
    try:
        response = await request_model_async(
            client, settings, messages, [_PLAN_TOOL],
            deadline=budget.deadline, tool_choice="required",
            max_tokens=MAX_PLANNING_OUTPUT_TOKENS,
        )
        if len(response.tool_calls) != 1 or response.tool_calls[0].name != "plan_task":
            raise ModelResponseError("规划阶段必须返回一次 plan_task 调用。")
        try:
            plan = TaskPlan.model_validate(response.tool_calls[0].arguments)
        except ValidationError:
            raise ModelResponseError("规划结果的字段无效。") from None
        return plan, number, response.usage
    except BaseException as error:
        error_type = type(error).__name__
        raise
    finally:
        if trace is not None:
            trace.model_calls.append(ModelCallTrace(
                call_number=number,
                status="FAILED" if error_type else "SUCCEEDED",
                duration_ms=round((perf_counter() - started) * 1000, 3),
                error_type=error_type,
                model=response.model if response else None,
                model_version=response.model_version if response else None,
                tool_call_count=len(response.tool_calls) if response else 0,
                usage=response.usage if response else None,
            ))


async def _execute_plan(
    plan: TaskPlan,
    arguments: dict[str, dict[str, str]],
    observations: dict[str, Observation],
    execute: ExecuteRead,
    budget: TurnBudget,
    model_call: int,
) -> bool:
    remaining = list(plan.steps)
    while remaining:
        succeeded = {key for key, value in observations.items() if value.succeeded}
        ready = [step for step in remaining if set(step.depends_on) <= succeeded]
        if not ready:
            break
        if len(ready) > budget.remaining_tool_calls:
            raise TurnLimitError("并行步骤超过本轮剩余工具次数。")

        tasks = [
            asyncio.create_task(execute(step.tool, arguments[step.id], model_call))
            for step in ready
        ]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        for step, result in zip(ready, results, strict=True):
            if (
                not result["ok"] and result["error"]["code"] in RETRYABLE_TOOL_ERRORS
                and budget.remaining_tool_calls > 0
            ):
                result = await execute(step.tool, arguments[step.id], model_call)
            observations[step.id] = Observation(step, result)
        remaining = [step for step in remaining if step.id not in observations]

    return all(step.id in observations and observations[step.id].succeeded for step in plan.steps)


def _order_prompt(batch: OrderCandidateBatch | None) -> str:
    if batch is not None:
        return format_order_selection_prompt(batch)
    return "请直接发完整订单号。"


def _wait_for_order(goal: str, observations: dict[str, Observation]) -> PlanOutcome:
    orders = next(
        (item.result["data"]["orders"] for item in observations.values()
         if item.step.tool == "find_orders" and item.succeeded),
        [],
    )
    batch = build_order_candidate_batch(orders)
    errors = [_describe(item) for item in observations.values() if not item.succeeded]
    return PlanOutcome(
        "\n".join(dict.fromkeys([*errors, _order_prompt(batch)])), PendingTask(goal, batch),
    )


async def _run_direct_lookup(
    goal: str,
    tool: OrderLookup,
    selection: OrderSelection | None,
    pending: PendingTask | None,
    budget: TurnBudget,
    execute: ExecuteRead,
    *,
    logistics_reason: str | None,
) -> PlanOutcome:
    if selection is None:
        return PlanOutcome("我先帮你查物流。请把订单号发给我。", PendingTask(goal))

    order_id = selection.order_id
    result = await execute(tool, {"order_id": order_id}, None)
    if result["ok"]:
        reply = _describe(Observation(PlanStep(id="lookup", tool=tool), result))
        if logistics_reason is None:
            return PlanOutcome(reply)

        # 用户描述用于填写原因，实际停滞时长及订单状态以服务端核查为准。
        eligibility = await execute(
            "check_eligibility", {"order_id": order_id, "business_type": "LOGISTICS_EXCEPTION"}, None,
        )
        if not eligibility["ok"]:
            return PlanOutcome(f"{reply}\n{eligibility['error']['message']}")
        if eligibility["data"]["status"] != "ELIGIBLE":
            return PlanOutcome(f"{reply}\n{eligibility['data']['reason']}")
        return PlanOutcome(
            reply, application=PlannedApplication("LOGISTICS_EXCEPTION", selection, logistics_reason),
        )
    if result["error"]["code"] != "ORDER_UNAVAILABLE":
        return PlanOutcome(result["error"]["message"], pending)

    batch = pending.batch if pending is not None else None
    if batch is None and budget.remaining_tool_calls > 0:
        # 查不到时用当前账号的订单给出可选项，避免用户反复猜编号。
        candidates = await execute("find_orders", {}, None)
        if candidates["ok"]:
            batch = build_order_candidate_batch(candidates["data"]["orders"])
    return PlanOutcome(
        f"这笔订单在当前账号下无法查询。\n{_order_prompt(batch)}",
        PendingTask(goal, batch),
    )


async def run_task_plan(
    client: httpx.AsyncClient,
    settings: Settings,
    user_message: str,
    *,
    pending: PendingTask | None,
    message_index: int,
    budget: TurnBudget,
    trace: TurnTrace | None,
    execute: ExecuteRead,
    allow_logistics_proposal: bool,
) -> PlanOutcome:
    text = user_message.strip().rstrip("。！？.!?").rstrip()
    if _stops_task(text, pending):
        return PlanOutcome("好，这次先到这里。" if pending else "当前没有待补充的任务。")

    goal = user_message.strip()
    resumed_order_id = None
    source_batch = None
    continuation = _order_follow_up(text, pending)
    if continuation is not None:
        if pending is None:
            return PlanOutcome("当前没有待继续的任务，请重新描述需求。")
        resumed_order_id = order_id_from_reply(continuation, pending.batch)
        if resumed_order_id is None:
            return PlanOutcome(_order_prompt(pending.batch), pending)
        if pending.batch is not None and any(
            item.order_id == resumed_order_id for item in pending.batch.orders
        ):
            source_batch = pending.batch
        goal = pending.goal

    permission = CONDITIONAL_PROPOSAL.fullmatch(goal)
    gate: AfterSalesIntent | None = None
    if permission is not None:
        gate = "RETURN" if permission["kind"] == "退货" else "LOGISTICS_EXCEPTION"
    direct_tool = direct_order_lookup(goal)
    delay_reason = logistics_delay_reason(goal) if direct_tool == "get_logistics" else None
    # 申请原因中的编号不能变成办理目标。
    order_text = goal.rpartition(delay_reason)[0] if delay_reason is not None else goal
    order_ids = mentioned_order_ids(order_text)
    if permission is not None and order_ids and order_ids != {permission["target"]}:
        return PlanOutcome("请在条件句开头指定要办理的订单号，再说明原因。")
    if len(order_ids) > 1 and resumed_order_id is None:
        return _wait_for_order(goal, {})
    order_id = resumed_order_id or next(iter(order_ids), None)

    if direct_tool is not None:
        selection = OrderSelection(order_id, source_batch, message_index) if order_id is not None else None
        if not allow_logistics_proposal or "?" in goal or "？" in goal:
            delay_reason = None
        return await _run_direct_lookup(
            goal, direct_tool, selection, pending, budget, execute,
            logistics_reason=delay_reason,
        )

    observations: dict[str, Observation] = {}
    reserved_tokens = 0
    feedback = None
    for attempt in range(MAX_PLANNING_CALLS):
        messages = [
            {"role": "system", "content": TASK_PLANNING_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({
                "goal": goal,
                "order_id": order_id,
                "required_eligibility": gate,
                "observations": _observations_for_model(observations),
                "feedback": feedback,
            }, ensure_ascii=False)},
        ]
        request_bytes = len(json.dumps([messages, _PLAN_TOOL], ensure_ascii=False).encode("utf-8"))
        reservation = request_bytes + 512 + MAX_PLANNING_OUTPUT_TOKENS
        reserved_tokens += reservation
        if reserved_tokens > PLANNING_TOKEN_BUDGET:
            raise TurnLimitError("本轮规划 Token 预算已用尽。")
        try:
            plan, model_call, usage = await _request_plan(client, settings, messages, budget, trace)
            if usage is not None and usage.total_tokens is not None:
                reserved_tokens += max(0, usage.total_tokens - reservation)
                if reserved_tokens > PLANNING_TOKEN_BUDGET:
                    raise TurnLimitError("本轮规划 Token 预算已用尽。")
            arguments = _validate_plan(plan, goal, order_id, gate, observations)
        except (ModelResponseError, ModelRetryableError) as error:
            if attempt + 1 == MAX_PLANNING_CALLS or budget.remaining_model_calls == 0:
                raise
            feedback = str(error)
            get_current_span().add_event("planning.retry")
            continue

        get_current_span().add_event("planning.revision", {
            "planning.attempt": attempt + 1, "planning.step_count": len(plan.steps),
        })
        completed = await _execute_plan(plan, arguments, observations, execute, budget, model_call)
        if order_id is None and completed:
            return _wait_for_order(goal, observations)
        if any(
            item.result.get("error", {}).get("code") == "ORDER_UNAVAILABLE"
            for item in observations.values()
        ):
            break
        if completed and not plan.replan_after:
            break
        if budget.remaining_model_calls == 0 or budget.remaining_tool_calls == 0:
            break
        feedback = "根据成功事实和失败状态改订剩余步骤。可用空步骤结束。"

    if order_id is None:
        return _wait_for_order(goal, observations)

    replies = [_describe(item) for item in observations.values()]
    if permission is None and "丢件" in goal:
        replies.append("目前的物流资料无法确认是否丢件。")
    if "预计" in goal and any(word in goal for word in ("送到", "到达", "送达")):
        replies.append("目前没有可核实的预计送达时间。")
    reply = "\n".join(dict.fromkeys(filter(None, replies))) or "目前无法完成这项查询，请补充具体需求。"

    if permission is not None:
        for item in observations.values():
            if item.step.tool != "check_eligibility" or not item.succeeded:
                continue
            data = item.result["data"]
            if (
                data.get("status") == "ELIGIBLE" and data.get("business_type") == gate
                and data.get("facts", {}).get("order_id") == order_id and order_id is not None
            ):
                assert gate is not None
                selection = OrderSelection(order_id, source_batch, message_index)
                return PlanOutcome(
                    "", application=PlannedApplication(gate, selection, permission["reason"])
                )
    unavailable = any(
        item.result.get("error", {}).get("code") == "ORDER_UNAVAILABLE"
        for item in observations.values()
    )
    return PlanOutcome(reply, pending if unavailable and continuation is not None else None)
