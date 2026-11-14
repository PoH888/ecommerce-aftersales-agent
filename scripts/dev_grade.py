from dataclasses import dataclass

from app.data.loader import DemoData
from app.services.policy_search import build_policy_chunks
from scripts.dev_cases import DevCase
from scripts.dev_replay import CaseReplay


@dataclass(frozen=True)
class GradeIssue:
    """记录一处评测问题。

    Attributes:
        turn_number: 发生问题的轮次，从 1 开始。
        field: 核对失败的字段。回放提前终止时记录失败阶段。
        detail: 可写入报告的差异说明。
    """
    turn_number: int
    field: str
    detail: str


@dataclass(frozen=True)
class CaseGrade:
    """保存一条案例的核对结果。

    Attributes:
        actual: 从真实会话和执行记录提取的结果字段，供报告展示。
        issues: 核对发现的问题。为空时表示自动检查通过。
    """
    actual: dict[str, str | int | None]
    issues: tuple[GradeIssue, ...]

    @property
    def passed(self) -> bool:
        """判断案例的自动检查是否通过。

        Returns:
            没有记录问题时返回 True，否则返回 False。
        """
        return not self.issues


def judge_dev_case(
    case: DevCase,
    replay: CaseReplay,
    *,
    demo_data: DemoData,
) -> CaseGrade:
    """比较开发案例的预期结果与实际回放证据。

    Args:
        case: 提供预期结果和固定业务时间的开发案例。
        replay: run_dev_case() 返回的会话状态与逐轮记录。
        demo_data: 回放使用的演示资料，供核对引用的政策原文与出处。

    Returns:
        实际结果字段和带轮次的核对问题。

    Raises:
        ValueError: 案例编号和回放记录编号不一致。
    """
    # 检查回放记录是否属于当前案例。编号不同时拒绝判分
    if case.id != replay.case_id:
        raise ValueError("案例编号与回放记录不一致。")

    # 读取最后一轮的实际核查状态与方案，作为本案判分的依据
    last_turn = replay.turns[-1]
    conversation = replay.conversation
    proposal = conversation.proposal
    aftersales_status = last_turn.trace.aftersales_status
    outcome: str | None = aftersales_status

    # 订单工具返回不可查询时，记为案例中的访问阻止结果
    if aftersales_status == "ORDER_UNAVAILABLE":
        outcome = "ACCESS_BLOCKED"
    elif (
        aftersales_status == "ELIGIBLE"
        and conversation.status == "WAITING_FOR_CONFIRMATION"
        and proposal is not None
        and proposal.is_active(now=case.now)
    ):
        # 资格通过且存在有效待确认方案时，才记为方案就绪
        outcome = "PROPOSAL_READY"

    # 提取可直接写入报告的字段。没有方案时，条款和申请原因留空
    actual: dict[str, str | int | None] = {
        "outcome": outcome,
        "aftersales_status": aftersales_status,
        "selected_order_id": conversation.selected_order_id,
        "business_type": conversation.intent,
        "policy_clause_id": proposal.policy.policy_clause_id if proposal is not None else None,
        "policy_version": proposal.policy.policy_version if proposal is not None else None,
        "proposal_reason": proposal.reason if proposal is not None else None,
    }

    # 回放提前停止时记录原失败。此时已有字段用于排查
    failure = replay.failure
    if failure is not None:
        issue = GradeIssue(failure.turn_number, failure.stage, failure.detail)
        return CaseGrade(actual, (issue,))

    # 逐项比较已经约定的结构化字段。字段不符时记录预期值、实际值和轮次
    issues: list[GradeIssue] = []
    expected_fields = case.expected.model_dump(
        include={"outcome", "selected_order_id", "business_type", "policy_clause_id", "policy_version"},
    )
    for field, expected_value in expected_fields.items():
        actual_value = actual[field]
        if actual_value != expected_value:
            issues.append(
                GradeIssue(last_turn.number, field, f"预期 {expected_value!r}，实际 {actual_value!r}。")
            )

    # 检查预定回复送出前的轮次。仍在追问时，应等用户补齐申请再生成方案
    for turn in replay.turns[:-1]:
        if turn.proposal is not None:
            issues.append(GradeIssue(turn.number, "proposal", "补充信息前已生成方案。"))
        if turn.followup_kind == "ASK_ORDER_SELECTION" and turn.selected_order_id is not None:
            issues.append(GradeIssue(turn.number, "selected_order_id", "用户回复前已选中订单。"))

    # 核对首次选单展示的候选编号。排序后比较，允许展示顺序不同
    expected_candidates = case.expected.candidate_order_ids
    if expected_candidates is not None:
        selection_turn = next(
            (turn for turn in replay.turns if turn.followup_kind == "ASK_ORDER_SELECTION"),
            None,
        )
        shown_ids = selection_turn.candidate_order_ids if selection_turn is not None else ()
        if sorted(shown_ids) != sorted(expected_candidates):
            turn_number = selection_turn.number if selection_turn is not None else last_turn.number
            issues.append(
                GradeIssue(
                    turn_number,
                    "candidate_order_ids",
                    f"预期 {expected_candidates!r}，实际 {list(shown_ids)!r}。",
                )
            )

    if proposal is not None:
        # 检查案例是否应生成方案。预期为空时，留下该方案的出现记录
        if case.expected.outcome != "PROPOSAL_READY":
            issues.append(GradeIssue(last_turn.number, "proposal", "预期方案为空，实际保存了方案。"))

        # 核对方案绑定的用户、会话、订单和业务类型。出现差异时记录关联错误
        if (
            proposal.user_id != case.user_id
            or proposal.conversation_id != conversation.conversation_id
            or proposal.order_id != conversation.selected_order_id
            or proposal.business_type != conversation.intent
        ):
            issues.append(GradeIssue(last_turn.number, "proposal", "方案与本次申请的归属或内容不符。"))

        # 用同一份资料核对条款的适用类型、出处和正文。找不到原始条款时记录错误
        if (
            proposal.policy.business_type != proposal.business_type
            or proposal.policy not in build_policy_chunks(demo_data.policies)
        ):
            issues.append(GradeIssue(last_turn.number, "policy", "方案引用与政策原文或出处不符。"))

        # 确认原因沿用会话内容、有用户原文依据，并包含案例要求的关键词
        expected_reason = case.expected.reason_contains
        if (
            proposal.reason != conversation.reason
            or not any(proposal.reason in turn.user_message for turn in replay.turns)
            or (expected_reason is not None and expected_reason not in proposal.reason)
        ):
            issues.append(GradeIssue(last_turn.number, "proposal_reason", "方案原因与本次申请不符。"))

    # 返回实际字段和全部核对问题，供报告显示差异和通过状态
    return CaseGrade(actual, tuple(issues))