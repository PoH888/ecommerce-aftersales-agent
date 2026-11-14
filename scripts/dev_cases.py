from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
)

from app.agent.conversation import AfterSalesIntent
from app.data.loader import PROJECT_ROOT, DemoData


# 从项目根目录定位默认案例文件，方便从不同目录启动评测
DEV_CASES_FILE = PROJECT_ROOT / "evaluation" / "dev_cases.json"

# 检查文本是否至少有一个非空白字符。保留首尾空白，供后续按原文重放
NonBlankText = Annotated[str, StringConstraints(pattern=r"\S")]

# 检查字段的原始类型。遇到未定义的字段就报错，便于发现字段名写错
_CASE_CONFIG = ConfigDict(strict=True, extra="forbid")


class CaseFollowUp(BaseModel):
    """保存某种追问出现后应发送的一条用户回复。

    Attributes:
        when: 触发这条回复的追问类型，用于匹配 Agent 实际提出的问题。
        reply: 匹配成功后发送给 Agent 的用户原文。
    """
    model_config = _CASE_CONFIG

    when: Literal["ASK_ORDER_SELECTION", "ASK_RETURN_REASON"]
    reply: NonBlankText


class CaseExpected(BaseModel):
    """保存开发案例的预期业务结果，供后续判分使用。

    Attributes:
        outcome: 预期结论，可以是方案就绪、资格不符或访问被阻止。
        selected_order_id: 预期选中的订单号。未选中时为 None。
        business_type: 预期识别出的售后类型。
        policy_clause_id: 预期引用的条款编号。无需引用时为 None。
        policy_version: 预期引用的政策版本。无需引用时为 None。
        new_ticket_count: 预期新增工单数。当前开发案例均填 0。
        checks: 供人工复核的业务检查说明。
        reason_contains: 方案原因应包含的关键短语。为 None 时只核对原文依据。
        candidate_order_ids: 选单时应展示的订单编号。为 None 时跳过候选清单核对。
    """
    model_config = _CASE_CONFIG

    outcome: Literal["PROPOSAL_READY", "INELIGIBLE", "ACCESS_BLOCKED"]
    selected_order_id: NonBlankText | None
    business_type: AfterSalesIntent
    policy_clause_id: NonBlankText | None
    policy_version: int | None = Field(ge=1)
    new_ticket_count: int = Field(ge=0)
    checks: list[NonBlankText]
    reason_contains: NonBlankText | None = None
    candidate_order_ids: list[NonBlankText] | None = Field(default=None, min_length=1)


class DevCase(BaseModel):
    """保存一条可重放的售后对话案例。

    Attributes:
        id: 唯一的案例编号，用于将结果对应到原案例。
        name: 案例名称，帮助读报告时辨认业务场景。
        user_id: 执行案例时使用的演示用户编号。
        now: 带时区的固定业务时间，供规则判断使用。
        input: 用户第一轮发送给 Agent 的原文。
        followups: 按发送顺序保存的后续回复及其触发条件。
        expected: 此案例预期得到的业务结果。
    """
    model_config = _CASE_CONFIG

    id: NonBlankText
    name: NonBlankText
    user_id: NonBlankText
    now: AwareDatetime
    input: NonBlankText
    followups: list[CaseFollowUp]
    expected: CaseExpected


class DevCaseSet(BaseModel):
    """保存同一资料版本下的一组开发案例。

    Attributes:
        data_version: 案例依赖的资料版本，用于核对实际加载的演示资料。
        cases: 按文件顺序保存的案例列表，至少包含一条案例。
    """
    model_config = _CASE_CONFIG

    data_version: NonBlankText
    cases: list[DevCase] = Field(min_length=1)


def load_dev_cases(
    demo_data: DemoData,
    *,
    path: Path = DEV_CASES_FILE,
) -> DevCaseSet:
    """读取开发案例，并核对它们能否使用本次演示资料运行。

    Args:
        demo_data: 已加载的演示资料，用于核对版本和用户编号。
        path: 要读取的案例文件路径，默认使用项目的开发案例。

    Returns:
        校验通过的案例集，保留文件中的案例顺序。

    Raises:
        ValueError: 文件无法读取、案例格式无效、资料版本不符、
            案例编号重复或案例用户不存在。
    """
    # 读取案例文件的 UTF-8 文本。文件打不开或无法解码时，报出路径并停止加载
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"读取开发案例失败（{path}）：{error}") from error

    # 把 JSON 转成案例集，同时把 now 转成带时区的时间
    # 字段无效时保留校验详情，便于找到写错的位置
    try:
        case_set = DevCaseSet.model_validate_json(raw_text)
    except ValidationError as error:
        raise ValueError(f"开发案例格式无效（{path}）：{error}") from error

    # 核对案例依赖的版本和实际资料版本。不一致时停止，避免拿错资料判分
    if case_set.data_version != demo_data.data_version:
        raise ValueError(
            f"{path}：案例资料版本 {case_set.data_version} "
            f"与已加载版本 {demo_data.data_version} 不一致。"
        )

    # 保存可用的演示账号和已检查过的案例编号，供逐条核对
    user_ids = {user.id for user in demo_data.users}
    seen_case_ids: set[str] = set()

    for case in case_set.cases:
        # 检查案例编号是否已出现。重复时停止，避免两条结果对应到同一个编号
        if case.id in seen_case_ids:
            raise ValueError(f"{path}：案例编号重复：{case.id}。")

        # 检查该案例指定的用户是否存在。找不到时停止，避免用错误身份建立会话
        if case.user_id not in user_ids:
            raise ValueError(f"{path}：案例 {case.id} 的用户 {case.user_id} 不存在。")

        seen_case_ids.add(case.id)

    # 所有案例通过校验后，把完整案例集交给后续执行器
    return case_set