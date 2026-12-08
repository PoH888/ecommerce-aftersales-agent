import json
from datetime import UTC, datetime
from hashlib import sha256
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from app.agent.model_client import ModelUsage


class ModelCallTrace(BaseModel):
    """保存一次模型请求尝试的结果摘要。"""
    model_config = ConfigDict(strict=True, extra="forbid")

    call_number: int = Field(ge=1)                                   # 本轮模型请求序号，从 1 开始，失败的尝试也占一个序号
    status: Literal["SUCCEEDED", "FAILED"]                           # SUCCEEDED 表示取得合法响应，FAILED 表示调用抛出异常
    duration_ms: float = Field(ge=0)                                 # 本次模型客户端调用的毫秒耗时
    model: str | None = Field(default=None, min_length=1)            # 响应中实际返回的模型标识，请求失败时为 None
    model_version: str | None = Field(default=None, min_length=1)    # 服务明确返回的模型版本，无法取得时为 None
    tool_call_count: int | None = Field(default=None, ge=0)          # 模型本次提出的工具调用数，请求失败时为 None
    usage: ModelUsage | None = None                                  # 服务返回的 Token 用量，无法取得时为 None
    error_type: str | None = None                                    # 本次失败的异常类名，成功时为 None

class ToolCallTrace(BaseModel):
    """保存一次工具执行及结果回填的摘要。"""
    model_config = ConfigDict(strict=True, extra="forbid")

    call_number: int = Field(ge=1)                                     # 本轮工具执行序号，从 1 开始，包含失败的尝试
    model_call_number: int | None = Field(default=None, ge=1)          # 提出本次工具调用的模型请求序号，无法关联时为 None
    call_id: str = Field(min_length=1)                                 # 模型提供的调用 ID，用于关联工具请求与回填结果
    tool_name: str = Field(min_length=1)                               # 模型请求调用的工具名称
    arguments_summary: dict[str, Any] = Field(default_factory=dict)    # 参数字段、类型、文本长度与指纹的摘要
    status: Literal[                                                   # 区分处理中、查询成功、返回业务错误和抛异常
        "RUNNING", "SUCCEEDED", "BUSINESS_ERROR", "FAILED"
    ] = "RUNNING"
    duration_ms: float | None = Field(default=None, ge=0)              # 工具执行及结果回填的毫秒耗时，处理中为 None
    error_code: str | None = None                                      # 工具正常返回的业务错误码，查询成功时为 None
    error_stage: Literal["EXECUTE", "RESULT_MESSAGE"] | None = None          # 抛异常的阶段，正常返回时为 None
    error_type: str | None = None                                      # 执行或回填失败的异常类名，正常返回时为 None

# 声明每个工具允许进入参数摘要的字段，供摘要函数筛选
_TOOL_TRACE_FIELDS = {
    "search_policy": ("business_type", "query"),
    "get_order": ("order_id",),
    "get_logistics": ("order_id",),
    "check_eligibility": ("order_id", "business_type"),
    "find_orders": (
        "order_id",
        "product_name",
        "purchased_from",
        "purchased_to",
    ),
}

def summarize_tool_arguments(
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """将模型提交的工具参数转换成有限的排查摘要。
    
    Args:
        tool_name: 模型请求调用的工具名称，用于选择字段白名单。
        arguments: 模型提交的原始参数，用于提取类型、长度和内容指纹。

    Returns:
        包含 fields 和 extra_field_count 的字典。
        fields 保存允许字段的类型，以及文本的字符数和内容指纹。
        extra_field_count 保存白名单以外的字段数量。
    """
    # 根据工具名称取得允许字段，未知工具使用空白名单
    allowed_fields = _TOOL_TRACE_FIELDS.get(tool_name, ())

    # 为本次调用创建独立摘要，避免后续修改原参数时改写历史记录
    fields_summary: dict[str, dict[str, str | int]] = {}

    for field_name in allowed_fields:
        # 检查模型是否提交了当前允许字段，未提交时跳过
        if field_name not in arguments:
            continue

        # 保存字段类型，供排查参数类型错误
        value = arguments[field_name]
        value_summary: dict[str, str | int] = {
            "type": type(value).__name__,
        }

        # 检查字段值是否为文本，是文本时增加字符数和内容指纹
        if isinstance(value, str):
            value_summary["length"] = len(value)

            # 将文本转成 ASCII JSON 字节，统一中文及转义字符的指纹算法
            encoded_value = json.dumps(value, ensure_ascii=True).encode("ascii")
            value_summary["sha256"] = sha256(encoded_value).hexdigest()

        fields_summary[field_name] = value_summary

    # 返回字段摘要和额外字段数量，供排查模型提交了哪些查询线索
    return {
        "fields": fields_summary,
        "extra_field_count": len(arguments.keys() - set(allowed_fields)),
    }

class CitedSource(BaseModel):
    """标记答复引用过的一个来源版本。

    Attributes:
        source_id: 已验证的条款编号，供页面查询原文。
        version: 答复实际引用的资料版本。
    """

    source_id: str
    version: int


class TurnTrace(BaseModel):
    """保存一轮 Agent 执行的标识、版本和总体结果。

    Attributes:
        turn_id: 本轮唯一编号，用于关联终端结果与执行记录
        requested_model: 配置中指定的模型名，用于核对本轮请求目标
        prompt_version: 系统提示词的内容指纹，用于定位本轮使用的规则
        started_at: 创建本轮记录的 UTC 时间，用于按时间查找记录
        finished_at: 本轮结束的 UTC 时间，运行中为 None
        status: 本轮执行状态，区分运行中、正常返回和异常结束
        duration_ms: 从创建记录到结束的毫秒数，运行中为 None
        error_type: 导致本轮失败的异常类名，正常结束时为 None
        model_calls: 按请求顺序保存本轮的模型调用事件，包含失败的尝试，default_factory=list 为每轮创建自己的列表
        tool_calls: 按实际执行顺序保存工具事件，每轮使用独立列表
        question_route: 本轮意图路线，分类失败或旧调用时为None。
        business_action: 本轮识别的业务动作，NONE表示无需执行业务，PLAN_TASK用于兼容历史记录。
        evidence_status: 本次证据的回答支持情况，不表示办理资格。
        cited_sources: 已通过引用核对的资料编号和版本，供页面回查。
        aftersales_status: 本轮实际得到的订单查验结果或售后资格结论。
            只追问信息时为 None。
        trace_id: OpenTelemetry 链路编号，旧记录或未启用追踪时为空。
    """
    model_config = ConfigDict(strict=True, extra="forbid")

    turn_id: str = Field(min_length=1)
    requested_model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    started_at: datetime
    finished_at: datetime | None = None
    status: Literal["RUNNING", "SUCCEEDED", "FAILED"] = "RUNNING"
    duration_ms: float | None = Field(default=None, ge=0)
    error_type: str | None = None
    model_calls: list[ModelCallTrace] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    question_route: Literal[
        "OUT_OF_SCOPE", "CONSULTATION", "BUSINESS_ACTION", "MIXED", "CLARIFY"
    ] | None = None
    business_action: Literal[
        "NONE", "READ_ONLY_QUERY", "UPDATE_APPLICATION",
        "CANCEL_APPLICATION", "VIEW_PROPOSAL", "PLAN_TASK",
    ] | None = None
    evidence_status: Literal["FULL", "PARTIAL", "NONE"] | None = None
    cited_sources: list[CitedSource] = Field(default_factory=list)
    aftersales_status: Literal[
        "ORDER_UNAVAILABLE", "ELIGIBLE", "INELIGIBLE", "UNDETERMINED"
    ] | None = None
    trace_id: str | None = None

    # 保存进程内的计时起点，供结束时计算耗时
    _started_clock: float = PrivateAttr(default_factory=perf_counter)

    def record_aftersales_result(self, result: dict[str, Any], *, eligibility_tool: bool = False) -> None:
        """统一记录聊天、只读工具和页面选单得到的业务状态。"""
        data = result.get("data", {})
        order_error = data.get("order_lookup_error") or result.get("error", {}).get("code")
        if order_error == "ORDER_UNAVAILABLE":
            self.aftersales_status = "ORDER_UNAVAILABLE"
        else:
            eligibility = data if eligibility_tool else data.get("eligibility", {})
            status = eligibility.get("status")
            if status in {"ELIGIBLE", "INELIGIBLE", "UNDETERMINED"}:
                self.aftersales_status = status

    @classmethod
    def start(
        cls,
        model_name: str,
        system_prompt: str,
    ) -> "TurnTrace":
        """创建本轮执行记录，并开始计时。
        
        Args:
            model_name: 配置中指定的模型名。
            system_prompt: 本轮系统提示词原文，用于生成版本指纹。

        Returns:
            带唯一编号、版本指纹和开始时间的 RUNNING 状态记录。

        Raises:
            ValidationError: 创建记录时的字段不符合类型或取值要求。
        """
        # 将提示词转换成 UTF-8 字节并计算指纹，正文变化时版本标识随之变化
        prompt_version = sha256(system_prompt.encode("utf-8")).hexdigest()

        # 为本轮生成唯一编号，并保存请求目标、规则版本和 UTC 开始时间
        return cls(
            turn_id=uuid4().hex,
            requested_model=model_name,
            prompt_version=prompt_version,
            started_at=datetime.now(UTC),
        )

    def finish(self, error: BaseException | None = None) -> None:
        """结束本轮记录，保存总体状态、耗时和异常类型。
        
        Args:
            error: 导致本轮结束的异常。None 表示正常返回答复或追问
        """
        # 检查本轮是否已经结束，重复收尾时保留第一次的结果与耗时
        if self.status != "RUNNING":
            return

        # 保存 UTC 结束时间，供后续按时间排查执行记录
        self.finished_at = datetime.now(UTC)

        # 用单调时钟计算毫秒耗时，避免系统校时使耗时失真
        self.duration_ms = round(
            (perf_counter() - self._started_clock) * 1000,
            3,
        )

        # 检查本轮是否因异常结束，分别保存正常状态或失败状态
        if error is None:
            self.status = "SUCCEEDED"
        else:
            self.status = "FAILED"
            self.error_type = type(error).__name__
