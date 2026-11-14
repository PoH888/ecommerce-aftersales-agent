import asyncio
import json
import sys
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from hashlib import sha256
from datetime import UTC, datetime

import httpx
from pydantic import ValidationError

from app.agent.tracing import ModelCallTrace
from app.config import Settings
from app.data.loader import PROJECT_ROOT, DemoData, load_demo_data
from scripts.dev_cases import DevCase, DevCaseSet, load_dev_cases
from scripts.dev_grade import CaseGrade, judge_dev_case
from scripts.dev_replay import CaseReplay, run_dev_case
from app.agent.aftersales_turn import AFTERSALES_TOOL
from app.agent.prompts import ORDER_QUERY_SYSTEM_PROMPT
from app.agent.tools import get_tool_definitions


# 开发基线报告的保存目录。每次运行使用带 UTC 开始时间的文件名。
REPORT_DIR = PROJECT_ROOT / "evaluation"

def _build_run_config(settings: Settings) -> dict[str, Any]:
    """记录本次开发评测使用的提示词、工具定义和每轮预算。

    Args:
        settings: 本次评测的配置，用于读取每轮调用次数和时长上限。

    Returns:
        可写入报告的配置字典，包含提示词、工具定义、版本指纹和预算。
    """
    # 收集模型可能看到的工具定义。注册工具之后加入售后信息提取工具
    tool_definitions = [*get_tool_definitions(), AFTERSALES_TOOL]

    # 工具 JSON 按字典键名排序并去掉分隔符旁的空格
    # 这样键的排列和排版变化不会影响指纹，工具列表仍按原顺序参与计算
    tools_json = json.dumps(
        tool_definitions,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    # 提示词按 UTF-8 字节计算指纹，与逐轮记录的算法一致
    prompt_version = sha256(ORDER_QUERY_SYSTEM_PROMPT.encode("utf-8")).hexdigest()

    # 工具定义按整理后的 JSON 计算指纹，供复测时检查工具配置是否变化
    tools_version = sha256(tools_json.encode("utf-8")).hexdigest()

    return {
        # 保存提示词原文和指纹，便于查看规则和核对版本
        "system_prompt": ORDER_QUERY_SYSTEM_PROMPT,
        "prompt_version": prompt_version,
        # 保存工具名称、说明、参数规则及其整体版本
        "tool_definitions": tool_definitions,
        "tools_version": tools_version,
        # 保存每轮预算，供复盘超时和调用次数用尽的案例
        "limits": {
            "max_model_calls": settings.max_model_calls,
            "max_tool_calls": settings.max_tool_calls,
            "max_turn_seconds": settings.max_turn_seconds,
        },
    }

def _sum_usage(model_calls: list[ModelCallTrace]) -> dict[str, int | None]:
    """汇总案例中所有模型调用的 Token 用量。

    Args:
        model_calls: 本案例的模型调用记录，包含失败的调用尝试。

    Returns:
        输入、输出和总 Token 数。某项用量有缺失或没有调用时，该项为 None。
    """
    totals: dict[str, int | None] = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        # 检查每次调用是否给出了当前用量字段。缺任意一次时，保留为未知
        values = [getattr(call.usage, field, None) for call in model_calls]
        known_values = [value for value in values if value is not None]
        totals[field] = (
            sum(known_values) if values and len(known_values) == len(values) else None
        )
    return totals


def _build_case_record(
    case: DevCase,
    replay: CaseReplay,
    grade: CaseGrade,
) -> dict[str, Any]:
    """把一条案例的回放和判分转换为 JSON 可保存的记录。

    Args:
        case: 原始案例，提供编号、业务时间和预期结果。
        replay: 各轮对话和执行记录，供复查失败路径。
        grade: 结构化核对结果，包含实际值和问题所在轮次。

    Returns:
        一条案例的评测记录，包含判分、逐轮证据与资源用量。
    """
    # 展开各轮的调用尝试，失败的调用也计入总数
    traces = [turn.trace for turn in replay.turns]
    model_calls = [call for trace in traces for call in trace.model_calls]
    durations = [trace.duration_ms for trace in traces if trace.duration_ms is not None]

    # 汇总各轮实际耗时。缺任一轮时留空，避免低估案例耗时。
    duration_ms = round(sum(durations), 3) if len(durations) == len(traces) else None

    # 按执行顺序保存用户原文、Agent 答复和状态，方便定位一轮中的具体问题
    turns = []
    for turn in replay.turns:
        trace = turn.trace
        turns.append({
            "number": turn.number,
            "user_message": turn.user_message,
            "reply": turn.reply,
            "followup_kind": turn.followup_kind,
            "missing_fields": list(turn.missing_fields),
            "candidate_order_ids": list(turn.candidate_order_ids),
            "selected_order_id": turn.selected_order_id,
            "model_call_count": len(trace.model_calls),
            "tool_call_count": len(trace.tool_calls),
            "trace": trace.model_dump(mode="json"),
        })

    # 汇总自动核对项和人工复核项。新增工单数留给后续的工单存储验收
    return {
        "id": case.id,
        "name": case.name,
        "user_id": case.user_id,
        "now": case.now.isoformat(),
        "passed": grade.passed,
        "expected": case.expected.model_dump(mode="json", exclude={"checks", "new_ticket_count"}),
        "actual": grade.actual,
        "issues": [asdict(issue) for issue in grade.issues],
        "manual_checks": case.expected.checks,
        "model_call_count": len(model_calls),
        "tool_call_count": sum(len(trace.tool_calls) for trace in traces),
        "duration_ms": duration_ms,
        "usage": _sum_usage(model_calls),
        "turns": turns,
    }


async def evaluate_dev_cases(
    settings: Settings,
    case_set: DevCaseSet,
    *,
    demo_data: DemoData,
) -> dict[str, Any]:
    """顺序评测开发案例，并生成总体统计和逐条结果。

    Args:
        settings: 模型服务配置和本轮调用预算。
        case_set: 已与演示资料核对过的开发案例集。
        demo_data: 所有案例共用的演示资料快照。

    Returns:
        包含运行配置、资料版本、总体统计和全部案例记录的报告。
    """
    # 在发出第一条模型请求前记录本次配置，供后续复测核对。
    run_config = _build_run_config(settings)

    # 各案例共用一个 HTTP 客户端。会话由回放函数按案例新建
    records = []
    async with httpx.AsyncClient() as client:
        for case in case_set.cases:
            # 回放失败也会得到判分记录，保存后继续执行后面的案例
            replay = await run_dev_case(client, settings, case, demo_data=demo_data)
            grade = judge_dev_case(case, replay, demo_data=demo_data)
            records.append(_build_case_record(case, replay, grade))

    # 统计所有案例的通过与失败。方案正确率使用预期生成方案的案例作分母
    passed_count = sum(record["passed"] for record in records)
    proposal_cases = [
        record for record in records if record["expected"]["outcome"] == "PROPOSAL_READY"
    ]
    correct_proposal_count = sum(record["passed"] for record in proposal_cases)
    proposal_accuracy = (
        correct_proposal_count / len(proposal_cases) if proposal_cases else None
    )

    # 读取已记录的案例耗时。0 毫秒是有效值，只有 None 表示缺失
    case_durations = [
        record["duration_ms"]
        for record in records
        if record["duration_ms"] is not None
    ]

    # 检查是否每个案例都有耗时。缺少任一项时，总耗时保留为未知
    total_case_duration_ms = (
        round(sum(case_durations), 3)
        if len(case_durations) == len(records)
        else None
    )

    # 模型和资料版本帮助追溯报告。案例记录用于查看每一项差异
    return {
        "requested_model": settings.model_name,
        "data_version": case_set.data_version,
        "policy_version": demo_data.policies.policy_version,
        "run_config": run_config,
        "summary": {
            "case_count": len(records),
            "passed_count": passed_count,
            "failed_count": len(records) - passed_count,
            "proposal_case_count": len(proposal_cases),
            "correct_proposal_count": correct_proposal_count,
            "proposal_accuracy": proposal_accuracy,
            "total_case_duration_ms": total_case_duration_ms,
        },
        "cases": records,
    }


def _write_report(report: dict[str, Any], *, path: Path) -> None:
    """把一份完整评测报告写入已有目录。

    Args:
        report: 已整理为 JSON 兼容值的评测报告。
        path: 要保存的报告路径。同名报告会被本次结果替换。

    Raises:
        OSError: 创建临时文件、写入或替换目标文件失败。
        UnicodeError: 文本无法编码成 UTF-8。
        TypeError: 报告包含 JSON 无法编码的值。
        ValueError: 报告包含 JSON 不支持的数值。
    """
    # 先生成完整的 UTF-8 内容。序列化失败时让异常交给调用方处理
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    payload = text.encode("utf-8")
    temp_path: Path | None = None

    try:
        # 在目标目录写临时文件。写完并关闭后再替换报告，避免留下半份 JSON
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(payload)

        temp_path.replace(path)
    finally:
        # 替换失败时清理临时文件，原始的写入错误继续交给调用方
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)


def main() -> int:
    """从终端执行开发评测并保存完整报告。

    Returns:
        全部案例通过时返回 0。有案例失败、启动失败或保存失败时返回 1。
        用户中断时返回 130。
    """
    # 读取模型配置。校验失败时用固定提示，避免打印配置内容
    try:
        settings = Settings()
    except (ValidationError, OSError, UnicodeError):
        print("模型配置加载失败。可运行 python -m app.main 查看配置提示。", file=sys.stderr)
        return 1

    # 加载演示资料与案例。两者无法配套时在请求模型前停止
    try:
        demo_data = load_demo_data()
        case_set = load_dev_cases(demo_data)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1

    # 把评测开始时间写入文件名，便于保留和区分各次运行
    started_at = datetime.now(UTC)
    report_path = REPORT_DIR / f"m3_t15_baseline_{started_at:%Y%m%dT%H%M%S%fZ}.json"

    # 运行开发集。用户中断时结束本次运行
    try:
        report = asyncio.run(evaluate_dev_cases(settings, case_set, demo_data=demo_data))
    except KeyboardInterrupt:
        print("开发评测已中断。", file=sys.stderr)
        return 130

    # 先写入全部结果，再根据通过数返回退出码，让失败案例也可以查阅
    try:
        _write_report(report, path=report_path)
    except OSError as error:
        print(f"保存评测报告失败（{report_path}）：{error}", file=sys.stderr)
        return 1

    # 展示自动核对结果和报告位置。方案正确率缺少分母时显示不可用
    summary = report["summary"]
    print(f"自动核对 {summary['passed_count']}/{summary['case_count']} 条通过。")
    accuracy = summary["proposal_accuracy"]
    if accuracy is None:
        print("方案正确率不可用（无预期生成方案的案例）。")
    else:
        print(f"方案正确率 {accuracy:.1%}。")
    print(f"报告位置 {report_path}")
    return 1 if summary["failed_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())