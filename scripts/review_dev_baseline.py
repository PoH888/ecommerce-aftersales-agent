import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _print_failed_case(case: dict[str, Any]) -> None:
    """展示一条失败案例的判分差异和逐轮证据。

    Args:
        case: 基线报告中的失败案例，包含判分问题和已经执行的轮次。
    """
    # 用案例编号和名称标记证据，方便回到原报告核对
    print(f"\n{case['id']} · {case['name']}")

    # 展示每个判分项的差异，并标出发现差异的轮次
    for issue in case["issues"]:
        print(f"第 {issue['turn_number']} 轮 · {issue['field']} · {issue['detail']}")

    # 对照用户原文、答复和待补字段，确定流程停在哪一步
    for turn in case["turns"]:
        trace = turn["trace"]
        print(f"第 {turn['number']} 轮 · 用户「{turn['user_message']}」")
        print(f"答复 · {turn['reply']}")
        print(
            f"待补字段 {turn['missing_fields']} · "
            f"售后状态 {trace['aftersales_status']}"
        )

        # 检查本轮的模型请求。请求失败时展示异常类型
        for call in trace["model_calls"]:
            if call["status"] == "FAILED":
                print(f"模型请求失败 · {call['error_type']}")

        # 展示工具状态、业务错误码和异常类型，供复盘时定位调用结果
        for call in trace["tool_calls"]:
            print(
                f"工具 {call['tool_name']} · {call['status']} · "
                f"错误码 {call['error_code']} · 异常 {call['error_type']}"
            )


def main() -> int:
    """读取指定的开发基线，输出其中的失败案例。

    Returns:
        成功读取并展示结果时返回 0，文件无法读取或解析时返回 1。
    """
    # 接收明确的报告路径，让每次复盘都能回到同一份证据
    parser = argparse.ArgumentParser(description="查看开发基线中的失败案例。")
    parser.add_argument("report_path", type=Path, help="已保存的基线 JSON 路径")
    args = parser.parse_args()

    # 把 UTF-8 文本转换成报告字典。读取或解析失败时提示检查文件
    try:
        report = json.loads(args.report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        print("读取基线报告失败，请检查路径、编码和 JSON 格式。", file=sys.stderr)
        return 1

    # 按原报告的判分筛出失败案例，逐条查看证据
    cases = report["cases"]
    failed_cases = [case for case in cases if not case["passed"]]
    print(f"失败案例 {len(failed_cases)}/{len(cases)} 条。")
    for case in failed_cases:
        _print_failed_case(case)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())