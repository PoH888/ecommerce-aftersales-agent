"""
订单不可查询时正常结束.
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

from pydantic import ValidationError

from app.agent.tracing import TurnTrace, summarize_tool_arguments


MISSING_ORDER_ID = "order_a_999"


def main() -> int:
    """核对订单不可查询时，Agent 是否收到业务错误并完成答复。

    Returns:
        工具返回预期错误且本轮正常结束时返回 0。
        记录读取失败或证据不符时返回 1。

    Raises:
        SystemExit: 命令行参数无效或用户请求帮助时，由 argparse 结束进程。
    """
    # 将本轮记录路径转换为 Path，供后续读取
    parser = ArgumentParser(description="核对订单不可查询的执行记录。")
    parser.add_argument("trace_path", type=Path, help="本轮执行记录的 JSON 路径")
    args = parser.parse_args()

    # 将 JSON 解析为本轮执行记录。读取或字段校验失败时提示并退出
    try:
        trace = TurnTrace.model_validate_json(args.trace_path.read_bytes())
    except (OSError, ValidationError):
        print("执行记录不可读，或 JSON 格式与项目记录不符。", file=sys.stderr)
        return 1

    # 检查本轮是否正常结束。执行失败或缺少模型记录时结束核对
    if trace.status != "SUCCEEDED" or not trace.model_calls:
        print("本轮未正常完成，或缺少模型调用记录。", file=sys.stderr)
        return 1

    # 取最后一次模型请求。请求失败或仍在调用工具时，判定答复未完成
    final_call = trace.model_calls[-1]
    if final_call.status != "SUCCEEDED" or final_call.tool_call_count != 0:
        print("最后一次模型请求未完成答复环节。", file=sys.stderr)
        return 1

    # 按日志使用的规则生成参数摘要，供后续核对实际查询的订单号。
    expected_arguments = summarize_tool_arguments(
        "get_order", {"order_id": MISSING_ORDER_ID}
    )

    # 检查指定订单是否在最终答复前返回了预期业务错误
    has_expected_error = any(
        call.tool_name == "get_order"
        and call.arguments_summary == expected_arguments
        and call.status == "BUSINESS_ERROR"
        and call.error_code == "ORDER_UNAVAILABLE"
        and call.model_call_number is not None
        and call.model_call_number < final_call.call_number
        for call in trace.tool_calls
    )

    # 缺少匹配记录时判定失败，便于排查工具选择、订单号或错误码
    if not has_expected_error:
        print("缺少指定订单返回 ORDER_UNAVAILABLE 的记录。", file=sys.stderr)
        return 1

    # 输出本轮编号，方便将工具错误和终端答复对应起来
    print(f"订单不可查询记录核对通过。本轮标识 {trace.turn_id}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())