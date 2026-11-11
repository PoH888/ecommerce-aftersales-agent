"""
明确订单号查询。
"""

import sys
from argparse import ArgumentParser # 让程序能够从命令行接收参数。
from pathlib import Path

from pydantic import ValidationError

from app.agent.tracing import TurnTrace, summarize_tool_arguments


ORDER_ID = "order_a_001"


def main() -> int:
    """核对一轮明确订单查询的执行记录。

    Returns:
        查询证据齐全时返回 0。记录读取失败或证据不符时返回 1。

    Raises:
        SystemExit: 命令行参数无效或用户请求帮助时，由 argparse 结束进程。
    """
    # 将命令行传入的记录路径转换为 Path，供后续读取
    parser = ArgumentParser(description="核对明确订单的查询记录。")
    parser.add_argument("trace_path", type=Path, help="本轮执行记录的 JSON 路径")
    args = parser.parse_args()

    # 将 JSON 解析为本轮执行记录。文件读取或字段校验失败时提示并退出
    try:
        trace = TurnTrace.model_validate_json(args.trace_path.read_bytes())
    except (OSError, ValidationError):
        print("执行记录不可读，或 JSON 格式与项目记录不符。", file=sys.stderr) 
        return 1
    
    # 检查本轮状态和模型记录。本轮未成功或缺少模型请求时结束核对
    if trace.status != "SUCCEEDED" or not trace.model_calls:
        print("本轮未正常完成，或缺少模型调用记录。", file=sys.stderr)
        return 1

    # 检查最后一次模型请求。请求失败或仍有工具调用时，判定答复环节未完成
    final_call = trace.model_calls[-1]
    if final_call.status != "SUCCEEDED" or final_call.tool_call_count != 0:
        print("最后一次模型请求未完成答复环节。", file=sys.stderr)
        return 1

    # 按日志使用的规则生成预期参数摘要，以便核对实际查询的订单号
    expected_arguments = summarize_tool_arguments(
        "get_order", {"order_id": ORDER_ID}
    )

    # 检查工具名、查询结果和参数摘要。匹配的调用必须早于最终答复
    has_matching_call = any(
        call.tool_name == "get_order"
        and call.status == "SUCCEEDED"
        and call.arguments_summary == expected_arguments
        and call.model_call_number is not None
        and call.model_call_number < final_call.call_number
        for call in trace.tool_calls
    )

    # 缺少成功查询的证据时返回失败，便于定位工具选择或参数问题
    if not has_matching_call:
        print("缺少最终答复前成功查询指定订单的记录。", file=sys.stderr)
        return 1

    # 输出本轮编号和已核对的订单号，供验收记录引用
    print(f"记录核对通过。本轮标识 {trace.turn_id}，查询订单 {ORDER_ID}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())