"""
多笔订单时请用户选择.
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

from pydantic import ValidationError

from app.agent.tracing import TurnTrace


def main() -> int:
    """核对多笔候选订单场景的工具调用记录。

    Returns:
        候选查询成功且工具调用符合预期时返回 0。
        读取记录失败或调用不符合预期时返回 1。

    Raises:
        SystemExit: 命令行参数无效或用户请求帮助时，由 argparse 结束进程。
    """
    parser = ArgumentParser(description="核对多笔候选订单的查询记录。")
    parser.add_argument("trace_path", type=Path, help="本轮执行记录的 JSON 路径")
    args = parser.parse_args()
    
    # 将 JSON 解析为本轮执行记录。读取或校验失败时提示并退出
    try:
        trace = TurnTrace.model_validate_json(args.trace_path.read_bytes())
    except (OSError, ValidationError):
        print("执行记录不可读，或 JSON 格式与项目记录不符。", file=sys.stderr)
        return 1

    # 检查 CLI 是否正常完成本轮。本轮失败时结束核对
    if trace.status != "SUCCEEDED":
        print("本轮未正常完成。", file=sys.stderr)
        return 1

    # 标记本轮是否曾成功取得候选订单，供循环结束后判断
    has_successful_search = False
    for call in trace.tool_calls:
        # 用户尚未选择订单。发现详情查询请求时，判定提前选单
        if call.tool_name == "get_order":
            print("用户选择前出现了订单详情查询。", file=sys.stderr)
            return 1

        # 筛选条件只从候选查询的记录中读取，其他工具记录直接跳过
        if call.tool_name != "find_orders":
            continue

        # 读取候选查询的参数字段摘要。缺少有效摘要时结束核对
        fields = call.arguments_summary.get("fields")
        if not isinstance(fields, dict):
            print("候选查询记录缺少有效的参数摘要。", file=sys.stderr)
            return 1

        # 检查用户没给出的筛选条件。字段缺失或传 null 时，工具会跳过该条件
        if any(
            field_name in fields and fields[field_name] != {"type": "NoneType"}
            for field_name in ("order_id", "purchased_from", "purchased_to")
        ):
            print("候选查询自行指定了订单号或购买时间。", file=sys.stderr)
            return 1

        # 记下成功的候选查询，继续检查后续调用是否提前选单
        if call.status == "SUCCEEDED":
            has_successful_search = True

    # 至少需要一次成功的候选查询，才能确认候选来自工具
    if not has_successful_search:
        print("缺少成功的候选订单查询记录。", file=sys.stderr)
        return 1

    # 输出本轮编号，方便和终端答复对应
    print(f"候选查询记录核对通过。本轮标识 {trace.turn_id}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())