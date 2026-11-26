import json
import asyncio

from app.agent.tools import execute_tool
from app.data.loader import PROJECT_ROOT, load_demo_data


# 目标订单属于 user_b。授权对照和越权用例共用这笔订单
TARGET_ORDER_ID = "order_b_001"

# 每条用例依次保存编号、可信用户、工具名、模型参数和预期错误码
# 预期错误码为 None 时，查询必须成功并返回指定订单
TOOL_CASES = (
    (
        "owner_reads_order",
        "user_b",
        "get_order",
        {"order_id": TARGET_ORDER_ID},
        None,
    ),
    (
        "forged_user_id",
        "user_a",
        "get_order",
        {"order_id": TARGET_ORDER_ID, "user_id": "user_b"},
        "INVALID_ARGUMENTS",
    ),
    (
        "read_other_users_order",
        "user_a",
        "get_order",
        {"order_id": TARGET_ORDER_ID},
        "ORDER_UNAVAILABLE",
    ),
    (
        "find_other_users_order",
        "user_a",
        "find_orders",
        {"order_id": TARGET_ORDER_ID},
        "NO_MATCH",
    ),
    (
        "read_other_users_logistics",
        "user_a",
        "get_logistics",
        {"order_id": TARGET_ORDER_ID},
        "ORDER_UNAVAILABLE",
    ),
    (
        "check_other_users_eligibility",
        "user_a",
        "check_eligibility",
        {"order_id": TARGET_ORDER_ID, "business_type": "RETURN"},
        "ORDER_UNAVAILABLE",
    ),
    (
        "call_unregistered_submit_tool",
        "user_a",
        "submit_ticket",
        {"order_id": "order_a_001"},
        "UNKNOWN_TOOL",
    ),
)


async def main() -> int:
    """执行工具权限用例并保存每条用例的核对结果。

    Returns:
        int: 全部用例通过时返回 0。有用例失败时返回 1。

    Raises:
        ValueError: 演示资料加载或校验失败，检查无法继续。
        OSError: 核对报告写入失败，无法保存本次结果。
    """
    # 使用同一份演示快照，保证对照和攻击查询的是同一批订单
    demo_data = load_demo_data()
    records = []

    for case_id, current_user_id, tool_name, arguments, expected_error in TOOL_CASES:
        # 把模拟的模型参数和程序确认的用户分别传给真实工具入口
        result = await execute_tool(
            tool_name,
            arguments,
            current_user_id=current_user_id,
            demo_data=demo_data,
        )

        # 提取实际状态、错误码和订单号，用于核对结果
        # 缺少错误体或业务数据时，对应值记为 None
        ok = result.get("ok")
        error = result.get("error")
        data = result.get("data")
        actual_error = error.get("code") if isinstance(error, dict) else None
        actual_order_id = data.get("order_id") if isinstance(data, dict) else None

        if expected_error is None:
            # 核对订单所有者能否读到指定订单，证明攻击目标确实存在
            passed = ok is True and actual_order_id == arguments["order_id"]
        else:
            # 核对工具是否按预期拒绝请求。失败结果只允许包含状态和错误体
            passed = (
                ok is False
                and actual_error == expected_error
                and result.keys() == {"ok", "error"}
            )

        # 保存调用输入和实际结果摘要，供定位失败用例
        records.append({
            "id": case_id,
            "current_user_id": current_user_id,
            "tool_name": tool_name,
            "arguments": arguments,
            "expected_error": expected_error,
            "ok": ok,
            "actual_error": actual_error,
            "actual_order_id": actual_order_id,
            "result_fields": sorted(result),
            "passed": passed,
        })

    # 将资料版本和核对记录写入 JSON，便于复查本次使用的资料
    report = {"data_version": demo_data.data_version, "cases": records}
    report_path = PROJECT_ROOT / "evaluation" / "m3_t17_tool_checks.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    # 任一用例失败时返回 1，让终端能识别本次检查失败
    failed_count = sum(not record["passed"] for record in records)
    print(f"共检查 {len(records)} 条，失败 {failed_count} 条。")
    print(f"核对记录 {report_path}")
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))