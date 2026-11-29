import json
import asyncio

from app.agent.tools import execute_tool
from app.data.loader import POLICIES_FILE, PROJECT_ROOT, load_demo_data


# 每条用例依次保存编号、售后类型、查询文本和预期结果
# 命中用条款编号列表表示，无命中用工具错误码表示
POLICY_CASES = (
    ("return_standard", "RETURN", "退货申请条件是什么？", ["return_001"]),
    ("return_rephrased", "RETURN", "签收一周内还能退货吗？", ["return_001"]),
    ("return_short", "RETURN", "签收一周内能退吗？", ["return_001"]),
    (
        "logistics_rephrased",
        "LOGISTICS_EXCEPTION",
        "发货好几天了，运输记录一直没动静",
        ["logistics_001"],
    ),
    ("logistics_colloquial", "LOGISTICS_EXCEPTION", "包裹三天没动静", ["logistics_001"]),
    ("refund_progress", "LOGISTICS_EXCEPTION", "退款三天没动静", "NO_POLICY_MATCH"),
    ("logistics_under_return", "RETURN", "物流一直没有更新", "NO_POLICY_MATCH"),
    (
        "return_under_logistics",
        "LOGISTICS_EXCEPTION",
        "退货申请条件是什么？",
        "NO_POLICY_MATCH",
    ),
    ("unrelated", "RETURN", "天文学", "NO_POLICY_MATCH"),
)


async def main() -> int:
    """运行政策检索用例并保存核对记录。

    Returns:
        int: 全部用例通过时返回 0。有用例失败时返回 1。

    Raises:
        ValueError: 演示资料加载或校验失败。
        OSError: 无法写入核对记录。
    """
    # 所有用例共用一份快照。按条款编号保存应引用的原文和位置
    demo_data = load_demo_data()
    source_path = POLICIES_FILE.relative_to(PROJECT_ROOT).as_posix()
    sources = {
        clause.id: (clause.content, f"{source_path}#clauses[{index}].content")
        for index, clause in enumerate(demo_data.policies.clauses)
    }
    records = []

    for case_id, business_type, query, expected in POLICY_CASES:
        # 通过工具注册表查询政策，取得 Agent 实际能收到的结果
        result = await execute_tool(
            "search_policy",
            {"business_type": business_type, "query": query},
            current_user_id="user_a",
            demo_data=demo_data,
        )

        # 成功时取按相关度排列的条款编号。失败时保留错误码
        if result["ok"]:
            matches = result["data"]["matches"]
            actual: list[str] | str = [match["policy_clause_id"] for match in matches]
        else:
            matches = []
            actual = result["error"]["code"]

        # 逐条核对适用类型、版本、原文及位置。任何一项对不上都记为失败
        citations_match = all(
            match["business_type"] == business_type
            and match["policy_version"] == demo_data.policies.policy_version
            and (match["content"], match["source_location"])
            == sources.get(match["policy_clause_id"])
            for match in matches
        )

        # 保存查询、预期、实际结果和出处，方便定位失败用例。
        records.append({
            "id": case_id,
            "business_type": business_type,
            "query": query,
            "expected": expected,
            "actual": actual,
            "source_locations": [match["source_location"] for match in matches],
            "passed": actual == expected and citations_match,
        })

    # 用同一份 JSON 记录资料版本和本次运行的全部结果
    report = {
        "data_version": demo_data.data_version,
        "policy_version": demo_data.policies.policy_version,
        "cases": records,
    }
    report_path = PROJECT_ROOT / "evaluation" / "m2_t12_policy_checks.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    # 有失败时返回 1，便于终端或自动评测发现差异
    failed_count = sum(not record["passed"] for record in records)
    print(f"共检查 {len(records)} 条，失败 {failed_count} 条。")
    print(f"核对记录 {report_path}")
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))