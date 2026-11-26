import asyncio
from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime
import json
from typing import Any

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from app.config import DatabaseSettings
from app.db import DatabaseTarget, create_db_engine, create_session_factory
from app.services.ticket_query_service import (
    get_submission_result,
    get_user_ticket,
    list_user_tickets,
)
from scripts.run_agent import DEMO_USER_ID


def _json_default(value: Any) -> str:
    """将查询结果中的时间转换为 JSON 可以保存的文本。

    Args:
        value: JSON 编码器不能直接处理的字段值。

    Returns:
        datetime 对应的 ISO 格式时间文本，保留原有时区。

    Raises:
        TypeError: 字段不是本入口支持转换的时间类型。
    """
    # 为展示数据库返回的创建时间，将 datetime 转换为文本
    if isinstance(value, datetime):
        return value.isoformat()

    # 为暴露未约定的返回类型，遇到其他对象时直接报错
    raise TypeError("查询结果包含不支持的 JSON 类型。")


async def _run_query(
    *,
    target: DatabaseTarget,
    ticket_id: str | None,
    proposal_id: str | None,
) -> dict[str, Any]:
    """连接指定数据库，执行一种工单查询。

    Args:
        target: demo 表示演示库，test 表示测试库。
        ticket_id: 要查看的工单编号，未选择详情查询时为 None。
        proposal_id: 要核查的原方案编号，未选择结果核查时为 None。
            两个编号都为 None 时查询列表。
            命令行解析器保证两种编号不会同时提供。

    Returns:
        包含 status 和业务数据的结果字典。
        列表使用 tickets 字段，详情使用 ticket 字段。
        原方案核查沿用提交结果查询服务的返回结构。

    Raises:
        ValidationError: 本地数据库配置不符合要求。
        ValueError: 查询编号或演示用户编号无效。
        SQLAlchemyError: 数据库连接、查询或事务结束失败。
        OSError: 数据库连接发生系统错误或超时。
    """
    # 为连接明确选择的数据库，只读取已有数据库配置
    # engine 管理本次入口使用的数据库连接池
    engine = create_db_engine(DatabaseSettings(), target=target)

    try:
        # 为复用已有查询服务，创建绑定到目标数据库的会话工厂
        # session_factory 由服务用于创建各自独立的查询事务
        session_factory = create_session_factory(engine)

        if ticket_id is not None:
            # 为查看指定申请，按工单编号和固定演示账号查询详情
            # ticket 为 None 时，表示没有当前用户可访问的匹配工单
            ticket = await get_user_ticket(
                session_factory,
                current_user_id=DEMO_USER_ID,
                ticket_id=ticket_id,
            )
            return {
                # FOUND 表示本次查询命中，不代表新创建了一张工单
                "status": "FOUND" if ticket is not None else "NOT_FOUND",
                # 将工单信息转换为字典，时间稍后统一编码
                "ticket": asdict(ticket) if ticket is not None else None,
                "message": (
                    "已查到原工单。"
                    if ticket is not None
                    else "未找到当前用户可访问的工单。"
                ),
            }

        if proposal_id is not None:
            # 为核实响应丢失后的实际结果，沿原方案查询成功关联
            # result 保留已提交、未找到和查询失败三种业务结论
            result = await get_submission_result(
                session_factory,
                current_user_id=DEMO_USER_ID,
                proposal_id=proposal_id,
            )
            return asdict(result)

        # 两个编号都未提供时，表示解析器接受了列表查询
        # tickets 保存当前用户按时间排序的历史工单
        tickets = await list_user_tickets(
            session_factory,
            current_user_id=DEMO_USER_ID,
        )
        return {
            "status": "FOUND" if tickets else "NOT_FOUND",
            "tickets": [asdict(ticket) for ticket in tickets],
            "message": (
                f"已查询到 {len(tickets)} 张工单。"
                if tickets
                else "当前用户暂无工单。"
            ),
        }
    finally:
        # 为释放数据库连接，成功返回和异常退出时都关闭本次连接池
        await engine.dispose()


def main() -> int:
    """解析命令行参数，输出当前演示用户的查询结果。

    Returns:
        查询完成时返回 0，未找到记录也属于正常完成。
        配置不可用或查询失败时返回 1。

    Raises:
        SystemExit: 参数缺失、查询方式冲突或编号为空白。
        TypeError: 查询结果包含不支持的 JSON 类型。
    """
    # 为明确本次查询用途，要求用户选择数据库和一种查询方式
    # parser 负责拒绝缺失参数和相互冲突的查询方式
    parser = ArgumentParser(description="查询当前演示用户的历史工单。")
    parser.add_argument(
        "--target",
        choices=("demo", "test"),
        required=True,
        help="demo 使用演示库，test 使用测试库。",
    )

    # 为避免同时执行多种查询，将三个入口设置为互斥且必须选择一个
    # modes 保存这一组查询参数的约束
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--list",
        action="store_true",
        help="查询当前用户的工单列表。",
    )
    modes.add_argument(
        "--ticket-id",
        help="查询指定工单的详情。",
    )
    modes.add_argument(
        "--proposal-id",
        help="按原方案核查提交结果。",
    )
    args = parser.parse_args()

    # 为避免复制编号时带入空格，清理工单编号的首尾空白
    if args.ticket_id is not None:
        args.ticket_id = args.ticket_id.strip()
        if not args.ticket_id:
            parser.error("工单编号不能为空。")

    # 为明确原方案核查目标，按同样规则清理并检查方案编号
    if args.proposal_id is not None:
        args.proposal_id = args.proposal_id.strip()
        if not args.proposal_id:
            parser.error("方案编号不能为空。")

    try:
        # 为运行异步数据库查询，在命令行入口启动事件循环
        # result 保存最终需要展示的查询结论
        result = asyncio.run(
            _run_query(
                target=args.target,
                ticket_id=args.ticket_id,
                proposal_id=args.proposal_id,
            )
        )
    except ValidationError:
        # 数据库配置无效时返回查询失败，不输出可能包含敏感输入的异常原文
        result = {
            "status": "QUERY_FAILED",
            "message": "数据库配置不可用，请检查本地配置。",
        }
    except (SQLAlchemyError, OSError):
        # 数据库连接、查询或超时失败时，明确说明结果尚未核实
        result = {
            "status": "QUERY_FAILED",
            "message": "工单查询暂不可用，请稍后重试查询。",
        }

    # 为让用户确认正在查看谁的记录，在输出中标明固定演示账号
    result["current_user_id"] = DEMO_USER_ID

    # 为便于查看完整字段，输出带缩进的 JSON，时间由专用函数转换
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
    )

    # 查询失败返回非零退出码，未找到记录仍表示查询正常完成
    return 1 if result["status"] == "QUERY_FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())