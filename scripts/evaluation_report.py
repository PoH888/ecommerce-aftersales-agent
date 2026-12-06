"""开发评测与落库验收共用的报告函数。"""

import json
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.agent.tracing import ModelCallTrace


def sum_usage(model_calls: list[ModelCallTrace]) -> dict[str, int | None]:
    """任意调用缺少该项用量时，将总量保留为未知。"""
    totals: dict[str, int | None] = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        values = [getattr(call.usage, field, None) for call in model_calls]
        known_values = [value for value in values if value is not None]
        totals[field] = sum(known_values) if values and len(known_values) == len(values) else None
    return totals


def write_report(report: dict[str, Any], *, path: Path) -> None:
    """写入并替换报告文件，写入失败时保留原报告。"""
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp_path = path.with_name(f".{path.stem}.{uuid4().hex}.tmp")
    created = False
    try:
        # 独占创建使目录拒绝写入时立即失败，避免临时文件辅助函数在 Windows 上反复试名。
        with temp_path.open("xb") as temp_file:
            created = True
            temp_file.write(content.encode("utf-8"))
        temp_path.replace(path)
    finally:
        if created:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)
