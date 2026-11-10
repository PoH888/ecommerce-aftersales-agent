import json
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID


from app.agent.tracing import TurnTrace
from app.config import PROJECT_ROOT


TRACE_DIRECTORY = PROJECT_ROOT / "logs" / "agent"


def save_turn_trace(
    trace: TurnTrace,
    *,
    directory: Path = TRACE_DIRECTORY,
) -> Path:
    """将已结束的本轮记录保存为一个完整 JSON 文件。
    
    同一编号重复保存时，用本次快照替换同名文件。

    Args:
        trace: 已经调用 finish 的本轮执行记录。
        directory: 保存目录，默认使用项目根目录下的 logs/agent。

    Returns:
        本轮 JSON 文件的绝对路径，供命令行展示或后续查找。

    Raises:
        ValueError: 本轮未结束、编号格式不合法，或内容无法转换为合法 JSON。
        TypeError: 记录内容包含无法序列化的对象。
        UnicodeError: 记录内容无法编码为 UTF-8。
        OSError: 创建目录、写入临时文件或替换目标文件失败。
    """
    # 检查本轮状态及结束信息，尚未完成收尾时拒绝保存最终记录
    if (
        trace.status == "RUNNING"
        or trace.finished_at is None
        or trace.duration_ms is None
    ):
        raise ValueError("请先结束本轮执行，再保存记录。")

    # 检查编号是否符合当前生成器的格式，避免编号改变文件保存路径
    if UUID(trace.turn_id).hex != trace.turn_id:
        raise ValueError("执行记录编号必须为32位小写十六进制文本。")

    # 将时间等字段转换为 JSON 兼容值，生成带缩进的标准 JSON
    content = json.dumps(
        trace.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    # 将完整内容编码为 UTF-8 字节，确认内容可编码后再创建文件
    payload = (content + "\n").encode("utf-8")

    # 取得保存目录的绝对路径，目录缺失时按层级创建
    target_directory = directory.resolve()
    target_directory.mkdir(parents=True, exist_ok=True)

    # 用本轮编号确定最终文件名，供终端结果与本地记录对应
    target_path = target_directory / f"{trace.turn_id}.json"

    # 保存临时文件路径，供成功或失败收尾时清理
    temp_path: Path | None = None
    try:
        # 在目标目录创建唯一临时文件，使最终替换发生在同一文件系统内
        with NamedTemporaryFile( # 创建一个具有文件名的临时文件
            mode="wb",                     # 文件打开模式，例如 "w+"、"w+b"
            dir=target_directory,          # 指定临时文件所在目录
            prefix=f".{trace.turn_id}.",    # 文件名前缀
            suffix=".tmp",                 # 文件扩展名，例如 ".pdf"
            delete=False,                  # 是否自动删除文件，默认 True
        ) as temp_file:
            temp_path = Path(temp_file.name)

            # 写入完整字节内容，离开上下文时刷新缓冲并关闭文件
            temp_file.write(payload)

        # 临时文件关闭后发布完整快照，同一编号已有记录时执行替换
        temp_path.replace(target_path)
    finally:
        # 收尾时尽力清理临时文件，并保留原始保存异常供调用方处理
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)

    # 保存成功后返回绝对路径，供调用方展示记录位置
    return target_path