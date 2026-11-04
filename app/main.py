import sys

from pydantic import ValidationError

from app.config import Settings


# 保存允许展示的配置名和修改要求，避免直接输出异常中的原始内容
CONFIG_HINTS = {
    "model_name": ("MODEL_NAME", "必须为非空文本。"),
    "model_base_url": ("MODEL_BASE_URL", "必须为有效的 HTTP 或 HTTPS 地址。"),
    "model_api_key": ("MODEL_API_KEY", "必须填写非空凭据。"),
    "max_model_calls": ("MAX_MODEL_CALLS", "必须为 1 至 6 的整数。"),
    "max_tool_calls": ("MAX_TOOL_CALLS", "必须为 1 至 8 的整数。"),
    "max_turn_seconds": ("MAX_TURN_SECONDS", "必须为 1 至 60 的整数。"),
}

def main() -> int:
    """检查启动配置，并向终端报告检查结果。
    
    Returns:
        配置检查通过时返回 0；配置校验或文件读取失败时返回 1。
    """
    try:
        Settings()
    except ValidationError as error:
        print("启动失败，请修改以下配置：", file=sys.stderr)

        # 提取字段位置和错误类型
        for issue in error.errors(
            include_input=False,      # 不包含用户填写的原始值
            include_context=False,    # 不包含错误的附加上下文
            include_url=False,        # 不包含错误说明链接
        ):
            # 获取出错字段
            field_name = issue["loc"][0] if issue["loc"] else None
            field_hint = CONFIG_HINTS.get(field_name)

            # 检查出错字段是否在允许展示的清单内，不在时使用固定提示
            if field_hint is None:
                print(
                    "存在未定义的配置项，请检查 .env 中的字段名。",
                    file=sys.stderr,
                )
                continue

            # 取出安全的配置名称和修改要求
            config_name, requirement = field_hint

            # 检查该字段是否缺失
            if issue["type"] == "missing":
                print(f"{config_name}：缺少必填配置。", file=sys.stderr)
            else:
                print(f"{config_name}：{requirement}", file=sys.stderr)

        return 1
    except (OSError, UnicodeError):
        print(
            "启动失败：无法读取配置文件，请检查文件权限和 UTF-8 编码。",
            file=sys.stderr,
        )
        return 1

    print("启动成功：配置检查通过。")
    return 0

if __name__ == "__main__":
    # 将 main 的返回值转换成进程退出码，交给终端判断执行结果
    raise SystemExit(main())