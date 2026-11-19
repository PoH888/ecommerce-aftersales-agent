from pathlib import Path
from typing import Any

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """读取并校验 Agent 运行所需的配置。"""

    # 集中声明配置来源和校验方式，供 BaseSettings 创建配置对象时使用
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False, # 忽略配置大小写
        extra="forbid", # 拒绝 .env 中未定义的配置项
        hide_input_in_errors=True,
    )

    # 保存实际请求的模型名称；清理后为空时拒绝创建配置对象
    model_name: str = Field(min_length=1)
    # 检查模型服务地址是否符合 HTTP 或 HTTPS 格式
    model_base_url: AnyHttpUrl
    # 保存模型访问凭证
    model_api_key: SecretStr = Field(min_length=1, repr=False)
    # 限制每轮模型调用次数：默认 6 次，配置只能在 1 至 6 次之间
    max_model_calls: int = Field(default=6, gt=0, le=6)
    # 限制每轮工具执行次数；默认 8 次，配置只能在 1 至 8 次之间
    max_tool_calls: int = Field(default=8, gt=0, le=8)
    # 限制每轮处理时长；默认 60 秒，配置只能在 1 至 60 秒之间
    max_turn_seconds: int = Field(default=60, gt=0, le=60)

                                              # 在 Pydantic 转换字段类型、检查 Field 约束之前执行
    @field_validator("model_name", "model_api_key", mode="before")
    @classmethod
    def strip_required_text(cls, value: Any) -> Any:
        """在字段类型校验前清理必填文本的首尾空白。
        
        Args:
            value: 从配置来源取得、尚未完成类型校验的字段原值。

        Returns:
            文本返回去掉首尾空白后的值；其他类型返回原值，交给后续字段校验处理。
        """

        if isinstance(value, str):
            return value.strip()

        return value


class DatabaseSettings(BaseSettings):
    """读取本地 PostgreSQL 的连接配置。

    Attributes:
        postgres_port: 演示库和测试库所在 PostgreSQL 服务的端口。
        demo_database_password: 演示库角色的登录密码。
        test_database_password: 测试库角色的登录密码。
    """
    # 从项目根目录读取数据库配置。字段名写错时拒绝加载，错误消息隐藏输入值
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env.database",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
        hide_input_in_errors=True,
    )

    # 两个库共用一个 PostgreSQL 服务。端口默认是 5432，校验范围是 1 到 65535
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    # 两个角色都需要非空密码。显示配置对象时隐藏这两个字段
    demo_database_password: SecretStr = Field(min_length=1, repr=False)
    test_database_password: SecretStr = Field(min_length=1, repr=False)