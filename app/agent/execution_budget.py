from asyncio import get_running_loop
from dataclasses import dataclass, field
from typing import Self

from app.config import Settings


class TurnLimitError(RuntimeError):
    """表示本轮达到执行上限，或触发重复调用的停止条件。"""


@dataclass
class TurnBudget:
    """保存一轮共用的执行预算，各阶段传递同一个对象。

    Attributes:
        max_model_calls: 本轮最多允许的模型请求次数。
        max_tool_calls: 本轮最多允许的业务工具执行次数。
        deadline: 使用事件循环时钟表示的整轮截止点。
        model_calls_used: 已开始的模型请求次数，包括失败的尝试。
        tool_calls_used: 已开始的业务工具调用次数，包括失败的尝试。
    """

    max_model_calls: int
    max_tool_calls: int
    deadline: float
    model_calls_used: int = field(default=0, init=False)
    tool_calls_used: int = field(default=0, init=False)

    @classmethod
    def create(cls, settings: Settings) -> Self:
        """在本轮入口根据配置创建一次预算。

        Args:
            settings: 已校验的模型次数、工具次数和整轮时限配置。

        Returns:
            初始计数为零、截止点已经固定的预算对象。

        Raises:
            RuntimeError: 当前没有正在运行的事件循环。
        """
        return cls(
            max_model_calls=settings.max_model_calls,
            max_tool_calls=settings.max_tool_calls,
            deadline=get_running_loop().time() + settings.max_turn_seconds,
        )

    @property
    def remaining_model_calls(self) -> int:
        """读取本轮剩余的模型请求次数。

        Returns:
            允许继续发起的模型请求次数。
        """
        return self.max_model_calls - self.model_calls_used

    @property
    def remaining_tool_calls(self) -> int:
        """读取本轮剩余的业务工具调用次数。

        Returns:
            允许继续执行的业务工具次数。
        """
        return self.max_tool_calls - self.tool_calls_used

    def check_deadline(self) -> None:
        """检查本轮是否已经到达截止点。

        Raises:
            TurnLimitError: 当前时刻已经达到或超过整轮截止点。
        """
        if get_running_loop().time() >= self.deadline:
            raise TurnLimitError("本轮处理时间已用尽。")

    def take_model_call(self) -> int:
        """在发起模型请求前占用一次额度。

        Returns:
            本轮模型请求序号，从1开始，可用于执行记录。

        Raises:
            TurnLimitError: 整轮已经超时，或模型请求额度已用尽。
        """
        self.check_deadline()
        if self.remaining_model_calls <= 0:
            raise TurnLimitError("本轮模型调用次数已用尽。")

        # 在请求前计数，失败的请求也消耗额度，不能无限重试。
        self.model_calls_used += 1
        return self.model_calls_used

    def take_tool_call(self) -> int:
        """在执行业务工具前占用一次额度。

        Returns:
            本轮业务工具执行序号，从1开始，可用于执行记录。

        Raises:
            TurnLimitError: 整轮已经超时，或业务工具额度已用尽。
        """
        self.check_deadline()
        if self.remaining_tool_calls <= 0:
            raise TurnLimitError("本轮工具调用次数已用尽。")

        self.tool_calls_used += 1
        return self.tool_calls_used