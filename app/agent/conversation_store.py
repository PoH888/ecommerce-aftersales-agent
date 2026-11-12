from app.agent.conversation import ConversationState


class ConversationNotFoundError(LookupError):
    """表示当前用户找不到可访问的会话。"""

class InMemoryConversationStore:
    """在当前进程中创建会话，并按用户归属读取会话。

    Attributes:
        _conversations: 按会话编号索引状态对象，供后续轮次查找。
    """
    def __init__(self) -> None:
        """为当前存储实例初始化空索引。"""
        self._conversations: dict[str, ConversationState] = {}

    def create(self, *, current_user_id: str) -> ConversationState:
        """为当前用户创建并保存一段会话。

        Args:
            current_user_id: 程序确认的用户编号，作为新会话的归属。

        Returns:
            已保存的会话状态。调用方可用其中的会话编号继续对话。

        Raises:
            ValueError: 当前用户编号为空或只包含空白字符。
        """
        # 先创建完整状态。创建失败时直接传递异常，索引中不会留下记录
        conversation = ConversationState.create(current_user_id)

        # 按会话编号保存原对象，供同一会话的后续轮次取回
        self._conversations[conversation.conversation_id] = conversation
        return conversation

    def get(
        self,
        conversation_id: str,
        *,
        current_user_id: str,
    ) -> ConversationState:
        """读取当前用户有权访问的会话状态。

        Args:
            conversation_id: 要继续处理的会话编号。
            current_user_id: 程序确认的用户编号，用于核对会话归属。

        Returns:
            内存中的原会话状态对象，供当前用户继续对话。

        Raises:
            ConversationNotFoundError: 会话编号未知或归属与当前用户不符。
        """
        # 按编号定位要继续的会话。查不到时得到 None
        conversation = self._conversations.get(conversation_id)

        # 查会话是否存在且属于当前用户
        if conversation is None or conversation.user_id != current_user_id:
            raise ConversationNotFoundError("找不到可访问的会话。")

        return conversation