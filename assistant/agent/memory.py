"""Conversation memory, saved in SQLite.

- Messages: everything said in a chat, shown again when you reopen it.
- History for the model: only the last few messages (ASSISTANT_HISTORY_MESSAGES),
  shortened, so the prompt stays small and fast.
- State: small facts per conversation, such as the last task or document used
  (so "make it high priority" works) and an action waiting for confirmation.
- Tool-call log: every tool run with its arguments, result, success and time.
"""

import logging
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from assistant.db import now as db_now
from assistant.db import session_scope
from assistant.errors import AssistantError
from assistant.models import ChatMessage, Conversation, ToolCallLog

log = logging.getLogger(__name__)

NEW_CHAT_TITLE = "New chat"


class ConversationOut(BaseModel):
    """A conversation as the UI sees it (a plain copy of the database row)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    """One chat message as the UI sees it."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


def _title_from(text: str) -> str:
    """A chat title made from the first message (at most 50 characters)."""
    title = " ".join(text.split())
    return title if len(title) <= 50 else title[:47] + "..."


class ConversationStore:
    """Saves and loads conversations, messages, state and the tool-call log."""

    # ------------------------------------------------------------------ conversations

    def create(self, title: str = NEW_CHAT_TITLE) -> int:
        """Start a new, empty conversation and return its number."""
        with session_scope() as session:
            conversation = Conversation(title=title, state={}, created_at=db_now(), updated_at=db_now())
            session.add(conversation)
            session.flush()
            return conversation.id

    def exists(self, conversation_id: int) -> bool:
        """True if the conversation is still in the database."""
        with session_scope() as session:
            return session.get(Conversation, int(conversation_id)) is not None

    def list_conversations(self, limit: int = 30) -> list[ConversationOut]:
        """The most recently used conversations first."""
        with session_scope() as session:
            query = select(Conversation).order_by(Conversation.updated_at.desc(), Conversation.id.desc()).limit(limit)
            return [ConversationOut.model_validate(row) for row in session.scalars(query)]

    def rename(self, conversation_id: int, title: str) -> None:
        """Give a conversation a new title."""
        with session_scope() as session:
            conversation = self._get(session, conversation_id)
            conversation.title = _title_from(title) or NEW_CHAT_TITLE

    def delete(self, conversation_id: int) -> None:
        """Delete a conversation with all its messages."""
        with session_scope() as session:
            conversation = session.get(Conversation, int(conversation_id))
            if conversation is not None:
                session.delete(conversation)

    @staticmethod
    def _get(session: Any, conversation_id: int) -> Conversation:
        """The conversation row, or a clear error if it does not exist."""
        conversation = session.get(Conversation, int(conversation_id))
        if conversation is None:
            raise AssistantError(f"Conversation #{conversation_id} does not exist.")
        return conversation

    # ------------------------------------------------------------------ messages

    def add_message(self, conversation_id: int, role: str, content: str, meta: dict[str, Any] | None = None) -> MessageOut:
        """Save one message. The first user message also becomes the chat title."""
        with session_scope() as session:
            conversation = self._get(session, conversation_id)
            message = ChatMessage(
                conversation_id=conversation.id, role=role, content=content, meta=dict(meta or {}), created_at=db_now()
            )
            session.add(message)
            conversation.updated_at = db_now()
            if role == "user" and conversation.title == NEW_CHAT_TITLE:
                conversation.title = _title_from(content)
            session.flush()
            return MessageOut.model_validate(message)

    def messages(self, conversation_id: int) -> list[MessageOut]:
        """Every message of a conversation, oldest first (for showing the chat)."""
        with session_scope() as session:
            query = select(ChatMessage).where(ChatMessage.conversation_id == int(conversation_id)).order_by(ChatMessage.id)
            return [MessageOut.model_validate(row) for row in session.scalars(query)]

    def history_for_llm(self, conversation_id: int, limit: int, max_chars: int = 1200) -> list[dict[str, str]]:
        """The last `limit` messages as {"role", "content"}, each shortened to `max_chars`."""
        if limit <= 0:
            return []
        with session_scope() as session:
            query = (
                select(ChatMessage)
                .where(ChatMessage.conversation_id == int(conversation_id))
                .where(ChatMessage.role.in_(("user", "assistant")))
                .order_by(ChatMessage.id.desc())
                .limit(limit)
            )
            rows = list(session.scalars(query))
        history = []
        for row in reversed(rows):
            content = row.content if len(row.content) <= max_chars else row.content[:max_chars] + " [...]"
            history.append({"role": row.role, "content": content})
        return history

    # ------------------------------------------------------------------ state

    def get_state(self, conversation_id: int) -> dict[str, Any]:
        """A copy of the conversation's small facts (last task, pending action...)."""
        with session_scope() as session:
            conversation = self._get(session, conversation_id)
            return dict(conversation.state or {})

    def set_state(self, conversation_id: int, state: dict[str, Any]) -> None:
        """Save the conversation's small facts."""
        with session_scope() as session:
            conversation = self._get(session, conversation_id)
            conversation.state = dict(state)  # a new dict, so SQLAlchemy notices the change

    # ------------------------------------------------------------------ tool log

    def log_tool_call(
        self,
        conversation_id: int | None,
        tool_name: str,
        arguments: dict[str, Any],
        result: str,
        ok: bool,
        duration_ms: int,
    ) -> None:
        """Record one tool run (shown on the System page)."""
        try:
            with session_scope() as session:
                session.add(
                    ToolCallLog(
                        conversation_id=conversation_id,
                        tool_name=tool_name,
                        arguments=dict(arguments),
                        result=result[:4000],
                        ok=ok,
                        duration_ms=duration_ms,
                        created_at=db_now(),
                    )
                )
        except Exception:  # logging must never break a reply
            log.exception("Could not save the tool-call log")

    def recent_tool_calls(self, limit: int = 50) -> list[dict[str, Any]]:
        """The latest tool runs, newest first, ready to show in a table."""
        with session_scope() as session:
            query = select(ToolCallLog).order_by(ToolCallLog.id.desc()).limit(limit)
            return [
                {
                    "time": row.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "tool": row.tool_name,
                    "ok": row.ok,
                    "ms": row.duration_ms,
                    "arguments": row.arguments,
                    "result": row.result[:200],
                }
                for row in session.scalars(query)
            ]
