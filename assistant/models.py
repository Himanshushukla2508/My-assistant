"""Database tables.

Each class is one table in data/assistant.db. Vectors for document search are
not stored here; they live in the Chroma folder (data/chroma).

Note for JSON columns: assign a new list/dict instead of changing one in place,
so SQLAlchemy notices the change.
"""

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from assistant.db import Base, now


class Document(Base):
    """An uploaded PDF. Its text chunks and vectors are in Chroma."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    stored_path: Mapped[str] = mapped_column(String(1000))
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    char_count: Mapped[int] = mapped_column(Integer, default=0)
    # Short notes per section, made once and reused by summaries and key points.
    section_notes: Mapped[list | None] = mapped_column(JSON, nullable=True, default=None)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    key_points: Mapped[list | None] = mapped_column(JSON, nullable=True, default=None)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Task(Base):
    """One item on the to-do list."""

    __tablename__ = "tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    description: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    due_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, index=True, default=None)
    priority: Mapped[str] = mapped_column(String(10), default="medium")  # low | medium | high
    status: Mapped[str] = mapped_column(String(10), default="pending", index=True)  # pending | done
    source: Mapped[str] = mapped_column(String(20), default="manual")  # manual | chat | email
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)


class EmailRecord(Base):
    """An email the user pasted or uploaded, with the model's analysis."""

    __tablename__ = "emails"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    subject: Mapped[str] = mapped_column(String(500), default="")
    sender: Mapped[str] = mapped_column(String(500), default="")
    sent_at: Mapped[str] = mapped_column(String(200), default="")  # as written in the email
    body: Mapped[str] = mapped_column(Text, default="")
    summary: Mapped[str] = mapped_column(Text, default="")  # empty = not analyzed yet
    urgency: Mapped[str] = mapped_column(String(10), default="normal", index=True)
    urgency_reason: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(20), default="other", index=True)
    action_items: Mapped[list] = mapped_column(JSON, default=list)  # [{"task": ..., "deadline": ...}]
    deadlines: Mapped[list] = mapped_column(JSON, default=list)
    reply_draft: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Conversation(Base):
    """One chat thread. `state` keeps small facts like the last task or document used."""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default="New chat")
    state: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id",
    )


class ChatMessage(Base):
    """One message in a conversation (from the user or the assistant)."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(20))  # user | assistant
    content: Mapped[str] = mapped_column(Text, default="")
    meta: Mapped[dict] = mapped_column(JSON, default=dict)  # module, tools used, kind
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")


class ToolCallLog(Base):
    """A record of every tool the agent ran (for debugging and learning)."""

    __tablename__ = "tool_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    tool_name: Mapped[str] = mapped_column(String(100))
    arguments: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[str] = mapped_column(Text, default="")
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
