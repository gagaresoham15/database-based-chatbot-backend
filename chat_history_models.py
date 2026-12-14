"""SQLAlchemy ORM models and timezone-aware timestamp helpers for chat_history_db."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import Boolean, DateTime, Enum, ForeignKey, Index, Integer, String, Text, BigInteger
from sqlalchemy.dialects.mysql import DATETIME as MYSQL_DATETIME
from sqlalchemy.dialects.mysql import LONGTEXT as MYSQL_LONGTEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from chat_history_db import ChatHistoryBase

IST_TZ = ZoneInfo("Asia/Kolkata")

# MySQL DATETIME(3) for millisecond precision; falls back to standard DateTime on SQLite in tests
DATETIME_MS = MYSQL_DATETIME(fsp=3).with_variant(DateTime(), "sqlite")
LONG_CONTENT = MYSQL_LONGTEXT().with_variant(Text(), "sqlite")
BIGINT_PK = BigInteger().with_variant(Integer(), "sqlite")


def utc_now_ms_naive() -> datetime:
    """Return current UTC timestamp truncated to millisecond precision (naive UTC for MySQL DATETIME(3))."""
    now = datetime.now(timezone.utc)
    ms_micro = (now.microsecond // 1000) * 1000
    return now.replace(microsecond=ms_micro, tzinfo=None)


def ensure_utc_aware(dt: datetime) -> datetime:
    """Normalize a stored naive-UTC or tz-aware datetime to UTC-aware."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_ist_iso(dt: Optional[datetime]) -> Optional[str]:
    """Convert a stored UTC datetime to Asia/Kolkata ISO 8601 string with millisecond precision."""
    if dt is None:
        return None
    utc_dt = ensure_utc_aware(dt)
    ist_dt = utc_dt.astimezone(IST_TZ)
    return ist_dt.isoformat(timespec="milliseconds")


def new_uuid() -> str:
    return str(uuid4())


class Conversation(ChatHistoryBase):
    """Represents a ChatGPT-style conversation thread stored exclusively in chat_history_db."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(128), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="New Chat")
    created_at: Mapped[datetime] = mapped_column(DATETIME_MS, nullable=False, default=utc_now_ms_naive)
    updated_at: Mapped[datetime] = mapped_column(DATETIME_MS, nullable=False, default=utc_now_ms_naive, index=True)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DATETIME_MS, nullable=True, index=True)

    messages: Mapped[List["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        Index("ix_conversations_user_deleted_updated", "user_id", "deleted_at", "updated_at"),
        Index("ix_conversations_user_title", "user_id", "title"),
    )


class Message(ChatHistoryBase):
    """Represents an individual user or assistant message with independent millisecond timestamps."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(
        Enum("user", "assistant", name="chat_message_role_enum"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(LONG_CONTENT, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DATETIME_MS, nullable=False, default=utc_now_ms_naive, index=True)
    updated_at: Mapped[datetime] = mapped_column(DATETIME_MS, nullable=False, default=utc_now_ms_naive)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DATETIME_MS, nullable=True, index=True)
    is_edited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")
    edit_history: Mapped[List["MessageEditHistory"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="MessageEditHistory.edited_at.asc()",
    )

    __table_args__ = (
        Index("ix_messages_conv_deleted_created", "conversation_id", "deleted_at", "created_at"),
    )


class MessageEditHistory(ChatHistoryBase):
    """Audit log storing previous versions of edited user messages."""

    __tablename__ = "message_edit_history"

    id: Mapped[int] = mapped_column(BIGINT_PK, primary_key=True, autoincrement=True)
    message_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    previous_content: Mapped[str] = mapped_column(LONG_CONTENT, nullable=False)
    edited_at: Mapped[datetime] = mapped_column(DATETIME_MS, nullable=False, default=utc_now_ms_naive, index=True)

    message: Mapped["Message"] = relationship(back_populates="edit_history")

    __table_args__ = (
        Index("ix_msg_edit_history_msg_edited", "message_id", "edited_at"),
    )
