"""Business logic for ChatGPT-style conversation & message history in local chat_history_db."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_GENERIC_PLACEHOLDER_TITLES = {
    "New Chat",
    "General Greeting",
    "Greeting",
    "Greeting & Help",
    "General Inquiry",
}

from sqlalchemy import and_, desc, func, or_, select
from sqlalchemy.orm import Session, selectinload

from chat_history_db import ChatHistoryDatabaseManager
from chat_history_models import (
    IST_TZ,
    Conversation,
    Message,
    MessageEditHistory,
    ensure_utc_aware,
    new_uuid,
    to_ist_iso,
    utc_now_ms_naive,
)
from chat_history_schemas import (
    ConversationDetailResponse,
    ConversationItem,
    ConversationListResponse,
    DeleteResourceResponse,
    MessageEditHistoryItem,
    MessageItem,
    MessageListResponse,
    SearchHitItem,
    SearchResponse,
)

HISTORY_BUCKETS = (
    "Today",
    "Yesterday",
    "Previous 7 Days",
    "Previous 30 Days",
    "Older",
)


def _clean_generated_title(raw_title: str, max_len: int = 60) -> str:
    """Normalize an LLM-generated title into clean Title Case without quotes or trailing punctuation."""
    text = (raw_title or "").strip().splitlines()[0].strip()
    text = text.strip("\"'`*_#:-.?! ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    if len(text) > max_len:
        text = text[: max_len - 3].rsplit(" ", 1)[0].strip() or text[: max_len - 3]
        text = f"{text}..."
    return text


def generate_title_from_question(question: str, max_len: int = 60) -> str:
    """Create a clean, concise conversation title from the first user question."""
    cleaned = " ".join((question or "").strip().split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    truncated = cleaned[: max_len - 3].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = cleaned[: max_len - 3]
    return f"{truncated}..."


def classify_history_group(dt: datetime, now_ist: Optional[datetime] = None) -> str:
    """Classify a stored UTC datetime into ChatGPT-style buckets using Asia/Kolkata calendar dates."""
    ref_ist = now_ist or datetime.now(IST_TZ)
    today_date = ref_ist.date()
    item_date = ensure_utc_aware(dt).astimezone(IST_TZ).date()
    delta_days = (today_date - item_date).days

    if delta_days <= 0:
        return "Today"
    if delta_days == 1:
        return "Yesterday"
    if delta_days <= 7:
        return "Previous 7 Days"
    if delta_days <= 30:
        return "Previous 30 Days"
    return "Older"


def _serialize_conversation(conv: Conversation, now_ist: Optional[datetime] = None) -> ConversationItem:
    return ConversationItem(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        created_at=to_ist_iso(conv.created_at) or "",
        updated_at=to_ist_iso(conv.updated_at) or "",
        history_group=classify_history_group(conv.updated_at, now_ist=now_ist),  # type: ignore[arg-type]
    )


def _serialize_message(
    msg: Message,
    edits_override: Optional[List[MessageEditHistory]] = None,
) -> MessageItem:
    raw_edits = edits_override if edits_override is not None else msg.edit_history
    edits = [
        MessageEditHistoryItem(
            id=e.id,
            message_id=e.message_id,
            previous_content=e.previous_content,
            edited_at=to_ist_iso(e.edited_at) or "",
        )
        for e in sorted(raw_edits, key=lambda x: x.edited_at)
    ]
    return MessageItem(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,  # type: ignore[arg-type]
        content=msg.content,
        created_at=to_ist_iso(msg.created_at) or "",
        updated_at=to_ist_iso(msg.updated_at) or "",
        is_edited=bool(msg.is_edited),
        edit_history=edits,
    )


def _make_snippet(text: str, query: str, radius: int = 70) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        return ""
    idx = clean.lower().find(query.lower())
    if idx == -1:
        return clean[: radius * 2] + ("..." if len(clean) > radius * 2 else "")
    start = max(0, idx - radius)
    end = min(len(clean), idx + len(query) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


class ChatHistoryService:
    """Thread-safe async facade around SQLAlchemy operations on local chat_history_db."""

    def __init__(self, db_manager: ChatHistoryDatabaseManager) -> None:
        self.db = db_manager

    # ------------------------------------------------------------------
    # Conversation CRUD
    # ------------------------------------------------------------------

    def _create_conversation_sync(
        self,
        user_id: str,
        title: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> ConversationItem:
        now = utc_now_ms_naive()
        conv = Conversation(
            id=conversation_id or new_uuid(),
            user_id=user_id,
            title=title or "New Chat",
            created_at=now,
            updated_at=now,
            deleted_at=None,
        )
        with self.db.session_scope() as session:
            session.add(conv)
            session.flush()
            return _serialize_conversation(conv)

    async def create_conversation(
        self,
        user_id: str,
        title: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> ConversationItem:
        return await asyncio.to_thread(
            self._create_conversation_sync, user_id, title, conversation_id
        )

    def _ensure_conversation_sync(
        self,
        conversation_id: str,
        user_id: str,
        first_question: Optional[str] = None,
    ) -> Conversation:
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            conv = session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            ).scalar_one_or_none()
            if conv is None:
                auto_title = (
                    generate_title_from_question(first_question)
                    if first_question
                    else "New Chat"
                )
                conv = Conversation(
                    id=conversation_id,
                    user_id=user_id,
                    title=auto_title,
                    created_at=now,
                    updated_at=now,
                    deleted_at=None,
                )
                session.add(conv)
                session.flush()
            elif conv.deleted_at is not None:
                # If caller explicitly re-uses an old deleted session_id via /chat, raise KeyError
                raise KeyError(f"Conversation '{conversation_id}' has been deleted.")
            elif conv.user_id != user_id:
                raise PermissionError(
                    f"Conversation '{conversation_id}' belongs to another user."
                )
            return conv

    async def ensure_conversation(
        self,
        conversation_id: str,
        user_id: str,
        first_question: Optional[str] = None,
    ) -> ConversationItem:
        def _run() -> ConversationItem:
            conv = self._ensure_conversation_sync(conversation_id, user_id, first_question)
            return _serialize_conversation(conv)

        return await asyncio.to_thread(_run)

    def _record_user_turn_fast_sync(
        self,
        conversation_id: str,
        user_id: str,
        content: str,
    ) -> Tuple[ConversationItem, MessageItem]:
        """Ensure conversation exists and insert user message in a single DB transaction."""
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            conv = session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            ).scalar_one_or_none()

            if conv is None:
                conv = Conversation(
                    id=conversation_id,
                    user_id=user_id,
                    title="New Chat",
                    created_at=now,
                    updated_at=now,
                    deleted_at=None,
                )
                session.add(conv)
                msg_created = now
            else:
                if conv.deleted_at is not None:
                    raise KeyError(f"Conversation '{conversation_id}' has been deleted.")
                if conv.user_id != user_id:
                    raise PermissionError(
                        f"Conversation '{conversation_id}' belongs to another user."
                    )
                last_created = session.execute(
                    select(func.max(Message.created_at)).where(
                        Message.conversation_id == conversation_id
                    )
                ).scalar_one()
                msg_created = now
                if last_created is not None and msg_created <= last_created:
                    msg_created = last_created + timedelta(milliseconds=1)

            msg = Message(
                id=new_uuid(),
                conversation_id=conversation_id,
                role="user",
                content=content,
                created_at=msg_created,
                updated_at=msg_created,
                deleted_at=None,
                is_edited=False,
            )
            conv.updated_at = msg_created
            session.add(msg)
            session.flush()
            msg_item = MessageItem(
                id=msg.id,
                conversation_id=msg.conversation_id,
                role="user",
                content=msg.content,
                created_at=to_ist_iso(msg.created_at) or "",
                updated_at=to_ist_iso(msg.updated_at) or "",
                is_edited=False,
                edit_history=[],
            )
            return _serialize_conversation(conv), msg_item

    async def record_user_turn_fast(
        self,
        conversation_id: str,
        user_id: str,
        content: str,
    ) -> Tuple[ConversationItem, MessageItem]:
        return await asyncio.to_thread(
            self._record_user_turn_fast_sync, conversation_id, user_id, content
        )

    def _list_conversations_sync(
        self, user_id: str, page: int, page_size: int
    ) -> ConversationListResponse:
        now_ist = datetime.now(IST_TZ)
        with self.db.read_session_scope() as session:
            base_filter = and_(
                Conversation.user_id == user_id,
                Conversation.deleted_at.is_(None),
            )
            total = int(
                session.execute(
                    select(func.count(Conversation.id)).where(base_filter)
                ).scalar_one()
            )
            offset = (page - 1) * page_size
            rows = session.execute(
                select(Conversation)
                .where(base_filter)
                .order_by(desc(Conversation.updated_at), desc(Conversation.created_at))
                .offset(offset)
                .limit(page_size)
            ).scalars().all()

            items = [_serialize_conversation(r, now_ist=now_ist) for r in rows]
            grouped: Dict[str, List[ConversationItem]] = {b: [] for b in HISTORY_BUCKETS}
            for item in items:
                grouped[item.history_group].append(item)

            total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
            return ConversationListResponse(
                items=items,
                grouped=grouped,
                total=total,
                page=page,
                page_size=page_size,
                total_pages=total_pages,
            )

    async def list_conversations(
        self, user_id: str, page: int = 1, page_size: int = 20
    ) -> ConversationListResponse:
        return await asyncio.to_thread(
            self._list_conversations_sync, user_id, page, page_size
        )

    def _get_active_conversation(
        self, session: Session, chat_id: str, user_id: str
    ) -> Optional[Conversation]:
        return session.execute(
            select(Conversation).where(
                Conversation.id == chat_id,
                Conversation.user_id == user_id,
                Conversation.deleted_at.is_(None),
            )
        ).scalar_one_or_none()

    def _fetch_messages_page(
        self, session: Session, chat_id: str, page: int, page_size: int
    ) -> Tuple[List[MessageItem], int, int]:
        msg_filter = and_(
            Message.conversation_id == chat_id,
            Message.deleted_at.is_(None),
        )
        total = int(
            session.execute(
                select(func.count(Message.id)).where(msg_filter)
            ).scalar_one()
        )
        offset = (page - 1) * page_size
        msgs = session.execute(
            select(Message)
            .where(msg_filter)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .offset(offset)
            .limit(page_size)
        ).scalars().all()

        edited_ids = [m.id for m in msgs if m.is_edited]
        edits_by_msg: Dict[str, List[MessageEditHistory]] = {}
        if edited_ids:
            edit_rows = session.execute(
                select(MessageEditHistory)
                .where(MessageEditHistory.message_id.in_(edited_ids))
                .order_by(MessageEditHistory.edited_at.asc())
            ).scalars().all()
            for er in edit_rows:
                edits_by_msg.setdefault(er.message_id, []).append(er)

        items = [
            _serialize_message(m, edits_override=edits_by_msg.get(m.id, []))
            for m in msgs
        ]
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
        return items, total, total_pages

    def _get_conversation_detail_sync(
        self, chat_id: str, user_id: str, page: int, page_size: int
    ) -> Optional[ConversationDetailResponse]:
        with self.db.read_session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            if conv is None:
                return None

            items, total, total_pages = self._fetch_messages_page(
                session, chat_id, page, page_size
            )
            return ConversationDetailResponse(
                conversation=_serialize_conversation(conv),
                messages=items,
                total_messages=total,
                page=page,
                page_size=page_size,
                total_pages=total_pages,
            )

    async def get_conversation_detail(
        self, chat_id: str, user_id: str, page: int = 1, page_size: int = 50
    ) -> Optional[ConversationDetailResponse]:
        return await asyncio.to_thread(
            self._get_conversation_detail_sync, chat_id, user_id, page, page_size
        )

    def _rename_conversation_sync(
        self, chat_id: str, user_id: str, new_title: str
    ) -> Optional[ConversationItem]:
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            if conv is None:
                return None
            conv.title = new_title
            conv.updated_at = now
            session.flush()
            return _serialize_conversation(conv)

    async def rename_conversation(
        self, chat_id: str, user_id: str, new_title: str
    ) -> Optional[ConversationItem]:
        return await asyncio.to_thread(
            self._rename_conversation_sync, chat_id, user_id, new_title
        )

    def _get_conversation_title_sync(self, chat_id: str, user_id: str) -> Optional[str]:
        with self.db.read_session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            return conv.title if conv is not None else None

    def _set_auto_title_sync(
        self, chat_id: str, user_id: str, new_title: str
    ) -> Optional[ConversationItem]:
        with self.db.session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            if conv is None:
                return None
            if conv.title not in _GENERIC_PLACEHOLDER_TITLES:
                return _serialize_conversation(conv)
            conv.title = new_title
            session.flush()
            return _serialize_conversation(conv)

    async def auto_generate_title(
        self,
        chat_id: str,
        user_id: str,
        question: str,
        answer: str,
        llm_client: Any = None,
        model: Optional[str] = None,
    ) -> Optional[ConversationItem]:
        """
        Generate a concise, ChatGPT-style conversation title (2-5 words, Title Case)
        when the conversation still has a default/generic placeholder title.
        """
        try:
            current_title = await asyncio.to_thread(
                self._get_conversation_title_sync, chat_id, user_id
            )
            if current_title is None or current_title not in _GENERIC_PLACEHOLDER_TITLES:
                return None

            title_candidate = ""
            if llm_client is not None:
                try:
                    prompt = (
                        "Generate a concise, natural ChatGPT-style conversation title (2 to 5 words, Title Case) "
                        "summarizing the topic of this exchange.\n"
                        "Rules:\n"
                        "- Summarize the intent/topic cleanly (do NOT copy the raw question verbatim if it is casual, "
                        "misspelled, lowercase, or vague).\n"
                        "- Never include quotes, question marks, trailing periods, or markdown.\n"
                        "- If the message is only a greeting or single vague word like 'hi', 'hii', 'hello', 'how', "
                        "return 'General Greeting'.\n"
                        "- Match the user's language if non-English, or use clear English Title Case.\n"
                        "- Output ONLY the short title."
                    )
                    raw = await llm_client.chat(
                        messages=[
                            {"role": "system", "content": prompt},
                            {
                                "role": "user",
                                "content": f"User: {question[:400]}\nAssistant: {answer[:400]}",
                            },
                        ],
                        model=model,
                        temperature=0.2,
                    )
                    title_candidate = _clean_generated_title(raw)
                except Exception as exc:
                    logger.debug("Smart title generation fell back to heuristic: %s", exc)

            if not title_candidate:
                title_candidate = generate_title_from_question(question)

            return await asyncio.to_thread(
                self._set_auto_title_sync, chat_id, user_id, title_candidate
            )
        except Exception as exc:
            logger.warning("Background title generation skipped for '%s': %s", chat_id, exc)
            return None

    def _delete_conversation_sync(
        self, chat_id: str, user_id: str
    ) -> Optional[DeleteResourceResponse]:
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            if conv is None:
                return None
            conv.deleted_at = now
            conv.updated_at = now
            active_msgs = session.execute(
                select(Message).where(
                    Message.conversation_id == chat_id,
                    Message.deleted_at.is_(None),
                )
            ).scalars().all()
            for msg in active_msgs:
                msg.deleted_at = now
            session.flush()
            return DeleteResourceResponse(
                status="deleted",
                id=chat_id,
                deleted_at=to_ist_iso(now) or "",
            )

    async def delete_conversation(
        self, chat_id: str, user_id: str
    ) -> Optional[DeleteResourceResponse]:
        return await asyncio.to_thread(self._delete_conversation_sync, chat_id, user_id)

    # ------------------------------------------------------------------
    # Message CRUD & Editing
    # ------------------------------------------------------------------

    def _append_message_sync(
        self,
        chat_id: str,
        user_id: str,
        role: str,
        content: str,
        auto_title_from_first_user_msg: bool = True,
    ) -> Tuple[ConversationItem, MessageItem]:
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            if conv is None:
                raise KeyError(f"Conversation '{chat_id}' not found.")

            # Ensure monotonically non-decreasing created_at relative to last message in conversation
            last_created = session.execute(
                select(func.max(Message.created_at)).where(
                    Message.conversation_id == chat_id
                )
            ).scalar_one()
            msg_created = now
            if last_created is not None and msg_created <= last_created:
                msg_created = last_created + timedelta(milliseconds=1)

            if (
                auto_title_from_first_user_msg
                and role == "user"
                and conv.title == "New Chat"
            ):
                active_user_msg_count = int(
                    session.execute(
                        select(func.count(Message.id)).where(
                            Message.conversation_id == chat_id,
                            Message.role == "user",
                            Message.deleted_at.is_(None),
                        )
                    ).scalar_one()
                )
                if active_user_msg_count == 0:
                    conv.title = generate_title_from_question(content)

            msg = Message(
                id=new_uuid(),
                conversation_id=chat_id,
                role=role,
                content=content,
                created_at=msg_created,
                updated_at=msg_created,
                deleted_at=None,
                is_edited=False,
            )
            conv.updated_at = msg_created
            session.add(msg)
            session.flush()
            # Explicitly initialize empty edit_history list before returning
            msg_item = MessageItem(
                id=msg.id,
                conversation_id=msg.conversation_id,
                role=msg.role,  # type: ignore[arg-type]
                content=msg.content,
                created_at=to_ist_iso(msg.created_at) or "",
                updated_at=to_ist_iso(msg.updated_at) or "",
                is_edited=False,
                edit_history=[],
            )
            return _serialize_conversation(conv), msg_item

    async def append_message(
        self,
        chat_id: str,
        user_id: str,
        role: str,
        content: str,
        auto_title_from_first_user_msg: bool = True,
    ) -> Tuple[ConversationItem, MessageItem]:
        return await asyncio.to_thread(
            self._append_message_sync,
            chat_id,
            user_id,
            role,
            content,
            auto_title_from_first_user_msg,
        )

    def _list_messages_sync(
        self, chat_id: str, user_id: str, page: int, page_size: int
    ) -> Optional[MessageListResponse]:
        with self.db.read_session_scope() as session:
            conv = self._get_active_conversation(session, chat_id, user_id)
            if conv is None:
                return None

            items, total, total_pages = self._fetch_messages_page(
                session, chat_id, page, page_size
            )
            return MessageListResponse(
                conversation=_serialize_conversation(conv),
                items=items,
                total=total,
                page=page,
                page_size=page_size,
                total_pages=total_pages,
            )

    async def list_messages(
        self, chat_id: str, user_id: str, page: int = 1, page_size: int = 50
    ) -> Optional[MessageListResponse]:
        return await asyncio.to_thread(
            self._list_messages_sync, chat_id, user_id, page, page_size
        )

    def _edit_user_message_sync(
        self,
        message_id: str,
        user_id: str,
        new_content: str,
        soft_delete_subsequent: bool,
    ) -> Tuple[Optional[MessageItem], Optional[str]]:
        """
        Edit a user message, preserve created_at, record previous content in message_edit_history,
        and optionally soft-delete subsequent messages before AI regeneration.
        Returns (updated_message_item, conversation_id) or (None, None) if not found.
        """
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            msg = session.execute(
                select(Message)
                .options(selectinload(Message.edit_history))
                .join(Conversation, Conversation.id == Message.conversation_id)
                .where(
                    Message.id == message_id,
                    Message.deleted_at.is_(None),
                    Conversation.user_id == user_id,
                    Conversation.deleted_at.is_(None),
                )
            ).scalar_one_or_none()
            if msg is None:
                return None, None

            if msg.role != "user":
                raise ValueError("Only user messages can be edited.")

            conv = session.execute(
                select(Conversation).where(Conversation.id == msg.conversation_id)
            ).scalar_one()

            edit_entry = MessageEditHistory(
                message_id=msg.id,
                previous_content=msg.content,
                edited_at=now,
            )
            session.add(edit_entry)

            msg.content = new_content
            msg.is_edited = True
            # Keep msg.created_at strictly untouched; update only updated_at
            msg.updated_at = now
            conv.updated_at = now

            if soft_delete_subsequent:
                later_msgs = session.execute(
                    select(Message).where(
                        Message.conversation_id == msg.conversation_id,
                        Message.deleted_at.is_(None),
                        Message.created_at > msg.created_at,
                    )
                ).scalars().all()
                for later in later_msgs:
                    later.deleted_at = now

            session.flush()
            session.refresh(msg)
            return _serialize_message(msg), msg.conversation_id

    async def edit_user_message(
        self,
        message_id: str,
        user_id: str,
        new_content: str,
        soft_delete_subsequent: bool = True,
    ) -> Tuple[Optional[MessageItem], Optional[str]]:
        return await asyncio.to_thread(
            self._edit_user_message_sync,
            message_id,
            user_id,
            new_content,
            soft_delete_subsequent,
        )

    def _delete_message_sync(
        self, message_id: str, user_id: str
    ) -> Optional[DeleteResourceResponse]:
        now = utc_now_ms_naive()
        with self.db.session_scope() as session:
            msg = session.execute(
                select(Message)
                .join(Conversation, Conversation.id == Message.conversation_id)
                .where(
                    Message.id == message_id,
                    Message.deleted_at.is_(None),
                    Conversation.user_id == user_id,
                    Conversation.deleted_at.is_(None),
                )
            ).scalar_one_or_none()
            if msg is None:
                return None

            deleted_response_ids: List[str] = []
            if msg.role == "user":
                subsequent_msgs = session.execute(
                    select(Message)
                    .where(
                        Message.conversation_id == msg.conversation_id,
                        Message.deleted_at.is_(None),
                        Message.id != msg.id,
                        or_(
                            Message.created_at > msg.created_at,
                            and_(
                                Message.created_at == msg.created_at,
                                Message.role == "assistant",
                            ),
                        ),
                    )
                    .order_by(Message.created_at.asc(), Message.role.asc(), Message.id.asc())
                ).scalars().all()
                for sub_msg in subsequent_msgs:
                    if sub_msg.role != "assistant":
                        break
                    sub_msg.deleted_at = now
                    deleted_response_ids.append(sub_msg.id)

            msg.deleted_at = now
            session.flush()
            return DeleteResourceResponse(
                status="deleted",
                id=message_id,
                deleted_at=to_ist_iso(now) or "",
                deleted_response_id=deleted_response_ids[0] if deleted_response_ids else None,
                deleted_response_ids=deleted_response_ids,
            )

    async def delete_message(
        self, message_id: str, user_id: str
    ) -> Optional[DeleteResourceResponse]:
        return await asyncio.to_thread(self._delete_message_sync, message_id, user_id)

    # ------------------------------------------------------------------
    # Search across titles and message content
    # ------------------------------------------------------------------

    def _search_sync(
        self, user_id: str, query: str, page: int, page_size: int
    ) -> SearchResponse:
        q_clean = query.strip()
        pattern = f"%{q_clean}%"
        now_ist = datetime.now(IST_TZ)

        with self.db.read_session_scope() as session:
            # Find conversations where title matches OR any active message content matches
            matching_msg_subq = (
                select(Message.conversation_id)
                .where(
                    Message.deleted_at.is_(None),
                    Message.content.ilike(pattern),
                )
                .distinct()
            )

            conv_filter = and_(
                Conversation.user_id == user_id,
                Conversation.deleted_at.is_(None),
                or_(
                    Conversation.title.ilike(pattern),
                    Conversation.id.in_(matching_msg_subq),
                ),
            )

            total = int(
                session.execute(
                    select(func.count(Conversation.id)).where(conv_filter)
                ).scalar_one()
            )
            offset = (page - 1) * page_size
            convs = session.execute(
                select(Conversation)
                .where(conv_filter)
                .order_by(desc(Conversation.updated_at), desc(Conversation.created_at))
                .offset(offset)
                .limit(page_size)
            ).scalars().all()

            conv_ids = [c.id for c in convs]
            latest_matched_msgs: Dict[str, Message] = {}
            if conv_ids:
                matched_msgs = session.execute(
                    select(Message)
                    .where(
                        Message.conversation_id.in_(conv_ids),
                        Message.deleted_at.is_(None),
                        Message.content.ilike(pattern),
                    )
                    .order_by(desc(Message.created_at))
                ).scalars().all()
                for m in matched_msgs:
                    if m.conversation_id not in latest_matched_msgs:
                        latest_matched_msgs[m.conversation_id] = m

            hits: List[SearchHitItem] = []
            for conv in convs:
                conv_item = _serialize_conversation(conv, now_ist=now_ist)
                matched_msg = latest_matched_msgs.get(conv.id)
                if matched_msg is not None:
                    hits.append(
                        SearchHitItem(
                            conversation=conv_item,
                            match_type="message",
                            matched_message_id=matched_msg.id,
                            matched_role=matched_msg.role,  # type: ignore[arg-type]
                            snippet=_make_snippet(matched_msg.content, q_clean),
                            matched_at=to_ist_iso(matched_msg.created_at) or "",
                        )
                    )
                else:
                    hits.append(
                        SearchHitItem(
                            conversation=conv_item,
                            match_type="title",
                            matched_message_id=None,
                            matched_role=None,
                            snippet=conv.title,
                            matched_at=to_ist_iso(conv.updated_at) or "",
                        )
                    )

            total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
            return SearchResponse(
                query=q_clean,
                items=hits,
                total=total,
                page=page,
                page_size=page_size,
                total_pages=total_pages,
            )

    async def search(
        self, user_id: str, query: str, page: int = 1, page_size: int = 20
    ) -> SearchResponse:
        return await asyncio.to_thread(self._search_sync, user_id, query, page, page_size)
