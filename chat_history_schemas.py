"""Pydantic schemas for ChatGPT-style chat history API endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class CreateConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)

    @field_validator("title")
    @classmethod
    def clean_title(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        stripped = " ".join(v.strip().split())
        return stripped or None


class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)

    @field_validator("title")
    @classmethod
    def clean_title(cls, v: str) -> str:
        stripped = " ".join(v.strip().split())
        if not stripped:
            raise ValueError("Title must not be blank.")
        return stripped


class CreateMessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=8000)
    include_sql: bool = Field(default=True)

    @field_validator("content")
    @classmethod
    def clean_content(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Message content must not be blank.")
        return stripped


class EditMessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=8000)
    regenerate: bool = Field(
        default=True,
        description="Whether to regenerate the AI response using the existing chatbot pipeline.",
    )
    include_sql: bool = Field(default=True)

    @field_validator("content")
    @classmethod
    def clean_content(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Edited content must not be blank.")
        return stripped


class MessageEditHistoryItem(BaseModel):
    id: int
    message_id: str
    previous_content: str
    edited_at: str  # Asia/Kolkata ISO 8601 with millisecond precision


class MessageItem(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: str  # Asia/Kolkata ISO 8601 with millisecond precision
    updated_at: str
    is_edited: bool
    edit_history: List[MessageEditHistoryItem] = Field(default_factory=list)


class ConversationItem(BaseModel):
    id: str
    user_id: str
    title: str
    created_at: str  # Asia/Kolkata ISO 8601 with millisecond precision
    updated_at: str
    history_group: Literal[
        "Today",
        "Yesterday",
        "Previous 7 Days",
        "Previous 30 Days",
        "Older",
    ]


class ConversationListResponse(BaseModel):
    items: List[ConversationItem]
    grouped: Dict[str, List[ConversationItem]]
    total: int
    page: int
    page_size: int
    total_pages: int


class MessageListResponse(BaseModel):
    conversation: ConversationItem
    items: List[MessageItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class ConversationDetailResponse(BaseModel):
    conversation: ConversationItem
    messages: List[MessageItem]
    total_messages: int
    page: int
    page_size: int
    total_pages: int


class PostMessageResponse(BaseModel):
    conversation: ConversationItem
    user_message: MessageItem
    assistant_message: MessageItem
    generated_sql: Optional[str] = None
    data: List[Dict[str, Any]] = Field(default_factory=list)
    record_count: int = 0
    retries_used: int = 0


class EditMessageResponse(BaseModel):
    message: MessageItem
    regenerated_assistant_message: Optional[MessageItem] = None
    generated_sql: Optional[str] = None
    data: Optional[List[Dict[str, Any]]] = None
    record_count: Optional[int] = None
    retries_used: Optional[int] = None


class DeleteResourceResponse(BaseModel):
    status: str
    id: str
    deleted_at: str
    deleted_response_id: Optional[str] = None
    deleted_response_ids: List[str] = Field(default_factory=list)


class SearchHitItem(BaseModel):
    conversation: ConversationItem
    match_type: Literal["title", "message"]
    matched_message_id: Optional[str] = None
    matched_role: Optional[Literal["user", "assistant"]] = None
    snippet: str
    matched_at: str


class SearchResponse(BaseModel):
    query: str
    items: List[SearchHitItem]
    total: int
    page: int
    page_size: int
    total_pages: int
