"""FastAPI router for ChatGPT-style chat history endpoints using isolated chat_history_db."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from error_utils import execute_agent_guarded, format_exception_response

logger = logging.getLogger(__name__)

from chat_history_schemas import (
    ConversationDetailResponse,
    ConversationItem,
    ConversationListResponse,
    CreateConversationRequest,
    CreateMessageRequest,
    DeleteResourceResponse,
    EditMessageRequest,
    EditMessageResponse,
    MessageListResponse,
    PostMessageResponse,
    RenameConversationRequest,
    SearchResponse,
)
from chat_history_service import ChatHistoryService

router = APIRouter(prefix="/api", tags=["Chat History"])


def get_current_user_id(
    request: Request,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
) -> str:
    """
    Reuse authenticated user identity if provided via request state or X-User-Id header;
    otherwise fall back safely to 'default' so unauthenticated callers remain compatible.
    """
    state_user = getattr(request.state, "user_id", None)
    if isinstance(state_user, str) and state_user.strip():
        return state_user.strip()
    if x_user_id and x_user_id.strip():
        return x_user_id.strip()
    return "default"


def _get_container(request: Request):
    ctx = getattr(request.app.state, "container", None)
    if ctx is None:
        raise HTTPException(status_code=503, detail="Application is still starting up.")
    return ctx


def get_history_service(request: Request) -> ChatHistoryService:
    ctx = _get_container(request)
    service = getattr(ctx, "chat_history_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Chat history service is unavailable.")
    return service


@router.post("/chats", response_model=ConversationItem, status_code=201)
async def create_chat(
    payload: Optional[CreateConversationRequest] = None,
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> ConversationItem:
    """Create a new conversation in local chat_history_db."""
    title = payload.title if payload else None
    return await service.create_conversation(user_id=user_id, title=title)


@router.get("/chats", response_model=ConversationListResponse)
async def list_chats(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> ConversationListResponse:
    """List paginated conversations sorted by latest activity and grouped by time buckets."""
    return await service.list_conversations(user_id=user_id, page=page, page_size=page_size)


@router.get("/chats/{chat_id}", response_model=ConversationDetailResponse)
async def get_chat(
    chat_id: str = Path(..., min_length=1, max_length=128),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> ConversationDetailResponse:
    """Open an existing conversation with its paginated messages."""
    detail = await service.get_conversation_detail(
        chat_id=chat_id, user_id=user_id, page=page, page_size=page_size
    )
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    return detail


@router.patch("/chats/{chat_id}", response_model=ConversationItem)
async def rename_chat(
    payload: RenameConversationRequest,
    chat_id: str = Path(..., min_length=1, max_length=128),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> ConversationItem:
    """Rename an existing conversation."""
    updated = await service.rename_conversation(
        chat_id=chat_id, user_id=user_id, new_title=payload.title
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    return updated


@router.delete("/chats/{chat_id}", response_model=DeleteResourceResponse)
async def delete_chat(
    chat_id: str = Path(..., min_length=1, max_length=128),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> DeleteResourceResponse:
    """Soft-delete a conversation and its messages from chat_history_db."""
    deleted = await service.delete_conversation(chat_id=chat_id, user_id=user_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    return deleted


@router.get("/chats/{chat_id}/messages", response_model=MessageListResponse)
async def list_chat_messages(
    chat_id: str = Path(..., min_length=1, max_length=128),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> MessageListResponse:
    """Fetch paginated chronological message history for a conversation."""
    res = await service.list_messages(
        chat_id=chat_id, user_id=user_id, page=page, page_size=page_size
    )
    if res is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    return res


@router.post("/chats/{chat_id}/messages", response_model=PostMessageResponse, status_code=201)
async def post_chat_message(
    request: Request,
    payload: CreateMessageRequest,
    chat_id: str = Path(..., min_length=1, max_length=128),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> PostMessageResponse:
    """
    Save a user question in local chat_history_db, run the existing AI chatbot pipeline
    against the Hostinger production DB without modification, and persist the AI response.
    """
    ctx = _get_container(request)
    try:
        _, user_msg = await service.append_message(
            chat_id=chat_id,
            user_id=user_id,
            role="user",
            content=payload.content,
            auto_title_from_first_user_msg=False,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Conversation '{chat_id}' not found.")
    except PermissionError:
        raise HTTPException(status_code=403, detail="You do not have permission to access this conversation.")
    except SQLAlchemyError as db_exc:
        logger.error("Error saving user message to chat_history_db: %s", db_exc)
        status_code, body = format_exception_response(db_exc)
        return JSONResponse(status_code=status_code, content=body)  # type: ignore[return-value]

    try:
        state = await execute_agent_guarded(ctx, session_id=chat_id, question=payload.content)
    except HTTPException as http_exc:
        try:
            await service.delete_message(message_id=user_msg.id, user_id=user_id)
        except Exception:
            pass
        return JSONResponse(
            status_code=http_exc.status_code,
            content={
                "error": True,
                "status_code": http_exc.status_code,
                "error_type": "server_busy" if http_exc.status_code == 503 else "http_error",
                "message": str(http_exc.detail),
                "detail": str(http_exc.detail),
            },
        )  # type: ignore[return-value]
    except Exception as exc:
        # Avoid leaving an orphaned unanswered user message when AI/DB fails
        try:
            await service.delete_message(message_id=user_msg.id, user_id=user_id)
        except Exception:
            pass
        logger.error("Error in POST /api/chats/%s/messages: %s", chat_id, exc)
        status_code, body = format_exception_response(exc)
        return JSONResponse(status_code=status_code, content=body)  # type: ignore[return-value]

    try:
        updated_conv, assistant_msg = await service.append_message(
            chat_id=chat_id,
            user_id=user_id,
            role="assistant",
            content=state.answer,
            auto_title_from_first_user_msg=False,
        )
    except SQLAlchemyError as db_exc:
        logger.error("Error saving assistant message to chat_history_db: %s", db_exc)
        status_code, body = format_exception_response(db_exc)
        return JSONResponse(status_code=status_code, content=body)  # type: ignore[return-value]

    try:
        titled_conv = await asyncio.wait_for(
            service.auto_generate_title(
                chat_id=chat_id,
                user_id=user_id,
                question=payload.content,
                answer=state.answer,
                llm_client=getattr(ctx, "llm_client", None),
                model=ctx.settings.effective_chat_model if hasattr(ctx, "settings") else None,
            ),
            timeout=2.0,
        )
        if titled_conv is not None:
            updated_conv = titled_conv
    except asyncio.TimeoutError:
        logger.debug("Title generation timed out for chat '%s'; keeping current title.", chat_id)

    return PostMessageResponse(
        conversation=updated_conv,
        user_message=user_msg,
        assistant_message=assistant_msg,
        generated_sql=state.generated_sql if payload.include_sql else None,
        data=state.data,
        record_count=state.record_count,
        retries_used=state.retries_used,
    )


@router.patch("/messages/{message_id}", response_model=EditMessageResponse)
async def edit_message(
    request: Request,
    payload: EditMessageRequest,
    message_id: str = Path(..., min_length=1, max_length=36),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> EditMessageResponse:
    """
    Edit an individual user message, preserve original created_at, store previous content
    in message_edit_history, and optionally regenerate the AI response using the existing chatbot.
    """
    ctx = _get_container(request)
    try:
        edited_msg, conv_id = await service.edit_user_message(
            message_id=message_id,
            user_id=user_id,
            new_content=payload.content,
            soft_delete_subsequent=payload.regenerate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if edited_msg is None or conv_id is None:
        raise HTTPException(status_code=404, detail=f"Message '{message_id}' not found.")

    if not payload.regenerate:
        return EditMessageResponse(message=edited_msg)

    try:
        state = await execute_agent_guarded(ctx, session_id=conv_id, question=payload.content)
    except HTTPException as http_exc:
        return JSONResponse(
            status_code=http_exc.status_code,
            content={
                "error": True,
                "status_code": http_exc.status_code,
                "error_type": "server_busy" if http_exc.status_code == 503 else "http_error",
                "message": str(http_exc.detail),
                "detail": str(http_exc.detail),
            },
        )  # type: ignore[return-value]
    except Exception as exc:
        logger.error("Error in PATCH /api/messages/%s regeneration: %s", message_id, exc)
        status_code, body = format_exception_response(exc)
        return JSONResponse(status_code=status_code, content=body)  # type: ignore[return-value]

    try:
        _, regenerated_msg = await service.append_message(
            chat_id=conv_id,
            user_id=user_id,
            role="assistant",
            content=state.answer,
            auto_title_from_first_user_msg=False,
        )
    except SQLAlchemyError as db_exc:
        logger.error("Error saving regenerated message to chat_history_db: %s", db_exc)
        status_code, body = format_exception_response(db_exc)
        return JSONResponse(status_code=status_code, content=body)  # type: ignore[return-value]

    return EditMessageResponse(
        message=edited_msg,
        regenerated_assistant_message=regenerated_msg,
        generated_sql=state.generated_sql if payload.include_sql else None,
        data=state.data,
        record_count=state.record_count,
        retries_used=state.retries_used,
    )


@router.delete("/messages/{message_id}", response_model=DeleteResourceResponse)
async def delete_message(
    message_id: str = Path(..., min_length=1, max_length=36),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> DeleteResourceResponse:
    """Soft-delete an individual message."""
    deleted = await service.delete_message(message_id=message_id, user_id=user_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail=f"Message '{message_id}' not found.")
    return deleted


@router.get("/search", response_model=SearchResponse)
async def search_history(
    q: str = Query(..., min_length=1, max_length=255),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user_id: str = Depends(get_current_user_id),
    service: ChatHistoryService = Depends(get_history_service),
) -> SearchResponse:
    """Search conversation titles and message contents in local chat_history_db."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Search query 'q' must not be blank.")
    return await service.search(
        user_id=user_id, query=q, page=page, page_size=page_size
    )
