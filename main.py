"""FastAPI entrypoint, REST API endpoints, and lifecycle management."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from chat_history_db import ChatHistoryDatabaseManager
from chat_history_router import get_current_user_id, router as chat_history_router
from chat_history_service import ChatHistoryService
from database import DatabaseManager, SessionStore
from error_utils import format_exception_response, sanitize_db_error_message
from llm_agent import TextToSQLAgent, create_llm_client
from models import (
    ChatRequest,
    ChatResponse,
    ComponentHealth,
    HealthResponse,
    RefreshSchemaResponse,
    SchemaResponse,
    SessionDeleteResponse,
    Settings,
    TableSummaryItem,
)
from schema_inspector import SchemaInspector

settings = Settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class AppContainer:
    """Holds initialized application singletons for clean lifecycle management."""

    def __init__(self, cfg: Settings) -> None:
        self.settings = cfg
        self.db_manager = DatabaseManager(cfg)
        self.session_store = SessionStore(cfg.session_db_path)
        self.schema_inspector = SchemaInspector(self.db_manager, cfg)
        self.llm_client = create_llm_client(cfg)
        self.agent = TextToSQLAgent(
            db_manager=self.db_manager,
            schema_inspector=self.schema_inspector,
            session_store=self.session_store,
            llm_client=self.llm_client,
            settings=cfg,
        )
        # Isolated local chat_history_db engine & service (strictly separate from production DB)
        self.chat_history_db = ChatHistoryDatabaseManager(cfg)
        self.chat_history_service = ChatHistoryService(self.chat_history_db)


container: Optional[AppContainer] = None


def get_container() -> AppContainer:
    if container is None:
        raise HTTPException(status_code=503, detail="Application is still starting up.")
    return container


@asynccontextmanager
async def lifespan(app: FastAPI):
    global container
    logger.info("Starting Dynamic Text-to-SQL Chatbot API...")
    container = AppContainer(settings)
    app.state.container = container

    try:
        await container.schema_inspector.refresh_schema()
    except Exception as exc:
        logger.warning(
            "Startup schema introspection failed (API will still start; call POST /refresh-schema once DB is ready): %s",
            exc,
        )

    try:
        await asyncio.to_thread(container.chat_history_db.run_migrations)
    except Exception as exc:
        logger.warning(
            "Local chat_history_db migration check failed (existing chatbot remains operational): %s",
            exc,
        )

    yield

    logger.info("Shutting down Dynamic Text-to-SQL Chatbot API...")
    await container.llm_client.close()
    container.db_manager.dispose()
    container.chat_history_db.dispose()
    app.state.container = None
    container = None


app = FastAPI(
    title="Dynamic Text-to-SQL AI Chatbot API",
    description="Schema-aware MariaDB/MySQL Text-to-SQL chatbot powered by FastAPI, SQLAlchemy, and Gemini / Ollama.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_history_router)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    msg = str(exc.detail) if exc.detail else "Request failed."
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "status_code": exc.status_code,
            "error_type": "http_error",
            "message": msg,
            "detail": msg,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    fields = []
    messages = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", []) if x != "body")
        err_msg = str(err.get("msg", "Invalid value"))
        fields.append({"field": loc or "request", "message": err_msg})
        messages.append(f"{loc}: {err_msg}" if loc else err_msg)
    summary = "Invalid request: " + "; ".join(messages) if messages else "Invalid request payload."
    return JSONResponse(
        status_code=422,
        content={
            "error": True,
            "status_code": 422,
            "error_type": "validation_error",
            "message": summary,
            "detail": summary,
            "fields": fields,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server exception: %s", exc)
    status_code, body = format_exception_response(exc)
    return JSONResponse(status_code=status_code, content=body)


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_endpoint(
    payload: ChatRequest,
    user_id: str = Depends(get_current_user_id),
) -> ChatResponse:
    """Run the multi-step agentic Text-to-SQL pipeline for a user question."""
    ctx = get_container()

    # Safely persist user question to isolated local chat_history_db without altering AI flow
    history_ready = False
    user_msg_id: Optional[str] = None
    try:
        await ctx.chat_history_service.ensure_conversation(
            conversation_id=payload.session_id,
            user_id=user_id,
            first_question=None,
        )
        _, u_msg = await ctx.chat_history_service.append_message(
            chat_id=payload.session_id,
            user_id=user_id,
            role="user",
            content=payload.question,
            auto_title_from_first_user_msg=False,
        )
        user_msg_id = u_msg.id
        history_ready = True
    except Exception as hist_exc:
        logger.warning("Chat history user-message persistence skipped: %s", hist_exc)

    try:
        state = await ctx.agent.run(
            session_id=payload.session_id,
            question=payload.question,
        )
    except Exception as exc:
        if history_ready and user_msg_id:
            try:
                await ctx.chat_history_service.delete_message(
                    message_id=user_msg_id, user_id=user_id
                )
            except Exception:
                pass
        logger.error("Error in /chat pipeline: %s", exc)
        status_code, body = format_exception_response(exc)
        return JSONResponse(status_code=status_code, content=body)  # type: ignore[return-value]

    if history_ready:
        try:
            await ctx.chat_history_service.append_message(
                chat_id=payload.session_id,
                user_id=user_id,
                role="assistant",
                content=state.answer,
                auto_title_from_first_user_msg=False,
            )
            await ctx.chat_history_service.auto_generate_title(
                chat_id=payload.session_id,
                user_id=user_id,
                question=payload.question,
                answer=state.answer,
                llm_client=ctx.llm_client,
                model=ctx.settings.effective_chat_model,
            )
        except Exception as hist_exc:
            logger.warning("Chat history assistant-message persistence skipped: %s", hist_exc)

    return ChatResponse(
        session_id=state.session_id,
        answer=state.answer,
        generated_sql=state.generated_sql if payload.include_sql else None,
        data=state.data,
        record_count=state.record_count,
        retries_used=state.retries_used,
    )


@app.post("/refresh-schema", response_model=RefreshSchemaResponse, tags=["Schema"])
async def refresh_schema_endpoint() -> RefreshSchemaResponse:
    """Re-scan the live MariaDB/MySQL database schema immediately without restarting."""
    ctx = get_container()
    try:
        schema = await ctx.schema_inspector.refresh_schema()
    except Exception as exc:
        logger.error("Schema refresh failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=sanitize_db_error_message(exc),
        ) from exc

    return RefreshSchemaResponse(
        status="ok",
        message=f"Successfully refreshed schema for {schema.table_count} table(s).",
        database_name=schema.database_name,
        db_version=schema.db_version,
        table_count=schema.table_count,
        refreshed_at=schema.refreshed_at,
    )


@app.get("/schema", response_model=SchemaResponse, tags=["Schema"])
async def get_schema_endpoint() -> SchemaResponse:
    """Return the currently cached dynamic schema summary."""
    ctx = get_container()
    cached = ctx.schema_inspector.cached_schema
    if cached is None:
        return SchemaResponse(
            status="not_initialized",
            database_name=ctx.settings.db_name,
            db_version="Unknown",
            refreshed_at=None,
            table_count=0,
            tables=[],
            schema_context_preview="Schema cache is empty. Call POST /refresh-schema when the database is reachable.",
        )

    table_items = [
        TableSummaryItem(
            name=t.name,
            row_estimate=t.row_estimate,
            column_count=len(t.columns),
            columns=t.columns,
            foreign_keys=t.foreign_keys,
            sample_rows=t.sample_rows,
        )
        for t in cached.tables
    ]

    return SchemaResponse(
        status="ok",
        database_name=cached.database_name,
        db_version=cached.db_version,
        refreshed_at=cached.refreshed_at,
        table_count=cached.table_count,
        tables=table_items,
        schema_context_preview=cached.full_context_text,
    )


@app.delete("/session/{session_id}", response_model=SessionDeleteResponse, tags=["Session"])
async def delete_session_endpoint(
    session_id: str = Path(..., min_length=1, max_length=128)
) -> SessionDeleteResponse:
    """Clear conversation history for the given session_id."""
    ctx = get_container()
    deleted = await ctx.session_store.clear_session(session_id)
    return SessionDeleteResponse(
        status="ok",
        session_id=session_id,
        deleted_turns=deleted,
        message=f"Cleared {deleted} conversation turn(s) for session '{session_id}'.",
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_endpoint() -> HealthResponse:
    """Check MariaDB/MySQL connectivity, LLM API reachability, and schema cache readiness."""
    ctx = get_container()

    db_ok, db_version, db_latency, db_err = await ctx.db_manager.test_connection()
    llm_ok, llm_latency, llm_meta, llm_err = await ctx.llm_client.check_health()

    cached = ctx.schema_inspector.cached_schema
    cache_ok = cached is not None

    db_health = ComponentHealth(
        status="up" if db_ok else "down",
        detail=f"Connected ({db_version})" if db_ok else (db_err or "Connection failed"),
        latency_ms=db_latency,
        metadata={"database": ctx.settings.db_name, "version": db_version},
    )

    provider = ctx.settings.llm_provider.strip().lower()
    active_model = ctx.settings.effective_sql_model
    if llm_ok and not llm_meta.get("model_available", False):
        llm_status = "degraded"
        llm_detail = (
            f"{provider} reachable, but configured model '{active_model}' was not found"
        )
    elif llm_ok:
        llm_status = "up"
        llm_detail = f"Connected ({provider}, model: {active_model})"
    else:
        llm_status = "down"
        llm_detail = llm_err or f"{provider} unreachable"

    llm_health = ComponentHealth(
        status=llm_status,
        detail=llm_detail,
        latency_ms=llm_latency,
        metadata=llm_meta,
    )

    schema_health = ComponentHealth(
        status="ready" if cache_ok else "empty",
        detail=(
            f"Cached {cached.table_count} table(s)"
            if cached
            else "Schema not yet cached; call POST /refresh-schema"
        ),
        metadata={
            "table_count": cached.table_count if cached else 0,
            "refreshed_at": cached.refreshed_at.isoformat() if cached else None,
        },
    )

    overall = "healthy" if (db_ok and llm_ok and llm_meta.get("model_available", False)) else "degraded"
    return HealthResponse(
        status=overall,
        timestamp=datetime.now(timezone.utc),
        database=db_health,
        llm=llm_health,
        schema_cache=schema_health,
    )


@app.get("/", tags=["Info"])
async def api_root() -> Dict[str, object]:
    """API root metadata and available endpoints."""
    return {
        "service": "Dynamic Text-to-SQL AI Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "chat": "POST /chat",
            "refresh_schema": "POST /refresh-schema",
            "schema": "GET /schema",
            "delete_session": "DELETE /session/{session_id}",
            "health": "GET /health",
        },
    }
