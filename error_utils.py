"""Clean, safe error formatting helpers so clients never see raw stack traces or internal DB/URL details."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, Tuple

import httpx
from sqlalchemy.exc import SQLAlchemyError, TimeoutError as SATimeoutError


def sanitize_db_error_message(exc: Exception) -> str:
    """Convert raw SQLAlchemy/PyMySQL exceptions into clean, user-friendly messages."""
    raw = str(exc or "")
    low = raw.lower()

    if "1045" in raw or "access denied" in low:
        return "Database authentication failed. Please verify database credentials and remote access settings."
    if "1040" in raw or "1203" in raw or "too many connections" in low or "max_user_connections" in low:
        return "Database is currently experiencing high traffic. Please try again in a few seconds."
    if "queuepool limit" in low or isinstance(exc, SATimeoutError):
        return "Server is currently handling high load. Please try again in a few seconds."
    if "1205" in raw or "1213" in raw or "lock wait timeout" in low or "deadlock" in low:
        return "Database is temporarily busy. Please retry your request shortly."
    if "2006" in raw or "2013" in raw or "gone away" in low or "lost connection" in low or "ssleoferror" in low:
        return "Database connection was interrupted temporarily. Please try again."
    if "2002" in raw or "2003" in raw or "timed out" in low or "can't connect" in low or "connection refused" in low:
        return "Unable to reach the database server right now. Please try again shortly."
    if "1049" in raw or "unknown database" in low:
        return "Configured database was not found on the server."
    if "1142" in raw or "command denied" in low:
        return "This database operation is not permitted."
    if "1146" in raw or "doesn't exist" in low:
        return "Requested table was not found in the database."
    if "1054" in raw or "unknown column" in low:
        return "Requested column was not found in the database."
    if "1064" in raw or "syntax" in low:
        return "The generated database query had a syntax issue."
    return "A database error occurred while processing your request."


def format_http_or_llm_error(exc: httpx.HTTPError) -> Tuple[int, str, str]:
    """Map httpx / Gemini / Ollama errors to (status_code, error_type, clean_message)."""
    if isinstance(exc, httpx.TimeoutException):
        return (
            504,
            "llm_timeout",
            "The AI service took too long to respond. Please try again.",
        )
    if isinstance(exc, httpx.ConnectError):
        return (
            503,
            "llm_unreachable",
            "Could not connect to the AI service. Please verify it is reachable.",
        )
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code if exc.response is not None else 502
        raw_msg = str(exc)
        if status in (401, 403):
            return (
                502,
                "llm_auth_error",
                "AI service authentication failed. Please check your configured API key.",
            )
        if status == 404:
            if "ollama pull" in raw_msg.lower():
                # Preserve helpful pull hint without raw HTTP boilerplate
                m = re.search(r"\(Run:\s*ollama pull [^)]+\)", raw_msg)
                hint = f" {m.group(0)}" if m else ""
                return (
                    502,
                    "llm_model_not_found",
                    f"Configured AI model was not found.{hint}",
                )
            return (
                502,
                "llm_model_not_found",
                "Configured AI model is unavailable or not found.",
            )
        if status == 429:
            return (
                429,
                "llm_rate_limited",
                "AI service rate limit reached. Please wait a few seconds and try again.",
            )
        if status >= 500:
            return (
                503,
                "llm_unavailable",
                "AI service is temporarily busy or unavailable. Please try again in a few seconds.",
            )
        return (
            502,
            "llm_request_error",
            "AI service rejected the request. Please try again.",
        )
    return (
        503,
        "llm_error",
        "AI service is temporarily unavailable. Please try again.",
    )


def format_exception_response(exc: Exception) -> Tuple[int, Dict[str, Any]]:
    """Map any backend exception to (http_status, clean_json_body)."""
    if isinstance(exc, httpx.HTTPError):
        status_code, err_type, msg = format_http_or_llm_error(exc)
    elif isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        status_code = 504
        err_type = "request_timeout"
        msg = "The request took too long to process under current load. Please try again."
    elif isinstance(exc, SQLAlchemyError):
        status_code = 503
        err_type = "database_error"
        msg = sanitize_db_error_message(exc)
    elif isinstance(exc, PermissionError):
        status_code = 403
        err_type = "forbidden"
        msg = "You do not have permission to access this conversation."
    elif isinstance(exc, KeyError):
        status_code = 404
        err_type = "not_found"
        msg = "Requested conversation or resource was not found."
    elif isinstance(exc, ValueError):
        status_code = 400
        err_type = "bad_request"
        msg = str(exc) or "Invalid request."
    elif isinstance(exc, RuntimeError) and "GEMINI_API_KEY" in str(exc):
        status_code = 500
        err_type = "configuration_error"
        msg = "GEMINI_API_KEY is not configured. Please set it in .env."
    elif isinstance(exc, RuntimeError) and "Gemini blocked request" in str(exc):
        status_code = 422
        err_type = "llm_content_blocked"
        msg = "The AI service could not process this prompt. Please rephrase your question."
    else:
        status_code = 500
        err_type = "internal_error"
        msg = "Something went wrong while processing your request. Please try again."

    return status_code, {
        "error": True,
        "status_code": status_code,
        "error_type": err_type,
        "message": msg,
        "detail": msg,
    }


async def execute_agent_guarded(ctx: Any, session_id: str, question: str) -> Any:
    """
    Execute `ctx.agent.run` bounded by an optional concurrency semaphore and
    overall request timeout ceiling so traffic bursts never exhaust memory or hang.
    """
    from fastapi import HTTPException

    sem = getattr(ctx, "request_semaphore", None)
    cfg = getattr(ctx, "settings", None)
    raw_timeout = getattr(cfg, "request_timeout_seconds", 25.0) if cfg is not None else 25.0
    timeout_s = float(raw_timeout) if isinstance(raw_timeout, (int, float)) and raw_timeout > 0 else 25.0

    if isinstance(sem, asyncio.Semaphore):
        try:
            await asyncio.wait_for(sem.acquire(), timeout=3.0)
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=503,
                detail="Server is currently handling high traffic. Please try again in a few seconds.",
            ) from exc
        try:
            return await asyncio.wait_for(
                ctx.agent.run(session_id=session_id, question=question),
                timeout=timeout_s,
            )
        finally:
            sem.release()

    return await asyncio.wait_for(
        ctx.agent.run(session_id=session_id, question=question),
        timeout=timeout_s,
    )
