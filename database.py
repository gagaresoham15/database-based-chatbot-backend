"""Database connection pooling, JSON-safe query execution, and SQLite session store."""

from __future__ import annotations

import asyncio
import base64
import logging
import sqlite3
import threading
import time
from datetime import date, datetime, time as dt_time, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from models import ConversationTurn, Settings

logger = logging.getLogger(__name__)


def serialize_db_value(value: Any) -> Any:
    """Convert database driver values (Decimal, date, datetime, timedelta, bytes) to JSON-safe types."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, Decimal):
        if value.is_nan() or value.is_infinite():
            return str(value)
        if value == value.to_integral_value() and abs(value) <= 10**15:
            return int(value)
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (date, dt_time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        total_seconds = int(value.total_seconds())
        hours, remainder = divmod(abs(total_seconds), 3600)
        minutes, seconds = divmod(remainder, 60)
        sign = "-" if total_seconds < 0 else ""
        return f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}"
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"base64:{base64.b64encode(raw).decode('ascii')}"
    return str(value)


def serialize_row(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize all values in a SQLAlchemy row mapping."""
    return {str(k): serialize_db_value(v) for k, v in mapping.items()}


class DatabaseManager:
    """Manages the MariaDB/MySQL SQLAlchemy engine and safe read-only query execution."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine: Engine = create_engine(
            settings.sqlalchemy_database_uri,
            pool_pre_ping=True,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_recycle=settings.db_pool_recycle,
            connect_args={
                "connect_timeout": 10,
                "read_timeout": settings.db_query_timeout_seconds,
                "write_timeout": settings.db_query_timeout_seconds,
            },
            future=True,
        )

    def _check_connection_sync(self) -> Tuple[bool, str, float, Optional[str]]:
        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                version_row = conn.execute(text("SELECT VERSION()")).fetchone()
                version = str(version_row[0]) if version_row else "Unknown"
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return True, version, latency_ms, None
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.warning("Database health check failed: %s", exc)
            return False, "Unavailable", latency_ms, str(exc)

    async def test_connection(self) -> Tuple[bool, str, float, Optional[str]]:
        """Asynchronously test database connectivity and return (ok, version, latency_ms, error)."""
        return await asyncio.to_thread(self._check_connection_sync)

    def _execute_readonly_sync(
        self, sql: str, max_rows: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], int]:
        limit = max_rows or self.settings.max_result_rows
        with self.engine.connect() as conn:
            # Enforce read-only transaction at DB session level where supported.
            try:
                conn.execute(text("SET TRANSACTION READ ONLY"))
            except SQLAlchemyError:
                pass

            result = conn.execute(text(sql))
            keys = list(result.keys())
            rows_raw = result.fetchmany(limit)
            rows: List[Dict[str, Any]] = []
            for row in rows_raw:
                mapping = {keys[i]: row[i] for i in range(len(keys))}
                rows.append(serialize_row(mapping))
            # Always roll back read-only transaction cleanly
            conn.rollback()
            return rows, len(rows)

    async def execute_readonly_query(
        self, sql: str, max_rows: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Execute a validated read-only SQL query and return JSON-serializable rows."""
        return await asyncio.to_thread(self._execute_readonly_sync, sql, max_rows)

    def dispose(self) -> None:
        """Dispose the SQLAlchemy engine connection pool."""
        self.engine.dispose()


class SessionStore:
    """Thread-safe SQLite-backed conversation history store keyed by session_id."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._get_conn() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_turns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        question TEXT NOT NULL,
                        resolved_question TEXT NOT NULL,
                        generated_sql TEXT,
                        answer TEXT NOT NULL,
                        record_count INTEGER NOT NULL DEFAULT 0,
                        result_preview TEXT,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_session_turns
                    ON conversation_turns (session_id, id);
                    """
                )
                conn.commit()

    def _add_turn_sync(self, turn: ConversationTurn) -> None:
        with self._lock:
            with self._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO conversation_turns (
                        session_id, question, resolved_question, generated_sql,
                        answer, record_count, result_preview, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        turn.session_id,
                        turn.question,
                        turn.resolved_question,
                        turn.generated_sql,
                        turn.answer,
                        turn.record_count,
                        turn.result_preview,
                        turn.created_at.isoformat(),
                    ),
                )
                conn.commit()

    async def add_turn(self, turn: ConversationTurn) -> None:
        """Persist a completed conversation turn."""
        await asyncio.to_thread(self._add_turn_sync, turn)

    def _get_recent_turns_sync(
        self, session_id: str, limit: int
    ) -> List[ConversationTurn]:
        with self._lock:
            with self._get_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT session_id, question, resolved_question, generated_sql,
                           answer, record_count, result_preview, created_at
                    FROM conversation_turns
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()

        turns: List[ConversationTurn] = []
        for row in reversed(rows):
            created_raw = row["created_at"]
            try:
                created_at = datetime.fromisoformat(created_raw)
            except ValueError:
                created_at = datetime.now(timezone.utc)
            turns.append(
                ConversationTurn(
                    session_id=row["session_id"],
                    question=row["question"],
                    resolved_question=row["resolved_question"],
                    generated_sql=row["generated_sql"],
                    answer=row["answer"],
                    record_count=row["record_count"],
                    result_preview=row["result_preview"],
                    created_at=created_at,
                )
            )
        return turns

    async def get_recent_turns(
        self, session_id: str, limit: int = 8
    ) -> List[ConversationTurn]:
        """Fetch recent conversation turns for a session in chronological order."""
        return await asyncio.to_thread(self._get_recent_turns_sync, session_id, limit)

    def _clear_session_sync(self, session_id: str) -> int:
        with self._lock:
            with self._get_conn() as conn:
                cursor = conn.execute(
                    "DELETE FROM conversation_turns WHERE session_id = ?",
                    (session_id,),
                )
                conn.commit()
                return cursor.rowcount

    async def clear_session(self, session_id: str) -> int:
        """Delete all stored turns for a session and return the count deleted."""
        return await asyncio.to_thread(self._clear_session_sync, session_id)
