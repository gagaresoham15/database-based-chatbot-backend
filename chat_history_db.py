"""Isolated SQLAlchemy engine, session management, and migrations for local chat_history_db."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import contextmanager
from typing import Iterator, Optional, Tuple

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from models import Settings

logger = logging.getLogger(__name__)


class ChatHistoryBase(DeclarativeBase):
    """Separate SQLAlchemy DeclarativeBase reserved exclusively for chat_history_db."""


class ChatHistoryDatabaseManager:
    """
    Manages the isolated SQLAlchemy engine and sessions for `chat_history_db`.
    Strictly separated from the Hostinger production DatabaseManager.
    """

    def __init__(self, settings: Settings, database_uri: Optional[str] = None) -> None:
        self.settings = settings
        uri = database_uri or settings.chat_history_database_uri
        is_sqlite = uri.startswith("sqlite")

        engine_kwargs: dict = {
            "pool_pre_ping": True,
            "future": True,
        }
        if not is_sqlite:
            engine_kwargs.update(
                {
                    "pool_size": settings.chat_history_db_pool_size,
                    "max_overflow": settings.chat_history_db_max_overflow,
                    "pool_timeout": settings.db_pool_timeout_seconds,
                    "pool_recycle": settings.chat_history_db_pool_recycle,
                    "connect_args": {
                        "connect_timeout": 10,
                    },
                }
            )
        else:
            engine_kwargs["connect_args"] = {"check_same_thread": False}

        self.engine: Engine = create_engine(uri, **engine_kwargs)

        if not is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _set_utc_session_timezone(dbapi_connection, _connection_record) -> None:
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("SET time_zone = '+00:00'")
                finally:
                    cursor.close()

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session scope for chat_history_db."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    @contextmanager
    def read_session_scope(self) -> Iterator[Session]:
        """Provide a fast read-only session scope without commit overhead on GET endpoints."""
        session = self.SessionLocal()
        try:
            yield session
        finally:
            session.close()

    def run_migrations(self) -> None:
        """
        Safely create chat_history_db tables and record schema version.
        Targets ONLY `self.engine` (`chat_history_db`), never the production database.
        """
        # Import models to register metadata before create_all
        import chat_history_models  # noqa: F401

        ChatHistoryBase.metadata.create_all(bind=self.engine)

        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS chat_history_schema_migrations (
                        version VARCHAR(64) PRIMARY KEY,
                        applied_at DATETIME(3) NOT NULL
                    )
                    """
                )
                if not str(self.engine.url).startswith("sqlite")
                else text(
                    """
                    CREATE TABLE IF NOT EXISTS chat_history_schema_migrations (
                        version VARCHAR(64) PRIMARY KEY,
                        applied_at TEXT NOT NULL
                    )
                    """
                )
            )
            existing = conn.execute(
                text("SELECT version FROM chat_history_schema_migrations WHERE version = :v"),
                {"v": "001_initial_chat_history_tables"},
            ).fetchone()
            if not existing:
                from chat_history_models import utc_now_ms_naive

                conn.execute(
                    text(
                        "INSERT INTO chat_history_schema_migrations (version, applied_at) "
                        "VALUES (:v, :ts)"
                    ),
                    {"v": "001_initial_chat_history_tables", "ts": utc_now_ms_naive()},
                )
        logger.info("chat_history_db migrations verified cleanly.")

    def _test_connection_sync(self) -> Tuple[bool, str, float, Optional[str]]:
        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                ver_row = conn.execute(text("SELECT VERSION()")).fetchone()
                version = str(ver_row[0]) if ver_row else "Unknown"
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return True, version, latency_ms, None
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.warning("chat_history_db health check failed: %s", exc)
            return False, "Unavailable", latency_ms, str(exc)

    async def test_connection(self) -> Tuple[bool, str, float, Optional[str]]:
        """Asynchronously test connectivity to local chat_history_db."""
        return await asyncio.to_thread(self._test_connection_sync)

    def dispose(self) -> None:
        """Dispose the isolated chat_history_db connection pool."""
        self.engine.dispose()
