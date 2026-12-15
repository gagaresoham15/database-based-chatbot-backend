"""Automated unit and integration tests for the Dynamic Text-to-SQL Chatbot API."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from database import SessionStore, serialize_db_value, serialize_row
from llm_agent import (
    GeminiClient,
    TextToSQLAgent,
    extract_sql_from_text,
    validate_readonly_sql,
)
from models import (
    CachedSchema,
    ColumnSchema,
    ForeignKeySchema,
    Settings,
    TableSchema,
)
from schema_inspector import SchemaInspector, _is_header_artifact_row


class TestSerializationAndGuardrail(unittest.TestCase):
    def test_serialize_db_values(self) -> None:
        self.assertEqual(serialize_db_value(Decimal("10.00")), 10)
        self.assertEqual(serialize_db_value(Decimal("98.75")), 98.75)
        self.assertEqual(serialize_db_value(date(2026, 5, 1)), "2026-05-01")
        self.assertEqual(
            serialize_db_value(datetime(2026, 5, 1, 14, 30, 0)),
            "2026-05-01T14:30:00",
        )
        self.assertEqual(serialize_db_value(timedelta(hours=2, minutes=5, seconds=9)), "02:05:09")
        self.assertEqual(serialize_db_value(b"hello"), "hello")

        row = serialize_row({"qty": Decimal("1.250"), "dt": date(2026, 1, 2)})
        self.assertEqual(row, {"qty": 1.25, "dt": "2026-01-02"})

    def test_extract_sql_from_fences_and_json(self) -> None:
        fenced = "```sql\nSELECT id, name FROM clients LIMIT 5;\n```"
        self.assertEqual(extract_sql_from_text(fenced), "SELECT id, name FROM clients LIMIT 5;")

        js = json.dumps({"sql": "SELECT COUNT(*) AS cnt FROM batch_product"})
        self.assertEqual(extract_sql_from_text(js), "SELECT COUNT(*) AS cnt FROM batch_product")

    def test_guardrail_allows_safe_queries(self) -> None:
        safe_queries = [
            "SELECT * FROM batch_product LIMIT 10;",
            "SELECT CAST(NULLIF(TRIM(REPLACE(purity, '%', '')), '') AS DECIMAL(10,3)) AS p FROM batch_product WHERE batch_no != 'batch_no'",
            "WITH ranked AS (SELECT id, created_at, updated_at FROM analysis_reports) SELECT * FROM ranked LIMIT 5",
            "SELECT c.company_name, r.report_no FROM analysis_reports r JOIN a_clients c ON r.client_id = c.id WHERE LOWER(r.overall_status) LIKE LOWER('%pending%')",
        ]
        for q in safe_queries:
            ok, cleaned, err = validate_readonly_sql(q)
            self.assertTrue(ok, f"Expected safe query to pass: {q} | err={err}")
            self.assertTrue(len(cleaned) > 0)

    def test_guardrail_blocks_unsafe_queries(self) -> None:
        unsafe_queries = [
            "DROP TABLE batch_product;",
            "DELETE FROM a_clients WHERE id = 1;",
            "UPDATE batch_product SET purity = '99%' WHERE id = 1",
            "INSERT INTO a_clients (company_name) VALUES ('hack')",
            "ALTER TABLE batch_product ADD COLUMN x INT",
            "TRUNCATE TABLE analysis_reports",
            "GRANT ALL PRIVILEGES ON *.* TO 'evil'@'%'",
            "SELECT * FROM batch_product; DROP TABLE batch_product;",
            "SELECT * FROM batch_product WHERE id = 1 /* ; */ ; DELETE FROM users",
            "WITH x AS (DELETE FROM batch_product RETURNING *) SELECT * FROM x",
            "SELECT * FROM batch_product INTO OUTFILE '/tmp/dump.txt'",
            "SELECT SLEEP(10)",
            "REPLACE INTO batch_product VALUES (1, 'a')",
        ]
        for q in unsafe_queries:
            ok, _, err = validate_readonly_sql(q)
            self.assertFalse(ok, f"Expected unsafe query to be blocked: {q}")
            self.assertIsNotNone(err)


class TestSchemaAndSession(unittest.TestCase):
    def test_header_artifact_detection(self) -> None:
        self.assertTrue(_is_header_artifact_row({"batch_no": "batch_no", "purity": "purity"}))
        self.assertTrue(_is_header_artifact_row({"batch_no": "COL 1", "product_name": "COL 2"}))
        self.assertFalse(
            _is_header_artifact_row({"batch_no": "CL-117-ASCA", "purity": "98.5%"})
        )

    def test_dynamic_schema_context_pruning(self) -> None:
        tables = []
        for i in range(25):
            tables.append(
                TableSchema(
                    name=f"sample_table_{i}",
                    row_estimate=100 + i,
                    columns=[
                        ColumnSchema(name="id", data_type="int(11)", is_primary_key=True),
                        ColumnSchema(
                            name=f"metric_{i}",
                            data_type="varchar(100)",
                            sample_values=["98.5%", "0.5 gm"],
                        ),
                        ColumnSchema(
                            name="description",
                            data_type="text",
                            sample_values=[f"Details for entity {i}"],
                        ),
                    ],
                    foreign_keys=(
                        [
                            ForeignKeySchema(
                                constrained_columns=["id"],
                                referred_table="sample_table_0",
                                referred_columns=["id"],
                                inferred=True,
                            )
                        ]
                        if i == 1
                        else []
                    ),
                )
            )

        cfg = Settings(max_schema_chars=1800)
        inspector = SchemaInspector(MagicMock(), cfg)
        cached = CachedSchema(
            database_name="test_db",
            db_version="10.11.6-MariaDB",
            refreshed_at=datetime.now(timezone.utc),
            table_count=len(tables),
            tables=tables,
            full_context_text="",
        )
        cached.full_context_text = inspector.format_schema_context(cached)
        inspector._cached_schema = cached

        ctx = inspector.get_schema_context(question="Show metric_14 from sample_table_14")
        self.assertIn("ALL TABLES OVERVIEW", ctx)
        self.assertIn("TABLE `sample_table_14`", ctx)
        self.assertLessEqual(len(ctx), 1850)

    def test_session_store_crud(self) -> None:
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            store = SessionStore(path)

            async def run_ops() -> None:
                from models import ConversationTurn

                await store.add_turn(
                    ConversationTurn(
                        session_id="s1",
                        question="Show top 3 batches",
                        resolved_question="Show top 3 batches",
                        generated_sql="SELECT batch_no FROM batch_product LIMIT 3",
                        answer="Here are 3 batches.",
                        record_count=3,
                        result_preview='[{"batch_no": "B1"}]',
                        created_at=datetime.now(timezone.utc),
                    )
                )
                turns = await store.get_recent_turns("s1", limit=5)
                self.assertEqual(len(turns), 1)
                self.assertEqual(turns[0].question, "Show top 3 batches")
                deleted = await store.clear_session("s1")
                self.assertEqual(deleted, 1)
                self.assertEqual(await store.get_recent_turns("s1", limit=5), [])

            asyncio.run(run_ops())
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestAgenticPipelineAndAPI(unittest.TestCase):
    def test_self_correction_loop_and_follow_up(self) -> None:
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            cfg = Settings(session_db_path=path, max_sql_retries=3)
            store = SessionStore(path)

            db_manager = MagicMock()
            # First execution throws DB error, second succeeds
            db_manager.execute_readonly_query = AsyncMock(
                side_effect=[
                    Exception("1054, Unknown column 'wrong_col' in 'field list'"),
                    ([{"batch_no": "CL-117", "purity": "99.2%"}], 1),
                ]
            )

            inspector = MagicMock()
            inspector.cached_schema = CachedSchema(
                database_name="u213260077_portal_data",
                db_version="10.11.6-MariaDB",
                refreshed_at=datetime.now(timezone.utc),
                table_count=1,
                tables=[],
                full_context_text="TABLE `batch_product` (id, batch_no, purity)",
            )
            inspector.get_schema_context = MagicMock(
                return_value="TABLE `batch_product` (id, batch_no, purity)"
            )

            ollama = MagicMock()
            # Sequence of LLM calls:
            # 1. Resolve context (Step A)
            # 2. Initial SQL (Step B - will be blocked by guardrail!)
            # 3. Retry 1 SQL (Step D - valid SQL, but DB raises unknown column!)
            # 4. Retry 2 SQL (Step D - valid SQL, DB succeeds!)
            # 5. Synthesize answer (Step E)
            ollama.chat = AsyncMock(
                side_effect=[
                    json.dumps(
                        {
                            "intent": "database_query",
                            "resolved_question": "What is the purity of batch CL-117?",
                            "direct_reply": None,
                        }
                    ),
                    "DELETE FROM batch_product",  # Attempt 0: blocked by guardrail
                    "SELECT wrong_col FROM batch_product LIMIT 1",  # Retry 1: DB error
                    "SELECT batch_no, purity FROM batch_product WHERE batch_no LIKE '%CL-117%' LIMIT 1",  # Retry 2: succeeds
                    "Batch CL-117 has a purity of 99.2%.",
                ]
            )

            agent = TextToSQLAgent(
                db_manager=db_manager,
                schema_inspector=inspector,
                session_store=store,
                llm_client=ollama,
                settings=cfg,
            )

            state = asyncio.run(agent.run("sess-1", "What is its purity?"))
            self.assertEqual(state.retries_used, 2)
            self.assertEqual(state.record_count, 1)
            self.assertEqual(state.data[0]["purity"], "99.2%")
            self.assertIn("99.2%", state.answer)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_fastapi_endpoints(self) -> None:
        import main

        mock_schema = CachedSchema(
            database_name="u213260077_portal_data",
            db_version="10.11.6-MariaDB",
            refreshed_at=datetime.now(timezone.utc),
            table_count=1,
            tables=[
                TableSchema(
                    name="batch_product",
                    row_estimate=10,
                    columns=[ColumnSchema(name="id", data_type="int(11)", is_primary_key=True)],
                    foreign_keys=[],
                    sample_rows=[{"id": 1}],
                )
            ],
            full_context_text="TABLE `batch_product`...",
        )

        with patch("main.AppContainer") as MockContainer:
            inst = MockContainer.return_value
            inst.settings = Settings()
            inst.schema_inspector.cached_schema = mock_schema
            inst.schema_inspector.refresh_schema = AsyncMock(return_value=mock_schema)
            inst.db_manager.test_connection = AsyncMock(
                return_value=(True, "10.11.6-MariaDB", 2.5, None)
            )
            inst.llm_client.check_health = AsyncMock(
                return_value=(
                    True,
                    5.1,
                    {
                        "provider": "gemini",
                        "configured_model": "gemini-3.5-flash-lite",
                        "model_available": True,
                    },
                    None,
                )
            )
            inst.llm_client.close = AsyncMock()
            inst.session_store.clear_session = AsyncMock(return_value=2)
            inst.chat_history_db.run_migrations = MagicMock()
            inst.chat_history_db.dispose = MagicMock()
            inst.chat_history_service.ensure_conversation = AsyncMock()
            inst.chat_history_service.record_user_turn_fast = AsyncMock(
                return_value=(MagicMock(), MagicMock(id="u1"))
            )
            inst.chat_history_service.append_message = AsyncMock(
                return_value=(MagicMock(), MagicMock())
            )
            inst.chat_history_service.auto_generate_title = AsyncMock()

            mock_state = MagicMock()
            mock_state.session_id = "demo"
            mock_state.answer = "Top batch is CL-117."
            mock_state.generated_sql = "SELECT batch_no FROM batch_product LIMIT 1"
            mock_state.data = [{"batch_no": "CL-117"}]
            mock_state.record_count = 1
            mock_state.retries_used = 0
            inst.agent.run = AsyncMock(return_value=mock_state)

            with TestClient(main.app) as client:
                root_resp = client.get("/")
                self.assertEqual(root_resp.status_code, 200)
                self.assertEqual(
                    root_resp.json()["service"],
                    "Dynamic Text-to-SQL AI Chatbot API",
                )

                health_resp = client.get("/health")
                self.assertEqual(health_resp.status_code, 200)
                self.assertEqual(health_resp.json()["status"], "healthy")
                self.assertEqual(health_resp.json()["llm"]["status"], "up")

                schema_resp = client.get("/schema")
                self.assertEqual(schema_resp.status_code, 200)
                self.assertEqual(schema_resp.json()["table_count"], 1)

                refresh_resp = client.post("/refresh-schema")
                self.assertEqual(refresh_resp.status_code, 200)
                self.assertEqual(refresh_resp.json()["status"], "ok")

                chat_resp = client.post(
                    "/chat",
                    json={"session_id": "demo", "question": "Show top batch", "include_sql": True},
                )
                self.assertEqual(chat_resp.status_code, 200)
                body = chat_resp.json()
                self.assertEqual(body["record_count"], 1)
                self.assertEqual(body["generated_sql"], "SELECT batch_no FROM batch_product LIMIT 1")

                chat_nosql = client.post(
                    "/chat",
                    json={"session_id": "demo", "question": "Show top batch", "include_sql": False},
                )
                self.assertEqual(chat_nosql.status_code, 200)
                self.assertIsNone(chat_nosql.json()["generated_sql"])

                del_resp = client.delete("/session/demo")
                self.assertEqual(del_resp.status_code, 200)
                self.assertEqual(del_resp.json()["deleted_turns"], 2)


    def test_gemini_extract_text(self) -> None:
        sample_resp = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "internal thought", "thought": True},
                            {"text": "SELECT COUNT(*) AS total FROM batch_product"},
                        ]
                    }
                }
            ]
        }
        self.assertEqual(
            GeminiClient._extract_text(sample_resp),
            "SELECT COUNT(*) AS total FROM batch_product",
        )

    def test_clean_error_responses(self) -> None:
        import httpx
        from sqlalchemy.exc import OperationalError
        import main

        with patch("main.AppContainer") as MockContainer:
            inst = MockContainer.return_value
            inst.settings = Settings()
            inst.schema_inspector.cached_schema = None
            inst.schema_inspector.refresh_schema = AsyncMock(
                side_effect=OperationalError("stmt", {}, Exception("1045 Access denied"))
            )
            inst.db_manager.dispose = MagicMock()
            inst.llm_client.close = AsyncMock()
            inst.chat_history_db.run_migrations = MagicMock()
            inst.chat_history_db.dispose = MagicMock()
            inst.chat_history_service.ensure_conversation = AsyncMock()
            inst.chat_history_service.record_user_turn_fast = AsyncMock(
                return_value=(MagicMock(), MagicMock(id="u1"))
            )
            inst.chat_history_service.append_message = AsyncMock(
                return_value=(MagicMock(), MagicMock(id="u1"))
            )
            inst.chat_history_service.delete_message = AsyncMock()

            with TestClient(main.app, raise_server_exceptions=False) as client:
                # 1. Validation error (422) returns clean message
                r422 = client.post("/chat", json={"session_id": "s1", "question": "   "})
                self.assertEqual(r422.status_code, 422)
                self.assertTrue(r422.json()["error"])
                self.assertEqual(r422.json()["error_type"], "validation_error")

                # 2. LLM timeout (504) returns clean message without raw URLs/stack trace
                inst.agent.run = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))
                r504 = client.post("/chat", json={"session_id": "s1", "question": "Count rows"})
                self.assertEqual(r504.status_code, 504)
                self.assertEqual(r504.json()["error_type"], "llm_timeout")
                self.assertNotIn("sqlalche.me", r504.json()["message"])

                # 3. DB error (503) hides raw PyMySQL/SQLAlchemy boilerplate
                inst.agent.run = AsyncMock(
                    side_effect=OperationalError(
                        "SELECT 1", {}, Exception("(1045, \"Access denied for user 'secret'@'host'\")")
                    )
                )
                r503 = client.post("/chat", json={"session_id": "s1", "question": "Count rows"})
                self.assertEqual(r503.status_code, 503)
                self.assertEqual(r503.json()["error_type"], "database_error")
                self.assertNotIn("secret", r503.json()["message"])
                self.assertIn("Database authentication failed", r503.json()["message"])

    def test_step_a_skip_heuristics(self) -> None:
        from models import ConversationTurn

        self.assertTrue(TextToSQLAgent._can_skip_context_resolution("Show top 5 chemical products", []))
        self.assertFalse(TextToSQLAgent._can_skip_context_resolution("What is its purity?", []))
        self.assertFalse(TextToSQLAgent._can_skip_context_resolution("who developed you", []))
        self.assertFalse(TextToSQLAgent._can_skip_context_resolution("tula koni banavale ahe", []))
        self.assertFalse(TextToSQLAgent._can_skip_context_resolution("what is your name", []))
        self.assertFalse(TextToSQLAgent._can_skip_context_resolution("hii", []))

        turn = ConversationTurn(
            session_id="s",
            question="Show batches",
            resolved_question="Show batches",
            generated_sql="SELECT 1",
            answer="ok",
            record_count=1,
            created_at=datetime.now(timezone.utc),
        )
        self.assertFalse(TextToSQLAgent._can_skip_context_resolution("Show top 5 chemical products", [turn]))


if __name__ == "__main__":
    unittest.main()
