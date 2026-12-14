"""Tests for isolated ChatGPT-style chat history API, timestamps, edit history, search, and pagination."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from chat_history_db import ChatHistoryDatabaseManager
from chat_history_models import IST_TZ, Conversation, Message, to_ist_iso, utc_now_ms_naive
from chat_history_service import ChatHistoryService, classify_history_group, generate_title_from_question
from models import CachedSchema, ColumnSchema, Settings, TableSchema


class TestChatHistoryIsolationAndLogic(unittest.TestCase):
    def setUp(self) -> None:
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.settings = Settings()
        self.history_db = ChatHistoryDatabaseManager(
            self.settings, database_uri=f"sqlite:///{self.db_path}"
        )
        self.history_db.run_migrations()
        self.service = ChatHistoryService(self.history_db)

    def tearDown(self) -> None:
        self.history_db.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_ist_millisecond_timestamps_and_grouping(self) -> None:
        now_utc = utc_now_ms_naive()
        ist_iso = to_ist_iso(now_utc)
        self.assertIsNotNone(ist_iso)
        self.assertTrue(ist_iso.endswith("+05:30"), f"Expected +05:30 IST offset, got {ist_iso}")
        # Check millisecond precision (.mmm+05:30)
        self.assertRegex(ist_iso, r"\.\d{3}\+05:30$")

        ref_ist = datetime(2026, 12, 14, 15, 0, 0, tzinfo=IST_TZ)
        self.assertEqual(classify_history_group(ref_ist.astimezone(timezone.utc), now_ist=ref_ist), "Today")
        self.assertEqual(
            classify_history_group((ref_ist - timedelta(days=1)).astimezone(timezone.utc), now_ist=ref_ist),
            "Yesterday",
        )
        self.assertEqual(
            classify_history_group((ref_ist - timedelta(days=5)).astimezone(timezone.utc), now_ist=ref_ist),
            "Previous 7 Days",
        )
        self.assertEqual(
            classify_history_group((ref_ist - timedelta(days=20)).astimezone(timezone.utc), now_ist=ref_ist),
            "Previous 30 Days",
        )
        self.assertEqual(
            classify_history_group((ref_ist - timedelta(days=45)).astimezone(timezone.utc), now_ist=ref_ist),
            "Older",
        )

    def test_auto_title_generation(self) -> None:
        self.assertEqual(generate_title_from_question("   "), "New Chat")
        self.assertEqual(generate_title_from_question("Show top 5 batches"), "Show top 5 batches")
        long_q = "Show all pending analysis reports for Scope Pharma along with their test results and client contacts"
        title = generate_title_from_question(long_q, max_len=50)
        self.assertLessEqual(len(title), 50)
        self.assertTrue(title.endswith("..."))

    def test_smart_auto_title_and_greeting_upgrade(self) -> None:
        async def run_title_flow() -> None:
            conv = await self.service.create_conversation(user_id="user-title")
            self.assertEqual(conv.title, "New Chat")

            fake_llm = MagicMock()
            fake_llm.chat = AsyncMock(
                side_effect=[
                    '"General Greeting"',
                    "Pending Analysis Reports.",
                ]
            )

            # Turn 1: raw casual greeting "hii" -> proper title "General Greeting"
            titled1 = await self.service.auto_generate_title(
                chat_id=conv.id,
                user_id="user-title",
                question="hii",
                answer="Hello! How can I help you?",
                llm_client=fake_llm,
            )
            self.assertIsNotNone(titled1)
            self.assertEqual(titled1.title, "General Greeting")

            # Turn 2: real domain question upgrades generic greeting title -> "Pending Analysis Reports"
            titled2 = await self.service.auto_generate_title(
                chat_id=conv.id,
                user_id="user-title",
                question="Show pending analysis reports",
                answer="There are 4 pending reports.",
                llm_client=fake_llm,
            )
            self.assertIsNotNone(titled2)
            self.assertEqual(titled2.title, "Pending Analysis Reports")

            # Turn 3: subsequent question must NOT overwrite established specific title
            titled3 = await self.service.auto_generate_title(
                chat_id=conv.id,
                user_id="user-title",
                question="What about clients?",
                answer="Here are clients.",
                llm_client=fake_llm,
            )
            self.assertIsNone(titled3)

        asyncio.run(run_title_flow())

    def test_conversation_message_edit_search_and_pagination(self) -> None:
        async def run_flow() -> None:
            conv = await self.service.create_conversation(user_id="user-1")
            self.assertEqual(conv.title, "New Chat")

            # Add first user message -> auto-title
            conv_after, user_msg = await self.service.append_message(
                chat_id=conv.id,
                user_id="user-1",
                role="user",
                content="Show pending analysis reports",
            )
            self.assertEqual(conv_after.title, "Show pending analysis reports")

            _, assistant_msg = await self.service.append_message(
                chat_id=conv.id,
                user_id="user-1",
                role="assistant",
                content="Found 3 pending reports: RPT-101, RPT-102, RPT-103.",
            )
            self.assertGreaterEqual(assistant_msg.created_at, user_msg.created_at)

            # Edit user message and verify created_at is preserved while updated_at & edit_history update
            orig_created = user_msg.created_at
            edited, conv_id = await self.service.edit_user_message(
                message_id=user_msg.id,
                user_id="user-1",
                new_content="Show completed analysis reports",
                soft_delete_subsequent=True,
            )
            self.assertIsNotNone(edited)
            self.assertEqual(conv_id, conv.id)
            self.assertEqual(edited.created_at, orig_created)
            self.assertTrue(edited.is_edited)
            self.assertEqual(len(edited.edit_history), 1)
            self.assertEqual(edited.edit_history[0].previous_content, "Show pending analysis reports")

            # Verify subsequent assistant message was soft-deleted
            msgs_res = await self.service.list_messages(chat_id=conv.id, user_id="user-1")
            self.assertEqual(msgs_res.total, 1)

            # Rename conversation
            renamed = await self.service.rename_conversation(
                chat_id=conv.id, user_id="user-1", new_title="Analysis Reports Audit"
            )
            self.assertEqual(renamed.title, "Analysis Reports Audit")

            # Create extra conversations for pagination & search
            for i in range(4):
                c = await self.service.create_conversation(
                    user_id="user-1", title=f"Batch Query {i}"
                )
                await self.service.append_message(
                    chat_id=c.id, user_id="user-1", role="user", content=f"Purity check {i}"
                )

            page1 = await self.service.list_conversations(user_id="user-1", page=1, page_size=2)
            self.assertEqual(page1.total, 5)
            self.assertEqual(len(page1.items), 2)
            self.assertEqual(page1.total_pages, 3)

            # Search title and message content
            search_title = await self.service.search(user_id="user-1", query="Audit")
            self.assertEqual(search_title.total, 1)
            self.assertEqual(search_title.items[0].conversation.id, conv.id)

            search_msg = await self.service.search(user_id="user-1", query="completed analysis")
            self.assertEqual(search_msg.total, 1)
            self.assertEqual(search_msg.items[0].match_type, "message")

            # User isolation check
            other_user_list = await self.service.list_conversations(user_id="user-2")
            self.assertEqual(other_user_list.total, 0)

            # Delete message & delete conversation
            del_msg = await self.service.delete_message(message_id=user_msg.id, user_id="user-1")
            self.assertEqual(del_msg.status, "deleted")

            del_conv = await self.service.delete_conversation(chat_id=conv.id, user_id="user-1")
            self.assertEqual(del_conv.status, "deleted")

            after_del = await self.service.get_conversation_detail(chat_id=conv.id, user_id="user-1")
            self.assertIsNone(after_del)

        asyncio.run(run_flow())

    def test_delete_user_message_also_deletes_paired_assistant_response(self) -> None:
        async def run_delete_pair() -> None:
            conv = await self.service.create_conversation(user_id="user-del")
            _, u1 = await self.service.append_message(conv.id, "user-del", "user", "Q1")
            _, a1 = await self.service.append_message(conv.id, "user-del", "assistant", "A1")
            _, u2 = await self.service.append_message(conv.id, "user-del", "user", "Q2")
            _, a2 = await self.service.append_message(conv.id, "user-del", "assistant", "A2")

            del_res = await self.service.delete_message(message_id=u1.id, user_id="user-del")
            self.assertIsNotNone(del_res)
            self.assertEqual(del_res.id, u1.id)
            self.assertEqual(del_res.deleted_response_id, a1.id)
            self.assertEqual(del_res.deleted_response_ids, [a1.id])

            remaining = await self.service.list_messages(conv.id, "user-del")
            self.assertEqual(remaining.total, 2)
            self.assertEqual([m.id for m in remaining.items], [u2.id, a2.id])

        asyncio.run(run_delete_pair())


class TestChatHistoryAPIRoutes(unittest.TestCase):
    def setUp(self) -> None:
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.history_db = ChatHistoryDatabaseManager(
            Settings(), database_uri=f"sqlite:///{self.db_path}"
        )
        self.history_service = ChatHistoryService(self.history_db)

    def tearDown(self) -> None:
        self.history_db.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_all_chat_history_endpoints_and_existing_chat_flow(self) -> None:
        import main

        mock_schema = CachedSchema(
            database_name="u505801804_scopepharma_db",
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
                return_value=(True, "10.11.6-MariaDB", 2.0, None)
            )
            inst.db_manager.dispose = MagicMock()
            inst.llm_client.check_health = AsyncMock(
                return_value=(True, 3.0, {"provider": "gemini", "model_available": True}, None)
            )
            inst.llm_client.close = AsyncMock()
            inst.llm_client.chat = AsyncMock(
                side_effect=["Total Batches Inquiry", "Top 5 Products Overview"]
            )
            inst.session_store.clear_session = AsyncMock(return_value=0)
            inst.chat_history_db = self.history_db
            inst.chat_history_service = self.history_service

            async def fake_agent_run(session_id: str, question: str):
                s = MagicMock()
                s.session_id = session_id
                s.answer = f"Answer for: {question}"
                s.generated_sql = "SELECT COUNT(*) AS cnt FROM batch_product"
                s.data = [{"cnt": 10}]
                s.record_count = 1
                s.retries_used = 0
                return s

            inst.agent.run = AsyncMock(side_effect=fake_agent_run)

            with TestClient(main.app) as client:
                headers = {"X-User-Id": "user-42"}

                # 1. Existing /chat persists to local chat_history_db while returning exact original ChatResponse
                legacy_chat = client.post(
                    "/chat",
                    headers=headers,
                    json={"session_id": "legacy-sess-1", "question": "Total batches?", "include_sql": True},
                )
                self.assertEqual(legacy_chat.status_code, 200)
                self.assertEqual(
                    set(legacy_chat.json().keys()),
                    {"session_id", "answer", "generated_sql", "data", "record_count", "retries_used"},
                )

                # Verify it was persisted into chat_history_db
                listed = client.get("/api/chats", headers=headers)
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(listed.json()["total"], 1)
                self.assertIn("Today", listed.json()["grouped"])

                # 2. Create new chat via POST /api/chats
                created = client.post("/api/chats", headers=headers, json={})
                self.assertEqual(created.status_code, 201)
                chat_id = created.json()["id"]

                # 3. Post message & get AI reply via existing agent
                posted = client.post(
                    f"/api/chats/{chat_id}/messages",
                    headers=headers,
                    json={"content": "Show top 5 products", "include_sql": True},
                )
                self.assertEqual(posted.status_code, 201)
                user_msg_id = posted.json()["user_message"]["id"]
                self.assertEqual(posted.json()["conversation"]["title"], "Top 5 Products Overview")
                self.assertIn("Answer for: Show top 5 products", posted.json()["assistant_message"]["content"])

                # 4. Get chat & paginated messages
                detail = client.get(f"/api/chats/{chat_id}?page=1&page_size=10", headers=headers)
                self.assertEqual(detail.status_code, 200)
                self.assertEqual(detail.json()["total_messages"], 2)

                msgs = client.get(f"/api/chats/{chat_id}/messages?page=1&page_size=10", headers=headers)
                self.assertEqual(msgs.status_code, 200)
                self.assertEqual(len(msgs.json()["items"]), 2)

                # 5. Edit user message + regenerate AI response
                edited = client.patch(
                    f"/api/messages/{user_msg_id}",
                    headers=headers,
                    json={"content": "Show top 10 products", "regenerate": True},
                )
                self.assertEqual(edited.status_code, 200)
                self.assertTrue(edited.json()["message"]["is_edited"])
                self.assertEqual(len(edited.json()["message"]["edit_history"]), 1)
                self.assertIn(
                    "Answer for: Show top 10 products",
                    edited.json()["regenerated_assistant_message"]["content"],
                )

                # 6. Rename conversation
                renamed = client.patch(
                    f"/api/chats/{chat_id}",
                    headers=headers,
                    json={"title": "Top Products Session"},
                )
                self.assertEqual(renamed.status_code, 200)
                self.assertEqual(renamed.json()["title"], "Top Products Session")

                # 7. Search
                searched = client.get("/api/search?q=top%2010", headers=headers)
                self.assertEqual(searched.status_code, 200)
                self.assertGreaterEqual(searched.json()["total"], 1)

                # 8. Delete message & delete conversation
                del_msg = client.delete(f"/api/messages/{user_msg_id}", headers=headers)
                self.assertEqual(del_msg.status_code, 200)

                del_chat = client.delete(f"/api/chats/{chat_id}", headers=headers)
                self.assertEqual(del_chat.status_code, 200)


if __name__ == "__main__":
    unittest.main()
