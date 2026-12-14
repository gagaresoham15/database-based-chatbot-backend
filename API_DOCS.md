# API Documentation — cURL & Sample Responses

Base URL (Local): `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`  
OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

> **Notes:**
> - **Windows PowerShell:** Use `curl.exe` instead of `curl` (since `curl` is an alias for `Invoke-WebRequest`), or import any `curl` command directly into Postman (`Import -> Raw text`).
> - **User Identity (`X-User-Id`):** Optional header on `/api/*` and `/chat` endpoints (defaults to `"default"` if omitted).
> - **Timestamps:** All chat history timestamps (`created_at`, `updated_at`, `deleted_at`, `edited_at`, `matched_at`) are stored in UTC (`DATETIME(3)`) inside local `chat_history_db` and returned in `Asia/Kolkata` (`+05:30`) ISO 8601 format with millisecond precision.

---

## Table of Contents

- [A. Core Chatbot & System Endpoints](#a-core-chatbot--system-endpoints)
  1. [`GET /`](#1-get---api-metadata)
  2. [`GET /health`](#2-get-health--health-check)
  3. [`GET /schema`](#3-get-schema--cached-production-schema-summary)
  4. [`POST /refresh-schema`](#4-post-refresh-schema--re-scan-live-production-schema)
  5. [`POST /chat`](#5-post-chat--ask-chatbot-auto-persists-to-chat_history_db)
  6. [`DELETE /session/{session_id}`](#6-delete-sessionsession_id--clear-legacy-sqlite-session)
- [B. ChatGPT-Style Chat History Endpoints](#b-chatgpt-style-chat-history-endpoints)
  7. [`POST /api/chats`](#7-post-apichats--create-new-conversation)
  8. [`GET /api/chats`](#8-get-apichats--list-conversations-paginated--grouped)
  9. [`GET /api/chats/{chat_id}`](#9-get-apichatschat_id--open-conversation-with-messages)
  10. [`PATCH /api/chats/{chat_id}`](#10-patch-apichatschat_id--rename-conversation)
  11. [`DELETE /api/chats/{chat_id}`](#11-delete-apichatschat_id--soft-delete-conversation)
  12. [`POST /api/chats/{chat_id}/messages`](#12-post-apichatschat_idmessages--send-question--save-both-turns)
  13. [`GET /api/chats/{chat_id}/messages`](#13-get-apichatschat_idmessages--paginated-message-history)
  14. [`PATCH /api/messages/{message_id}`](#14-patch-apimessagesmessage_id--edit-user-message--regenerate-ai-response)
  15. [`DELETE /api/messages/{message_id}`](#15-delete-apimessagesmessage_id--soft-delete-individual-message)
  16. [`GET /api/search`](#16-get-apisearch--search-conversation-titles--message-contents)

---

## A. Core Chatbot & System Endpoints

### 1. `GET /` — API Metadata

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/"
```

**Response (`200 OK`):**
```json
{
  "service": "Dynamic Text-to-SQL AI Chatbot API",
  "version": "1.0.0",
  "docs": "/docs",
  "openapi": "/openapi.json",
  "endpoints": {
    "chat": "POST /chat",
    "refresh_schema": "POST /refresh-schema",
    "schema": "GET /schema",
    "delete_session": "DELETE /session/{session_id}",
    "health": "GET /health"
  }
}
```

---

### 2. `GET /health` — Health Check

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/health"
```

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "timestamp": "2026-12-14T10:46:10.123456Z",
  "database": {
    "status": "up",
    "detail": "Connected (12.3.4-MariaDB-log)",
    "latency_ms": 145.2,
    "metadata": {
      "database": "u505801804_scopepharma_db",
      "version": "12.3.4-MariaDB-log"
    }
  },
  "llm": {
    "status": "up",
    "detail": "Connected (gemini, model: gemini-3.5-flash-lite)",
    "latency_ms": 210.5,
    "metadata": {
      "provider": "gemini",
      "base_url": "https://generativelanguage.googleapis.com/v1beta",
      "configured_model": "gemini-3.5-flash-lite",
      "model_available": true
    }
  },
  "schema_cache": {
    "status": "ready",
    "detail": "Cached 19 table(s)",
    "latency_ms": null,
    "metadata": {
      "table_count": 19,
      "refreshed_at": "2026-12-14T10:45:00.000000Z"
    }
  }
}
```

---

### 3. `GET /schema` — Cached Production Schema Summary

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/schema"
```

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "database_name": "u505801804_scopepharma_db",
  "db_version": "12.3.4-MariaDB-log",
  "refreshed_at": "2026-12-14T10:45:00.000000Z",
  "table_count": 19,
  "tables": [
    {
      "name": "chemical_products",
      "row_estimate": 500,
      "column_count": 12,
      "columns": [
        {
          "name": "id",
          "data_type": "int(11)",
          "nullable": false,
          "is_primary_key": true,
          "is_indexed": true,
          "default": null,
          "comment": null,
          "sample_values": ["1", "2", "3"]
        }
      ],
      "foreign_keys": [],
      "sample_rows": [{ "id": 1 }]
    }
  ],
  "schema_context_preview": "DATABASE: `u505801804_scopepharma_db` ..."
}
```

---

### 4. `POST /refresh-schema` — Re-scan Live Production Schema

**cURL:**
```bash
curl.exe -X POST "http://127.0.0.1:8000/refresh-schema"
```

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "message": "Successfully refreshed schema for 19 table(s).",
  "database_name": "u505801804_scopepharma_db",
  "db_version": "12.3.4-MariaDB-log",
  "table_count": 19,
  "refreshed_at": "2026-12-14T10:48:12.456789Z"
}
```

---

### 5. `POST /chat` — Ask Chatbot (Auto-Persists to `chat_history_db`)

**cURL:**
```bash
curl.exe -X POST "http://127.0.0.1:8000/chat" ^
  -H "Content-Type: application/json" ^
  -H "X-User-Id: user-1" ^
  -d "{\"session_id\":\"sess-101\",\"question\":\"How many chemical products are in the database?\",\"include_sql\":true}"
```

**Response (`200 OK`):**
```json
{
  "session_id": "sess-101",
  "answer": "There are 500 chemical products in the database.",
  "generated_sql": "SELECT COUNT(*) AS total_products FROM chemical_products",
  "data": [
    { "total_products": 500 }
  ],
  "record_count": 1,
  "retries_used": 0
}
```

---

### 6. `DELETE /session/{session_id}` — Clear Legacy SQLite Session

**cURL:**
```bash
curl.exe -X DELETE "http://127.0.0.1:8000/session/sess-101"
```

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "session_id": "sess-101",
  "deleted_turns": 2,
  "message": "Cleared 2 conversation turn(s) for session 'sess-101'."
}
```

---

## B. ChatGPT-Style Chat History Endpoints

### 7. `POST /api/chats` — Create New Conversation

**cURL:**
```bash
curl.exe -X POST "http://127.0.0.1:8000/api/chats" ^
  -H "Content-Type: application/json" ^
  -H "X-User-Id: user-1" ^
  -d "{}"
```

**Response (`201 Created`):**
```json
{
  "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
  "user_id": "user-1",
  "title": "New Chat",
  "created_at": "2026-12-14T16:17:10.123+05:30",
  "updated_at": "2026-12-14T16:17:10.123+05:30",
  "history_group": "Today"
}
```

---

### 8. `GET /api/chats` — List Conversations (Paginated & Grouped)

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/api/chats?page=1&page_size=20" ^
  -H "X-User-Id: user-1"
```

**Response (`200 OK`):**
```json
{
  "items": [
    {
      "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
      "user_id": "user-1",
      "title": "How many chemical products are...",
      "created_at": "2026-12-14T16:17:10.123+05:30",
      "updated_at": "2026-12-14T16:17:15.456+05:30",
      "history_group": "Today"
    }
  ],
  "grouped": {
    "Today": [
      {
        "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
        "user_id": "user-1",
        "title": "How many chemical products are...",
        "created_at": "2026-12-14T16:17:10.123+05:30",
        "updated_at": "2026-12-14T16:17:15.456+05:30",
        "history_group": "Today"
      }
    ],
    "Yesterday": [],
    "Previous 7 Days": [],
    "Previous 30 Days": [],
    "Older": []
  },
  "total": 1,
  "page": 1,
  "page_size": 20,
  "total_pages": 1
}
```

---

### 9. `GET /api/chats/{chat_id}` — Open Conversation with Messages

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/api/chats/b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100?page=1&page_size=50" ^
  -H "X-User-Id: user-1"
```

**Response (`200 OK`):**
```json
{
  "conversation": {
    "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "user_id": "user-1",
    "title": "How many chemical products are...",
    "created_at": "2026-12-14T16:17:10.123+05:30",
    "updated_at": "2026-12-14T16:17:15.456+05:30",
    "history_group": "Today"
  },
  "messages": [
    {
      "id": "11111111-2222-3333-4444-555555555555",
      "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
      "role": "user",
      "content": "How many chemical products are in the database?",
      "created_at": "2026-12-14T16:17:12.100+05:30",
      "updated_at": "2026-12-14T16:17:12.100+05:30",
      "is_edited": false,
      "edit_history": []
    },
    {
      "id": "66666666-7777-8888-9999-000000000000",
      "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
      "role": "assistant",
      "content": "There are 500 chemical products in the database.",
      "created_at": "2026-12-14T16:17:15.456+05:30",
      "updated_at": "2026-12-14T16:17:15.456+05:30",
      "is_edited": false,
      "edit_history": []
    }
  ],
  "total_messages": 2,
  "page": 1,
  "page_size": 50,
  "total_pages": 1
}
```

---

### 10. `PATCH /api/chats/{chat_id}` — Rename Conversation

**cURL:**
```bash
curl.exe -X PATCH "http://127.0.0.1:8000/api/chats/b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100" ^
  -H "Content-Type: application/json" ^
  -H "X-User-Id: user-1" ^
  -d "{\"title\":\"Chemical Products Overview\"}"
```

**Response (`200 OK`):**
```json
{
  "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
  "user_id": "user-1",
  "title": "Chemical Products Overview",
  "created_at": "2026-12-14T16:17:10.123+05:30",
  "updated_at": "2026-12-14T16:18:02.789+05:30",
  "history_group": "Today"
}
```

---

### 11. `DELETE /api/chats/{chat_id}` — Soft-Delete Conversation

**cURL:**
```bash
curl.exe -X DELETE "http://127.0.0.1:8000/api/chats/b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100" ^
  -H "X-User-Id: user-1"
```

**Response (`200 OK`):**
```json
{
  "status": "deleted",
  "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
  "deleted_at": "2026-12-14T16:19:00.250+05:30"
}
```

---

### 12. `POST /api/chats/{chat_id}/messages` — Send Question & Save Both Turns

**cURL:**
```bash
curl.exe -X POST "http://127.0.0.1:8000/api/chats/b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100/messages" ^
  -H "Content-Type: application/json" ^
  -H "X-User-Id: user-1" ^
  -d "{\"content\":\"Show top 5 categories\",\"include_sql\":true}"
```

**Response (`201 Created`):**
```json
{
  "conversation": {
    "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "user_id": "user-1",
    "title": "Show top 5 categories",
    "created_at": "2026-12-14T16:17:10.123+05:30",
    "updated_at": "2026-12-14T16:20:05.312+05:30",
    "history_group": "Today"
  },
  "user_message": {
    "id": "11111111-2222-3333-4444-555555555555",
    "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "role": "user",
    "content": "Show top 5 categories",
    "created_at": "2026-12-14T16:20:01.100+05:30",
    "updated_at": "2026-12-14T16:20:01.100+05:30",
    "is_edited": false,
    "edit_history": []
  },
  "assistant_message": {
    "id": "66666666-7777-8888-9999-000000000000",
    "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "role": "assistant",
    "content": "Here are the top 5 categories...",
    "created_at": "2026-12-14T16:20:05.312+05:30",
    "updated_at": "2026-12-14T16:20:05.312+05:30",
    "is_edited": false,
    "edit_history": []
  },
  "generated_sql": "SELECT id, name FROM categories LIMIT 5",
  "data": [
    { "id": 1, "name": "API" }
  ],
  "record_count": 5,
  "retries_used": 0
}
```

---

### 13. `GET /api/chats/{chat_id}/messages` — Paginated Message History

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/api/chats/b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100/messages?page=1&page_size=50" ^
  -H "X-User-Id: user-1"
```

**Response (`200 OK`):**
```json
{
  "conversation": {
    "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "user_id": "user-1",
    "title": "Show top 5 categories",
    "created_at": "2026-12-14T16:17:10.123+05:30",
    "updated_at": "2026-12-14T16:20:05.312+05:30",
    "history_group": "Today"
  },
  "items": [
    {
      "id": "11111111-2222-3333-4444-555555555555",
      "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
      "role": "user",
      "content": "Show top 5 categories",
      "created_at": "2026-12-14T16:20:01.100+05:30",
      "updated_at": "2026-12-14T16:20:01.100+05:30",
      "is_edited": false,
      "edit_history": []
    }
  ],
  "total": 2,
  "page": 1,
  "page_size": 50,
  "total_pages": 1
}
```

---

### 14. `PATCH /api/messages/{message_id}` — Edit User Message & Regenerate AI Response

**cURL:**
```bash
curl.exe -X PATCH "http://127.0.0.1:8000/api/messages/11111111-2222-3333-4444-555555555555" ^
  -H "Content-Type: application/json" ^
  -H "X-User-Id: user-1" ^
  -d "{\"content\":\"Show top 10 categories\",\"regenerate\":true,\"include_sql\":true}"
```

**Response (`200 OK`):**
```json
{
  "message": {
    "id": "11111111-2222-3333-4444-555555555555",
    "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "role": "user",
    "content": "Show top 10 categories",
    "created_at": "2026-12-14T16:20:01.100+05:30",
    "updated_at": "2026-12-14T16:21:10.450+05:30",
    "is_edited": true,
    "edit_history": [
      {
        "id": 1,
        "message_id": "11111111-2222-3333-4444-555555555555",
        "previous_content": "Show top 5 categories",
        "edited_at": "2026-12-14T16:21:10.450+05:30"
      }
    ]
  },
  "regenerated_assistant_message": {
    "id": "99999999-8888-7777-6666-555555555555",
    "conversation_id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
    "role": "assistant",
    "content": "Here are the top 10 categories...",
    "created_at": "2026-12-14T16:21:13.820+05:30",
    "updated_at": "2026-12-14T16:21:13.820+05:30",
    "is_edited": false,
    "edit_history": []
  },
  "generated_sql": "SELECT id, name FROM categories LIMIT 10",
  "data": [
    { "id": 1, "name": "API" }
  ],
  "record_count": 10,
  "retries_used": 0
}
```

---

### 15. `DELETE /api/messages/{message_id}` — Soft-Delete Message (and Paired AI Response)

**cURL:**
```bash
curl.exe -X DELETE "http://127.0.0.1:8000/api/messages/11111111-2222-3333-4444-555555555555" ^
  -H "X-User-Id: user-1"
```

**Response (`200 OK`):**
```json
{
  "status": "deleted",
  "id": "11111111-2222-3333-4444-555555555555",
  "deleted_at": "2026-12-14T16:22:00.111+05:30",
  "deleted_response_id": "99999999-8888-7777-6666-555555555555"
}
```

---

### 16. `GET /api/search` — Search Conversation Titles & Message Contents

**cURL:**
```bash
curl.exe -X GET "http://127.0.0.1:8000/api/search?q=categories&page=1&page_size=20" ^
  -H "X-User-Id: user-1"
```

**Response (`200 OK`):**
```json
{
  "query": "categories",
  "items": [
    {
      "conversation": {
        "id": "b7c4e9f2-3a11-4c9a-9f51-2d8a4b6c1100",
        "user_id": "user-1",
        "title": "Show top 5 categories",
        "created_at": "2026-12-14T16:17:10.123+05:30",
        "updated_at": "2026-12-14T16:21:13.820+05:30",
        "history_group": "Today"
      },
      "match_type": "message",
      "matched_message_id": "99999999-8888-7777-6666-555555555555",
      "matched_role": "assistant",
      "snippet": "Here are the top 10 categories...",
      "matched_at": "2026-12-14T16:21:13.820+05:30"
    }
  ],
  "total": 1,
  "page": 1,
  "page_size": 20,
  "total_pages": 1
}
```
