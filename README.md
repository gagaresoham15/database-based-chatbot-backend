# Dynamic Text-to-SQL AI Chatbot API

A production-ready, 100% schema-aware Text-to-SQL AI Chatbot API built with **FastAPI**, **SQLAlchemy (PyMySQL)**, and **Google Gemini API** (with optional local **Ollama** fallback) for MariaDB/MySQL databases.

## Key Features

- **100% Dynamic Schema Introspection & Caching**:
  - Automatically inspects `INFORMATION_SCHEMA` + `sqlalchemy.inspect` + clean sample rows (`SELECT * FROM <table>`, filtering out blank/header-artifact rows) on startup and via `POST /refresh-schema`.
  - Discovers table names, column types, primary keys, formal and inferred foreign keys, and sample values with zero hardcoded table or column names.
  - Dynamically handles large schemas (e.g., 48+ tables) by prioritizing relevant tables when needed while keeping an overview of every table in context.
- **Multi-Step Agentic Query Pipeline**:
  1. **Context & Intent Resolution**: SQLite-backed session history (`session_id`) resolves follow-ups (e.g., *"What is its purity?"*, *"Show top 5 from those"*).
  2. **MariaDB SQL Generation**: Generates read-only `SELECT` / `WITH ... SELECT` queries with sanitization guidance for messy real-world data (`NULLIF`, `REPLACE`, `CAST(... AS DECIMAL(10,3))`, case-insensitive `LIKE`, and header-row exclusions).
  3. **Strict Read-Only SQL Guardrail**: AST/token-level validation via `sqlparse` + regex checks blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `GRANT`, `INTO OUTFILE`, and multi-statement injection.
  4. **Auto-Retry & Self-Correction Loop**: Automatically feeds validation or MariaDB execution errors back to Ollama (up to `MAX_SQL_RETRIES=3` retries).
  5. **Natural Language Synthesis**: Responds in the exact language and script/style of the user's question (English, Marathi, or Romanized Marathi/Hinglish).

---

## Project Structure

```text
├── main.py              # FastAPI app, REST API endpoints, and lifecycle management
├── llm_agent.py         # Gemini / Ollama AsyncClient, SQL guardrail, and agentic pipeline
├── schema_inspector.py  # Dynamic MariaDB/MySQL schema introspection & caching
├── database.py          # SQLAlchemy connection pooling, JSON serialization, SQLite session store
├── models.py            # Pydantic settings, API schemas, and pipeline state models
├── requirements.txt     # Python dependencies
├── .env.example         # Environment configuration template
└── README.md            # Setup & API documentation
```

---

## Prerequisites

1. **Python 3.10+**
2. **MariaDB 10.4+ or MySQL 8.0+** with your database imported (e.g., `u213260077_portal_data.sql`).
3. **Google Gemini API key** (or local Ollama if switching `LLM_PROVIDER=ollama`).

---

## Setup Instructions

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Linux/macOS:**
  ```bash
  source .venv/bin/activate
  ```

Install packages:

```bash
pip install -r requirements.txt
```

### 2. Import the Database (If Not Already Loaded)

```bash
mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS u213260077_portal_data CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
mysql -u root -p u213260077_portal_data < u213260077_portal_data.sql
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and set your database credentials and Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
DB_HOST=127.0.0.1
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_password_here
DB_NAME=u213260077_portal_data

LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 4. Run the FastAPI Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open the interactive Swagger / OpenAPI docs at:
- **Swagger / OpenAPI Docs:** http://127.0.0.1:8000/docs

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API metadata and available endpoint list |
| `POST` | `/chat` | Ask a natural language question (`session_id`, `question`, `include_sql`) |
| `POST` | `/refresh-schema` | Re-inspect the live database schema without restarting |
| `GET` | `/schema` | View the currently cached dynamic schema summary |
| `DELETE` | `/session/{session_id}` | Clear conversation history for a session |
| `GET` | `/health` | Check MariaDB/MySQL connection, Gemini/Ollama reachability, and schema cache status |

### Example `POST /chat` Request

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-user-1",
    "question": "Show top 5 batches with highest balance quantity",
    "include_sql": true
  }'
```

### Example `POST /chat` Response

```json
{
  "session_id": "demo-user-1",
  "answer": "Here are the top 5 batches by balance quantity...",
  "generated_sql": "SELECT batch_no, product_name, balence_qty, unit FROM batch_product WHERE ...",
  "data": [...],
  "record_count": 5,
  "retries_used": 0
}
```
