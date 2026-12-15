"""Multi-step agentic Text-to-SQL pipeline, Ollama client, and strict read-only SQL guardrail."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
import sqlparse
from sqlparse import tokens as T

from database import DatabaseManager, SessionStore
from error_utils import sanitize_db_error_message
from models import (
    ConversationTurn,
    PipelineState,
    PipelineStep,
    Settings,
)
from schema_inspector import SchemaInspector

logger = logging.getLogger(__name__)

# Forbidden SQL commands / keywords outside string literals & comments
FORBIDDEN_SQL_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "TRUNCATE",
    "GRANT",
    "REVOKE",
    "CREATE",
    "REPLACE",
    "EXEC",
    "EXECUTE",
    "CALL",
    "SET",
    "LOCK",
    "UNLOCK",
    "RENAME",
    "MERGE",
    "HANDLER",
    "PREPARE",
    "DEALLOCATE",
    "DO",
    "LOAD",
    "INTO",  # checked carefully below with OUTFILE/DUMPFILE
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "USE",
    "SHOW",
    "DESCRIBE",
    "EXPLAIN",
    "ANALYZE",
    "OPTIMIZE",
    "REPAIR",
    "FLUSH",
    "RESET",
    "PURGE",
    "KILL",
    "SHUTDOWN",
    "INSTALL",
    "UNINSTALL",
}

# Note: REPLACE is allowed ONLY as a scalar function `REPLACE(...)`, never as a command `REPLACE INTO`!
SCALAR_FUNCTION_ALLOWED = {"REPLACE", "SET"}  # e.g. REPLACE(col, 'a', 'b'), CHARACTER SET

_DANGEROUS_PATTERNS = [
    re.compile(r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b", re.IGNORECASE),
    re.compile(r"\bLOAD_FILE\s*\(", re.IGNORECASE),
    re.compile(r"\bSLEEP\s*\(", re.IGNORECASE),
    re.compile(r"\bBENCHMARK\s*\(", re.IGNORECASE),
    re.compile(r"\bFOR\s+UPDATE\b", re.IGNORECASE),
    re.compile(r"\bLOCK\s+IN\s+SHARE\s+MODE\b", re.IGNORECASE),
    re.compile(r"\bREPLACE\s+INTO\b", re.IGNORECASE),
]


def extract_sql_from_text(raw_text: str) -> str:
    """Extract SQL from markdown code blocks, JSON payloads, or raw model output."""
    text_clean = (raw_text or "").strip()
    if not text_clean:
        return ""

    # Try JSON wrapper {"sql": "..."}
    if text_clean.startswith("{") and text_clean.endswith("}"):
        try:
            parsed = json.loads(text_clean)
            if isinstance(parsed, dict) and isinstance(parsed.get("sql"), str):
                text_clean = parsed["sql"].strip()
        except json.JSONDecodeError:
            pass

    # Extract fenced ```sql ... ``` or ``` ... ``` block
    fenced = re.search(r"```(?:sql|mariadb|mysql)?\s*\n?(.*?)```", text_clean, re.IGNORECASE | re.DOTALL)
    if fenced:
        text_clean = fenced.group(1).strip()

    # Strip leading "SQL:" label if model echoed one
    text_clean = re.sub(r"^(?:sql\s*query|sql)\s*:\s*", "", text_clean, flags=re.IGNORECASE).strip()
    return text_clean


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Strip SQL comments and string literals for secondary regex checks."""
    # Remove /* ... */ and -- ... and # ... comments, and replace '...' / "..." literals with ''
    pattern = re.compile(
        r"/\*.*?\*/|--[^\r\n]*|#[^\r\n]*|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"",
        re.DOTALL,
    )

    def _replacer(match: re.Match[str]) -> str:
        val = match.group(0)
        if val.startswith(("'", '"')):
            return "''"
        return " "

    return pattern.sub(_replacer, sql)


def validate_readonly_sql(raw_sql: str) -> Tuple[bool, str, Optional[str]]:
    """
    Strictly validate that `raw_sql` is a single read-only SELECT or WITH ... SELECT query.
    Returns (is_valid, cleaned_sql, error_message).
    """
    sql = extract_sql_from_text(raw_sql)
    if not sql:
        return False, "", "Generated SQL was empty."

    # Strip a single trailing semicolon, but reject internal/multiple semicolons
    sql_no_trailing = sql.rstrip()
    if sql_no_trailing.endswith(";"):
        sql_no_trailing = sql_no_trailing[:-1].rstrip()

    if not sql_no_trailing:
        return False, "", "Generated SQL was empty after trimming semicolon."

    parsed_statements = [s for s in sqlparse.parse(sql_no_trailing) if str(s).strip()]
    if len(parsed_statements) != 1:
        return False, sql_no_trailing, "Multi-statement SQL is strictly prohibited."

    stmt = parsed_statements[0]

    # Secondary check on comment/string-stripped SQL for semicolons and dangerous patterns
    stripped = _strip_sql_comments_and_strings(sql_no_trailing)
    if ";" in stripped:
        return False, sql_no_trailing, "Multiple SQL statements or embedded semicolons are prohibited."

    for pat in _DANGEROUS_PATTERNS:
        if pat.search(stripped):
            return False, sql_no_trailing, f"Forbidden SQL construct detected: {pat.pattern}"

    # Inspect tokens using sqlparse AST flattening
    flat_tokens = list(stmt.flatten())
    meaningful_tokens = [
        tok
        for tok in flat_tokens
        if tok.ttype not in T.Whitespace and tok.ttype not in T.Comment
    ]
    if not meaningful_tokens:
        return False, sql_no_trailing, "SQL contains no executable tokens."

    first_tok = meaningful_tokens[0]
    first_upper = first_tok.value.strip().upper()
    if first_upper not in {"SELECT", "WITH"}:
        return (
            False,
            sql_no_trailing,
            f"Only SELECT or WITH ... SELECT queries are allowed (got '{first_tok.value}').",
        )

    saw_top_select = first_upper == "SELECT"

    for idx, tok in enumerate(meaningful_tokens):
        # Ignore string literals & backtick-quoted identifiers
        if tok.ttype in T.String or tok.ttype in T.Literal.String:
            continue
        val_upper = tok.value.strip().upper()

        # Skip dotted identifiers like `t.update_date`
        if idx > 0 and meaningful_tokens[idx - 1].value == ".":
            continue
        if tok.value.startswith("`"):
            continue

        # Block any DDL token
        if tok.ttype in T.Keyword.DDL:
            return False, sql_no_trailing, f"DDL operation '{tok.value}' is prohibited."

        # Block any non-SELECT DML token
        if tok.ttype in T.Keyword.DML and val_upper != "SELECT":
            return False, sql_no_trailing, f"Write/DML operation '{tok.value}' is prohibited."

        if val_upper == "SELECT":
            saw_top_select = True

        # Check forbidden keywords
        if val_upper in FORBIDDEN_SQL_KEYWORDS:
            # Allow `REPLACE(...)` scalar string function
            if val_upper == "REPLACE":
                next_tok = meaningful_tokens[idx + 1] if idx + 1 < len(meaningful_tokens) else None
                if next_tok and next_tok.value == "(":
                    continue
                return False, sql_no_trailing, "REPLACE statement is prohibited."

            # Allow `INTO` only as part of nothing dangerous? Actually SELECT shouldn't have INTO (INTO OUTFILE / INTO @var)
            if val_upper == "INTO":
                return False, sql_no_trailing, "SELECT ... INTO is prohibited in read-only mode."

            # Allow `SET` only inside `CHARACTER SET` or `UNION`? Block standalone SET
            if val_upper == "SET":
                prev_tok = meaningful_tokens[idx - 1] if idx > 0 else None
                if prev_tok and prev_tok.value.strip().upper() == "CHARACTER":
                    continue
                return False, sql_no_trailing, "SET statement is prohibited."

            # Allow column/alias names if sqlparse tagged them as Name (not Keyword)
            if tok.ttype in T.Name:
                continue

            return False, sql_no_trailing, f"Forbidden SQL keyword '{tok.value}' is prohibited."

    if not saw_top_select:
        return False, sql_no_trailing, "Query must contain a SELECT clause."

    return True, sql_no_trailing, None


class OllamaClient:
    """Async HTTPX client wrapper for local Ollama API calls."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.ollama_base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=10.0,
                read=settings.ollama_timeout_seconds,
                write=30.0,
                pool=10.0,
            ),
        )

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request to Ollama /api/chat."""
        target_model = model or self.settings.ollama_model
        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": (
                    self.settings.ollama_temperature
                    if temperature is None
                    else temperature
                ),
            },
        }
        if json_mode:
            payload["format"] = "json"

        response = await self._client.post("/api/chat", json=payload)
        if response.status_code >= 400:
            err_detail = ""
            try:
                err_json = response.json()
                err_detail = str(err_json.get("error") or "")
            except Exception:
                err_detail = response.text[:300]
            hint = (
                f" (Run: ollama pull {target_model})"
                if response.status_code == 404 and "not found" in err_detail.lower()
                else ""
            )
            raise httpx.HTTPStatusError(
                f"Ollama error {response.status_code}: {err_detail or response.reason_phrase}{hint}",
                request=response.request,
                response=response,
            )
        data = response.json()
        message = data.get("message") or {}
        content = message.get("content", "")
        return str(content).strip()

    async def check_health(self) -> Tuple[bool, float, Dict[str, Any], Optional[str]]:
        """Check Ollama server reachability and verify configured model availability."""
        start = time.perf_counter()
        try:
            resp = await self._client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            payload = resp.json()
            models = [m.get("name", "") for m in payload.get("models", []) if isinstance(m, dict)]
            configured = self.settings.ollama_model
            model_available = any(
                m == configured or m.split(":")[0] == configured.split(":")[0]
                for m in models
            )
            return (
                True,
                latency_ms,
                {
                    "provider": "ollama",
                    "base_url": self.base_url,
                    "configured_model": configured,
                    "model_available": model_available,
                    "installed_models_count": len(models),
                },
                None,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.warning("Ollama health check failed: %s", exc)
            return (
                False,
                latency_ms,
                {
                    "base_url": self.base_url,
                    "configured_model": self.settings.ollama_model,
                    "model_available": False,
                },
                str(exc),
            )

    async def close(self) -> None:
        await self._client.aclose()


class GeminiClient:
    """Async HTTPX client wrapper for Google Gemini REST API (/v1beta/models/...:generateContent)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.gemini_base_url.rstrip("/")
        self.api_key = (settings.gemini_api_key or "").strip()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(
                connect=5.0,
                read=settings.gemini_timeout_seconds,
                write=15.0,
                pool=5.0,
            ),
        )

    @staticmethod
    def _normalize_model(model_name: str) -> str:
        clean = model_name.strip()
        return clean.removeprefix("models/")

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            prompt_fb = data.get("promptFeedback") or {}
            if prompt_fb.get("blockReason"):
                raise RuntimeError(f"Gemini blocked request: {prompt_fb.get('blockReason')}")
            return ""
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        texts = [
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and p.get("text") and not p.get("thought")
        ]
        if not texts:
            texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(texts).strip()

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request to Gemini generateContent."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        target_model = self._normalize_model(model or self.settings.gemini_model)
        system_parts: List[Dict[str, str]] = []
        contents: List[Dict[str, Any]] = []

        for msg in messages:
            role = (msg.get("role") or "user").strip().lower()
            text_val = str(msg.get("content") or "")
            if role == "system":
                system_parts.append({"text": text_val})
            else:
                gemini_role = "model" if role in {"assistant", "model"} else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text_val}]})

        payload: Dict[str, Any] = {
            "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
            "generationConfig": {
                "temperature": (
                    self.settings.gemini_temperature
                    if temperature is None
                    else temperature
                ),
            },
        }
        if system_parts:
            payload["system_instruction"] = {"parts": system_parts}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        response = await self._client.post(
            f"/models/{target_model}:generateContent",
            json=payload,
        )
        if response.status_code >= 400:
            err_detail = ""
            try:
                err_json = response.json()
                err_obj = err_json.get("error") or {}
                err_detail = str(err_obj.get("message") or err_json)
            except Exception:
                err_detail = response.text[:300]
            raise httpx.HTTPStatusError(
                f"Gemini API error {response.status_code}: {err_detail or response.reason_phrase}",
                request=response.request,
                response=response,
            )

        return self._extract_text(response.json())

    async def check_health(self) -> Tuple[bool, float, Dict[str, Any], Optional[str]]:
        """Check Gemini API reachability and verify configured model availability."""
        start = time.perf_counter()
        configured = self._normalize_model(self.settings.gemini_model)
        if not self.api_key:
            return (
                False,
                0.0,
                {
                    "provider": "gemini",
                    "configured_model": configured,
                    "model_available": False,
                },
                "GEMINI_API_KEY is not configured",
            )
        try:
            resp = await self._client.get(f"/models/{configured}", timeout=8.0)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            if resp.status_code >= 400:
                detail = resp.text[:250]
                return (
                    False,
                    latency_ms,
                    {
                        "provider": "gemini",
                        "configured_model": configured,
                        "model_available": False,
                    },
                    f"HTTP {resp.status_code}: {detail}",
                )
            return (
                True,
                latency_ms,
                {
                    "provider": "gemini",
                    "base_url": self.base_url,
                    "configured_model": configured,
                    "model_available": True,
                },
                None,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.warning("Gemini health check failed: %s", exc)
            return (
                False,
                latency_ms,
                {
                    "provider": "gemini",
                    "configured_model": configured,
                    "model_available": False,
                },
                str(exc),
            )

    async def close(self) -> None:
        await self._client.aclose()


def create_llm_client(settings: Settings):
    """Instantiate the configured LLM client ('gemini' or 'ollama')."""
    provider = settings.llm_provider.strip().lower()
    if provider == "ollama":
        return OllamaClient(settings)
    return GeminiClient(settings)


class TextToSQLAgent:
    """
    Async multi-step agentic Text-to-SQL state machine:
      Step A: RESOLVE_CONTEXT (session history & follow-up resolution)
      Step B: GENERATE_SQL (dynamic schema-aware MariaDB SELECT generation)
      Step C: VALIDATE_SQL (strict read-only SQL guardrail)
      Step D: EXECUTE_SQL + SELF_CORRECT loop (up to MAX_SQL_RETRIES retries)
      Step E: SYNTHESIZE_ANSWER (natural language response matching user's language/style)
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        schema_inspector: SchemaInspector,
        session_store: SessionStore,
        llm_client: Any,
        settings: Settings,
    ) -> None:
        self.db_manager = db_manager
        self.schema_inspector = schema_inspector
        self.session_store = session_store
        self.llm = llm_client
        self.settings = settings

    @staticmethod
    def _format_history_for_prompt(turns: List[ConversationTurn]) -> str:
        if not turns:
            return "No previous conversation turns."
        lines: List[str] = []
        for idx, t in enumerate(turns, 1):
            lines.append(f"Turn {idx}:")
            lines.append(f"  User Question: {t.question}")
            if t.resolved_question and t.resolved_question != t.question:
                lines.append(f"  Resolved Intent: {t.resolved_question}")
            if t.generated_sql:
                lines.append(f"  Executed SQL: {t.generated_sql}")
            lines.append(f"  Records Found: {t.record_count}")
            if t.result_preview:
                lines.append(f"  Result Preview: {t.result_preview}")
            lines.append(f"  Assistant Answer: {t.answer[:300]}")
        return "\n".join(lines)

    @staticmethod
    def _build_result_preview(rows: List[Dict[str, Any]], max_rows: int = 3) -> Optional[str]:
        if not rows:
            return None
        preview_rows = []
        for row in rows[:max_rows]:
            compact = {
                k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v)
                for k, v in list(row.items())[:8]
            }
            preview_rows.append(compact)
        return json.dumps(preview_rows, ensure_ascii=False)

    @staticmethod
    def _can_skip_context_resolution(
        question: str, history: List[ConversationTurn]
    ) -> bool:
        """
        Skip Step A LLM call on first-turn clear database questions (zero prior history),
        while preserving Step A for greetings, bot-identity questions, pronouns, and follow-ups.
        """
        if history:
            return False
        low = " ".join(question.lower().strip().split())
        words = [w.strip("?!.,;:\"'()") for w in low.split()]
        if len(words) < 4:
            return False
        followup_pronouns = {
            "it",
            "its",
            "they",
            "them",
            "their",
            "those",
            "these",
            "that",
            "this",
            "tyachi",
            "tyacha",
            "tyache",
            "te",
            "ti",
            "to",
            "previous",
            "above",
        }
        if any(w in followup_pronouns for w in words):
            return False
        conversational_markers = (
            "hi ",
            "hii",
            "hello",
            "hey ",
            "thank",
            "bye",
            "good morning",
            "good evening",
            "good afternoon",
            "who are you",
            "who develop",
            "who created",
            "who made",
            "who built",
            "koni banav",
            "your name",
            "naav kay",
            "tumhara naam",
            "what can you do",
            "how are you",
        )
        if any(m in low for m in conversational_markers):
            return False
        return True

    async def _step_resolve_context(
        self, state: PipelineState, history: List[ConversationTurn]
    ) -> None:
        """Step A: Resolve pronouns/follow-ups against session history and classify intent."""
        state.current_step = PipelineStep.RESOLVE_CONTEXT
        if self._can_skip_context_resolution(state.original_question, history):
            state.intent = "database_query"
            state.resolved_question = state.original_question
            return

        history_text = self._format_history_for_prompt(history)

        bot_name = self.settings.bot_name
        bot_developer = self.settings.bot_developer
        system_prompt = (
            f"You are a conversation context resolver for {bot_name}, a database AI assistant developed by {bot_developer}.\n"
            "Analyze the user's latest message together with the conversation history.\n"
            "Return ONLY a JSON object with keys:\n"
            '  - "intent": "database_query" OR "conversational"\n'
            '  - "resolved_question": standalone, unambiguous version of the user\'s question '
            "with all pronouns ('its', 'those', 'that', 'tyachi', 'te') replaced using entities/filters from prior turns.\n"
            '  - "direct_reply": only when intent is "conversational" (greetings, thanks, identity/developer questions, or asking what you can do), '
            "write a polite reply in the EXACT same language/style as the user (English, Marathi, or Romanized Marathi/Hinglish); otherwise null.\n\n"
            "Bot Identity Rules (STRICT):\n"
            f"- Your name is {bot_name}.\n"
            f"- If the user asks who developed/created/built you (e.g. 'who developed you', 'who develop you', 'tula koni banavale ahe'), "
            f"always state clearly that you are developed by {bot_developer} (e.g. 'I am developed by {bot_developer}.' in English, "
            f"or 'Mala {bot_developer} ne banavale aahe.' / 'मला {bot_developer} ने बनवले आहे.' matching the user's language/script). "
            "NEVER say you were created by Google, Gemini, OpenAI, or any other company.\n"
            f"- If the user asks your name or who you are (e.g. 'what is your name', 'tuze naav kay ahe'), "
            f"reply that your name is {bot_name}, an AI database assistant developed by {bot_developer}.\n\n"
            "Classification Rules:\n"
            "- Classify as 'conversational' ONLY for pure greetings, farewells, thanks, or meta-questions about the bot (name, developer, capabilities).\n"
            "- Any question asking for data, counts, records, status, details, or follow-ups MUST be 'database_query'.\n"
            "- Keep all entity names, codes, numbers, and keywords intact in resolved_question."
        )
        user_prompt = (
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"LATEST USER MESSAGE:\n{state.original_question}"
        )

        try:
            raw = await self.llm.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.settings.effective_chat_model,
                temperature=0.0,
                json_mode=True,
            )
            parsed = json.loads(raw)
            intent = str(parsed.get("intent", "database_query")).strip().lower()
            resolved = str(parsed.get("resolved_question") or state.original_question).strip()
            direct_reply = parsed.get("direct_reply")

            state.intent = intent if intent in {"database_query", "conversational"} else "database_query"
            state.resolved_question = resolved or state.original_question
            if state.intent == "conversational" and isinstance(direct_reply, str) and direct_reply.strip():
                state.direct_reply = direct_reply.strip()
        except httpx.HTTPError:
            raise
        except Exception as exc:
            logger.debug("Context resolution fallback to original question: %s", exc)
            state.intent = "database_query"
            state.resolved_question = state.original_question

    def _build_sql_system_prompt(self, schema_context: str) -> str:
        """Build a 100% schema-driven, zero-hardcoding MariaDB SQL generation prompt."""
        return (
            "You are an expert MariaDB/MySQL data engineer generating precise, read-only SQL queries.\n"
            "Use ONLY the dynamically discovered database schema below. NEVER invent table or column names.\n\n"
            f"LIVE DATABASE SCHEMA:\n{schema_context}\n\n"
            "CRITICAL SQL RULES:\n"
            "1. Output ONLY a single valid MariaDB `SELECT` (or `WITH ... SELECT`) query. Do NOT output explanations or markdown.\n"
            "2. NEVER use INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, GRANT, CREATE, or multiple statements.\n"
            "3. Handle messy real-world data safely:\n"
            "   - Many numeric quantities, weights, percentages, or measurements may be stored in VARCHAR/TEXT columns "
            "and can contain units/symbols (e.g., '%', 'gm', 'mg', 'kg'), extra spaces, or empty strings.\n"
            "   - Before numeric sorting, comparison, or aggregation (SUM/AVG/MIN/MAX) on a VARCHAR/TEXT column, "
            "sanitize and cast safely using MariaDB functions, e.g.: "
            "`CAST(NULLIF(TRIM(REPLACE(REPLACE(col, '%', ''), 'gm', '')), '') AS DECIMAL(10,3))` or "
            "`CAST(NULLIF(REGEXP_REPLACE(TRIM(col), '[^0-9.-]', ''), '') AS DECIMAL(10,3))`.\n"
            "   - Some tables may contain dirty CSV-header rows (where a column equals its own column name like `col != 'col'`, "
            "or `'COL 1'`/`'COL 2'`, or `'0000-00-00'`, or empty string `''`). Exclude NULLs, empty strings (`TRIM(col) != ''`), "
            "and header-like placeholder values when filtering, counting, or sorting.\n"
            "4. Use case-insensitive partial matching (`LOWER(col) LIKE LOWER('%keyword%')`) for text searches "
            "unless an exact code/ID match is clearly intended.\n"
            "5. Use explicit `JOIN ... ON ...` clauses following the foreign keys/relationships in the schema, "
            "and always qualify column names with table aliases when joining.\n"
            f"6. For row-listing queries without an explicit user limit, add `LIMIT {self.settings.max_result_rows}` "
            "(do not add LIMIT to single-row aggregate queries like `SELECT COUNT(*) ...`)."
        )

    async def _step_generate_sql(
        self, state: PipelineState, history: List[ConversationTurn]
    ) -> None:
        """Step B: Generate initial MariaDB SELECT query."""
        state.current_step = PipelineStep.GENERATE_SQL
        history_text = self._format_history_for_prompt(history)
        state.schema_context = self.schema_inspector.get_schema_context(
            question=state.resolved_question,
            history_text=history_text,
        )

        system_prompt = self._build_sql_system_prompt(state.schema_context)
        user_prompt = (
            f"CONVERSATION CONTEXT:\n{history_text}\n\n"
            f"USER QUESTION (original): {state.original_question}\n"
            f"RESOLVED QUESTION: {state.resolved_question}\n\n"
            "Write the single best MariaDB SELECT query to answer this question."
        )

        raw_sql = await self.llm.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self.settings.effective_sql_model,
            temperature=self.settings.gemini_temperature
            if self.settings.llm_provider.strip().lower() == "gemini"
            else self.settings.ollama_temperature,
        )
        state.generated_sql = extract_sql_from_text(raw_sql)

    async def _step_self_correct_sql(self, state: PipelineState) -> None:
        """Step D: Feed exact SQL error + schema back to Ollama for self-correction."""
        state.current_step = PipelineStep.SELF_CORRECT
        system_prompt = self._build_sql_system_prompt(state.schema_context)
        user_prompt = (
            f"RESOLVED QUESTION: {state.resolved_question}\n\n"
            f"PREVIOUS FAILED SQL:\n{state.generated_sql}\n\n"
            f"ERROR MESSAGE FROM VALIDATOR / DATABASE:\n{state.last_error}\n\n"
            "Fix the SQL query carefully using ONLY valid tables and columns from the schema above. "
            "Output ONLY the corrected MariaDB SELECT query."
        )

        raw_sql = await self.llm.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=self.settings.effective_sql_model,
            temperature=0.0,
        )
        state.generated_sql = extract_sql_from_text(raw_sql)

    async def _step_synthesize_answer(self, state: PipelineState) -> None:
        """Step E: Synthesize a human-friendly answer in the user's exact language/style."""
        state.current_step = PipelineStep.SYNTHESIZE_ANSWER

        # Cap JSON payload sent to synthesis model to avoid overflowing context window
        rows_for_llm = state.data[:25]
        data_json = json.dumps(rows_for_llm, ensure_ascii=False, indent=2)
        if len(data_json) > 12000:
            data_json = json.dumps(state.data[:10], ensure_ascii=False, indent=2)[:12000] + "\n... (truncated)"

        execution_failed = bool(state.last_error and state.record_count == 0 and not state.data and state.retries_used >= self.settings.max_sql_retries)

        system_prompt = (
            "You are a helpful, accurate data assistant.\n"
            "CRITICAL LANGUAGE RULE: Respond in the EXACT same language and script/style as the user's original question:\n"
            "- If the user asked in English -> answer in clear English.\n"
            "- If the user asked in Marathi (Devanagari script) -> answer in natural Marathi (Devanagari).\n"
            "- If the user asked in Romanized Marathi or Hinglish (e.g., 'kitna stock baki aahe', 'top 5 batch dakhav') -> "
            "answer in natural Romanized Marathi / Hinglish matching their style.\n\n"
            "RESPONSE RULES:\n"
            "- Rely STRICTLY on the provided SQL query and JSON result rows. Never invent or guess values.\n"
            "- Format numbers, counts, and multi-row results cleanly using concise bullet points or a markdown table.\n"
            "- If `record_count` is 0 and there was no SQL failure: clearly explain what tables/filters were searched "
            "and suggest practical alternatives (such as partial keywords, checking spelling, or broader filters).\n"
            "- If SQL execution failed after retries: apologize concisely in the user's language, explain what could not be queried, "
            "and suggest rephrasing the question."
        )

        user_prompt = (
            f"USER ORIGINAL QUESTION: {state.original_question}\n"
            f"RESOLVED QUESTION: {state.resolved_question}\n"
            f"EXECUTED SQL: {state.generated_sql or 'None'}\n"
            f"EXECUTION STATUS: {'FAILED: ' + str(state.last_error) if execution_failed else 'SUCCESS'}\n"
            f"RECORD COUNT: {state.record_count}\n"
            f"QUERY RESULTS (JSON, showing {len(rows_for_llm)} of {state.record_count} returned rows):\n"
            f"{data_json}"
        )

        try:
            answer = await self.llm.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.settings.effective_chat_model,
                temperature=0.2,
            )
            state.answer = answer
        except Exception as exc:
            logger.error("Answer synthesis failed: %s", exc)
            if state.record_count > 0:
                state.answer = f"Found {state.record_count} matching record(s)."
            elif state.last_error:
                clean_err = sanitize_db_error_message(Exception(state.last_error))
                state.answer = f"Unable to complete your request: {clean_err}"
            else:
                state.answer = "No matching records were found for your query."

    async def run(self, session_id: str, question: str) -> PipelineState:
        """Execute the full multi-step Text-to-SQL pipeline for a user question."""
        state = PipelineState(session_id=session_id, original_question=question)

        # Ensure schema cache is populated (e.g. if DB came up after app startup)
        if self.schema_inspector.cached_schema is None:
            await self.schema_inspector.refresh_schema()

        history = await self.session_store.get_recent_turns(
            session_id=session_id,
            limit=self.settings.max_history_turns,
        )

        # Step A: Intent & Context Resolution
        await self._step_resolve_context(state, history)

        if state.intent == "conversational" and state.direct_reply:
            state.answer = state.direct_reply
            state.current_step = PipelineStep.COMPLETED
            await self.session_store.add_turn(
                ConversationTurn(
                    session_id=session_id,
                    question=question,
                    resolved_question=state.resolved_question,
                    generated_sql=None,
                    answer=state.answer,
                    record_count=0,
                    result_preview=None,
                    created_at=datetime.now(timezone.utc),
                )
            )
            return state

        # Step B: Initial SQL Generation
        await self._step_generate_sql(state, history)

        # Steps C & D: Validation + Execution + Auto-Retry Self-Correction Loop
        max_retries = self.settings.max_sql_retries
        attempt = 0
        succeeded = False

        while attempt <= max_retries:
            state.current_step = PipelineStep.VALIDATE_SQL
            is_valid, cleaned_sql, validation_err = validate_readonly_sql(
                state.generated_sql or ""
            )
            state.generated_sql = cleaned_sql

            if not is_valid:
                state.last_error = validation_err or "Invalid read-only SQL."
                state.error_history.append(state.last_error)
                logger.warning(
                    "SQL validation rejected (attempt %d/%d): %s | SQL=%s",
                    attempt,
                    max_retries,
                    state.last_error,
                    state.generated_sql,
                )
            else:
                state.current_step = PipelineStep.EXECUTE_SQL
                try:
                    rows, count = await self.db_manager.execute_readonly_query(
                        state.generated_sql,
                        max_rows=self.settings.max_result_rows,
                    )
                    state.data = rows
                    state.record_count = count
                    state.last_error = None
                    succeeded = True
                    break
                except Exception as db_exc:
                    state.last_error = str(db_exc)
                    state.error_history.append(state.last_error)
                    logger.warning(
                        "SQL execution error (attempt %d/%d): %s | SQL=%s",
                        attempt,
                        max_retries,
                        state.last_error,
                        state.generated_sql,
                    )

            if attempt >= max_retries:
                break

            attempt += 1
            state.retries_used = attempt
            await self._step_self_correct_sql(state)

        # Step E: Natural Language Synthesis
        await self._step_synthesize_answer(state)
        state.current_step = PipelineStep.COMPLETED if succeeded else PipelineStep.FAILED

        # Persist conversation turn
        await self.session_store.add_turn(
            ConversationTurn(
                session_id=session_id,
                question=question,
                resolved_question=state.resolved_question,
                generated_sql=state.generated_sql,
                answer=state.answer,
                record_count=state.record_count,
                result_preview=self._build_result_preview(state.data),
                created_at=datetime.now(timezone.utc),
            )
        )
        return state
