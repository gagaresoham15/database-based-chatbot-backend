"""Pydantic configuration, API request/response schemas, and pipeline state models."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database settings
    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "u213260077_portal_data"
    database_url: Optional[str] = None

    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_recycle: int = 240
    db_pool_timeout_seconds: int = 8
    db_query_timeout_seconds: int = 12

    # LLM Provider settings ("gemini" or "ollama")
    llm_provider: str = "gemini"

    # Gemini API settings
    gemini_api_key: Optional[str] = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_chat_model: Optional[str] = None
    gemini_fallback_models: str = "gemini-3.1-flash-lite"
    gemini_thinking_level: str = "MINIMAL"
    gemini_max_output_tokens: int = 1024
    gemini_timeout_seconds: float = 15.0
    gemini_temperature: float = 0.1

    # Ollama settings (optional fallback when llm_provider=ollama)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    ollama_chat_model: Optional[str] = None
    ollama_timeout_seconds: float = 120.0
    ollama_temperature: float = 0.1

    # Pipeline & cache settings
    max_sql_retries: int = 2
    max_result_rows: int = 100
    sample_rows_per_table: int = 3
    max_schema_chars: int = 12000
    schema_inspect_workers: int = 8
    max_history_turns: int = 6
    session_db_path: str = "./chat_sessions.db"
    response_cache_ttl_seconds: int = 60
    response_cache_max_entries: int = 512
    enable_fast_synthesis: bool = True

    # Server & load-protection settings
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    max_concurrent_requests: int = 25
    request_timeout_seconds: float = 25.0

    # Bot identity settings
    bot_name: str = "GeerAI"
    bot_developer: str = "Geersoft IT Solution"

    # Isolated Chat History MySQL Database settings (separate from production DB)
    chat_history_db_host: str = "127.0.0.1"
    chat_history_db_port: int = 3306
    chat_history_db_name: str = "chat_history_db"
    chat_history_db_user: str = "chat_history_user"
    chat_history_db_password: str = ""
    chat_history_database_url: Optional[str] = None
    chat_history_db_pool_size: int = 5
    chat_history_db_max_overflow: int = 10
    chat_history_db_pool_recycle: int = 300

    @property
    def sqlalchemy_database_uri(self) -> str:
        """Build the SQLAlchemy PyMySQL connection URI."""
        if self.database_url and self.database_url.strip():
            return self.database_url.strip()
        user_enc = quote_plus(self.db_user)
        pass_enc = quote_plus(self.db_password)
        return (
            f"mysql+pymysql://{user_enc}:{pass_enc}@"
            f"{self.db_host}:{self.db_port}/{self.db_name}?charset=utf8mb4"
        )

    @property
    def chat_history_database_uri(self) -> str:
        """Build the isolated SQLAlchemy PyMySQL connection URI for chat_history_db."""
        if self.chat_history_database_url and self.chat_history_database_url.strip():
            return self.chat_history_database_url.strip()
        user_enc = quote_plus(self.chat_history_db_user)
        pass_enc = quote_plus(self.chat_history_db_password)
        return (
            f"mysql+pymysql://{user_enc}:{pass_enc}@"
            f"{self.chat_history_db_host}:{self.chat_history_db_port}/"
            f"{self.chat_history_db_name}?charset=utf8mb4"
        )

    @property
    def effective_sql_model(self) -> str:
        """Return the primary SQL generation model for the configured provider."""
        if self.llm_provider.strip().lower() == "gemini":
            return self.gemini_model.strip()
        return self.ollama_model.strip()

    @property
    def effective_chat_model(self) -> str:
        """Return the synthesis/chat model, falling back to the primary provider model."""
        if self.llm_provider.strip().lower() == "gemini":
            if self.gemini_chat_model and self.gemini_chat_model.strip():
                return self.gemini_chat_model.strip()
            return self.gemini_model.strip()
        if self.ollama_chat_model and self.ollama_chat_model.strip():
            return self.ollama_chat_model.strip()
        return self.ollama_model.strip()


# ==============================================================================
# Schema Introspection Models
# ==============================================================================


class ColumnSchema(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    is_primary_key: bool = False
    is_indexed: bool = False
    default: Optional[str] = None
    comment: Optional[str] = None
    sample_values: List[str] = Field(default_factory=list)


class ForeignKeySchema(BaseModel):
    constrained_columns: List[str]
    referred_table: str
    referred_columns: List[str]
    inferred: bool = False


class TableSchema(BaseModel):
    name: str
    row_estimate: Optional[int] = None
    comment: Optional[str] = None
    columns: List[ColumnSchema] = Field(default_factory=list)
    foreign_keys: List[ForeignKeySchema] = Field(default_factory=list)
    sample_rows: List[Dict[str, Any]] = Field(default_factory=list)


class CachedSchema(BaseModel):
    database_name: str
    db_version: str = "Unknown"
    refreshed_at: datetime
    table_count: int
    tables: List[TableSchema] = Field(default_factory=list)
    full_context_text: str = ""


# ==============================================================================
# API Request / Response Models
# ==============================================================================


class ChatRequest(BaseModel):
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Unique conversation session identifier.",
    )
    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural language question in English, Marathi, or Hinglish.",
    )
    include_sql: bool = Field(
        default=True,
        description="Whether to include the generated SQL query in the response.",
    )

    @field_validator("session_id", "question")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    generated_sql: Optional[str] = None
    data: List[Dict[str, Any]] = Field(default_factory=list)
    record_count: int = 0
    retries_used: int = 0


class TableSummaryItem(BaseModel):
    name: str
    row_estimate: Optional[int] = None
    column_count: int
    columns: List[ColumnSchema]
    foreign_keys: List[ForeignKeySchema]
    sample_rows: List[Dict[str, Any]]


class SchemaResponse(BaseModel):
    status: str
    database_name: str
    db_version: str
    refreshed_at: Optional[datetime] = None
    table_count: int
    tables: List[TableSummaryItem] = Field(default_factory=list)
    schema_context_preview: str = ""


class RefreshSchemaResponse(BaseModel):
    status: str
    message: str
    database_name: str
    db_version: str
    table_count: int
    refreshed_at: datetime


class SessionDeleteResponse(BaseModel):
    status: str
    session_id: str
    deleted_turns: int
    message: str


class ComponentHealth(BaseModel):
    status: str
    detail: str
    latency_ms: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    database: ComponentHealth
    llm: ComponentHealth
    schema_cache: ComponentHealth


# ==============================================================================
# Pipeline & Session State Models
# ==============================================================================


class ConversationTurn(BaseModel):
    session_id: str
    question: str
    resolved_question: str
    generated_sql: Optional[str] = None
    answer: str
    record_count: int = 0
    result_preview: Optional[str] = None
    created_at: datetime


class PipelineStep(str, Enum):
    RESOLVE_CONTEXT = "RESOLVE_CONTEXT"
    GENERATE_SQL = "GENERATE_SQL"
    VALIDATE_SQL = "VALIDATE_SQL"
    EXECUTE_SQL = "EXECUTE_SQL"
    SELF_CORRECT = "SELF_CORRECT"
    SYNTHESIZE_ANSWER = "SYNTHESIZE_ANSWER"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class PipelineState(BaseModel):
    session_id: str
    original_question: str
    resolved_question: str = ""
    intent: str = "database_query" # "d atabase_query" | "conversational"
    direct_reply: Optional[str] = None
    schema_context: str = ""
    generated_sql: Optional[str] = None
    last_error: Optional[str] = None
    error_history: List[str] = Field(default_factory=list)
    retries_used: int = 0
    data: List[Dict[str, Any]] = Field(default_factory=list)
    record_count: int = 0
    answer: str = ""
    current_step: PipelineStep = PipelineStep.RESOLVE_CONTEXT
