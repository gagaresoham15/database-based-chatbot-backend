"""Dynamic MariaDB/MySQL schema introspection, junk-row filtering, and caching."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import inspect, text

from database import DatabaseManager, serialize_db_value
from models import (
    CachedSchema,
    ColumnSchema,
    ForeignKeySchema,
    Settings,
    TableSchema,
)

logger = logging.getLogger(__name__)

_COL_HEADER_PLACEHOLDER_RE = re.compile(r"^col[\s_]*\d+$", re.IGNORECASE)
_NUMERIC_WITH_UNIT_RE = re.compile(
    r"^\s*[-+]?\d+(?:\.\d+)?\s*(?:%|gm|g|mg|kg|ml|l|ppm|rs|inr|usd)?\s*$",
    re.IGNORECASE,
)
_BLANK_STRINGS = {"", "null", "none", "n/a", "na", "-", "0000-00-00", "0000-00-00 00:00:00"}


def _is_blank_or_junk_value(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return s.lower() in _BLANK_STRINGS


def _is_header_artifact_row(row_dict: Dict[str, Any]) -> bool:
    """Detect accidental CSV header rows or 'COL 1'/'COL 2' artifact rows dynamically."""
    header_matches = 0
    non_empty_count = 0
    for col_name, raw_val in row_dict.items():
        if raw_val is None:
            continue
        val_str = str(raw_val).strip()
        if not val_str:
            continue
        non_empty_count += 1
        if val_str.lower() == col_name.lower():
            header_matches += 1
        elif _COL_HEADER_PLACEHOLDER_RE.match(val_str):
            header_matches += 1
    if header_matches >= 1 and non_empty_count > 0:
        return True
    return False


def _truncate_sample(value: Any, max_len: int = 48) -> str:
    s = str(value).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _stem_token(tok: str) -> str:
    """Lightweight structural singularization without domain hardcoding."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("ches", "shes", "sses", "xes", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize(text_str: str) -> Set[str]:
    # Split camelCase identifiers before lowercasing (e.g., batchProduct -> batch Product)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text_str or "")
    tokens: Set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", spaced.lower()):
        if len(tok) >= 2:
            tokens.add(tok)
            stemmed = _stem_token(tok)
            if len(stemmed) >= 2:
                tokens.add(stemmed)
    return tokens


class SchemaInspector:
    """Inspects live database metadata + clean sample rows and caches the schema summary."""

    def __init__(self, db_manager: DatabaseManager, settings: Settings) -> None:
        self.db_manager = db_manager
        self.settings = settings
        self._cached_schema: Optional[CachedSchema] = None
        self._lock = asyncio.Lock()

    @property
    def cached_schema(self) -> Optional[CachedSchema]:
        return self._cached_schema

    def _inspect_sync(self) -> CachedSchema:
        engine = self.db_manager.engine
        inspector = inspect(engine)

        with engine.connect() as conn:
            db_name_row = conn.execute(text("SELECT DATABASE()")).fetchone()
            db_name = str(db_name_row[0]) if db_name_row and db_name_row[0] else self.settings.db_name

            ver_row = conn.execute(text("SELECT VERSION()")).fetchone()
            db_version = str(ver_row[0]) if ver_row and ver_row[0] else "Unknown"

            # Query INFORMATION_SCHEMA.TABLES for table list, comments, and approximate row counts
            tables_meta_rows = conn.execute(
                text(
                    """
                    SELECT TABLE_NAME, TABLE_ROWS, TABLE_COMMENT
                    FROM INFORMATION_SCHEMA.TABLES
                    WHERE TABLE_SCHEMA = :db_name
                      AND TABLE_TYPE = 'BASE TABLE'
                    ORDER BY TABLE_NAME
                    """
                ),
                {"db_name": db_name},
            ).fetchall()

            # Query INFORMATION_SCHEMA.COLUMNS for rich column types and comments
            cols_meta_rows = conn.execute(
                text(
                    """
                    SELECT TABLE_NAME, COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE,
                           COLUMN_KEY, COLUMN_DEFAULT, COLUMN_COMMENT
                    FROM INFORMATION_SCHEMA.COLUMNS
                    WHERE TABLE_SCHEMA = :db_name
                    ORDER BY TABLE_NAME, ORDINAL_POSITION
                    """
                ),
                {"db_name": db_name},
            ).fetchall()

            # Query INFORMATION_SCHEMA.KEY_COLUMN_USAGE for formal foreign keys
            fk_rows = conn.execute(
                text(
                    """
                    SELECT TABLE_NAME, CONSTRAINT_NAME, COLUMN_NAME,
                           REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
                    FROM INFORMATION_SCHEMA.KEY_COLUMN_USAGE
                    WHERE TABLE_SCHEMA = :db_name
                      AND REFERENCED_TABLE_NAME IS NOT NULL
                    ORDER BY TABLE_NAME, CONSTRAINT_NAME, ORDINAL_POSITION
                    """
                ),
                {"db_name": db_name},
            ).fetchall()

        table_meta_map: Dict[str, Tuple[Optional[int], Optional[str]]] = {}
        table_names: List[str] = []
        for row in tables_meta_rows:
            t_name = str(row[0])
            t_rows = int(row[1]) if row[1] is not None else None
            t_comment = str(row[2]).strip() if row[2] else None
            table_names.append(t_name)
            table_meta_map[t_name] = (t_rows, t_comment or None)

        # Fallback if INFORMATION_SCHEMA returned empty (unlikely, but safe)
        if not table_names:
            table_names = sorted(inspector.get_table_names())

        # Group columns by table
        cols_by_table: Dict[str, List[ColumnSchema]] = {t: [] for t in table_names}
        for row in cols_meta_rows:
            t_name = str(row[0])
            if t_name not in cols_by_table:
                continue
            col_key = str(row[4] or "")
            cols_by_table[t_name].append(
                ColumnSchema(
                    name=str(row[1]),
                    data_type=str(row[2]),
                    nullable=(str(row[3]).upper() == "YES"),
                    is_primary_key=(col_key == "PRI"),
                    is_indexed=(col_key in {"PRI", "UNI", "MUL"}),
                    default=str(row[5]) if row[5] is not None else None,
                    comment=str(row[6]).strip() if row[6] else None,
                )
            )

        # Group formal foreign keys by table + constraint name
        fk_grouped: Dict[str, Dict[str, Dict[str, Any]]] = {t: {} for t in table_names}
        for row in fk_rows:
            t_name, c_name, col_name, ref_table, ref_col = (
                str(row[0]),
                str(row[1]),
                str(row[2]),
                str(row[3]),
                str(row[4]),
            )
            if t_name not in fk_grouped:
                continue
            if c_name not in fk_grouped[t_name]:
                fk_grouped[t_name][c_name] = {
                    "constrained": [],
                    "referred_table": ref_table,
                    "referred": [],
                }
            fk_grouped[t_name][c_name]["constrained"].append(col_name)
            fk_grouped[t_name][c_name]["referred"].append(ref_col)

        fks_by_table: Dict[str, List[ForeignKeySchema]] = {t: [] for t in table_names}
        for t_name, constraints in fk_grouped.items():
            for c_data in constraints.values():
                fks_by_table[t_name].append(
                    ForeignKeySchema(
                        constrained_columns=c_data["constrained"],
                        referred_table=c_data["referred_table"],
                        referred_columns=c_data["referred"],
                        inferred=False,
                    )
                )

        # Dynamically infer likely *_id relationships when formal FKs are absent
        table_name_set = set(table_names)
        pk_map: Dict[str, str] = {}
        for t_name, cols in cols_by_table.items():
            pks = [c.name for c in cols if c.is_primary_key]
            if len(pks) == 1:
                pk_map[t_name] = pks[0]

        for t_name, cols in cols_by_table.items():
            existing_fk_cols = {
                col for fk in fks_by_table[t_name] for col in fk.constrained_columns
            }
            for col in cols:
                if col.name in existing_fk_cols or not col.name.endswith("_id"):
                    continue
                stem = col.name[:-3]  # e.g. 'client' from 'client_id'
                candidates = [stem, f"{stem}s", f"{stem}es", f"{stem}_list"]
                # Also match suffix if stem matches table suffix like 'header_id' -> '*_headers'
                for candidate in candidates:
                    if candidate in table_name_set and candidate != t_name and candidate in pk_map:
                        fks_by_table[t_name].append(
                            ForeignKeySchema(
                                constrained_columns=[col.name],
                                referred_table=candidate,
                                referred_columns=[pk_map[candidate]],
                                inferred=True,
                            )
                        )
                        break

        # Sample clean rows for each table in parallel for fast startup on large schemas (e.g. 80+ tables)
        def _inspect_one_table(t_name: str) -> TableSchema:
            row_estimate, t_comment = table_meta_map.get(t_name, (None, None))
            cols = [c.model_copy() for c in cols_by_table.get(t_name, [])]
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as t_conn:
                if not cols:
                    # Fallback via SQLAlchemy inspector
                    for c in inspector.get_columns(t_name):
                        cols.append(
                            ColumnSchema(
                                name=str(c["name"]),
                                data_type=str(c["type"]),
                                nullable=bool(c.get("nullable", True)),
                            )
                        )
                sample_rows, col_samples = self._fetch_clean_samples_sync(
                    t_conn, t_name, cols, self.settings.sample_rows_per_table
                )
            for col in cols:
                col.sample_values = col_samples.get(col.name, [])

            return TableSchema(
                name=t_name,
                row_estimate=row_estimate,
                comment=t_comment,
                columns=cols,
                foreign_keys=fks_by_table.get(t_name, []),
                sample_rows=sample_rows,
            )

        max_workers = min(
            max(1, self.settings.schema_inspect_workers),
            max(1, len(table_names)),
            max(1, self.settings.db_pool_size),
        )
        if max_workers > 1 and len(table_names) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                table_schemas = list(executor.map(_inspect_one_table, table_names))
        else:
            table_schemas = [_inspect_one_table(t_name) for t_name in table_names]

        cached = CachedSchema(
            database_name=db_name,
            db_version=db_version,
            refreshed_at=datetime.now(timezone.utc),
            table_count=len(table_schemas),
            tables=table_schemas,
            full_context_text="",
        )
        cached.full_context_text = self.format_schema_context(cached)
        return cached

    def _fetch_clean_samples_sync(
        self,
        conn: Any,
        table_name: str,
        columns: List[ColumnSchema],
        target_rows: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
        """Fetch up to `target_rows` non-junk sample rows and per-column sample values."""
        fetch_limit = max(target_rows * 10, 30)
        safe_table = table_name.replace("`", "``")
        col_samples: Dict[str, List[str]] = {c.name: [] for c in columns}
        clean_rows: List[Dict[str, Any]] = []

        try:
            res = conn.execute(text(f"SELECT * FROM `{safe_table}` LIMIT {fetch_limit}"))
            keys = list(res.keys())
            raw_rows = res.fetchall()
        except Exception as exc:
            logger.debug("Could not sample table `%s`: %s", table_name, exc)
            return clean_rows, col_samples

        # Filter out header-artifact and nearly-blank rows
        candidate_dicts: List[Dict[str, Any]] = []
        for raw in raw_rows:
            row_dict = {keys[i]: serialize_db_value(raw[i]) for i in range(len(keys))}
            if _is_header_artifact_row(row_dict):
                continue
            non_blank = sum(1 for v in row_dict.values() if not _is_blank_or_junk_value(v))
            min_required = 1 if len(keys) <= 2 else 2
            if non_blank < min_required:
                continue
            candidate_dicts.append(row_dict)

        for row_dict in candidate_dicts:
            if len(clean_rows) < target_rows:
                # Truncate very long strings in sample_rows for readability
                compact_row = {
                    k: (
                        _truncate_sample(v, 80)
                        if isinstance(v, str) and len(v) > 80
                        else v
                    )
                    for k, v in row_dict.items()
                }
                clean_rows.append(compact_row)

            # Collect distinct non-blank sample values per column across candidate rows
            for col_name, val in row_dict.items():
                if col_name not in col_samples:
                    continue
                if _is_blank_or_junk_value(val):
                    continue
                sample_str = _truncate_sample(val, 40)
                if sample_str not in col_samples[col_name] and len(col_samples[col_name]) < target_rows:
                    col_samples[col_name].append(sample_str)

        return clean_rows, col_samples

    async def refresh_schema(self, if_missing_only: bool = False) -> CachedSchema:
        """Inspect the live database and update the cached schema."""
        async with self._lock:
            if if_missing_only and self._cached_schema is not None:
                return self._cached_schema
            schema = await asyncio.to_thread(self._inspect_sync)
            self._cached_schema = schema
            logger.info(
                "Schema cache refreshed: database=%s, version=%s, tables=%d, context_chars=%d",
                schema.database_name,
                schema.db_version,
                schema.table_count,
                len(schema.full_context_text),
            )
            return schema

    def _format_table_detailed(self, table: TableSchema) -> str:
        """Format a single table's columns, types, FKs, and sample values."""
        header = f"TABLE `{table.name}`"
        if table.row_estimate is not None:
            header += f" (~{table.row_estimate} rows)"
        if table.comment:
            header += f" -- {table.comment}"

        lines = [header]
        for col in table.columns:
            flags = []
            if col.is_primary_key:
                flags.append("PK")
            elif col.is_indexed:
                flags.append("IDX")
            if not col.nullable:
                flags.append("NOT NULL")

            flag_str = f" [{', '.join(flags)}]" if flags else ""
            col_line = f"  - {col.name}: {col.data_type}{flag_str}"
            if col.comment:
                col_line += f" ({col.comment})"
            if col.sample_values:
                samples_fmt = ", ".join(repr(s) for s in col.sample_values)
                col_line += f" | e.g. {samples_fmt}"
                # Dynamically flag text columns that hold numeric+unit strings
                if (
                    "char" in col.data_type.lower() or "text" in col.data_type.lower()
                ) and any(_NUMERIC_WITH_UNIT_RE.match(s) for s in col.sample_values):
                    if any(re.search(r"[a-zA-Z%]", s) for s in col.sample_values):
                        col_line += " [unit/numeric-in-text]"
            lines.append(col_line)

        if table.foreign_keys:
            fk_parts = []
            for fk in table.foreign_keys:
                tag = " (inferred)" if fk.inferred else ""
                fk_parts.append(
                    f"{', '.join(fk.constrained_columns)} -> "
                    f"{fk.referred_table}({', '.join(fk.referred_columns)}){tag}"
                )
            lines.append("  FOREIGN KEYS: " + "; ".join(fk_parts))

        return "\n".join(lines)

    def _format_table_compact(self, table: TableSchema, max_cols: Optional[int] = None) -> str:
        """Compact one-line representation of a table for large schemas."""
        cols = table.columns
        if max_cols is not None and len(cols) > max_cols:
            # Prioritize PK and indexed columns first, then remaining columns up to max_cols
            priority = [c for c in cols if c.is_primary_key or c.is_indexed]
            others = [c for c in cols if not (c.is_primary_key or c.is_indexed)]
            kept = (priority + others)[:max_cols]
            col_names = ", ".join(col.name for col in kept) + f", ... (+{len(cols) - len(kept)})"
        else:
            col_names = ", ".join(col.name for col in cols)
        return f"- `{table.name}` ({col_names})"

    def format_schema_context(self, schema: CachedSchema) -> str:
        """Render the complete database schema string."""
        intro = (
            f"DATABASE: `{schema.database_name}` | ENGINE: {schema.db_version} | "
            f"TABLES: {schema.table_count}\n"
        )
        blocks = [self._format_table_detailed(t) for t in schema.tables]
        return intro + "\n\n".join(blocks)

    def get_schema_context(
        self,
        question: Optional[str] = None,
        history_text: str = "",
    ) -> str:
        """
        Return the schema context for the LLM.
        If the full schema fits within `max_schema_chars`, return all tables in full detail.
        Otherwise, dynamically include a compact catalog of ALL tables + detailed schema
        for the most relevant tables matched against the question and conversation history.
        """
        if not self._cached_schema:
            return ""

        schema = self._cached_schema
        max_chars = self.settings.max_schema_chars
        if len(schema.full_context_text) <= max_chars:
            return schema.full_context_text

        query_tokens = _tokenize(f"{question or ''} {history_text}")

        # Score every table dynamically by token overlap across table name, columns, comments, samples
        scored_tables: List[Tuple[int, TableSchema]] = []
        table_map = {t.name: t for t in schema.tables}

        for table in schema.tables:
            score = 0
            t_tokens = _tokenize(table.name.replace("_", " "))
            score += 6 * len(query_tokens & t_tokens)
            if table.name.lower() in (question or "").lower() or table.name.lower() in history_text.lower():
                score += 15

            for col in table.columns:
                c_tokens = _tokenize(col.name.replace("_", " "))
                score += 3 * len(query_tokens & c_tokens)
                if col.comment:
                    score += 2 * len(query_tokens & _tokenize(col.comment))
                for s in col.sample_values:
                    score += 2 * len(query_tokens & _tokenize(s))

            scored_tables.append((score, table))

        scored_tables.sort(key=lambda item: item[0], reverse=True)

        # Boost 1-hop FK-linked tables (both outgoing and incoming FKs) for top matched tables
        reverse_fks: Dict[str, List[str]] = {t.name: [] for t in schema.tables}
        for t in schema.tables:
            for fk in t.foreign_keys:
                if fk.referred_table in reverse_fks and t.name not in reverse_fks[fk.referred_table]:
                    reverse_fks[fk.referred_table].append(t.name)

        selected_names: List[str] = []
        seen: Set[str] = set()
        for score, table in scored_tables[:12]:
            if table.name not in seen:
                selected_names.append(table.name)
                seen.add(table.name)
            if score > 0:
                for fk in table.foreign_keys:
                    if fk.referred_table in table_map and fk.referred_table not in seen:
                        selected_names.append(fk.referred_table)
                        seen.add(fk.referred_table)
                for child_table in reverse_fks.get(table.name, []):
                    if child_table in table_map and child_table not in seen:
                        selected_names.append(child_table)
                        seen.add(child_table)

        for _, table in scored_tables:
            if table.name not in seen:
                selected_names.append(table.name)
                seen.add(table.name)

        header = (
            f"DATABASE: `{schema.database_name}` | ENGINE: {schema.db_version} | "
            f"TOTAL TABLES: {schema.table_count}\n"
            "ALL TABLES OVERVIEW (table_name (columns)):\n"
        )
        catalog_lines = [self._format_table_compact(t) for t in schema.tables]
        catalog_block = header + "\n".join(catalog_lines) + "\n\nDETAILED RELEVANT TABLES:\n"
        # Ensure at least ~40% of max_chars remains for detailed relevant tables on very large (80+ table) schemas
        if len(catalog_block) > int(max_chars * 0.6):
            catalog_lines = [self._format_table_compact(t, max_cols=10) for t in schema.tables]
            catalog_block = header + "\n".join(catalog_lines) + "\n\nDETAILED RELEVANT TABLES:\n"

        remaining_budget = max_chars - len(catalog_block)
        detailed_blocks: List[str] = []
        used = 0
        for t_name in selected_names:
            block = self._format_table_detailed(table_map[t_name])
            if used + len(block) + 2 > remaining_budget and detailed_blocks:
                break
            detailed_blocks.append(block)
            used += len(block) + 2

        return catalog_block + "\n\n".join(detailed_blocks)
