from datetime import date, datetime, timezone
from decimal import Decimal
import logging
import time
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, Field
import yaml

from config import PipelineConfig, configure_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Typed Profile Models (Single Owner of Stats + Prompt Formatting)
# ---------------------------------------------------------------------------
class MinMaxProfile(BaseModel):
    profile_type: Literal["min_max"] = "min_max"
    min: Any
    max: Any
    null_count: int

    def to_prompt_str(self) -> str:
        return f" | Range: [{self.min} .. {self.max}] (nulls: {self.null_count})"


class DistinctValuesProfile(BaseModel):
    profile_type: Literal["distinct_values"] = "distinct_values"
    distinct_count: int
    null_count: int
    allowed_values: list[Any] | None = None
    allowed_values_truncated: bool = False

    def to_prompt_str(self) -> str:
        if self.allowed_values is not None:
            return f" | Allowed values: {self.allowed_values} (nulls: {self.null_count})"
        return (
            f" | Distinct count: {self.distinct_count} "
            f"(list truncated; nulls: {self.null_count})"
        )


class ProfileError(BaseModel):
    profile_type: Literal["error"] = "error"
    error: str

    def to_prompt_str(self) -> str:
        return f" | Profile error: {self.error}"


ColumnProfile = MinMaxProfile | DistinctValuesProfile | ProfileError


class TableProfile(BaseModel):
    row_count: int | None = None
    profiled_at: str
    columns: dict[str, ColumnProfile] = Field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
# 2. Internal Profiling Helpers
# ---------------------------------------------------------------------------
def _quote_ident(name: str) -> str:
    """Safely double-quote SQL table or column identifiers."""
    return '"' + name.replace('"', '""') + '"'


def _to_json_safe(value: Any) -> Any:
    """Convert DuckDB return types (dates, Decimals, etc.) into JSON-safe values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


def _profile_column(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    col_name: str,
    profile_mode: str,
    max_distinct_values: int,
) -> ColumnProfile | None:
    """Compute column-level statistics based on the YAML profile directive."""
    if profile_mode == "none":
        return None

    t_ident = _quote_ident(table_name)
    c_ident = _quote_ident(col_name)

    if profile_mode == "min_max":
        min_val, max_val, null_count = conn.execute(
            f"SELECT MIN({c_ident}), MAX({c_ident}), COUNT(*) - COUNT({c_ident}) FROM {t_ident}"
        ).fetchone()
        return MinMaxProfile(
            min=_to_json_safe(min_val),
            max=_to_json_safe(max_val),
            null_count=int(null_count),
        )

    if profile_mode == "distinct_values":
        distinct_count, null_count = conn.execute(
            f"SELECT COUNT(DISTINCT {c_ident}), COUNT(*) - COUNT({c_ident}) FROM {t_ident}"
        ).fetchone()

        if 0 < distinct_count <= max_distinct_values:
            rows = conn.execute(
                f"SELECT DISTINCT {c_ident} FROM {t_ident} "
                f"WHERE {c_ident} IS NOT NULL ORDER BY {c_ident}"
            ).fetchall()
            return DistinctValuesProfile(
                distinct_count=int(distinct_count),
                null_count=int(null_count),
                allowed_values=[_to_json_safe(r[0]) for r in rows],
            )

        truncated = distinct_count > max_distinct_values
        if truncated:
            logger.warning(
                "Column %s.%s has %d distinct values (exceeds max_distinct_values=%d); "
                "skipping allowed_values list.",
                table_name,
                col_name,
                distinct_count,
                max_distinct_values,
            )
        return DistinctValuesProfile(
            distinct_count=int(distinct_count),
            null_count=int(null_count),
            allowed_values_truncated=truncated,
        )

    raise ValueError(
        f"Unsupported profile mode '{profile_mode}' on {table_name}.{col_name}. "
        "Use 'min_max', 'distinct_values', or 'none'."
    )


# ---------------------------------------------------------------------------
# 3. Public Profiling Entrypoints
# ---------------------------------------------------------------------------
def profile_database(
    db_path: str,
    semantic_model: dict[str, Any],
    max_distinct_values: int = 25,
) -> dict[str, TableProfile]:
    """Profile all tables and flagged columns defined in semantic_model."""
    started = time.perf_counter()
    profiled_at = datetime.now(timezone.utc).isoformat()
    table_profiles: dict[str, TableProfile] = {}

    logger.info("Starting DuckDB profiling on '%s'", db_path)
    conn = duckdb.connect(db_path, read_only=True)
    try:
        for table in semantic_model.get("tables", []):
            table_name = table["name"]
            t_ident = _quote_ident(table_name)

            try:
                (row_count,) = conn.execute(f"SELECT COUNT(*) FROM {t_ident}").fetchone()
            except duckdb.Error as exc:
                logger.exception("Failed to read row count for table '%s'", table_name)
                table_profiles[table_name] = TableProfile(
                    profiled_at=profiled_at,
                    error=f"Failed to profile table '{table_name}': {exc}",
                )
                continue

            col_profiles: dict[str, ColumnProfile] = {}
            for col in table.get("columns", []):
                col_name = col["name"]
                mode = col.get("profile", "none")
                if mode == "none":
                    continue

                try:
                    stats = _profile_column(
                        conn=conn,
                        table_name=table_name,
                        col_name=col_name,
                        profile_mode=mode,
                        max_distinct_values=max_distinct_values,
                    )
                    if stats is not None:
                        col_profiles[col_name] = stats
                        logger.debug("Profiled %s.%s (%s)", table_name, col_name, mode)
                except duckdb.Error as exc:
                    logger.exception("Failed to profile column %s.%s", table_name, col_name)
                    col_profiles[col_name] = ProfileError(error=str(exc))

            table_profiles[table_name] = TableProfile(
                row_count=int(row_count),
                profiled_at=profiled_at,
                columns=col_profiles,
            )
            logger.debug(
                "Table '%s': %d rows, %d columns profiled.",
                table_name,
                row_count,
                len(col_profiles),
            )
    finally:
        conn.close()

    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "Completed profiling %d tables in %.1f ms.",
        len(table_profiles),
        elapsed_ms,
    )
    return table_profiles


def profile_from_yaml(
    db_path: str,
    yaml_path: str,
    max_distinct_values: int = 25,
) -> dict[str, TableProfile]:
    """Convenience wrapper that loads semantic_model.yaml and profiles the database."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        semantic_model = yaml.safe_load(f)
    return profile_database(
        db_path=db_path,
        semantic_model=semantic_model,
        max_distinct_values=max_distinct_values,
    )


if __name__ == "__main__":
    cfg = PipelineConfig()
    configure_logging(level=cfg.log_level, log_file=cfg.log_file)

    profiles = profile_from_yaml(cfg.db_path, cfg.yaml_path, cfg.max_distinct_values)
    for name, prof in profiles.items():
        logger.info("Profile summary for '%s': %s", name, prof.model_dump())