import argparse
import logging
import time
from typing import Any, Literal
import uuid

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models
import yaml

from config import (
    PipelineConfig,
    build_embeddings,
    build_vector_store,
    configure_logging,
    open_qdrant,
)
from db_profiler import DistinctValuesProfile, TableProfile, profile_database

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Semantic Model Contract (Pydantic Schemas)
# ---------------------------------------------------------------------------
class ColumnSpec(BaseModel):
    name: str
    type: str
    description: str
    synonyms: list[str] = Field(default_factory=list)
    calculation_logic: str | None = None
    embed: bool = True  # Set False on surrogate/foreign keys to keep retrieval clean
    profile: Literal["none", "min_max", "distinct_values"] = "none"


class RelationshipSpec(BaseModel):
    target_table: str
    cardinality: Literal["many_to_one", "one_to_one", "one_to_many", "many_to_many"]
    join_type: str
    join_sql: str
    description: str


class KpiSpec(BaseModel):
    name: str
    description: str
    sql_formula: str
    filter_sql: str = ""
    synonyms: list[str] = Field(default_factory=list)
    embed: bool = True


class DerivedMetricSpec(KpiSpec):
    """Optional cross-table KPI spanning 2 or more fact tables."""

    required_tables: list[str] = Field(default_factory=list)


class TableSpec(BaseModel):
    name: str
    table_role: str = "table"
    primary_key: str = "none"
    short_description: str = ""
    description: str
    columns: list[ColumnSpec] = Field(default_factory=list)
    relationships: list[RelationshipSpec] = Field(default_factory=list)
    kpis: list[KpiSpec] = Field(default_factory=list)

    @property
    def context_gloss(self) -> str:
        """Short label for 1-line contextual headers without inflating BM25 IDF."""
        return self.short_description or self.description

    @property
    def outbound_tables(self) -> list[str]:
        """Return deduplicated outbound many_to_one targets (avoids hub-table explosion)."""
        return list(
            dict.fromkeys(
                rel.target_table
                for rel in self.relationships
                if rel.cardinality == "many_to_one"
            )
        )


class SemanticModelSpec(BaseModel):
    domain: str = "default"
    tables: list[TableSpec] = Field(default_factory=list)
    derived_metrics: list[DerivedMetricSpec] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Shared Ingestion Helpers (DRY)
# ---------------------------------------------------------------------------
def make_point_id(domain: str, record_type: str, key: str) -> str:
    """Deterministic UUID5 so re-running ingestion overwrites points in place."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain}:{record_type}:{key}"))


def load_and_profile(
    cfg: PipelineConfig,
) -> tuple[SemanticModelSpec, dict[str, TableProfile]]:
    """Validate semantic_model.yaml via Pydantic and pull live column stats from DuckDB."""
    logger.info("Loading semantic model contract from '%s'", cfg.yaml_path)
    with open(cfg.yaml_path, "r", encoding="utf-8") as f:
        raw_yaml = yaml.safe_load(f)

    model = SemanticModelSpec.model_validate(raw_yaml)
    logger.info(
        "Validated domain='%s' (%d tables, %d derived metrics)",
        model.domain,
        len(model.tables),
        len(model.derived_metrics),
    )

    profiles = profile_database(
        db_path=cfg.db_path,
        semantic_model=model.model_dump(),
        max_distinct_values=cfg.max_distinct_values,
    )
    return model, profiles


def ensure_hybrid_collection(
    client: QdrantClient,
    cfg: PipelineConfig,
    dense_embeddings: GoogleGenerativeAIEmbeddings,
    recreate: bool,
) -> None:
    """Create the Qdrant collection with named Dense (Cosine) and Sparse (BM25 IDF) slots."""
    if recreate and client.collection_exists(cfg.collection_name):
        logger.warning("Dropping existing Qdrant collection '%s' (--recreate)", cfg.collection_name)
        client.delete_collection(cfg.collection_name)

    if not client.collection_exists(cfg.collection_name):
        vector_size = len(dense_embeddings.embed_query("dimension probe"))
        logger.info(
            "Creating hybrid Qdrant collection '%s' (dense_dim=%d, sparse=BM25/IDF)",
            cfg.collection_name,
            vector_size,
        )
        client.create_collection(
            collection_name=cfg.collection_name,
            vectors_config={
                cfg.dense_vector_name: models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                cfg.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
    else:
        logger.debug("Reusing existing Qdrant collection '%s'", cfg.collection_name)


# ---------------------------------------------------------------------------
# 3. Document Builders (Profiled Parent Tables + Uniform Contextual Children)
# ---------------------------------------------------------------------------
def _render_parent_text(table: TableSpec, table_profile: TableProfile | None) -> str:
    """Assemble the full SQL-ready table schema, live stats, joins, and KPIs."""
    col_profiles = table_profile.columns if table_profile else {}
    row_count = table_profile.row_count if table_profile and table_profile.row_count is not None else "unknown"
    profiled_at = table_profile.profiled_at if table_profile else "unknown"

    lines = [
        f"Table: {table.name} (role: {table.table_role})",
        f"Primary Key: {table.primary_key}",
        f"Row Count: {row_count} | Profiled At (UTC): {profiled_at}",
        f"Description: {table.description}",
        "Columns:",
    ]

    for col in table.columns:
        col_prof = col_profiles.get(col.name)
        # Delegates formatting to db_profiler's typed model (no duplicate branching)
        stats = col_prof.to_prompt_str() if col_prof else ""
        entry = f"- {col.name} ({col.type}): {col.description}{stats}"
        if col.calculation_logic:
            entry += f"\n  Calculation logic: {col.calculation_logic}"
        lines.append(entry)

    if table.relationships:
        lines.append("Direct Relationships:")
        for rel in table.relationships:
            lines.append(
                f"- {rel.join_type} {rel.target_table} ON {rel.join_sql} "
                f"(cardinality: {rel.cardinality}) - {rel.description}"
            )

    if table.kpis:
        lines.append("Table KPIs / Metrics:")
        for kpi in table.kpis:
            syn_text = f" (synonyms: {', '.join(kpi.synonyms)})" if kpi.synonyms else ""
            filter_text = f" | Filter: {kpi.filter_sql}" if kpi.filter_sql else ""
            lines.append(
                f"- {kpi.name}{syn_text}: {kpi.description}\n"
                f"  Formula: {kpi.sql_formula}{filter_text}"
            )

    return "\n".join(lines)


def _serialize_col_profiles(table_profile: TableProfile | None) -> dict[str, dict[str, Any]]:
    """Convert typed ColumnProfile models into JSON-safe dicts for Qdrant payloads."""
    if not table_profile:
        return {}
    return {name: prof.model_dump() for name, prof in table_profile.columns.items()}


def _build_child_doc(
    *,
    domain: str,
    parent_table: str,
    table_gloss: str,
    chunk_type: str,
    entity_name: str,
    description: str,
    synonyms: list[str] | None = None,
    business_rule: str | None = None,
    allowed_values: list[Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Document, str]:
    """Single DRY factory for all searchable child chunks (overviews, columns, KPIs, derived)."""
    lines = [
        f"Domain: {domain} | Table: {parent_table} ({table_gloss})",
        f"Field: {entity_name} ({chunk_type})",
    ]
    if synonyms:
        lines.append(f"Synonyms: {', '.join(synonyms)}")
    lines.append(f"Description: {description}")
    if business_rule:
        lines.append(f"Business rule: {business_rule}")
    if allowed_values:
        lines.append(f"Allowed values: {', '.join(map(str, allowed_values))}")

    metadata: dict[str, Any] = {
        "record_type": "child",
        "chunk_type": chunk_type,
        "domain": domain,
        "parent_table": parent_table,  # Target key for Qdrant grouped retrieval
        "entity_name": entity_name,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    point_id = make_point_id(domain, f"child_{chunk_type}", f"{parent_table}.{entity_name}")
    return Document(page_content="\n".join(lines), metadata=metadata), point_id


def build_documents(
    model: SemanticModelSpec,
    db_profiles: dict[str, TableProfile],
) -> tuple[list[Document], list[str]]:
    """Build LangChain Documents and deterministic UUIDs for parent tables and child chunks."""
    docs: list[Document] = []
    ids: list[str] = []
    skipped_columns = 0

    for table in model.tables:
        table_profile = db_profiles.get(table.name)
        col_profiles = table_profile.columns if table_profile else {}

        # 1. PARENT RECORD: Full schema + live profile stats + outbound FK list
        docs.append(
            Document(
                page_content=_render_parent_text(table, table_profile),
                metadata={
                    "record_type": "parent_table",
                    "domain": model.domain,
                    "table_name": table.name,
                    "table_role": table.table_role,
                    "outbound_tables": table.outbound_tables,
                    "row_count": table_profile.row_count if table_profile else None,
                    "profiled_at": table_profile.profiled_at if table_profile else None,
                    "column_profiles": _serialize_col_profiles(table_profile),
                },
            )
        )
        ids.append(make_point_id(model.domain, "parent_table", table.name))

        # 2. CHILD CHUNK: Concise table overview for broad table-level queries
        embeddable_cols = [c.name for c in table.columns if c.embed]
        overview_doc, overview_id = _build_child_doc(
            domain=model.domain,
            parent_table=table.name,
            table_gloss=table.context_gloss,
            chunk_type="table_overview",
            entity_name=table.name,
            description=table.description,
            business_rule=f"Key fields: {', '.join(embeddable_cols)}" if embeddable_cols else None,
        )
        docs.append(overview_doc)
        ids.append(overview_id)

        # 3. CHILD CHUNKS: Uniform contextual chunks for all embeddable columns
        for col in table.columns:
            if not col.embed:
                skipped_columns += 1
                logger.debug("Skipping child embedding for %s.%s (embed=False)", table.name, col.name)
                continue

            col_prof = col_profiles.get(col.name)
            allowed = col_prof.allowed_values if isinstance(col_prof, DistinctValuesProfile) else None

            col_doc, col_id = _build_child_doc(
                domain=model.domain,
                parent_table=table.name,
                table_gloss=table.context_gloss,
                chunk_type="column",
                entity_name=col.name,
                description=col.description,
                synonyms=col.synonyms,
                business_rule=col.calculation_logic,
                allowed_values=allowed,
            )
            docs.append(col_doc)
            ids.append(col_id)

        # 4. CHILD CHUNKS: Uniform contextual chunks for table-owned KPIs
        for kpi in table.kpis:
            if not kpi.embed:
                continue

            kpi_doc, kpi_id = _build_child_doc(
                domain=model.domain,
                parent_table=table.name,
                table_gloss=table.context_gloss,
                chunk_type="kpi",
                entity_name=kpi.name,
                description=kpi.description,
                synonyms=kpi.synonyms,
            )
            docs.append(kpi_doc)
            ids.append(kpi_id)

    # 5. OPTIONAL CHILD CHUNKS: Cross-table derived metrics (when defined in YAML)
    for metric in model.derived_metrics:
        if not metric.embed:
            continue

        primary_table = metric.required_tables[0] if metric.required_tables else "__derived__"
        metric_doc, metric_id = _build_child_doc(
            domain=model.domain,
            parent_table=primary_table,
            table_gloss=f"cross-table metric across {', '.join(metric.required_tables)}",
            chunk_type="derived_metric",
            entity_name=metric.name,
            description=metric.description,
            synonyms=metric.synonyms,
            extra_metadata={
                "required_tables": metric.required_tables,
                "sql_formula": metric.sql_formula,
                "filter_sql": metric.filter_sql,
            },
        )
        docs.append(metric_doc)
        ids.append(metric_id)

    parent_count = sum(1 for d in docs if d.metadata["record_type"] == "parent_table")
    child_count = len(docs) - parent_count
    logger.info(
        "Built %d documents (%d parent_table, %d child chunks; skipped %d non-embedded columns).",
        len(docs),
        parent_count,
        child_count,
        skipped_columns,
    )
    return docs, ids


# ---------------------------------------------------------------------------
# 4. Public Pipeline Entrypoints
# ---------------------------------------------------------------------------
def ingest_semantic_model(
    cfg: PipelineConfig | None = None,
    recreate: bool = False,
) -> None:
    """Run full Small-to-Big hybrid ingestion via LangChain QdrantVectorStore."""
    started = time.perf_counter()
    cfg = cfg or PipelineConfig()

    model, db_profiles = load_and_profile(cfg)
    docs, ids = build_documents(model, db_profiles)
    dense_embeddings, sparse_embeddings = build_embeddings(cfg)

    with open_qdrant(cfg.qdrant_path) as client:
        ensure_hybrid_collection(client, cfg, dense_embeddings, recreate=recreate)
        vector_store = build_vector_store(client, cfg, dense_embeddings, sparse_embeddings)

        logger.info("Embedding and upserting %d hybrid documents into '%s'...", len(docs), cfg.collection_name)
        vector_store.add_documents(documents=docs, ids=ids)

    elapsed_s = time.perf_counter() - started
    logger.info(
        "Ingestion complete: %d documents upserted into '%s' in %.2f s.",
        len(docs),
        cfg.collection_name,
        elapsed_s,
    )


def refresh_parent_profiles(cfg: PipelineConfig | None = None) -> None:
    """Fast ETL refresh: updates live DB stats on parent_table payloads without re-embedding."""
    started = time.perf_counter()
    cfg = cfg or PipelineConfig()
    model, db_profiles = load_and_profile(cfg)

    with open_qdrant(cfg.qdrant_path) as client:
        for table in model.tables:
            table_profile = db_profiles.get(table.name)
            parent_id = make_point_id(model.domain, "parent_table", table.name)

            client.set_payload(
                collection_name=cfg.collection_name,
                points=[parent_id],
                payload={"page_content": _render_parent_text(table, table_profile)},
                wait=True,
            )
            client.set_payload(
                collection_name=cfg.collection_name,
                points=[parent_id],
                key="metadata",  # Preserves untouched keys like table_name & outbound_tables
                payload={
                    "row_count": table_profile.row_count if table_profile else None,
                    "profiled_at": table_profile.profiled_at if table_profile else None,
                    "column_profiles": _serialize_col_profiles(table_profile),
                },
                wait=True,
            )
            logger.debug("Refreshed payload for parent_table '%s' (id=%s)", table.name, parent_id)

    elapsed_s = time.perf_counter() - started
    logger.info(
        "Refreshed live profile payloads for %d parent tables in %.2f s.",
        len(model.tables),
        elapsed_s,
    )


# ---------------------------------------------------------------------------
# 5. CLI Interface
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a semantic_model.yaml + live DB profiles into Qdrant (Small-to-Big)."
    )
    parser.add_argument("--db", dest="db_path", help="Path to DuckDB database file.")
    parser.add_argument("--yaml", dest="yaml_path", help="Path to semantic_model.yaml.")
    parser.add_argument("--collection", dest="collection_name", help="Target Qdrant collection.")
    parser.add_argument(
        "--log-level",
        dest="log_level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging verbosity.",
    )
    parser.add_argument(
        "--log-file",
        dest="log_file",
        help="Optional file path to mirror logs alongside console output.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and rebuild the Qdrant collection before ingesting.",
    )
    parser.add_argument(
        "--refresh-only",
        action="store_true",
        help="Only refresh live DB stats on existing parent_table payloads (no re-embedding).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    overrides = {
        k: v
        for k, v in {
            "db_path": args.db_path,
            "yaml_path": args.yaml_path,
            "collection_name": args.collection_name,
            "log_level": args.log_level,
            "log_file": args.log_file,
        }.items()
        if v is not None
    }
    config = PipelineConfig(**overrides)
    configure_logging(level=config.log_level, log_file=config.log_file)

    try:
        if args.refresh_only:
            refresh_parent_profiles(config)
        else:
            ingest_semantic_model(config, recreate=args.recreate)
    except Exception:
        logger.exception("Semantic model ingestion pipeline failed.")
        raise