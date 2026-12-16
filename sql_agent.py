import argparse
from datetime import datetime, timezone
import logging
import os
import re
import time
from typing import Any, Literal, TypedDict

import duckdb
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from config import (
    PipelineConfig,
    build_embeddings,
    configure_logging,
    open_qdrant,
)

logger = logging.getLogger(__name__)

MAX_RESULT_ROWS_IN_PROMPT = 50


# ---------------------------------------------------------------------------
# 1. Structured Output Schemas (Pydantic)
# ---------------------------------------------------------------------------
class ParsedQuery(BaseModel):
    db_intent: str = Field(
        description="The user's question rewritten in clear database/analytics language."
    )
    search_queries: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 concise hybrid-search queries combining business concepts, metrics, and likely field terms.",
    )


class FeasibilityAndSQL(BaseModel):
    feasibility_status: Literal["answerable", "data_out_of_range", "missing_schema"] = Field(
        description=(
            "'answerable' if a valid SQL query can be written from the retrieved schemas; "
            "'data_out_of_range' if live column stats (min/max or allowed_values) prove the requested "
            "period, range, or category does not exist in the database; "
            "'missing_schema' if required tables, columns, or metrics are absent from the retrieved context."
        )
    )
    reason: str = Field(
        description=(
            "If 'answerable', brief explanation of the SQL logic. "
            "If 'data_out_of_range', direct user-facing explanation citing the exact available range or allowed values. "
            "If 'missing_schema', specify which missing table, column, or business metric should be searched next."
        )
    )
    sql_query: str = Field(
        default="",
        description="Valid read-only DuckDB SELECT or WITH (CTE) query. Leave empty unless feasibility_status is 'answerable'.",
    )


class EvaluationResult(BaseModel):
    is_sufficient: bool = Field(
        description="True only if the SQL result accurately and completely answers the original user question."
    )
    confidence_score: int = Field(
        ge=0,
        le=100,
        description="Numeric confidence score from 0 to 100.",
    )
    confidence_range: str = Field(
        description="Estimated confidence range, e.g., '80% - 95%'."
    )
    critique: str = Field(
        description=(
            "If insufficient or wrong, explain what failed and name any additional tables, columns, "
            "or metrics to search for on the next attempt."
        )
    )
    extra_knowledge_needed: str = Field(
        description="Specific missing data, schema fields, or business rules needed to make the answer fully reliable."
    )
    draft_answer: str = Field(
        description="Clear plain-English answer to the user based on the current SQL result."
    )


# ---------------------------------------------------------------------------
# 2. LangGraph Shared State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    original_query: str
    parsed_query: dict[str, Any]
    # Cumulative map keyed by table_name so retries append & deduplicate without losing Attempt 1 tables
    retrieved_tables: dict[str, dict[str, Any]]
    # Optional cross-table derived metrics matched during child search (keyed by entity_name)
    derived_metrics: dict[str, str]
    retrieved_context: str
    attempt: int
    feasibility_status: Literal["answerable", "data_out_of_range", "missing_schema"]
    feasibility_reason: str
    sql_query: str
    sql_result: str
    evaluator_feedback: str
    is_sufficient: bool
    attempt_history: list[dict[str, Any]]
    final_output: str


# ---------------------------------------------------------------------------
# 3. Pure Helper Functions (Qdrant Retrieval & Safe DuckDB Execution)
# ---------------------------------------------------------------------------
def _scroll_parent_tables(
    client: QdrantClient,
    cfg: PipelineConfig,
    table_names: list[str],
) -> dict[str, dict[str, Any]]:
    """Deterministically fetch full parent_table payloads from Qdrant by exact table_name."""
    if not table_names:
        return {}

    parent_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.record_type",
                match=models.MatchValue(value="parent_table"),
            ),
            models.FieldCondition(
                key="metadata.table_name",
                match=models.MatchAny(any=table_names),
            ),
        ]
    )

    points, _ = client.scroll(
        collection_name=cfg.collection_name,
        scroll_filter=parent_filter,
        limit=max(len(table_names) * 2, 10),
        with_payload=True,
        with_vectors=False,
    )

    hydrated: dict[str, dict[str, Any]] = {}
    for pt in points:
        payload = pt.payload or {}
        meta = payload.get("metadata", {})
        t_name = meta.get("table_name")
        if not t_name:
            continue
        hydrated[t_name] = {
            "page_content": payload.get("page_content", ""),
            "outbound_tables": meta.get("outbound_tables", []),
            "table_role": meta.get("table_role", "table"),
            "profiled_at": meta.get("profiled_at"),
        }

    missing = set(table_names) - set(hydrated.keys())
    if missing:
        logger.warning("Requested parent_table records not found in Qdrant: %s", sorted(missing))

    return hydrated


def _grouped_hybrid_search_tables(
    client: QdrantClient,
    cfg: PipelineConfig,
    dense_embeddings: Any,
    sparse_embeddings: Any,
    queries: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Run Qdrant native Dense + Sparse RRF search grouped by metadata.parent_table.

    Returns up to cfg.max_tables_per_search (default 3) distinct parent table names ranked
    by best fused score across queries, plus any matched cross-table derived metrics.
    """
    child_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.record_type",
                match=models.MatchValue(value="child"),
            )
        ]
    )

    # Track best score per distinct parent table across all queries in this attempt
    table_best_scores: dict[str, float] = {}
    extra_required_tables: set[str] = set()
    matched_derived_metrics: dict[str, str] = {}

    for query_text in queries:
        dense_vec = dense_embeddings.embed_query(query_text)
        sparse_vec = sparse_embeddings.embed_query(query_text)

        # Prefetch dense and sparse child chunks independently, then fuse via RRF and group by table
        response = client.query_points_groups(
            collection_name=cfg.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=cfg.dense_vector_name,
                    filter=child_filter,
                    limit=15,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=list(sparse_vec.indices),
                        values=list(sparse_vec.values),
                    ),
                    using=cfg.sparse_vector_name,
                    filter=child_filter,
                    limit=15,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=child_filter,
            group_by="metadata.parent_table",
            group_size=1,
            limit=cfg.max_tables_per_search,
            with_payload=True,
            with_vectors=False,
        )

        for group in response.groups:
            if not group.hits:
                continue
            top_hit = group.hits[0]
            payload = top_hit.payload or {}
            meta = payload.get("metadata", {})
            parent_table = str(group.id)
            score = float(top_hit.score)

            logger.debug(
                "Grouped hit | query=%r | parent_table=%s | chunk=%s:%s | rrf_score=%.4f",
                query_text,
                parent_table,
                meta.get("chunk_type"),
                meta.get("entity_name"),
                score,
            )

            # Capture cross-table derived metrics and all tables they depend on
            if meta.get("chunk_type") == "derived_metric":
                metric_name = meta.get("entity_name", "derived_metric")
                matched_derived_metrics[metric_name] = (
                    f"{payload.get('page_content', '')}\n"
                    f"Formula: {meta.get('sql_formula', '')} | "
                    f"Filter: {meta.get('filter_sql', 'none')}"
                )
                extra_required_tables.update(meta.get("required_tables", []))

            if parent_table != "__derived__":
                prev = table_best_scores.get(parent_table, -1.0)
                if score > prev:
                    table_best_scores[parent_table] = score

    # Cap primary retrieved tables to max_tables_per_search (3 distinct tables per attempt)
    ranked_tables = sorted(
        table_best_scores.keys(),
        key=lambda t: table_best_scores[t],
        reverse=True,
    )[: cfg.max_tables_per_search]

    # Include any additional tables required by a matched cross-table derived metric
    for req_table in sorted(extra_required_tables):
        if req_table not in ranked_tables:
            ranked_tables.append(req_table)

    return ranked_tables, matched_derived_metrics


def _render_retrieved_context(
    retrieved_tables: dict[str, dict[str, Any]],
    derived_metrics: dict[str, str],
) -> str:
    """Assemble deduplicated parent_table definitions and any derived metrics for the LLM."""
    sections = [
        table_data["page_content"]
        for _, table_data in sorted(retrieved_tables.items())
    ]
    if derived_metrics:
        metrics_block = "Cross-Table Derived Metrics:\n" + "\n\n".join(
            derived_metrics.values()
        )
        sections.append(metrics_block)
    return "\n\n---\n\n".join(sections)


def _execute_readonly_duckdb(db_path: str, sql_query: str) -> str:
    """Validate and execute a single read-only SELECT/WITH query against DuckDB."""
    cleaned = sql_query.strip()
    # Strip leading SQL comments before verifying the statement verb
    uncommented = re.sub(r"^\s*(--[^\n]*\n|/\*.*?\*/\s*)*", "", cleaned, flags=re.DOTALL).strip()
    without_trailing_semi = uncommented.rstrip(";").strip()

    if not without_trailing_semi.upper().startswith(("SELECT", "WITH")):
        logger.warning("Blocked non-read-only SQL query: %s", cleaned)
        return "SQL Error: Only single read-only SELECT or WITH (CTE) queries are allowed."

    if ";" in without_trailing_semi:
        logger.warning("Blocked multi-statement SQL query.")
        return "SQL Error: Multiple SQL statements are not allowed."

    started = time.perf_counter()
    conn = duckdb.connect(db_path, read_only=True)
    try:
        cursor = conn.execute(without_trailing_semi)
        cols = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
    except duckdb.Error as exc:
        logger.warning("DuckDB execution error: %s", exc)
        return f"SQL Error: {exc}"
    finally:
        conn.close()

    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info("DuckDB query returned %d rows in %.1f ms.", len(rows), elapsed_ms)

    if not rows:
        return f"Columns: {cols}\nNo records found (0 rows)."

    shown_rows = rows[:MAX_RESULT_ROWS_IN_PROMPT]
    truncation_note = (
        f"\n(Showing first {MAX_RESULT_ROWS_IN_PROMPT} of {len(rows)} total rows.)"
        if len(rows) > MAX_RESULT_ROWS_IN_PROMPT
        else ""
    )
    return f"Columns: {cols}\nRows: {shown_rows}{truncation_note}"


# ---------------------------------------------------------------------------
# 4. Graph Factory (Binds Shared Config, Qdrant Client, and LLMs)
# ---------------------------------------------------------------------------
def build_sql_agent(cfg: PipelineConfig, qdrant_client: QdrantClient):
    """Compile the 5-node self-correcting LangGraph Text-to-SQL agent."""
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise EnvironmentError("LLM_API_KEY is not set in the environment or .env file.")

    llm = ChatGoogleGenerativeAI(model=cfg.llm_model, google_api_key=api_key)
    parser_llm = llm.with_structured_output(ParsedQuery, method="json_schema")
    sql_gate_llm = llm.with_structured_output(FeasibilityAndSQL, method="json_schema")
    evaluator_llm = llm.with_structured_output(EvaluationResult, method="json_schema")

    dense_embeddings, sparse_embeddings = build_embeddings(cfg)

    # -----------------------------------------------------------------------
    # NODE 1: Parse User Query into Database Language
    # -----------------------------------------------------------------------
    def parse_query_node(state: AgentState) -> dict[str, Any]:
        prompt = (
            "You are an enterprise database query parser.\n"
            "Rewrite the user's question into precise database/analytics intent and generate "
            "1 to 3 concise search queries for hybrid dense+BM25 retrieval over table/column/KPI metadata.\n\n"
            f"User Question: {state['original_query']}"
        )
        parsed: ParsedQuery = parser_llm.invoke(prompt)
        logger.info("[1. Parse Query] DB Intent: %s", parsed.db_intent)
        logger.debug("[1. Parse Query] Search queries: %s", parsed.search_queries)

        return {
            "parsed_query": parsed.model_dump(),
            "retrieved_tables": {},
            "derived_metrics": {},
            "retrieved_context": "",
            "attempt": 0,
            "feasibility_status": "answerable",
            "feasibility_reason": "",
            "sql_query": "",
            "sql_result": "",
            "evaluator_feedback": "",
            "is_sufficient": False,
            "attempt_history": [],
        }

    # -----------------------------------------------------------------------
    # NODE 2: Grouped Hybrid Retrieval + Outbound Expansion + Cumulative Dedup
    # -----------------------------------------------------------------------
    def grouped_hybrid_retrieve_node(state: AgentState) -> dict[str, Any]:
        next_attempt = state["attempt"] + 1
        feedback = state.get("evaluator_feedback", "").strip()

        # Attempt 1 searches parsed queries; Attempt 2 searches evaluator feedback to pull missing tables
        if next_attempt == 1 or not feedback:
            search_queries = list(state["parsed_query"]["search_queries"])
        else:
            search_queries = [feedback]

        logger.info(
            "[2. Grouped Retrieval | Attempt %d/%d] Running grouped hybrid search (%d queries)...",
            next_attempt,
            cfg.max_attempts,
            len(search_queries),
        )

        # A. Pull up to 3 distinct parent tables via Qdrant grouped RRF hybrid search
        primary_tables, new_derived = _grouped_hybrid_search_tables(
            client=qdrant_client,
            cfg=cfg,
            dense_embeddings=dense_embeddings,
            sparse_embeddings=sparse_embeddings,
            queries=search_queries,
        )

        # B. Copy prior attempts' tables so context accumulates and deduplicates by table_name
        cumulative_tables = dict(state.get("retrieved_tables", {}))
        cumulative_derived = dict(state.get("derived_metrics", {}))
        cumulative_derived.update(new_derived)

        # C. Hydrate newly discovered parent_table records not already in cumulative_tables
        tables_to_hydrate = [t for t in primary_tables if t not in cumulative_tables]
        newly_hydrated = _scroll_parent_tables(qdrant_client, cfg, tables_to_hydrate)
        cumulative_tables.update(newly_hydrated)

        # D. Expand outbound many_to_one foreign-key tables (1 hop) and deduplicate
        outbound_candidates: list[str] = []
        for table_data in newly_hydrated.values():
            for target in table_data.get("outbound_tables", []):
                if target not in cumulative_tables and target not in outbound_candidates:
                    outbound_candidates.append(target)

        if outbound_candidates:
            logger.debug(
                "[2. Grouped Retrieval] Expanding outbound many_to_one tables: %s",
                outbound_candidates,
            )
            expanded_tables = _scroll_parent_tables(qdrant_client, cfg, outbound_candidates)
            cumulative_tables.update(expanded_tables)

        context_text = _render_retrieved_context(cumulative_tables, cumulative_derived)
        logger.info(
            "[2. Grouped Retrieval | Attempt %d/%d] Primary hits: %s | Outbound added: %s | "
            "Total deduplicated tables: %s",
            next_attempt,
            cfg.max_attempts,
            primary_tables,
            outbound_candidates,
            sorted(cumulative_tables.keys()),
        )

        return {
            "retrieved_tables": cumulative_tables,
            "derived_metrics": cumulative_derived,
            "retrieved_context": context_text,
        }

    # -----------------------------------------------------------------------
    # NODE 3: Pre-SQL Feasibility Gate + SQL Generation & DuckDB Execution
    # -----------------------------------------------------------------------
    def feasibility_and_sql_node(state: AgentState) -> dict[str, Any]:
        current_attempt = state["attempt"] + 1
        current_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        prompt = f"""You are a senior DuckDB SQL developer with a strict pre-SQL Feasibility Gate.
Current UTC time: {current_utc}
Current Attempt: {current_attempt} of {cfg.max_attempts}

STEP 1 — FEASIBILITY GATE (check BEFORE writing SQL):
Inspect the retrieved tables, columns, calculation logic, KPIs, and live column profiles (Range [min .. max], Allowed values, Profiled At).
1. Choose feasibility_status = "data_out_of_range" ONLY if live column profiles prove the requested data cannot exist:
   - Example: User asks for a date/year clearly outside Range [min .. max] (note: do NOT fast-fail for dates near or slightly after Profiled At; query live DuckDB for recent dates).
   - Example: User asks for a numeric threshold outside [min .. max] or a categorical value clearly absent from Allowed values with no valid semantic mapping.
   When choosing "data_out_of_range", write a helpful user-facing explanation in `reason` citing the exact available range or allowed values, and leave `sql_query` empty.
2. Choose feasibility_status = "missing_schema" if the question requires a table, column, or business metric (e.g., shipping cost, profit margin) that does not exist anywhere in the retrieved schemas.
   Explain specifically what is missing in `reason` so retrieval can search for it (or report the gap to the user), and leave `sql_query` empty.
3. Choose feasibility_status = "answerable" if the retrieved schemas can answer the question, and write a clean read-only DuckDB SELECT or WITH (CTE) query using the exact documented join rules, KPI formulas, and allowed values.

Original User Question: {state['original_query']}
Parsed Database Intent: {state['parsed_query']['db_intent']}

Retrieved Profiled Semantic Schemas (Deduplicated):
{state['retrieved_context'] or 'No tables retrieved.'}

Previous Attempt Feedback (address if present):
{state['evaluator_feedback'] or 'None (First attempt)'}"""

        plan: FeasibilityAndSQL = sql_gate_llm.invoke(prompt)
        logger.info(
            "[3. Feasibility & SQL | Attempt %d/%d] Status: %s",
            current_attempt,
            cfg.max_attempts,
            plan.feasibility_status,
        )

        # Gate triggered: skip DuckDB execution completely
        if plan.feasibility_status != "answerable":
            logger.info("    Gate Reason: %s", plan.reason)
            return {
                "attempt": current_attempt,
                "feasibility_status": plan.feasibility_status,
                "feasibility_reason": plan.reason,
                "evaluator_feedback": plan.reason,
                "sql_query": "",
                "sql_result": "",
            }

        sql_query = plan.sql_query.strip()
        logger.info("[3. Feasibility & SQL | Attempt %d/%d] Executing SQL:\n%s", current_attempt, cfg.max_attempts, sql_query)
        sql_result = _execute_readonly_duckdb(cfg.db_path, sql_query)
        logger.debug("    DuckDB Result: %s", sql_result)

        return {
            "attempt": current_attempt,
            "feasibility_status": "answerable",
            "feasibility_reason": plan.reason,
            "sql_query": sql_query,
            "sql_result": sql_result,
        }

    # -----------------------------------------------------------------------
    # NODE 4: Evaluator / Critic Agent
    # -----------------------------------------------------------------------
    def evaluate_output_node(state: AgentState) -> dict[str, Any]:
        prompt = f"""You are a strict Data Quality & Analytics Evaluator.
Verify whether the SQL query and DuckDB result accurately and completely answer the ORIGINAL user question.

Original User Question: {state['original_query']}
SQL Query Executed:
{state['sql_query']}

DuckDB Result:
{state['sql_result']}

Retrieved Semantic Rules & Live Column Profiles:
{state['retrieved_context']}

Rules:
- Mark is_sufficient = False if there is a SQL error, violated KPI filter/formula, wrong join, or missing required metric/table.
- If insufficient, provide specific actionable critique naming any additional tables, columns, or business rules needed."""

        evaluation: EvaluationResult = evaluator_llm.invoke(prompt)
        logger.info(
            "[4. Evaluator | Attempt %d/%d] Sufficient=%s | Confidence=%d%% (%s)",
            state["attempt"],
            cfg.max_attempts,
            evaluation.is_sufficient,
            evaluation.confidence_score,
            evaluation.confidence_range,
        )
        if not evaluation.is_sufficient:
            logger.info("    Critique: %s", evaluation.critique)

        updated_history = list(state["attempt_history"])
        updated_history.append(
            {
                "attempt": state["attempt"],
                "sql_query": state["sql_query"],
                "sql_result": state["sql_result"],
                "confidence_score": evaluation.confidence_score,
                "confidence_range": evaluation.confidence_range,
                "draft_answer": evaluation.draft_answer,
                "extra_knowledge_needed": evaluation.extra_knowledge_needed,
                "critique": evaluation.critique,
            }
        )

        return {
            "is_sufficient": evaluation.is_sufficient,
            "evaluator_feedback": evaluation.critique,
            "attempt_history": updated_history,
        }

    # -----------------------------------------------------------------------
    # NODE 5: Finalize Response (Verified Answer, Gate Fast-Fail, or Fallback)
    # -----------------------------------------------------------------------
    def finalize_response_node(state: AgentState) -> dict[str, Any]:
        checked_tables = ", ".join(sorted(state["retrieved_tables"].keys())) or "none"

        # Case A: Fast-fail from Feasibility Gate (data range or allowed values mismatch)
        if state["feasibility_status"] == "data_out_of_range":
            final_text = (
                f"I checked the live database metadata before running SQL and found that "
                f"the requested data is not available in the database:\n\n"
                f"{state['feasibility_reason']}\n\n"
                f"(Fast-failed via pre-SQL feasibility gate | Tables checked: {checked_tables})"
            )
            return {"final_output": final_text}

        # Case B: Verified SQL answer
        if state["is_sufficient"] and state["attempt_history"]:
            latest = state["attempt_history"][-1]
            final_text = (
                f"{latest['draft_answer']}\n\n"
                f"(Verified on Attempt {latest['attempt']}/{cfg.max_attempts} | "
                f"Confidence: {latest['confidence_range']} | Tables used: {checked_tables})\n\n"
                f"**SQL Used:**\n```sql\n{latest['sql_query']}\n```"
            )
            return {"final_output": final_text}

        # Case C: Missing schema even after exhausting attempts (and no SQL ran on final attempt)
        if state["feasibility_status"] == "missing_schema":
            final_text = (
                f"I could not answer this question after {state['attempt']} attempt(s) because "
                f"the required data or schema fields are not available in the semantic model.\n\n"
                f"**What Is Missing:**\n{state['feasibility_reason']}\n\n"
                f"**Tables Checked:** {checked_tables}"
            )
            if state["attempt_history"]:
                best = max(state["attempt_history"], key=lambda x: x["confidence_score"])
                final_text += (
                    f"\n\n**Closest Partial Result (Attempt {best['attempt']} | "
                    f"Confidence: {best['confidence_range']}):**\n{best['draft_answer']}"
                )
            return {"final_output": final_text}

        # Case D: Max attempts reached after SQL execution without full verification
        best = max(state["attempt_history"], key=lambda x: x["confidence_score"])
        final_text = (
            f"I reached the maximum of {cfg.max_attempts} attempts without a fully verified answer. "
            f"Here is the highest-confidence result (from Attempt {best['attempt']}):\n\n"
            f"**Best Answer:**\n{best['draft_answer']}\n\n"
            f"**Confidence Range:** {best['confidence_range']}\n"
            f"**Evaluator Feedback:** {best['critique']}\n"
            f"**Extra Knowledge / Data Needed:** {best['extra_knowledge_needed']}\n"
            f"**Tables Checked:** {checked_tables}\n\n"
            f"**SQL Used:**\n```sql\n{best['sql_query']}\n```"
        )
        return {"final_output": final_text}

    # -----------------------------------------------------------------------
    # 5. Conditional Routers
    # -----------------------------------------------------------------------
    def route_after_feasibility_and_sql(
        state: AgentState,
    ) -> Literal["evaluate_output", "grouped_hybrid_retrieve", "finalize_response"]:
        status = state["feasibility_status"]

        # Data proven out of range / invalid categorical value -> answer immediately (0 retries)
        if status == "data_out_of_range":
            return "finalize_response"

        # Missing schema -> pull more tables on Attempt 2 if attempts remain; otherwise report gap
        if status == "missing_schema":
            if state["attempt"] < cfg.max_attempts:
                logger.info(
                    "Missing schema on Attempt %d; looping to retrieve additional tables.",
                    state["attempt"],
                )
                return "grouped_hybrid_retrieve"
            return "finalize_response"

        # SQL ran -> evaluate result against original user question
        return "evaluate_output"

    def route_after_evaluation(
        state: AgentState,
    ) -> Literal["grouped_hybrid_retrieve", "finalize_response"]:
        if state["is_sufficient"]:
            return "finalize_response"
        if state["attempt"] < cfg.max_attempts:
            logger.info(
                "Attempt %d insufficient; looping to retrieve additional tables with critique.",
                state["attempt"],
            )
            return "grouped_hybrid_retrieve"
        return "finalize_response"

    # -----------------------------------------------------------------------
    # 6. Assemble & Compile LangGraph Workflow
    # -----------------------------------------------------------------------
    builder = StateGraph(AgentState)

    builder.add_node("parse_query", parse_query_node)
    builder.add_node("grouped_hybrid_retrieve", grouped_hybrid_retrieve_node)
    builder.add_node("feasibility_and_sql", feasibility_and_sql_node)
    builder.add_node("evaluate_output", evaluate_output_node)
    builder.add_node("finalize_response", finalize_response_node)

    builder.add_edge(START, "parse_query")
    builder.add_edge("parse_query", "grouped_hybrid_retrieve")
    builder.add_edge("grouped_hybrid_retrieve", "feasibility_and_sql")
    builder.add_conditional_edges(
        "feasibility_and_sql",
        route_after_feasibility_and_sql,
        {
            "evaluate_output": "evaluate_output",
            "grouped_hybrid_retrieve": "grouped_hybrid_retrieve",
            "finalize_response": "finalize_response",
        },
    )
    builder.add_conditional_edges(
        "evaluate_output",
        route_after_evaluation,
        {
            "grouped_hybrid_retrieve": "grouped_hybrid_retrieve",
            "finalize_response": "finalize_response",
        },
    )
    builder.add_edge("finalize_response", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# 7. Public Runner & CLI Interface
# ---------------------------------------------------------------------------
def run_question(question: str, cfg: PipelineConfig | None = None) -> str:
    """Execute one natural-language analytics question through the full pipeline."""
    cfg = cfg or PipelineConfig()
    started = time.perf_counter()

    with open_qdrant(cfg.qdrant_path) as qdrant_client:
        app = build_sql_agent(cfg, qdrant_client)
        result = app.invoke({"original_query": question})

    elapsed_s = time.perf_counter() - started
    logger.info("Completed agent run in %.2f s.", elapsed_s)
    return result["final_output"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the self-correcting Small-to-Big Text-to-SQL LangGraph agent."
    )
    parser.add_argument(
        "-q",
        "--question",
        default="Who is president of india?",
        help="Natural-language analytics question to answer.",
    )
    parser.add_argument("--db", dest="db_path", help="Override DuckDB database path.")
    parser.add_argument("--collection", dest="collection_name", help="Override Qdrant collection.")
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
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    overrides = {
        k: v
        for k, v in {
            "db_path": args.db_path,
            "collection_name": args.collection_name,
            "log_level": args.log_level,
            "log_file": args.log_file,
        }.items()
        if v is not None
    }
    config = PipelineConfig(**overrides)
    configure_logging(level=config.log_level, log_file=config.log_file)

    try:
        answer = run_question(args.question, config)
        print("\n================ FINAL OUTPUT ================\n")
        print(answer)
    except Exception:
        logger.exception("Self-correcting SQL agent failed.")
        raise