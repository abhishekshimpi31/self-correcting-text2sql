# semantic-sql-pipeline

A contract-driven, self-correcting Text-to-SQL pipeline built with **LangGraph**, **Gemini**, **Qdrant** (hybrid dense + sparse retrieval), and **DuckDB**.

Any dataset can be onboarded without modifying pipeline code by providing a database path and a `semantic_model.yaml` file that conforms to the Pydantic contract.

## Key Capabilities

* **Table-Centric Semantic Contract (`semantic_model.yaml`):** Owns table schemas, column calculation rules, synonyms, outbound relationships, table-level KPIs, and explicit `embed` / `profile` directives validated with Pydantic.
* **Live Database Profiling (`db_profiler.py`):** Queries DuckDB in read-only mode to capture `row_count`, UTC `profiled_at` timestamps, numeric/date `min`–`max` ranges, and low-cardinality `allowed_values` (capped by `max_distinct_values` to protect against PII and token bloat).
* **Small-to-Big Hybrid RAG (`ingest_semantic_model.py`):** Indexes concise, 1-line contextual child chunks (table overviews, embeddable columns, KPIs) using Gemini dense vectors + local BM25 sparse vectors while storing full profiled schemas in `parent_table` payloads. Supports fast `--refresh-only` payload updates without re-embedding.
* **Grouped Retrieval & Hub-Safe Expansion:** Uses Qdrant `query_points_groups` with Reciprocal Rank Fusion (RRF) grouped by `metadata.parent_table` to pull up to 3 distinct tables per attempt, hydrates full `parent_table` payloads, and expands only outbound `many_to_one` foreign keys (1 hop) to prevent hub-table explosion.
* **Pre-SQL Feasibility Gate & Cumulative 2-Attempt Loop (`self_correcting_sql_agent.py`):** Inspects live `min`/`max` ranges and `allowed_values` before writing SQL to fast-fail out-of-range requests with zero SQL executions. When retries are needed, Attempt 2 appends newly retrieved tables to Attempt 1's context with deduplication and exits cleanly after 2 attempts with actionable feedback.

## Project Structure

```text
semantic-sql-pipeline/
├── config.py                     # Shared PipelineConfig, logging setup, Qdrant & embedding factories
├── semantic_model.yaml           # Table-centric semantic contract for the target domain
├── setup_db.py                   # Sample DuckDB generator (customers + orders)
├── db_profiler.py                # Read-only DuckDB profiler & typed Pydantic profile models
├── ingest_semantic_model.py      # YAML validation, profiling & Qdrant Small-to-Big ingestion CLI
├── self_correcting_sql_agent.py  # 5-node LangGraph agent CLI
├── .env.example                  # Template for environment variables
├── .gitignore
└── README.md
```

## Pipeline Flow

1. **Parse Query (`parse_query`):** Rewrites the user's question into database intent and 1–3 hybrid search queries.
2. **Grouped Hybrid Retrieval (`grouped_hybrid_retrieve`):** Runs dense + BM25 RRF search over child chunks grouped by `metadata.parent_table` (up to 3 distinct tables), hydrates full `parent_table` records, expands outbound `many_to_one` lookup tables, and merges/deduplicates across attempts.
3. **Feasibility Gate + SQL Execution (`feasibility_and_sql`):** Evaluates whether the request is `answerable`, `data_out_of_range` (fast-fail), or `missing_schema` (retry or report gap). For answerable queries, validates single-statement read-only `SELECT`/`WITH` syntax and runs against DuckDB.
4. **Evaluate (`evaluate_output`):** Verifies the SQL result against the original user question and generates structured critique if insufficient.
5. **Finalize (`finalize_response`):** Returns the verified answer with SQL, the pre-SQL feasibility fast-fail explanation, or the highest-confidence fallback report after 2 attempts.

## Setup (Bash)

### 1. Clone and Initialize Environment

```bash
git clone https://github.com/<your-username>/semantic-sql-pipeline.git
cd semantic-sql-pipeline

python3 -m venv .venv
source .venv/bin/activate
```

*(On Windows Git Bash, activate with `source .venv/Scripts/activate`.)*

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install duckdb pydantic pyyaml python-dotenv qdrant-client \
            langchain-core langchain-google-genai langchain-qdrant \
            fastembed langgraph
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```bash
cat << 'EOF' > .env
GEMINI_API_KEY=your_gemini_api_key_here

# Optional overrides (defaults shown)
DB_PATH=sales.duckdb
SEMANTIC_YAML_PATH=semantic_model.yaml
QDRANT_PATH=./qdrant_db
QDRANT_COLLECTION=semantic_model_small_to_big
GEMINI_LLM_MODEL=gemini-2.5-flash
GEMINI_EMBED_MODEL=gemini-embedding-001
SPARSE_EMBED_MODEL=Qdrant/bm25
LOG_LEVEL=INFO
# LOG_FILE=pipeline.log
EOF
```

## Quickstart (Bash)

### 1. Create the Sample Database

```bash
python setup_db.py
```

### 2. Profile DuckDB and Ingest into Qdrant

```bash
python ingest_semantic_model.py --recreate
```

### 3. Run the Agent

**Happy path (CTE + `net_revenue` KPI + outbound `orders` -> `customers` join):**

```bash
python self_correcting_sql_agent.py -q "Which buyers outspent the average buyer?"
```

**Pre-SQL feasibility gate (`data_out_of_range` fast-fail, zero SQL executed):**

```bash
python self_correcting_sql_agent.py -q "How much revenue did we make from cancelled orders in South America?"
```

**Missing-schema fallback (bounded to 2 attempts, reports exact schema gaps):**

```bash
python self_correcting_sql_agent.py -q "What was our net profit margin after shipping costs?" --log-level DEBUG
```

## Operating & Reusing on Another Dataset

### Refresh Live DB Stats Without Re-Embedding

Run on a schedule after ETL loads to update `row_count`, `min`/`max`, `allowed_values`, and `profiled_at` in Qdrant without calling the Gemini embedding API:

```bash
python ingest_semantic_model.py --refresh-only
```

### Onboard a New Domain / Database

Author a new YAML file following the contract in `semantic_model.yaml`, then pass CLI overrides without changing any Python code:

```bash
python ingest_semantic_model.py \
  --db finance.duckdb \
  --yaml finance_semantic_model.yaml \
  --collection finance_small_to_big \
  --recreate

python self_correcting_sql_agent.py \
  --db finance.duckdb \
  --collection finance_small_to_big \
  -q "What was total Q4 operating expense by department?"
```

### Logging Controls

Both CLIs share `configure_logging()` from `config.py` and accept:

```bash
# Inspect grouped RRF scores, skipped embed=false columns, and DuckDB timings
python self_correcting_sql_agent.py -q "Total net revenue by region" --log-level DEBUG

# Mirror structured logs to a file alongside console output
python ingest_semantic_model.py --recreate --log-file pipeline.log
```

## Configuration Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | API key for Gemini chat and dense embeddings |
| `DB_PATH` | `sales.duckdb` | Path to read-only DuckDB database |
| `SEMANTIC_YAML_PATH` | `semantic_model.yaml` | Path to the semantic model YAML contract |
| `QDRANT_PATH` | `./qdrant_db` | Local persistent Qdrant storage directory |
| `QDRANT_COLLECTION` | `semantic_model_small_to_big` | Qdrant hybrid collection name |
| `GEMINI_LLM_MODEL` | `gemini-2.5-flash` | LLM for parsing, feasibility gate, SQL, and evaluation |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Dense embedding model |
| `SPARSE_EMBED_MODEL` | `Qdrant/bm25` | Local sparse BM25 model via FastEmbed |
| `LOG_LEVEL` | `INFO` | Pipeline logging verbosity |
| `LOG_FILE` | *(unset)* | Optional log output file path |