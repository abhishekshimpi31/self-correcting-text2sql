from contextlib import contextmanager
import logging
import os
from typing import Iterator

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

load_dotenv()

# Module-level logger; inherits formatting/handlers configured by configure_logging()
logger = logging.getLogger(__name__)


def _env(key: str, default: str) -> str:
    """Read an environment variable with a clean fallback default."""
    return os.getenv(key, default)


class PipelineConfig(BaseModel):
    """Single source of truth for DB, Qdrant, model, logging, and agent settings (DRY)."""

    db_path: str = Field(default_factory=lambda: _env("DB_PATH", "sales.duckdb"))
    yaml_path: str = Field(default_factory=lambda: _env("SEMANTIC_YAML_PATH", "semantic_model.yaml"))
    qdrant_path: str = Field(default_factory=lambda: _env("QDRANT_PATH", "./qdrant_db"))
    collection_name: str = Field(
        default_factory=lambda: _env("QDRANT_COLLECTION", "semantic_model_small_to_big")
    )

    # Named vector slots inside Qdrant (must match across ingestion and retrieval)
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "sparse"

    # Model configuration
    llm_model: str = Field(default_factory=lambda: _env("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite"))
    dense_model: str = Field(default_factory=lambda: _env("GEMINI_EMBED_MODEL", "gemini-embedding-001"))
    sparse_model: str = Field(default_factory=lambda: _env("SPARSE_EMBED_MODEL", "Qdrant/bm25"))

    # Profiler & Agent guardrails
    max_distinct_values: int = 25
    max_tables_per_search: int = 3
    max_attempts: int = 2

    # Logging settings (overridable via .env or CLI)
    log_level: str = Field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    log_file: str | None = Field(default_factory=lambda: os.getenv("LOG_FILE") or None)


def configure_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """Configure standard Python logging once for the entire pipeline.

    Call this at CLI/application entrypoints rather than on module import so
    reusable modules stay friendly to external callers and test suites.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    # force=True prevents duplicate log lines if configure_logging() is called more than once
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )

    # Keep noisy HTTP client logs quiet unless the user explicitly asks for DEBUG
    if numeric_level > logging.DEBUG:
        for noisy_lib in ("httpx", "httpcore", "urllib3"):
            logging.getLogger(noisy_lib).setLevel(logging.WARNING)


@contextmanager
def open_qdrant(qdrant_path: str) -> Iterator[QdrantClient]:
    """Ensure local Qdrant closes cleanly on exit (prevents file lock issues on Windows)."""
    logger.debug("Opening Qdrant local storage at '%s'", qdrant_path)
    client = QdrantClient(path=qdrant_path)
    try:
        yield client
    finally:
        client.close()
        logger.debug("Closed Qdrant client for '%s'", qdrant_path)


def build_embeddings(
    cfg: PipelineConfig,
) -> tuple[GoogleGenerativeAIEmbeddings, FastEmbedSparse]:
    """Instantiate Gemini dense embeddings and local BM25 sparse embeddings."""
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        logger.error("Missing LLM_API_KEY in environment or .env file.")
        raise EnvironmentError("LLM_API_KEY is not set in the environment or .env file.")

    logger.debug(
        "Initializing embeddings (dense='%s', sparse='%s')",
        cfg.dense_model,
        cfg.sparse_model,
    )
    dense = GoogleGenerativeAIEmbeddings(model=cfg.dense_model, google_api_key=api_key)
    sparse = FastEmbedSparse(model_name=cfg.sparse_model)
    return dense, sparse


def build_vector_store(
    client: QdrantClient,
    cfg: PipelineConfig,
    dense_embeddings: GoogleGenerativeAIEmbeddings,
    sparse_embeddings: FastEmbedSparse,
) -> QdrantVectorStore:
    """Create a LangChain QdrantVectorStore bound to our named Dense + Sparse slots."""
    return QdrantVectorStore(
        client=client,
        collection_name=cfg.collection_name,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name=cfg.dense_vector_name,
        sparse_vector_name=cfg.sparse_vector_name,
    )