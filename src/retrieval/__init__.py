"""
src/retrieval/__init__.py – Interface publique du module retrieval.

Expose les fonctions et classes essentielles pour les phases suivantes.

Usage rapide :
    from src.retrieval import get_retriever, retrieve, build_chroma_index

    # Charger l'index et construire un retriever filtré
    retriever = get_retriever(
        model_name="BAAI/bge-base-en-v1.5",
        filter_dict={"title": {"$eq": "ACME Corp - Service Agreement"}},
        k=5,
    )
    docs = retriever.invoke("What is the termination notice period?")

    # Ou appel direct avec filtre
    docs = retrieve(
        query="termination clause",
        model_name="BAAI/bge-base-en-v1.5",
        title_filter="ACME Corp - Service Agreement",
        k=5,
    )
"""

from __future__ import annotations

# ── Embedder ──────────────────────────────────────────────────────────────────
from src.retrieval.embedder import (
    get_embedding_model,
    encode_texts,
    get_model_info,
    clear_model_cache,
    SUPPORTED_MODELS,
    DEFAULT_MODEL,
)

# ── Indexer ───────────────────────────────────────────────────────────────────
from src.retrieval.indexer import (
    build_chroma_index,
    load_chroma_index,
    index_exists,
    DEFAULT_PERSIST_DIR,
    DEFAULT_COLLECTION,
)

# ── Retriever ─────────────────────────────────────────────────────────────────
from src.retrieval.retriever import (
    get_retriever,
    retrieve,
    compute_recall_chroma,
)

# ── Reranker (Phase 6.2) ──────────────────────────────────────────────────────
from src.retrieval.reranker import (
    get_reranker,
    rerank,
    clear_reranker_cache,
    get_reranker_info,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_K_FETCH,
)

# ── Multi-query (Phase 6.3) ───────────────────────────────────────────────────
from src.retrieval.multi_query import (
    generate_queries,
    retrieve_multi_query,
    DEFAULT_N_QUERIES,
)

# ── Hybrid BM25 (Phase 6.4) ───────────────────────────────────────────────────
from src.retrieval.hybrid import (
    get_bm25_index,
    retrieve_hybrid,
    clear_bm25_cache,
    DEFAULT_RRF_K,
    DEFAULT_K_FETCH as DEFAULT_HYBRID_K_FETCH,
)


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(config_path: str | None = None) -> dict:
    """
    Charge configs/retrieval.yaml et retourne un dict de configuration.

    Paramètres :
        config_path : chemin vers le fichier YAML (None = configs/retrieval.yaml)

    Retourne :
        dict avec keys: embedding, vectorstore, retrieval, evaluation
    """
    from pathlib import Path

    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "retrieval.yaml"
    else:
        config_path = Path(config_path)

    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        raise ImportError("PyYAML requis : pip install pyyaml")
    except FileNotFoundError:
        raise FileNotFoundError(f"Config introuvable : {config_path}")


__all__ = [
    # Embedder
    "get_embedding_model",
    "encode_texts",
    "get_model_info",
    "clear_model_cache",
    "SUPPORTED_MODELS",
    "DEFAULT_MODEL",
    # Indexer
    "build_chroma_index",
    "load_chroma_index",
    "index_exists",
    "DEFAULT_PERSIST_DIR",
    "DEFAULT_COLLECTION",
    # Retriever
    "get_retriever",
    "retrieve",
    "compute_recall_chroma",
    # Reranker
    "get_reranker",
    "rerank",
    "clear_reranker_cache",
    "get_reranker_info",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_K_FETCH",
    # Multi-query
    "generate_queries",
    "retrieve_multi_query",
    "DEFAULT_N_QUERIES",
    # Hybrid BM25
    "get_bm25_index",
    "retrieve_hybrid",
    "clear_bm25_cache",
    "DEFAULT_RRF_K",
    "DEFAULT_HYBRID_K_FETCH",
    # Config
    "load_config",
]
