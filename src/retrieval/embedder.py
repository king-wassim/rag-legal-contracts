"""
src/retrieval/embedder.py – Chargement et gestion des modèles d'embedding.

Concept : pourquoi un singleton par modèle ?
─────────────────────────────────────────────
Charger un modèle HuggingFace (~90–435 MB) prend 3–10 secondes et alloue beaucoup
de RAM. Dans un pipeline RAG, le même modèle est appelé des centaines de fois
(encodage de chunks, encodage de requêtes, évaluation recall@k).
Le singleton garantit que le modèle est chargé une seule fois par processus.

Interface publique :
    get_embedding_model(model_name) → HuggingFaceEmbeddings (singleton)
    encode_texts(texts, model_name) → np.ndarray (batch, dim) normalisé L2

Modèles supportés :
    - "all-MiniLM-L6-v2"      : 384 dims, rapide, baseline Phase 3
    - "BAAI/bge-base-en-v1.5" : 768 dims, meilleur MTEB Retrieval, candidat Phase 4

Usage :
    from src.retrieval.embedder import get_embedding_model, encode_texts

    model = get_embedding_model("BAAI/bge-base-en-v1.5")
    vectors = encode_texts(["termination clause", "payment terms"], "BAAI/bge-base-en-v1.5")
    # → np.ndarray shape (2, 768), normalisé L2
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
from loguru import logger

# Essaie d'abord langchain-huggingface (paquet recommandé depuis LangChain 0.2.2).
# Fallback sur langchain-community si non installé.
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*LangChainDeprecationWarning.*")
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        except ImportError as e:
            raise ImportError(
                "Dépendances manquantes : pip install langchain-community sentence-transformers\n"
                "Recommandé : pip install langchain-huggingface"
            ) from e


# ── Constantes ────────────────────────────────────────────────────────────────

#: Modèles d'embedding supportés avec leurs métadonnées.
SUPPORTED_MODELS: Dict[str, dict] = {
    "all-MiniLM-L6-v2": {
        "dim": 384,
        "params_m": 22,
        "size_mb": 90,
        "mteb_retrieval": 49.5,
        "description": "Généraliste, rapide, baseline Phase 3",
    },
    "BAAI/bge-base-en-v1.5": {
        "dim": 768,
        "params_m": 109,
        "size_mb": 435,
        "mteb_retrieval": 53.3,
        "description": "Retrieval-focused, top MTEB anglais, candidat Phase 4",
    },
}

#: Modèle par défaut (gagnant Phase 3, utilisé comme baseline).
DEFAULT_MODEL = "all-MiniLM-L6-v2"

#: Batch size pour l'encodage (évite les OOM sur CPU avec 35k chunks).
DEFAULT_BATCH_SIZE = 64


# ── Singleton registry ────────────────────────────────────────────────────────

#: Registre des modèles chargés : model_name → HuggingFaceEmbeddings
_model_registry: Dict[str, HuggingFaceEmbeddings] = {}


def get_embedding_model(model_name: str = DEFAULT_MODEL) -> HuggingFaceEmbeddings:
    """
    Retourne un HuggingFaceEmbeddings pour le modèle demandé.

    Le modèle est chargé une seule fois (singleton par nom de modèle).
    Les appels suivants retournent l'instance en cache sans rechargement.

    Paramètres :
        model_name : nom du modèle HuggingFace (ex: "BAAI/bge-base-en-v1.5")

    Retourne :
        HuggingFaceEmbeddings configuré avec normalize_embeddings=True

    Note :
        normalize_embeddings=True → vecteurs normalisés L2 en sortie.
        Ceci permet d'utiliser le produit scalaire comme proxy de la similarité
        cosinus (plus rapide), ce qui est l'hypothèse de ChromaDB et de numpy.
    """
    global _model_registry

    if model_name not in _model_registry:
        t0 = time.perf_counter()
        logger.info(f"Chargement du modèle d'embedding : {model_name}")

        model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": DEFAULT_BATCH_SIZE,
            },
        )
        elapsed = time.perf_counter() - t0
        dim = SUPPORTED_MODELS.get(model_name, {}).get("dim", "?")
        logger.info(
            f"Modèle chargé en {elapsed:.1f}s | {model_name} | dim={dim}"
        )
        _model_registry[model_name] = model
    else:
        logger.debug(f"Modèle en cache : {model_name}")

    return _model_registry[model_name]


def clear_model_cache() -> None:
    """
    Libère tous les modèles du cache (utile pour libérer de la RAM entre benchmarks).
    """
    global _model_registry
    names = list(_model_registry.keys())
    _model_registry.clear()
    logger.info(f"Cache modèles vidé : {names}")


# ── Encodage batch ────────────────────────────────────────────────────────────

def encode_texts(
    texts: list[str],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Encode une liste de textes en vecteurs normalisés L2.

    Utilise le modèle HuggingFace sous-jacent directement (sentence-transformers)
    pour un contrôle fin du batch_size et de la progress bar.

    Paramètres :
        texts         : liste de chaînes à encoder
        model_name    : modèle d'embedding à utiliser
        batch_size    : taille de batch pour l'encodage (défaut 64)
        show_progress : afficher une barre de progression tqdm

    Retourne :
        np.ndarray shape (len(texts), dim), dtype float32, normalisé L2

    Exemple :
        vecs = encode_texts(["clause A", "clause B"], "all-MiniLM-L6-v2")
        # → array([[0.12, ...], [-0.44, ...]], dtype=float32)
    """
    if not texts:
        logger.warning("encode_texts : liste vide, retour array(0, ?)")
        # Détermine la dimension depuis les métadonnées
        dim = SUPPORTED_MODELS.get(model_name, {}).get("dim", 384)
        return np.empty((0, dim), dtype="float32")

    model = get_embedding_model(model_name)
    # Accès au modèle sentence-transformers sous-jacent pour encode() natif
    st_model = model.client

    t0 = time.perf_counter()
    vectors = st_model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    elapsed = time.perf_counter() - t0

    vectors = np.array(vectors, dtype="float32")
    logger.info(
        f"encode_texts : {len(texts)} textes → shape={vectors.shape} "
        f"| {elapsed:.1f}s | {len(texts)/elapsed:.0f} textes/s"
    )
    return vectors


# ── Utilitaires ───────────────────────────────────────────────────────────────

def get_model_info(model_name: str) -> dict:
    """
    Retourne les métadonnées d'un modèle (dim, params, MTEB score, etc.).

    Utile pour construire des tableaux comparatifs dans les scripts d'évaluation.
    """
    info = SUPPORTED_MODELS.get(model_name, {}).copy()
    info["model_name"] = model_name
    info["loaded"] = model_name in _model_registry
    return info


def print_model_comparison() -> None:
    """Affiche un tableau comparatif des modèles supportés."""
    print("\n" + "=" * 72)
    print("MODÈLES D'EMBEDDING SUPPORTÉS")
    print("=" * 72)
    print(f"{'Modèle':<30} {'Dims':>5} {'Params':>8} {'Size':>8} {'MTEB':>6}")
    print("-" * 72)
    for name, info in SUPPORTED_MODELS.items():
        print(
            f"{name:<30} {info['dim']:>5} "
            f"{info['params_m']:>7}M {info['size_mb']:>7}MB "
            f"{info['mteb_retrieval']:>5.1f}"
        )
    print("=" * 72 + "\n")
