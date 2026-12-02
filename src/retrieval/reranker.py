"""
src/retrieval/reranker.py – Reranking avec cross-encoder (Phase 6.2).

Concept : pourquoi un cross-encoder est plus précis qu'un bi-encoder ?
──────────────────────────────────────────────────────────────────────
Un bi-encoder (all-MiniLM-L6-v2, Phase 4) encode la question et le chunk
*SÉPARÉMENT* puis calcule cosine(vecteur_Q, vecteur_C). Le modèle ne voit
jamais la question et le chunk ensemble : il ne peut pas raisonner sur
leur interaction (attention croisée entre tokens).

Un cross-encoder concatène [CLS] question [SEP] chunk [SEP] et passe le
tout dans le transformer. L'attention croisée permet au modèle de
comparer directement chaque token de la question avec chaque token du
chunk → score de pertinence bien plus précis.

Coût : le cross-encoder n'est PAS indexable. Il faut inférer le modèle
pour chaque paire (question, chunk) au moment de la requête. Sur 20
chunks × ~10-20ms = 200-400ms sur CPU. C'est acceptable en second étage,
après que le bi-encoder (rapide, indexé) a filtré le corpus à 20
candidats.

Pattern two-stage retrieval :
    Étape 1 (bi-encoder, rapide)   : retrieve top-20 depuis ChromaDB
    Étape 2 (cross-encoder, précis) : rerank ces 20, garder top-5

Modèle utilisé : cross-encoder/ms-marco-MiniLM-L-6-v2
    - Entraîné sur MS MARCO (paires question/passage annotées)
    - 22M params, ~90MB, CPU-friendly
    - Sortie : score réel non borné (peut être négatif)

Interface publique :
    get_reranker(model_name) → CrossEncoder (singleton)
    rerank(query, docs, top_n) → list[Document] reranked

Usage :
    from src.retrieval.reranker import rerank

    # Étape 1 : retrieval vectoriel (bi-encoder) top-20
    docs = retrieve(query, model_name="all-MiniLM-L6-v2", k=20)
    # Étape 2 : reranking cross-encoder top-5
    docs = rerank(query, docs, top_n=5)
    for d in docs:
        print(d.metadata["rerank_score"], d.page_content[:100])
"""

from __future__ import annotations

import time
from typing import Dict

from loguru import logger

from langchain_core.documents import Document

try:
    from sentence_transformers import CrossEncoder
except ImportError as e:
    raise ImportError(
        "Dépendance manquante : pip install sentence-transformers"
    ) from e


# ── Constantes ────────────────────────────────────────────────────────────────

#: Modèle de reranking par défaut (cross-encoder entraîné sur MS MARCO).
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

#: Modèles de reranking supportés.
SUPPORTED_RERANKERS: Dict[str, dict] = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": {
        "params_m": 22,
        "size_mb": 90,
        "description": "MS MARCO, léger, CPU-friendly, baseline Phase 6",
    },
    "cross-encoder/ms-marco-MiniLM-L-12-v2": {
        "params_m": 118,
        "size_mb": 420,
        "description": "MS MARCO, plus précis mais ~2× plus lent",
    },
}

#: Nombre de chunks à récupérer avant reranking (first-stage retrieval).
#: k_fetch=20 : on élargit le filet du bi-encoder pour donner plus de
#: candidats au cross-encoder, qui les re-triera précisément.
DEFAULT_K_FETCH = 20

#: Score minimum pour qu'un chunk soit considéré pertinent après reranking.
#: Les cross-encoders MS MARCO retournent des scores non bornés (souvent
#: négatifs pour les chunks non pertinents). On ne filtre pas ici par défaut
#: pour garder recall@5 brut — le filtrage se fait au niveau génération.
DEFAULT_MIN_SCORE = None


# ── Singleton registry ────────────────────────────────────────────────────────

#: Registre des cross-encoders chargés : model_name → CrossEncoder
_reranker_registry: Dict[str, CrossEncoder] = {}


def get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    """
    Retourne un CrossEncoder sentence-transformers pour le modèle demandé.

    Le modèle est chargé une seule fois (singleton par nom de modèle).
    Les appels suivants retournent l'instance en cache sans rechargement.

    Paramètres :
        model_name : nom du modèle cross-encoder HuggingFace

    Retourne :
        CrossEncoder prêt à scorer des paires (query, passage)

    Note :
        Le cross-encoder est chargé sur CPU. Sur GPU, passer
        device="cuda" dans CrossEncoder() pour ~10× plus rapide.
    """
    global _reranker_registry

    if model_name not in _reranker_registry:
        t0 = time.perf_counter()
        logger.info(f"Chargement du cross-encoder : {model_name}")

        model = CrossEncoder(model_name, device="cpu")

        elapsed = time.perf_counter() - t0
        info = SUPPORTED_RERANKERS.get(model_name, {})
        logger.info(
            f"Cross-encoder chargé en {elapsed:.1f}s | "
            f"{model_name} | params={info.get('params_m', '?')}M"
        )
        _reranker_registry[model_name] = model
    else:
        logger.debug(f"Cross-encoder en cache : {model_name}")

    return _reranker_registry[model_name]


def clear_reranker_cache() -> None:
    """
    Libère tous les cross-encoders du cache (utile entre benchmarks).
    """
    global _reranker_registry
    names = list(_reranker_registry.keys())
    _reranker_registry.clear()
    logger.info(f"Cache cross-encoders vidé : {names}")


# ── Reranking ──────────────────────────────────────────────────────────────────

def rerank(
    query: str,
    docs: list[Document],
    top_n: int = 5,
    model_name: str = DEFAULT_RERANKER_MODEL,
    min_score: float | None = DEFAULT_MIN_SCORE,
) -> list[Document]:
    """
    Re-score et re-trie les chunks avec un cross-encoder, retourne les top_n.

    Pour chaque chunk, le cross-encoder calcule un score de pertinence
    en passant [CLS] query [SEP] chunk [SEP] dans le transformer.
    Ce score est plus précis que la similarité cosinus du bi-encoder car
    le modèle raisonne sur l'interaction question↔chunk.

    Paramètres :
        query      : question de l'utilisateur
        docs       : chunks candidats (typiquement top-20 du bi-encoder)
        top_n      : nombre de chunks à retourner après reranking
        model_name : modèle cross-encoder à utiliser
        min_score  : score minimum pour garder un chunk (None = pas de filtre)

    Retourne :
        list[Document] triée par rerank_score décroissant, length ≤ top_n.
        Chaque document a metadata["rerank_score"] ajouté.
        Le metadata["score"] original (cosinus) est conservé pour comparaison.

    Exemple :
        # Bi-encoder top-20
        docs = retrieve(query, k=20, model_name="all-MiniLM-L6-v2")
        # Cross-encoder rerank top-5
        docs = rerank(query, docs, top_n=5)
    """
    if not docs:
        logger.warning("rerank : liste de docs vide, retour []")
        return []

    # ── Construction des paires (query, chunk_text) ───────────────────────────
    pairs = [(query, doc.page_content) for doc in docs]

    # ── Scoring cross-encoder ─────────────────────────────────────────────────
    model = get_reranker(model_name)

    t0 = time.perf_counter()
    scores = model.predict(pairs)
    elapsed = time.perf_counter() - t0

    # predict() retourne un np.ndarray ; on convertit en liste de floats
    scores = [float(s) for s in scores]

    logger.info(
        f"rerank : {len(pairs)} paires scorées en {elapsed*1000:.0f}ms "
        f"| {len(pairs)/elapsed:.0f} paires/s | "
        f"top_score={max(scores):.4f}"
    )

    # ── Tri par score décroissant ─────────────────────────────────────────────
    # On crée des copies pour ne pas muter les Documents originaux
    scored_docs = []
    for doc, score in zip(docs, scores):
        # Copie du metadata pour ne pas polluer l'original
        meta = dict(doc.metadata)
        meta["rerank_score"] = round(score, 4)
        # Crée un nouveau Document avec le même contenu et le metadata mis à jour
        reranked_doc = Document(page_content=doc.page_content, metadata=meta)
        scored_docs.append(reranked_doc)

    # Tri par rerank_score décroissant
    scored_docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)

    # ── Filtrage optionnel par score minimum ──────────────────────────────────
    if min_score is not None:
        scored_docs = [d for d in scored_docs
                       if d.metadata["rerank_score"] >= min_score]

    # ── Top-n ─────────────────────────────────────────────────────────────────
    result = scored_docs[:top_n]

    logger.debug(
        f"rerank : retourne {len(result)} chunks "
        f"| top_rerank={result[0].metadata['rerank_score'] if result else 'N/A'} "
        f"| top_cosine={result[0].metadata.get('score', 'N/A') if result else 'N/A'}"
    )

    return result


# ── Utilitaires ───────────────────────────────────────────────────────────────

def get_reranker_info(model_name: str) -> dict:
    """
    Retourne les métadonnées d'un cross-encoder (params, taille, description).
    """
    info = SUPPORTED_RERANKERS.get(model_name, {}).copy()
    info["model_name"] = model_name
    info["loaded"] = model_name in _reranker_registry
    return info
