"""
src/retrieval/hybrid.py – Hybrid search BM25 + vectoriel avec RRF (Phase 6.4).

Concept : pourquoi combiner BM25 et retrieval vectoriel ?
──────────────────────────────────────────────────────────────────
Le retrieval vectoriel (bi-encoder) excelle en similarité sémantique
mais rate les correspondances lexicales exactes : "Article 7.3",
"indemnification", noms propres. Ces termes rares sont mal couverts
par les embeddings généralistes.

BM25 (TF-IDF amélioré) capture exactement ces correspondances lexicales.
Mais il rate les synonymes : "end" ne retrouve pas "termination".

La fusion RRF (Reciprocal Rank Fusion) combine les deux classements
sans paramètre à tuner :

    RRF_score(chunk) = 1/(k_rrf + rank_vectoriel) + 1/(k_rrf + rank_BM25)

avec k_rrf=60 (convention). Le chunk bien classé dans les DEUX systèmes
remonte fortement. Le chunk bon dans un seul monte modérément.

Avantage clé : RRF ne compare pas les scores bruts (cosinus vs BM25
sont sur des échelles incomparables) — elle ne compare que les RANGS,
qui sont normalisés et sans unité.

Interface publique :
    get_bm25_index()     → BM25Index (singleton, ~10s pour 35k chunks)
    retrieve_hybrid(query, ...) → list[Document] via RRF

Usage :
    from src.retrieval.hybrid import retrieve_hybrid

    docs = retrieve_hybrid(
        query        = "What is the termination notice period?",
        model_name    = "all-MiniLM-L6-v2",
        title_filter  = "ACME_Corp_Agreement.txt",
        k            = 5,
    )
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict

from loguru import logger

from langchain_core.documents import Document

from src.retrieval.retriever import retrieve
from src.retrieval.indexer import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION


# ── Constantes ────────────────────────────────────────────────────────────────

#: Chemin vers chunks.json (source de l'index BM25).
CHUNKS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "chunks.json"

#: Paramètre k de RRF (convention standard).
#: k=60 amortit l'avantage du rang 1 — un chunk n°1 dans un seul
#: système ne domine pas un chunk bien classé dans les deux.
DEFAULT_RRF_K = 60

#: Nombre de chunks à récupérer de chaque système avant fusion.
#: k_fetch > k final pour donner plus de candidats à la fusion RRF.
DEFAULT_K_FETCH = 20


# ── Tokenisation BM25 ──────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """
    Tokenisation simple pour BM25 : lowercase + split sur espaces.

    On retire la ponctuation basique qui n'apporte pas de signal
    lexical (points, virgules, guillemets). Pas de stemming ni
    lemmatisation : BM25Okapi gère la saturation de fréquence et
    la normalisation par longueur nativement.
    """
    # Normalisation : lowercase + suppression ponctuation simple
    cleaned = text.lower()
    for punct in ".,;:!?\"'()[]{}<>/\\|@#$%^&*+=~`":
        cleaned = cleaned.replace(punct, " ")
    return cleaned.split()


# ── Index BM25 (singleton) ────────────────────────────────────────────────────

class BM25Index:
    """
    Index BM25 en mémoire construit depuis chunks.json.

    Permet le filtrage intra-document (par title) essentiel pour CUAD.
    Le mapping title → indices permet de scorer uniquement les chunks
    du document concerné par la question.
    """

    def __init__(self, chunks: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.n_chunks = len(chunks)

        # Tokenisation de tous les chunks
        logger.info(f"BM25 : tokenisation de {self.n_chunks:,} chunks...")
        t0 = time.perf_counter()
        self.tokenized = [_tokenize(c["page_content"]) for c in chunks]
        t_tok = time.perf_counter() - t0
        logger.info(f"BM25 : tokenisation en {t_tok:.1f}s")

        # Construction de l'index BM25
        logger.info("BM25 : construction de l'index BM25Okapi...")
        t0 = time.perf_counter()
        self.bm25 = BM25Okapi(self.tokenized)
        t_build = time.perf_counter() - t0
        logger.info(f"BM25 : index construit en {t_build:.1f}s")

        # Mapping title → liste d'indices (pour filtrage intra-document)
        self.title_to_indices: Dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            title = c.get("metadata", {}).get("title", "")
            self.title_to_indices.setdefault(title, []).append(i)

        logger.info(
            f"BM25 : {len(self.title_to_indices)} documents indexés "
            f"| {self.n_chunks:,} chunks total"
        )

    def search(
        self,
        query: str,
        title_filter: str | None = None,
        k: int = 5,
    ) -> list[Document]:
        """
        Recherche BM25 avec filtre intra-document optionnel.

        Paramètres :
            query        : texte de recherche
            title_filter : si fourni, restreint aux chunks de ce document
            k            : nombre de chunks à retourner

        Retourne :
            list[Document] triée par score BM25 décroissant.
            metadata["bm25_score"] ajouté à chaque document.
        """
        query_tokens = _tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Filtrage par titre si fourni
        if title_filter:
            indices = self.title_to_indices.get(title_filter, [])
        else:
            indices = range(self.n_chunks)

        # Tri par score décroissant
        scored = [(i, float(scores[i])) for i in indices]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Construction des Documents
        result = []
        for idx, score in scored[:k]:
            chunk = self.chunks[idx]
            meta = dict(chunk.get("metadata", {}))
            meta["bm25_score"] = round(score, 4)
            result.append(Document(page_content=chunk["page_content"], metadata=meta))

        return result


# Singleton de l'index BM25
_bm25_index: BM25Index | None = None


def get_bm25_index(chunks_path: Path = CHUNKS_PATH) -> BM25Index:
    """
    Retourne l'index BM25 (singleton). Construit depuis chunks.json au
    premier appel (~10s pour 35k chunks). Les appels suivants retournent
    l'instance en cache.

    Paramètres :
        chunks_path : chemin vers chunks.json

    Retourne :
        BM25Index prêt à searcher
    """
    global _bm25_index

    if _bm25_index is not None:
        return _bm25_index

    logger.info(f"BM25 : chargement depuis {chunks_path}")
    t0 = time.perf_counter()
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    t_load = time.perf_counter() - t0
    logger.info(f"BM25 : {len(chunks):,} chunks chargés en {t_load:.1f}s")

    _bm25_index = BM25Index(chunks)
    return _bm25_index


def clear_bm25_cache() -> None:
    """Libère l'index BM25 du cache."""
    global _bm25_index
    _bm25_index = None
    logger.info("Cache BM25 vidé")


# ── Helper de hash (cohérent avec multi_query.py) ──────────────────────────────

def _chunk_hash(doc: Document) -> str:
    """Hash SHA-256 des 200 premiers caractères du page_content."""
    text = doc.page_content[:200]
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ── Fusion RRF ────────────────────────────────────────────────────────────────

def _rrf_fuse(
    vector_docs: list[Document],
    bm25_docs: list[Document],
    k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[Document]:
    """
    Fusionne deux classements par Reciprocal Rank Fusion.

    RRF_score(chunk) = 1/(rrf_k + rank_vectoriel) + 1/(rrf_k + rank_BM25)

    Si un chunk est présent dans un seul classement, son score RRF ne
    contient qu'un seul terme (l'autre est 0). S'il est dans les deux,
    les termes s'additionnent → score plus élevé.

    Paramètres :
        vector_docs : classement du retrieval vectoriel (déjà trié)
        bm25_docs   : classement du BM25 (déjà trié)
        k           : nombre de chunks à retourner
        rrf_k       : paramètre d'amortissement (60 par convention)

    Retourne :
        list[Document] trié par RRF score décroissant, length ≤ k.
        metadata["rrf_score"] et metadata["rrf_sources"] ajoutés.
    """
    # Dictionnaire : hash → {rrf_score, doc, sources}
    fused: Dict[str, dict] = {}

    # Contribution du classement vectoriel
    for rank, doc in enumerate(vector_docs):
        h = _chunk_hash(doc)
        score = 1.0 / (rrf_k + rank + 1)  # rank+1 car rank commence à 0
        if h not in fused:
            fused[h] = {"rrf_score": 0.0, "doc": doc, "sources": []}
        fused[h]["rrf_score"] += score
        fused[h]["sources"].append("vector")

    # Contribution du classement BM25
    for rank, doc in enumerate(bm25_docs):
        h = _chunk_hash(doc)
        score = 1.0 / (rrf_k + rank + 1)
        if h not in fused:
            fused[h] = {"rrf_score": 0.0, "doc": doc, "sources": []}
        fused[h]["rrf_score"] += score
        if "bm25" not in fused[h]["sources"]:
            fused[h]["sources"].append("bm25")

    # Tri par RRF score décroissant
    sorted_items = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)

    # Construction du résultat
    result = []
    for item in sorted_items[:k]:
        doc = item["doc"]
        meta = dict(doc.metadata)
        meta["rrf_score"] = round(item["rrf_score"], 6)
        meta["rrf_sources"] = item["sources"]
        # Conserver le score vectoriel original si disponible
        result.append(Document(page_content=doc.page_content, metadata=meta))

    return result


# ── Retrieval hybride ──────────────────────────────────────────────────────────

def retrieve_hybrid(
    query: str,
    model_name: str,
    title_filter: str | None = None,
    k: int = 5,
    k_fetch: int = DEFAULT_K_FETCH,
    rrf_k: int = DEFAULT_RRF_K,
    collection_name: str = DEFAULT_COLLECTION,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
) -> list[Document]:
    """
    Hybrid retrieval : vectoriel + BM25 fusionnés par RRF.

    Pipeline :
        1. Retrieval vectoriel (ChromaDB) → top-k_fetch chunks
        2. Retrieval BM25 (index en mémoire) → top-k_fetch chunks
        3. Fusion RRF des deux classements → top-k chunks

    Le filtre intra-document (title_filter) est appliqué aux DEUX systèmes.
    Sans filtre, BM25 cherche dans tout le corpus (35k chunks), ce qui
    est bruité par le boilerplate CUAD — exactement comme le vectoriel.

    Paramètres :
        query           : question de l'utilisateur
        model_name      : modèle d'embedding (bi-encoder)
        title_filter    : filtre intra-document (OBLIGATOIRE pour CUAD)
        k               : nombre de chunks à retourner au final
        k_fetch         : chunks récupérés de chaque système avant fusion
        rrf_k           : paramètre d'amortissement RRF (60 par convention)
        collection_name : nom de la collection ChromaDB
        persist_dir     : répertoire de l'index ChromaDB

    Retourne :
        list[Document] de k chunks, triés par RRF score décroissant.
        metadata["rrf_score"] : score de fusion
        metadata["rrf_sources"] : liste des systèmes qui ont retrouvé
                                  ce chunk (["vector"], ["bm25"], ou ["vector","bm25"])
        metadata["score"] : score cosinus original (si trouvé par vectoriel)
        metadata["bm25_score"] : score BM25 original (si trouvé par BM25)
    """
    # ── Étape 1 : retrieval vectoriel ──────────────────────────────────────────
    t0 = time.perf_counter()
    vector_docs = retrieve(
        query           = query,
        model_name      = model_name,
        title_filter    = title_filter,
        k               = k_fetch,
        collection_name = collection_name,
        persist_dir     = persist_dir,
    )
    t_vector = time.perf_counter() - t0

    # ── Étape 2 : retrieval BM25 ───────────────────────────────────────────────
    t0 = time.perf_counter()
    bm25_index = get_bm25_index()
    bm25_docs = bm25_index.search(
        query        = query,
        title_filter = title_filter,
        k            = k_fetch,
    )
    t_bm25 = time.perf_counter() - t0

    logger.info(
        f"retrieve_hybrid : vectoriel={len(vector_docs)} chunks ({t_vector*1000:.0f}ms) | "
        f"bm25={len(bm25_docs)} chunks ({t_bm25*1000:.0f}ms)"
    )

    # ── Étape 3 : fusion RRF ────────────────────────────────────────────────────
    fused_docs = _rrf_fuse(vector_docs, bm25_docs, k=k, rrf_k=rrf_k)

    # Statistiques de fusion
    n_both = sum(1 for d in fused_docs if len(d.metadata.get("rrf_sources", [])) == 2)
    n_vector_only = sum(1 for d in fused_docs if d.metadata.get("rrf_sources") == ["vector"])
    n_bm25_only = sum(1 for d in fused_docs if d.metadata.get("rrf_sources") == ["bm25"])

    logger.info(
        f"retrieve_hybrid : fusion RRF → {len(fused_docs)} chunks | "
        f"both={n_both} | vector_only={n_vector_only} | bm25_only={n_bm25_only} | "
        f"top_rrf={fused_docs[0].metadata['rrf_score'] if fused_docs else 'N/A'}"
    )

    return fused_docs
