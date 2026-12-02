"""
src/retrieval/multi_query.py – Multi-query retrieval (Phase 6.3).

Concept : pourquoi reformuler la question sous plusieurs angles ?
──────────────────────────────────────────────────────────────────
Une question encodée par le bi-encoder produit UN vecteur, qui pointe
dans UNE direction de l'espace sémantique. Si le bon chunk parle de
"consequences of default" mais que la question dit "what happens if
the licensee breaches", le vecteur question peut rater le vecteur chunk.

Multi-query : on demande au LLM de reformuler la question sous n angles
différents → n vecteurs → n directions de recherche → union dédupliquée.
Chaque reformulation augmente la probabilité qu'au moins une direction
tombe sur le bon chunk.

Coût : 1 appel LLM supplémentaire (~0.5s sur Groq). Pas de latence CPU
contrairement au cross-encoder. Attention au rate limit : les
reformulations sont courtes (~50 tokens chacune).

Stratégie de fusion :
    1. Générer n reformulations (1 appel LLM, n lignes en sortie)
    2. Pour chaque reformulation : retrieve(k) → k chunks
    3. Dédupliquer par hash du page_content (chunk_id content-based)
    4. Pour chaque chunk unique : garder le score max parmi tous les
       retrieve() calls qui l'ont retourné
    5. Trier par score max décroissant → top-k

Interface publique :
    generate_queries(question, n)        → list[str]
    retrieve_multi_query(question, ...)  → list[Document]

Usage :
    from src.retrieval.multi_query import retrieve_multi_query

    docs = retrieve_multi_query(
        question     = "What happens if the licensee breaches?",
        model_name    = "all-MiniLM-L6-v2",
        title_filter  = "ACME_Corp_Agreement.txt",
        k            = 5,
    )
"""

from __future__ import annotations

import hashlib
import time
from typing import Dict

from loguru import logger

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from src.retrieval.retriever import retrieve
from src.generation.generator import get_llm, DEFAULT_MODEL


# ── Constantes ────────────────────────────────────────────────────────────────

#: Nombre de reformulations par défaut.
DEFAULT_N_QUERIES = 3

#: Modèle LLM pour la reformulation (même que la génération).
DEFAULT_LLM_MODEL = DEFAULT_MODEL


# ── Prompt de reformulation ───────────────────────────────────────────────────

_QUERY_REFORMULATION_PROMPT = """You are a search query reformulator for a legal contract database.
Given a question about a contract, generate {n} alternative phrasings that capture different aspects of the same information need.
Each reformulation must be a self-contained question suitable for semantic search (no context needed).
Output ONLY the reformulations, one per line. No numbering, no explanation, no preamble.

Question: {question}

Reformulations:"""


# ── Génération de reformulations ──────────────────────────────────────────────

def generate_queries(
    question: str,
    n: int = DEFAULT_N_QUERIES,
    model_name: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> list[str]:
    """
    Génère n reformulations de la question via le LLM Groq.

    On utilise temperature=0.7 (et non 0.0) pour favoriser la diversité
    des reformulations. Le but n'est pas la reproductibilité mais la
    couverture : on veut des angles de recherche différents.

    Note sur max_tokens : le modèle openai/gpt-oss-20b est un modèle
    reasoning qui consomme des tokens de raisonnement (~200 tokens)
    dans le budget max_tokens. Avec max_tokens=256, il ne reste que
    ~34 tokens pour la sortie → troncature. On utilise 1024 pour
    laisser assez de place au raisonnement + à la sortie.

    Paramètres :
        question    : question originale de l'utilisateur
        n           : nombre de reformulations à générer
        model_name  : modèle Groq pour la reformulation
        temperature : 0.7 pour diversité (vs 0.0 pour la génération finale)
        max_tokens  : 1024 pour accommodate le reasoning + la sortie

    Retourne :
        list[str] de n reformulations (sans la question originale)

    Note :
        Si l'appel LLM échoue, on retourne une liste vide. Le caller
        peut alors fallback sur retrieve() classique.
    """
    if n <= 0:
        return []

    prompt = _QUERY_REFORMULATION_PROMPT.format(
        n=n,
        question=question,
    )

    llm = get_llm(model_name, temperature, max_tokens)

    try:
        t0 = time.perf_counter()
        response = llm.invoke([HumanMessage(content=prompt)])
        elapsed = time.perf_counter() - t0

        raw_text = response.content.strip()
        logger.info(
            f"generate_queries : {n} reformulations en {elapsed*1000:.0f}ms "
            f"| {len(raw_text)} chars"
        )

    except Exception as e:
        logger.warning(f"generate_queries : échec LLM ({e}), retour []")
        return []

    # Parsing : une reformulation par ligne, on filtre les lignes vides
    # et les artefacts (numérotation, préfixes)
    lines = raw_text.strip().split("\n")
    queries = []
    for line in lines:
        cleaned = line.strip()
        # Retirer numérotation éventuelle (1. 2. 3. ou - * •)
        for prefix in ["1.", "2.", "3.", "4.", "5.", "-", "*", "•"]:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        # Retirer guillemets éventuelles
        cleaned = cleaned.strip('"').strip("'").strip()
        if cleaned and len(cleaned) > 10:
            queries.append(cleaned)

    # Limiter à n reformulations
    queries = queries[:n]

    if len(queries) < n:
        logger.warning(
            f"generate_queries : {len(queries)}/{n} reformulations générées"
        )

    return queries


# ── Retrieval multi-query ──────────────────────────────────────────────────────

def _chunk_hash(doc: Document) -> str:
    """
    Hash du page_content pour identifier un chunk de façon unique.

    On utilise SHA-256 des 200 premiers caractères (suffisant pour
    distinguer les chunks sans dépendre d'un chunk_id qui peut varier
    entre appels ChromaDB).
    """
    text = doc.page_content[:200]
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def retrieve_multi_query(
    question: str,
    model_name: str,
    title_filter: str | None = None,
    k: int = 5,
    n_queries: int = DEFAULT_N_QUERIES,
    collection_name: str = "cuad_chunks",
    persist_dir=None,
) -> list[Document]:
    """
    Multi-query retrieval : génère n reformulations, retrieve, fusionne.

    Pipeline :
        1. generate_queries(question, n) → n reformulations
        2. Pour chaque reformulation : retrieve(k) → k chunks
        3. Dédupliquer par hash du page_content
        4. Garder le score max pour chaque chunk unique
        5. Trier par score max décroissant → top-k

    Paramètres :
        question        : question de l'utilisateur
        model_name      : modèle d'embedding (bi-encoder)
        title_filter    : filtre intra-document (OBLIGATOIRE pour CUAD)
        k               : nombre de chunks à retourner au final
        n_queries       : nombre de reformulations à générer
        collection_name : nom de la collection ChromaDB
        persist_dir     : répertoire de l'index

    Retourne :
        list[Document] de k chunks dédupliqués, triés par score max.
        Chaque doc a metadata["score"] = score max parmi tous les
        retrieve() calls qui l'ont retourné.
        metadata["n_queries_matched"] = nombre de reformulations
        qui ont retrouvé ce chunk (indicateur de robustesse).
    """
    from src.retrieval.indexer import DEFAULT_PERSIST_DIR
    if persist_dir is None:
        persist_dir = DEFAULT_PERSIST_DIR

    # ── Étape 1 : générer les reformulations ──────────────────────────────────
    reformulations = generate_queries(question, n=n_queries)

    # Toujours inclure la question originale comme première "reformulation"
    all_queries = [question] + reformulations

    logger.info(
        f"retrieve_multi_query : {len(all_queries)} requêtes "
        f"(1 originale + {len(reformulations)} reformulations)"
    )

    # ── Étape 2 : retrieve pour chaque requête ────────────────────────────────
    # On récupère k chunks par requête pour maximiser la couverture
    all_docs: list[list[Document]] = []
    for i, q in enumerate(all_queries):
        docs = retrieve(
            query           = q,
            model_name      = model_name,
            title_filter    = title_filter,
            k               = k,
            collection_name = collection_name,
            persist_dir     = persist_dir,
        )
        all_docs.append(docs)
        logger.debug(
            f"  requête {i+1}/{len(all_queries)}: '{q[:60]}...' → {len(docs)} chunks"
        )

    # ── Étape 3 : fusion + déduplication par hash ──────────────────────────────
    # Pour chaque chunk unique : score max + compteur de matches
    chunk_map: Dict[str, Document] = {}
    chunk_max_scores: Dict[str, float] = {}
    chunk_match_counts: Dict[str, int] = {}

    for query_idx, docs in enumerate(all_docs):
        for doc in docs:
            h = _chunk_hash(doc)
            score = doc.metadata.get("score", 0.0)

            if h not in chunk_map:
                # Première fois qu'on voit ce chunk : on le garde
                chunk_map[h] = doc
                chunk_max_scores[h] = score
                chunk_match_counts[h] = 1
            else:
                # Déjà vu : on met à jour le score max et le compteur
                if score > chunk_max_scores[h]:
                    chunk_max_scores[h] = score
                    # On remplace par la version avec le meilleur score
                    chunk_map[h] = doc
                chunk_match_counts[h] += 1

    # ── Étape 4 : tri par score max décroissant ────────────────────────────────
    unique_chunks = list(chunk_map.values())
    unique_chunks.sort(
        key=lambda d: chunk_max_scores[_chunk_hash(d)],
        reverse=True,
    )

    # ── Étape 5 : métadonnées + top-k ──────────────────────────────────────────
    result = []
    for doc in unique_chunks[:k]:
        h = _chunk_hash(doc)
        # On crée une copie du metadata pour ne pas muter l'original
        meta = dict(doc.metadata)
        meta["score"] = round(chunk_max_scores[h], 4)
        meta["n_queries_matched"] = chunk_match_counts[h]
        result.append(Document(page_content=doc.page_content, metadata=meta))

    logger.info(
        f"retrieve_multi_query : {len(all_docs)} × {k} chunks → "
        f"{len(chunk_map)} uniques → top-{len(result)}"
    )

    return result
