"""
src/api/rag_pipeline.py – Classe RAGPipeline : assemblage retrieve + generate.

Concept : pattern pipeline en ML
──────────────────────────────────
Encapsuler retrieve() + generate_with_sources() dans une classe présente
trois avantages :

1. Configuration centralisée : model_name, collection, k sont fixés à
   l'instanciation — pas de risque d'incohérence entre scripts.

2. Singletons partagés : l'embedding model et le LLM sont chargés une fois
   à l'init, pas à chaque appel. Sur CPU, charger all-MiniLM-L6-v2 prend
   ~30s — inacceptable par requête.

3. Interface stable : les scripts, l'API et l'évaluateur appellent tous
   pipeline.answer(question). L'implémentation interne peut changer
   (nouveau retriever, reranking) sans casser les appelants.

Détection du refus :
    Le LLM est instruit de répondre exactement :
    "Based on the provided documents, I cannot answer this question."
    quand la réponse n'est pas dans les chunks.
    On détecte ce refus par substring match sur des marqueurs connus.
    `refused=True` permet aux scripts d'aval de traiter ces cas séparément.

Interface publique :
    RAGPipeline.answer(question, title_filter) → dict

Usage :
    from src.api.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(
        model_name      = "all-MiniLM-L6-v2",
        collection_name = "cuad_chunks",
        k               = 5,
    )
    result = pipeline.answer(
        question     = "What is the termination notice period?",
        title_filter = "ACME_Corp_Agreement.txt",
    )
    print(result["answer"])
    print(result["refused"])   # True si hors-contexte
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from langchain_core.documents import Document

from src.retrieval.retriever import retrieve
from src.retrieval.reranker import rerank, DEFAULT_RERANKER_MODEL, DEFAULT_K_FETCH
from src.retrieval.multi_query import retrieve_multi_query, DEFAULT_N_QUERIES
from src.retrieval.hybrid import retrieve_hybrid, DEFAULT_RRF_K
from src.retrieval.indexer import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION
from src.generation.generator import generate_with_sources, DEFAULT_MODEL


# ── Marqueurs de refus ────────────────────────────────────────────────────────
# Ces phrases sont injectées dans le prompt template (instruction 4).
# On les retrouve dans la réponse quand le LLM refuse de répondre.
_REFUSAL_MARKERS = [
    "cannot answer this question",
    "cannot answer based on",
    "not mentioned in",
    "not found in",
    "no information",
    "i cannot find",
    "does not contain",
    "not provided in",
]


def _is_refusal(answer: str) -> bool:
    """
    Détecte si la réponse est un refus explicite du LLM.

    Stratégie : substring match insensible à la casse sur les marqueurs connus.
    Robuste aux variations mineures de formulation du LLM.

    Paramètres :
        answer : texte brut de la réponse du LLM

    Retourne :
        bool – True si la réponse est un refus.
    """
    answer_lower = answer.lower()
    return any(marker in answer_lower for marker in _REFUSAL_MARKERS)


# ── Classe principale ─────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Pipeline RAG complet : retrieve → prompt → generate → réponse citée.

    Paramètres d'instanciation :
        model_name      : modèle d'embedding (doit correspondre à l'index ChromaDB)
        collection_name : nom de la collection ChromaDB
        persist_dir     : répertoire de l'index ChromaDB persistant
        k               : nombre de chunks à récupérer
        llm_model       : modèle Groq pour la génération
        temperature     : température LLM (0.0 = déterministe)
        max_tokens      : limite de tokens pour la réponse générée
        title_filter    : filtre intra-document par défaut (None = pas de filtre)

    Méthode principale :
        answer(question, title_filter) → dict

    Le dict retourné contient :
        question   (str)          : question posée
        answer     (str)          : réponse générée
        sources    (list[str])    : titres des chunks utilisés (uniques, ordonnés)
        chunks     (list[Document]): top-k chunks récupérés
        top_score  (float)        : score cosinus du meilleur chunk (ou 0.0)
        refused    (bool)         : True si le LLM a refusé de répondre
    """

    def __init__(
        self,
        model_name:        str   = "all-MiniLM-L6-v2",
        collection_name:   str   = DEFAULT_COLLECTION,
        persist_dir:       Path  = DEFAULT_PERSIST_DIR,
        k:                 int   = 5,
        llm_model:         str   = DEFAULT_MODEL,
        temperature:       float = 0.0,
        max_tokens:        int   = 1024,
        title_filter:      str | None = None,
        use_reranker:      bool  = False,
        k_fetch:           int   = DEFAULT_K_FETCH,
        reranker_model:    str   = DEFAULT_RERANKER_MODEL,
        use_multi_query:   bool  = False,
        n_queries:         int   = DEFAULT_N_QUERIES,
        use_hybrid:        bool  = False,
        hybrid_k_fetch:    int   = 20,
        rrf_k:             int   = DEFAULT_RRF_K,
    ) -> None:
        self.model_name        = model_name
        self.collection_name   = collection_name
        self.persist_dir       = Path(persist_dir)
        self.k                 = k
        self.llm_model         = llm_model
        self.temperature       = temperature
        self.max_tokens        = max_tokens
        self.default_filter    = title_filter
        self.use_reranker      = use_reranker
        self.k_fetch           = k_fetch
        self.reranker_model    = reranker_model
        self.use_multi_query   = use_multi_query
        self.n_queries         = n_queries
        self.use_hybrid        = use_hybrid
        self.hybrid_k_fetch    = hybrid_k_fetch
        self.rrf_k             = rrf_k

        # Résumé des options activées pour logging
        options = []
        if use_reranker:
            options.append(f"reranker=ON({reranker_model},k_fetch={k_fetch})")
        if use_multi_query:
            options.append(f"multi_query=ON(n={n_queries})")
        if use_hybrid:
            options.append(f"hybrid=ON(k_fetch={hybrid_k_fetch},rrf_k={rrf_k})")
        opt_str = " | ".join(options) if options else "baseline (vectoriel seul)"

        logger.info(
            f"RAGPipeline initialisé | "
            f"embedding={model_name} | "
            f"collection={collection_name} | "
            f"k={k} | "
            f"llm={llm_model} | "
            f"{opt_str}"
        )

    # ── Méthode principale ────────────────────────────────────────────────────

    def answer(
        self,
        question:     str,
        title_filter: str | None = None,
    ) -> dict:
        """
        Pipeline complet : retrieve → generate → retourner le résultat structuré.

        Paramètres :
            question     : question de l'utilisateur
            title_filter : titre du document à filtrer (prioritaire sur default_filter)
                           None = utiliser default_filter, ou recherche globale si absent.

        Retourne :
            dict avec keys :
                question  (str)           : question posée
                answer    (str)           : réponse générée par le LLM
                sources   (list[str])     : titres uniques des chunks utilisés
                chunks    (list[Document]): top-k chunks récupérés
                top_score (float)         : score cosinus du meilleur chunk (0.0 si aucun)
                refused   (bool)          : True si réponse hors-contexte
        """
        # Résolution du filtre : argument > défaut d'instance > None
        effective_filter = title_filter or self.default_filter

        # ── Étape 1 : Retrieve ────────────────────────────────────────────────
        # Quatre modes de retrieval :
        #   - use_hybrid     : BM25 + vectoriel → fusion RRF → top-k
        #   - use_multi_query : reformulations LLM → multi-retrieve → dédup → top-k
        #   - use_reranker    : bi-encoder k_fetch → cross-encoder rerank → top-k
        #   - baseline        : retrieve(k) direct
        # On les teste séparément pour isoler leur apport.
        if self.use_hybrid:
            docs: list[Document] = retrieve_hybrid(
                query           = question,
                model_name      = self.model_name,
                title_filter    = effective_filter,
                k               = self.k,
                k_fetch          = self.hybrid_k_fetch,
                rrf_k           = self.rrf_k,
                collection_name = self.collection_name,
                persist_dir     = self.persist_dir,
            )
        elif self.use_multi_query:
            docs: list[Document] = retrieve_multi_query(
                question        = question,
                model_name      = self.model_name,
                title_filter    = effective_filter,
                k               = self.k,
                n_queries        = self.n_queries,
                collection_name = self.collection_name,
                persist_dir     = self.persist_dir,
            )
        elif self.use_reranker:
            # Stage 1 : bi-encoder retrieval élargi (k_fetch chunks)
            docs: list[Document] = retrieve(
                query           = question,
                model_name      = self.model_name,
                title_filter    = effective_filter,
                k               = self.k_fetch,
                collection_name = self.collection_name,
                persist_dir     = self.persist_dir,
            )
            # Stage 2 : cross-encoder reranking → top-k
            docs = rerank(
                query      = question,
                docs       = docs,
                top_n      = self.k,
                model_name = self.reranker_model,
            )
        else:
            docs: list[Document] = retrieve(
                query           = question,
                model_name      = self.model_name,
                title_filter    = effective_filter,
                k               = self.k,
                collection_name = self.collection_name,
                persist_dir     = self.persist_dir,
            )

        top_score = docs[0].metadata.get("rerank_score", docs[0].metadata.get("score", 0.0)) if docs else 0.0

        # ── Étape 2 : Generate ────────────────────────────────────────────────
        gen_result = generate_with_sources(
            question    = question,
            docs        = docs,
            model_name  = self.llm_model,
            temperature = self.temperature,
            max_tokens  = self.max_tokens,
        )

        answer  = gen_result["answer"]
        sources = gen_result["sources"]
        refused = _is_refusal(answer)

        logger.info(
            f"RAGPipeline.answer | "
            f"top_score={top_score:.4f} | "
            f"refused={refused} | "
            f"answer_len={len(answer)}"
        )

        return {
            "question":  question,
            "answer":    answer,
            "sources":   sources,
            "chunks":    docs,
            "top_score": round(float(top_score), 4),
            "refused":   refused,
        }
