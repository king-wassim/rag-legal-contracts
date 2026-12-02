"""
src/retrieval/retriever.py – Retriever LangChain avec filtre metadata ChromaDB.

Concept : filtre metadata intra-document
─────────────────────────────────────────
Phase 3 a démontré que le recall@5 passe de 0.127 (global) à 0.633 (intra-document).
La raison : les questions CUAD ont toutes le même boilerplate
"Highlight the parts of this contract related to..."
Sans filtre, l'embedding ramène des chunks de n'importe quel document.
Avec filtre `where={"title": {"$eq": "NOM_DU_CONTRAT"}}`, on restreint la
recherche aux chunks du document concerné.

En production, ce filtre est fourni par l'interface utilisateur (l'utilisateur
sélectionne le contrat sur lequel il veut poser sa question).

Interface publique :
    get_retriever(collection_name, k, filter_dict) → VectorStoreRetriever
    retrieve(query, title_filter, k)               → list[Document] avec scores

Usage :
    from src.retrieval.retriever import retrieve, get_retriever

    # Retrieval avec filtre document
    docs = retrieve(
        query="What is the termination notice period?",
        title_filter="ACME Corp - Service Agreement",
        k=5,
    )
    for doc in docs:
        print(doc.metadata["title"], doc.metadata.get("score", ""))
        print(doc.page_content[:200])
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

try:
    from langchain_core.documents import Document
    from langchain_core.vectorstores import VectorStoreRetriever
except ImportError as e:
    raise ImportError("Dépendances manquantes : pip install langchain-core") from e

try:
    # langchain-chroma (paquet séparé) → fallback sur langchain-community
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma  # type: ignore[no-redef]

from src.retrieval.indexer import (
    load_chroma_index,
    DEFAULT_PERSIST_DIR,
    DEFAULT_COLLECTION,
)


# ── Interface principale ──────────────────────────────────────────────────────

def get_retriever(
    model_name: str,
    collection_name: str = DEFAULT_COLLECTION,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    k: int = 5,
    filter_dict: dict | None = None,
) -> VectorStoreRetriever:
    """
    Retourne un VectorStoreRetriever LangChain depuis l'index ChromaDB persistant.

    Paramètres :
        model_name      : modèle d'embedding utilisé à l'indexation
        collection_name : nom de la collection ChromaDB
        persist_dir     : répertoire de persistence
        k               : nombre de chunks à retourner
        filter_dict     : filtre metadata ChromaDB (ex: {"title": {"$eq": "..."}})
                          Si None, recherche globale (tous les documents).

    Retourne :
        VectorStoreRetriever prêt à être utilisé dans une chaîne LangChain.

    Exemple :
        retriever = get_retriever(
            model_name="BAAI/bge-base-en-v1.5",
            filter_dict={"title": {"$eq": "ACME Corp - Service Agreement"}},
            k=5,
        )
        docs = retriever.invoke("What is the termination clause?")
    """
    vectorstore = load_chroma_index(
        model_name      = model_name,
        persist_dir     = Path(persist_dir),
        collection_name = collection_name,
    )

    search_kwargs: dict = {"k": k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict

    retriever = vectorstore.as_retriever(
        search_type   = "similarity",
        search_kwargs = search_kwargs,
    )
    logger.info(
        f"Retriever créé | collection={collection_name} | k={k} "
        f"| filter={filter_dict}"
    )
    return retriever


def retrieve(
    query: str,
    model_name: str,
    title_filter: str | None = None,
    k: int = 5,
    collection_name: str = DEFAULT_COLLECTION,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
) -> list[Document]:
    """
    Récupère les k chunks les plus similaires à query, avec scores.

    Si title_filter est fourni, restreint la recherche aux chunks du document
    dont le metadata `title` correspond exactement (filtre `$eq` ChromaDB).

    Paramètres :
        query        : question ou texte de recherche
        model_name   : modèle d'embedding utilisé à l'indexation
        title_filter : titre du document à filtrer (None = recherche globale)
        k            : nombre de chunks à retourner
        collection_name, persist_dir : identité de la collection

    Retourne :
        list[Document] – chaque document a un champ metadata["score"] ajouté.
        Trié par score décroissant (le plus pertinent en premier).

    Note sur les scores ChromaDB :
        ChromaDB retourne des distances (0 = identique pour cosine).
        On les convertit en similarité : score = 1 - distance.
    """
    vectorstore = load_chroma_index(
        model_name      = model_name,
        persist_dir     = Path(persist_dir),
        collection_name = collection_name,
    )

    # Construction du filtre
    filter_dict = None
    if title_filter:
        filter_dict = {"title": {"$eq": title_filter}}

    # similarity_search_with_relevance_scores retourne (Document, score)
    # ChromaDB cosine → score = 1 - distance, donc 1.0 = identique
    try:
        results_with_scores = vectorstore.similarity_search_with_relevance_scores(
            query  = query,
            k      = k,
            filter = filter_dict,
        )
    except Exception as e:
        logger.warning(
            f"similarity_search_with_relevance_scores a échoué ({e}), "
            f"fallback sur similarity_search_with_score"
        )
        raw = vectorstore.similarity_search_with_score(
            query  = query,
            k      = k,
            filter = filter_dict,
        )
        # ChromaDB distance → similarité
        results_with_scores = [(doc, 1.0 - dist) for doc, dist in raw]

    # Injection du score dans metadata
    docs = []
    for doc, score in results_with_scores:
        doc.metadata["score"] = round(float(score), 4)
        docs.append(doc)

    logger.debug(
        f"retrieve : '{query[:60]}...' → {len(docs)} chunks "
        f"| filter={title_filter} | top_score={docs[0].metadata['score'] if docs else 'N/A'}"
    )
    return docs


# ── Évaluation recall@k depuis ChromaDB ───────────────────────────────────────

def compute_recall_chroma(
    val_set: list[dict],
    model_name: str,
    k_values: list[int] = [1, 3, 5],
    collection_name: str = DEFAULT_COLLECTION,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
) -> dict:
    """
    Calcule recall@k sur le val set en utilisant le vrai retriever ChromaDB.

    C'est la mesure définitive de Phase 4 (pas numpy, pas mémoire) :
    elle teste exactement le stack qui sera utilisé en production.

    Paramètres :
        val_set         : liste de paires {question, expected_answer, source_title}
        model_name      : modèle d'embedding
        k_values        : valeurs de k à calculer
        collection_name, persist_dir : identité de la collection

    Retourne :
        dict avec keys: recalls, n_pairs, model_name, collection_name
    """
    import time

    def _contains_answer(chunk_text: str, gold_answer: str) -> bool:
        if not gold_answer or not chunk_text:
            return False
        def norm(s):
            return " ".join(s.lower().split())
        c, g = norm(chunk_text), norm(gold_answer)
        if g in c:
            return True
        if len(g) >= 40 and g[:40] in c:
            return True
        if len(g) >= 20 and g[:20] in c:
            return True
        return False

    max_k = max(k_values)
    hits  = {k: 0 for k in k_values}
    total = 0
    t0    = time.perf_counter()

    for i, pair in enumerate(val_set):
        q      = pair.get("question", "")
        gold   = pair.get("expected_answer", "")
        title  = pair.get("source_title", "")
        if not q or not gold:
            continue

        docs = retrieve(
            query           = q,
            model_name      = model_name,
            title_filter    = title if title else None,
            k               = max_k,
            collection_name = collection_name,
            persist_dir     = persist_dir,
        )

        for k in k_values:
            if any(_contains_answer(d.page_content, gold) for d in docs[:k]):
                hits[k] += 1

        total += 1
        if (i + 1) % 25 == 0:
            logger.info(
                f"  [{i+1}/{len(val_set)}] recall@5 running = "
                f"{hits[5]/total:.3f}"
            )

    elapsed = time.perf_counter() - t0
    recalls = {k: hits[k] / total if total > 0 else 0.0 for k in k_values}

    logger.info(
        f"compute_recall_chroma : recall@5={recalls.get(5, 0):.3f} "
        f"| {total} paires | {elapsed:.1f}s"
    )
    return {
        "model_name":      model_name,
        "collection_name": collection_name,
        "recalls":         recalls,
        "n_pairs":         total,
        "eval_time_sec":   round(elapsed, 1),
    }
