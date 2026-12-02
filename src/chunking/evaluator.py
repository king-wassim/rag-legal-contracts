"""
src/chunking/evaluator.py – Évaluation recall@k pour la sélection de config de chunking.

Concept : recall@k
──────────────────
Pour chaque paire (question, réponse_gold) du val set :
  1. Chercher les k chunks les plus proches de la question via similarité cosinus.
  2. Vérifier si au moins un chunk CONTIENT la réponse gold (substring match, case-insensitive).
  3. recall@k = nb_hits / total_paires

Pourquoi recall et pas precision ?
  En RAG, rater la réponse (faux négatif) est fatal — le LLM génère une hallucination.
  Un faux positif dans le top-k est gérable : le LLM peut l'ignorer s'il est hors-sujet.
  → On optimise recall@5 comme critère principal de sélection de config.

Pourquoi ChromaDB en mémoire ?
  Chaque configuration produit un index différent. Reconstruire en mémoire (sans écriture disque)
  permet de tester N configs en séquence sans laisser d'artefacts dans data/.

Usage :
    from src.chunking.evaluator import evaluate_configs, CONFIGS
    results = evaluate_configs(docs, val_set)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import NamedTuple

from loguru import logger

try:
    from langchain_core.documents import Document
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ImportError as e:
    raise ImportError(
        "Dépendances manquantes : pip install langchain-community sentence-transformers"
    ) from e

from src.chunking.splitter import chunk_documents, DEFAULT_SEPARATORS, LEGAL_SEPARATORS


# ── Configurations à tester ───────────────────────────────────────────────────

class ChunkConfig(NamedTuple):
    name: str
    chunk_size: int
    chunk_overlap: int
    separators: list[str]
    description: str


CONFIGS: list[ChunkConfig] = [
    ChunkConfig(
        name="Config A",
        chunk_size=512,
        chunk_overlap=50,
        separators=DEFAULT_SEPARATORS,
        description="chunk=512, overlap=50, séparateurs défaut",
    ),
    ChunkConfig(
        name="Config B",
        chunk_size=256,
        chunk_overlap=64,
        separators=DEFAULT_SEPARATORS,
        description="chunk=256, overlap=64, séparateurs défaut",
    ),
    ChunkConfig(
        name="Config C",
        chunk_size=1024,
        chunk_overlap=128,
        separators=DEFAULT_SEPARATORS,
        description="chunk=1024, overlap=128, séparateurs défaut",
    ),
    ChunkConfig(
        name="Config D",
        chunk_size=1024,
        chunk_overlap=128,
        separators=LEGAL_SEPARATORS,
        description="chunk=1024, overlap=128, séparateurs juridiques",
    ),
]


# ── Modèle d'embedding (singleton pour éviter rechargements) ─────────────────

_embedding_model: HuggingFaceEmbeddings | None = None


def _get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Charge le modèle d'embedding une seule fois (singleton)."""
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Chargement du modèle d'embedding : {model_name}")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_model


# ── Recall@k ──────────────────────────────────────────────────────────────────

def _contains_answer(chunk_text: str, gold_answer: str) -> bool:
    """
    Vérifie si chunk_text contient la réponse gold.

    Stratégie multi-niveaux (du plus strict au plus souple) :
    1. Substring exact (case-insensitive, whitespace normalisé) sur toute la réponse.
       → Couvre les réponses courtes où le chunk est assez grand.
    2. Ancre de 40 chars au début de la réponse.
       → Couvre les réponses longues (plusieurs phrases) qui peuvent dépasser un chunk.
       → 40 chars est assez long pour éviter les faux positifs sur du boilerplate.

    Pourquoi ne pas matcher le texte entier ?
       Les réponses CUAD peuvent être plus longues que chunk_size (512 chars).
       Dans ce cas, aucun chunk individuel ne contiendra toute la réponse —
       mais le chunk qui COMMENCE la réponse est suffisant pour un hit valide.
    """
    if not gold_answer or not chunk_text:
        return False

    def normalize(s: str) -> str:
        return " ".join(s.lower().split())

    chunk_n = normalize(chunk_text)
    gold_n  = normalize(gold_answer)

    # Niveau 1 : match complet (réponses courtes ≤ chunk_size)
    if gold_n in chunk_n:
        return True

    # Niveau 2 : ancre de 40 chars au début (réponses longues)
    anchor_len = 40
    if len(gold_n) >= anchor_len:
        anchor = gold_n[:anchor_len]
        if anchor in chunk_n:
            return True

    # Niveau 3 : ancre courte de 20 chars (réponses < 40 chars)
    if len(gold_n) >= 20:
        short_anchor = gold_n[:20]
        if short_anchor in chunk_n:
            return True

    return False


def _filter_chunks_for_val_set(
    chunks: list[Document],
    val_set: list[dict],
) -> list[Document]:
    """
    Filtre les chunks pour ne garder que ceux des documents du val set.

    Optimisation critique : le val set couvre un sous-ensemble de documents.
    Indexer les 68k+ chunks entiers est inutile — seuls les chunks des documents
    référencés dans val_set peuvent être des hits.
    Résultat : réduction typique de ~90% du nombre de chunks à indexer.

    Note : recall@k reste identique car les documents hors val_set ne peuvent
    jamais être des vrais positifs.
    """
    val_titles = {pair["source_title"] for pair in val_set if "source_title" in pair}
    filtered = [c for c in chunks if c.metadata.get("title", "") in val_titles]
    logger.info(
        f"Filtrage chunks : {len(chunks):,} → {len(filtered):,} "
        f"(documents val set : {len(val_titles)})"
    )
    return filtered


def compute_recall_at_k(
    chunks: list[Document],
    val_set: list[dict],
    k_values: list[int] = [1, 3, 5],
) -> tuple[dict[int, float], float, int]:
    """
    Calcule recall@k pour une liste de chunks sur le val set.

    Stratégie : recherche INTRA-DOCUMENT uniquement.
    Pourquoi ? Les questions CUAD sont toutes formatées "Highlight the parts of this
    contract related to X" — le boilerplate identique noie le signal sémantique
    et fait que l'embedding ramène des chunks d'autres documents.
    En production, le filtre metadata par source_title est la pratique standard.

    Paramètres :
        chunks    : list[Document] – chunks de la config testée
        val_set   : list[dict]     – paires {"question", "expected_answer", "source_title", ...}
        k_values  : valeurs de k à calculer (défaut : [1, 3, 5])

    Retourne :
        (recalls_dict, index_time_sec, n_pairs_evaluated)
        recalls_dict : { k: recall_at_k }  ex: {1: 0.42, 3: 0.61, 5: 0.68}
    """
    import numpy as np

    max_k = max(k_values)

    # Filtrage aux chunks pertinents pour accélérer l'indexation
    relevant_chunks = _filter_chunks_for_val_set(chunks, val_set)
    if not relevant_chunks:
        logger.error("Aucun chunk pertinent trouvé pour le val set.")
        return {k: 0.0 for k in k_values}, 0.0, 0

    embeddings = _get_embedding_model()
    st_model = embeddings.client

    # ── Index par document (title → indices dans relevant_chunks) ─────────────
    t_index_start = time.perf_counter()

    # Encodage de tous les chunks filtrés
    texts = [c.page_content for c in relevant_chunks]
    vectors = st_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vectors = np.array(vectors, dtype="float32")

    # Mapping title → liste d'indices dans relevant_chunks
    title_to_indices: dict[str, list[int]] = {}
    for i, c in enumerate(relevant_chunks):
        t = c.metadata.get("title", "")
        title_to_indices.setdefault(t, []).append(i)

    t_index_end = time.perf_counter()
    index_time  = t_index_end - t_index_start

    # ── Évaluation recall@k (intra-document) ──────────────────────────────────
    questions_valid  = []
    answers_valid    = []
    source_titles    = []

    for pair in val_set:
        q = pair.get("question", "")
        a = pair.get("expected_answer", "")
        s = pair.get("source_title", "")
        if q and a:
            questions_valid.append(q)
            answers_valid.append(a)
            source_titles.append(s)

    # Encodage des questions
    q_vectors = st_model.encode(
        questions_valid,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    q_vectors = np.array(q_vectors, dtype="float32")

    hits  = {k: 0 for k in k_values}
    total = len(questions_valid)

    for i, (gold_answer, source_title) in enumerate(zip(answers_valid, source_titles)):
        # Indices des chunks appartenant à ce document
        doc_indices = title_to_indices.get(source_title, [])
        if not doc_indices:
            continue  # Document pas dans le corpus filtré

        # Scores cosine uniquement sur les chunks de CE document
        doc_vectors = vectors[doc_indices]
        doc_scores  = q_vectors[i] @ doc_vectors.T  # shape: (n_doc_chunks,)

        # Top-k parmi les chunks du document
        actual_k = min(max_k, len(doc_indices))
        top_local = np.argpartition(doc_scores, -actual_k)[-actual_k:]
        top_local = top_local[np.argsort(doc_scores[top_local])[::-1]]

        # Conversion en indices globaux
        global_top_indices = [doc_indices[j] for j in top_local]

        for k in k_values:
            top_k_chunks = [relevant_chunks[idx] for idx in global_top_indices[:k]]
            if any(_contains_answer(c.page_content, gold_answer) for c in top_k_chunks):
                hits[k] += 1

    recalls = {k: hits[k] / total if total > 0 else 0.0 for k in k_values}
    logger.info(
        f"recall@5={recalls.get(5, 0):.3f} | "
        f"{total} paires | index_time={index_time:.1f}s"
    )
    return recalls, index_time, total


# ── Comparaison de configs ────────────────────────────────────────────────────

class ConfigResult(NamedTuple):
    config: ChunkConfig
    n_chunks: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    index_time_sec: float
    n_pairs_evaluated: int


def evaluate_configs(
    docs: list[Document],
    val_set: list[dict],
    configs: list[ChunkConfig] | None = None,
    k_values: list[int] = [1, 3, 5],
    verbose: bool = True,
) -> list[ConfigResult]:
    """
    Évalue plusieurs configurations de chunking sur le val set.

    Paramètres :
        docs    : 509 LangChain Documents
        val_set : 150 paires Q/R du val set
        configs : liste de ChunkConfig à tester (défaut : CONFIGS A/B/C)
        k_values: valeurs de k (défaut : [1, 3, 5])
        verbose : afficher le tableau comparatif

    Retourne :
        list[ConfigResult] triée par recall@5 décroissant
    """
    if configs is None:
        configs = CONFIGS

    results: list[ConfigResult] = []

    for cfg in configs:
        if verbose:
            print(f"\n{'─'*60}")
            print(f"⏳ {cfg.name} : {cfg.description}")

        # Chunking (silencieux pour ne pas polluer la sortie)
        chunks = chunk_documents(
            docs,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            separators=cfg.separators,
            verbose=False,
        )

        if verbose:
            print(f"   {len(chunks):,} chunks → indexation…")

        # Recall@k
        recalls, index_time, n_pairs = compute_recall_at_k(chunks, val_set, k_values)

        result = ConfigResult(
            config=cfg,
            n_chunks=len(chunks),
            recall_at_1=recalls.get(1, 0.0),
            recall_at_3=recalls.get(3, 0.0),
            recall_at_5=recalls.get(5, 0.0),
            index_time_sec=index_time,
            n_pairs_evaluated=n_pairs,
        )
        results.append(result)

        if verbose:
            print(f"   recall@1={result.recall_at_1:.3f}  "
                  f"recall@3={result.recall_at_3:.3f}  "
                  f"recall@5={result.recall_at_5:.3f}  "
                  f"[{index_time:.0f}s]")

    # Tri par recall@5 décroissant
    results.sort(key=lambda r: r.recall_at_5, reverse=True)

    if verbose:
        _print_comparison_table(results)

    return results


# ── Tableau comparatif ────────────────────────────────────────────────────────

def _print_comparison_table(results: list[ConfigResult]) -> None:
    """Affiche un tableau comparatif formaté des résultats."""
    print("\n" + "=" * 80)
    print("TABLEAU COMPARATIF – recall@k par configuration")
    print("=" * 80)
    header = f"{'Config':<12} {'Description':<38} {'chunks':>7} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'idx(s)':>7}"
    print(header)
    print("─" * 80)

    for r in results:
        marker = " ←" if r == results[0] else ""  # Meilleure config
        print(
            f"{r.config.name:<12} "
            f"{r.config.description:<38} "
            f"{r.n_chunks:>7,} "
            f"{r.recall_at_1:>6.3f} "
            f"{r.recall_at_3:>6.3f} "
            f"{r.recall_at_5:>6.3f} "
            f"{r.index_time_sec:>7.1f}"
            f"{marker}"
        )

    best = results[0]
    print("─" * 80)
    print(f"🏆 Config gagnante : {best.config.name} — {best.config.description}")
    print(f"   recall@5 = {best.recall_at_5:.3f} sur {best.n_pairs_evaluated} paires")
    print("=" * 80 + "\n")
