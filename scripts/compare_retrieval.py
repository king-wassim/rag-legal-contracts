"""
scripts/compare_retrieval.py – Comparaison des configurations de retrieval (Phase 6).

Objectif : mesurer recall@1/3/5 et latence pour plusieurs configurations
de retrieval sur le val set, afin de choisir la meilleure.

Configurations testées (Phase 6.2 – reranker uniquement) :
    - baseline : vectoriel seul (k=5)
    - reranker  : vectoriel k=20 → cross-encoder rerank → top 5

Usage :
    # Test rapide (10 paires)
    python scripts/compare_retrieval.py --sample 10

    # Val set complet (150 paires)
    python scripts/compare_retrieval.py

Sortie :
    - Tableau comparatif recall@1/3/5, latence moyenne
    - data/processed/retrieval_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

# Supprime les avertissements de dépréciation LangChain
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*LangChainDeprecationWarning.*")
warnings.filterwarnings("ignore", message=".*HuggingFaceEmbeddings.*")

# ── Ajout du root au PYTHONPATH ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loguru import logger

from langchain_core.documents import Document
from src.retrieval.retriever import retrieve
from src.retrieval.reranker import rerank, DEFAULT_RERANKER_MODEL, DEFAULT_K_FETCH
from src.retrieval.multi_query import retrieve_multi_query, DEFAULT_N_QUERIES
from src.retrieval.hybrid import retrieve_hybrid, DEFAULT_RRF_K
from src.retrieval.indexer import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION


# ── Configuration par défaut ──────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = DEFAULT_COLLECTION
PERSIST_DIR     = DEFAULT_PERSIST_DIR
VAL_SET_PATH    = ROOT / "data" / "eval" / "val_set.json"
OUTPUT_PATH     = ROOT / "data" / "processed" / "retrieval_comparison.json"
K_VALUES        = [1, 3, 5]
K_FINAL         = 5            # top-k retourné à la génération
K_FETCH         = DEFAULT_K_FETCH  # 20 chunks avant reranking
N_QUERIES       = DEFAULT_N_QUERIES  # 3 reformulations pour multi-query
RRF_K           = DEFAULT_RRF_K      # 60, paramètre d'amortissement RRF


# ── Helper : vérification de présence de la réponse ───────────────────────────

def _contains_answer(chunk_text: str, gold_answer: str) -> bool:
    """
    Vérifie si chunk_text contient gold_answer (multi-niveaux, case-insensitive).

    Repris de retriever.py pour cohérence avec la mesure de Phase 4.
    """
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


# ── Configurations de retrieval ──────────────────────────────────────────────

def config_baseline(pair: dict, k: int) -> list[Document]:
    """
    Configuration baseline : retrieval vectoriel seul (k chunks).

    C'est le comportement de Phase 4 — pas de reranking.
    """
    return retrieve(
        query           = pair["question"],
        model_name      = EMBEDDING_MODEL,
        title_filter    = pair["source_title"],
        k               = k,
        collection_name = COLLECTION_NAME,
        persist_dir     = PERSIST_DIR,
    )


def config_reranker(pair: dict, k: int, k_fetch: int = K_FETCH) -> list[Document]:
    """
    Configuration reranker : two-stage retrieval.

    Stage 1 : bi-encoder retrieve k_fetch chunks (élargit le filet)
    Stage 2 : cross-encoder rerank → top-k
    """
    docs = retrieve(
        query           = pair["question"],
        model_name      = EMBEDDING_MODEL,
        title_filter    = pair["source_title"],
        k               = k_fetch,
        collection_name = COLLECTION_NAME,
        persist_dir     = PERSIST_DIR,
    )
    reranked = rerank(
        query      = pair["question"],
        docs       = docs,
        top_n      = k,
        model_name = DEFAULT_RERANKER_MODEL,
    )
    return reranked


def config_multi_query(pair: dict, k: int, n_queries: int = N_QUERIES) -> list[Document]:
    """
    Configuration multi-query : reformulations LLM → multi-retrieve → dédup.

    1. Génère n_queries reformulations via le LLM Groq
    2. Pour chaque reformulation : retrieve(k) via ChromaDB
    3. Déduplique par hash du contenu, garde le score max
    4. Retourne top-k trié par score max décroissant
    """
    return retrieve_multi_query(
        question        = pair["question"],
        model_name      = EMBEDDING_MODEL,
        title_filter    = pair["source_title"],
        k               = k,
        n_queries        = n_queries,
        collection_name = COLLECTION_NAME,
        persist_dir     = PERSIST_DIR,
    )


def config_hybrid(pair: dict, k: int, k_fetch: int = K_FETCH) -> list[Document]:
    """
    Configuration hybrid : BM25 + vectoriel → fusion RRF → top-k.

    1. Retrieval vectoriel (ChromaDB) → top-k_fetch chunks
    2. Retrieval BM25 (index en mémoire) → top-k_fetch chunks
    3. Fusion RRF des deux classements → top-k chunks

    Le filtre intra-document est appliqué aux deux systèmes.
    """
    return retrieve_hybrid(
        query           = pair["question"],
        model_name      = EMBEDDING_MODEL,
        title_filter    = pair["source_title"],
        k               = k,
        k_fetch          = k_fetch,
        rrf_k           = RRF_K,
        collection_name = COLLECTION_NAME,
        persist_dir     = PERSIST_DIR,
    )


# ── Évaluation recall@k ───────────────────────────────────────────────────────

def evaluate_config(
    config_name: str,
    retrieve_fn,
    val_set: list[dict],
    k_values: list[int] = K_VALUES,
    rate_limit_sleep: float = 0.0,
) -> dict:
    """
    Évalue une configuration de retrieval sur le val set.

    Pour chaque paire Q/R :
        1. Retrieve top-max_k chunks
        2. Vérifie si le gold answer est dans top-k (pour chaque k)
        3. Mesure la latence

    Paramètres :
        config_name      : nom de la config (pour logging)
        retrieve_fn       : fonction(pair, k) → list[Document]
        val_set          : liste de paires {question, expected_answer, source_title}
        k_values         : valeurs de k à évaluer
        rate_limit_sleep : pause (sec) entre paires pour éviter le rate limit Groq

    Retourne :
        dict avec recalls@k, latence moyenne, n_pairs
    """
    max_k = max(k_values)
    hits = {k: 0 for k in k_values}
    total = 0
    latencies = []

    for i, pair in enumerate(val_set):
        q     = pair.get("question", "")
        gold  = pair.get("expected_answer", "")
        title = pair.get("source_title", "")

        if not q or not gold:
            continue

        t0 = time.perf_counter()
        docs = retrieve_fn(pair, max_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        if rate_limit_sleep > 0:
            time.sleep(rate_limit_sleep)

        for k in k_values:
            if any(_contains_answer(d.page_content, gold) for d in docs[:k]):
                hits[k] += 1

        total += 1
        if (i + 1) % 10 == 0 or (i + 1) == len(val_set):
            logger.info(
                f"  [{config_name}] {i+1}/{len(val_set)} | "
                f"recall@5 running = {hits[5]/total:.3f} | "
                f"latence moy = {sum(latencies)/len(latencies):.0f}ms"
            )

    recalls = {k: round(hits[k] / total, 4) if total > 0 else 0.0 for k in k_values}
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    logger.info(
        f"[{config_name}] TERMINÉ | "
        f"recall@1={recalls[1]:.3f} | "
        f"recall@3={recalls[3]:.3f} | "
        f"recall@5={recalls[5]:.3f} | "
        f"latence moy = {avg_latency:.0f}ms"
    )

    return {
        "config": config_name,
        "recalls": recalls,
        "n_pairs": total,
        "avg_latency_ms": avg_latency,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Comparaison des configurations de retrieval (Phase 6)"
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Nombre de paires à évaluer (défaut: tout le val set = 150)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Graine aléatoire pour le sampling reproductible"
    )
    args = parser.parse_args()

    # ── Chargement du val set ──────────────────────────────────────────────────
    logger.info(f"Chargement du val set : {VAL_SET_PATH}")
    with open(VAL_SET_PATH, "r", encoding="utf-8") as f:
        val_set = json.load(f)

    logger.info(f"Val set : {len(val_set)} paires")

    # ── Sampling ───────────────────────────────────────────────────────────────
    if args.sample and args.sample < len(val_set):
        import random
        random.seed(args.seed)
        val_set = random.sample(val_set, args.sample)
        logger.info(f"Sampling : {args.sample} paires (seed={args.seed})")

    # ── Évaluation des configurations ──────────────────────────────────────────
    # Phase 6.2 + 6.3 + 6.4 : baseline, reranker, multi-query, hybrid
    # rate_limit_sleep : multi-query fait 1 appel LLM/paire → pause pour Groq
    configs = [
        ("baseline",    lambda pair, k: config_baseline(pair, k),    0.0),
        ("reranker",    lambda pair, k: config_reranker(pair, k),    0.0),
        ("multi_query", lambda pair, k: config_multi_query(pair, k), 2.0),
        ("hybrid",     lambda pair, k: config_hybrid(pair, k),       0.0),
    ]

    results = []
    for config_name, retrieve_fn, sleep_sec in configs:
        logger.info(f"\n{'='*60}")
        logger.info(f"Évaluation : {config_name}")
        logger.info(f"{'='*60}")
        result = evaluate_config(
            config_name, retrieve_fn, val_set, K_VALUES,
            rate_limit_sleep=sleep_sec,
        )
        results.append(result)

    # ── Tableau comparatif ──────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("COMPARAISON DES CONFIGURATIONS DE RETRIEVAL")
    print("=" * 75)
    print(
        f"{'Config':<15} {'recall@1':>10} {'recall@3':>10} {'recall@5':>10} "
        f"{'latence(ms)':>12} {'n_pairs':>8}"
    )
    print("-" * 75)
    for r in results:
        print(
            f"{r['config']:<15} "
            f"{r['recalls'][1]:>10.3f} "
            f"{r['recalls'][3]:>10.3f} "
            f"{r['recalls'][5]:>10.3f} "
            f"{r['avg_latency_ms']:>10.0f}ms "
            f"{r['n_pairs']:>8}"
        )
    print("=" * 75)

    # ── Sauvegarde ──────────────────────────────────────────────────────────────
    report = {
        "phase": "6.4",
        "description": "Comparaison baseline vs reranker vs multi-query vs hybrid",
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": DEFAULT_RERANKER_MODEL,
        "n_queries": N_QUERIES,
        "k_fetch": K_FETCH,
        "rrf_k": RRF_K,
        "k_values": K_VALUES,
        "n_pairs": len(val_set),
        "sample": args.sample,
        "seed": args.seed,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"Rapport sauvegardé : {OUTPUT_PATH}")

    # ── Vérification du critère de succès ───────────────────────────────────────
    baseline_r5 = results[0]["recalls"][5]
    print(f"\nBaseline recall@5  = {baseline_r5:.3f}")
    for r in results[1:]:
        delta = r["recalls"][5] - baseline_r5
        if delta > 0:
            print(f"{r['config']:>15} recall@5  = {r['recalls'][5]:.3f} → +{delta:.3f} (+{delta/baseline_r5*100:.1f}%)")
        else:
            print(f"{r['config']:>15} recall@5  = {r['recalls'][5]:.3f} → {delta:+.3f}")


if __name__ == "__main__":
    main()
