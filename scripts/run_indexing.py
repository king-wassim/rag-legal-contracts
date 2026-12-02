"""
scripts/run_indexing.py – Pipeline complet Phase 4 : indexation ChromaDB + recall@5 final.

Étapes :
    1. Charge chunks.json (35 357 chunks)
    2. Charge val_set.json (150 paires)
    3. Indexe dans ChromaDB persistant avec le modèle retenu
    4. Calcule recall@1/3/5 final via le vrai retriever ChromaDB
    5. Sauvegarde data/processed/indexing_report.json
    6. Affiche le rapport complet

Usage :
    # Avec le modèle par défaut (BAAI/bge-base-en-v1.5)
    python scripts/run_indexing.py

    # Avec un modèle spécifique
    python scripts/run_indexing.py --model all-MiniLM-L6-v2

    # Forcer la réindexation (overwrite)
    python scripts/run_indexing.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

# Supprime les avertissements de dépréciation LangChain (HuggingFaceEmbeddings)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*HuggingFaceEmbeddings.*")

# ── PYTHONPATH ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loguru import logger
from src.ingestion.document_builder import load_documents
from src.retrieval.embedder import SUPPORTED_MODELS, get_model_info
from src.retrieval.indexer import (
    DEFAULT_COLLECTION,
    DEFAULT_PERSIST_DIR,
    build_chroma_index,
    index_exists,
    _get_dir_size_mb,
)
from src.retrieval.retriever import compute_recall_chroma


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 4 – Indexation ChromaDB + recall@5 final"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="BAAI/bge-base-en-v1.5",
        choices=list(SUPPORTED_MODELS.keys()),
        help="Modèle d'embedding à utiliser (défaut: BAAI/bge-base-en-v1.5)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Supprimer et recréer l'index ChromaDB existant",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        default=False,
        help="Sauter le calcul de recall@k (indexation seule)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=DEFAULT_COLLECTION,
        help=f"Nom de la collection ChromaDB (défaut: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=str(DEFAULT_PERSIST_DIR),
        help="Répertoire de persistence ChromaDB",
    )
    return parser.parse_args()


# ── Pipeline principal ────────────────────────────────────────────────────────

def main():
    args = parse_args()
    model_name   = args.model
    persist_dir  = Path(args.persist_dir)
    collection   = args.collection

    logger.info("=" * 60)
    logger.info("PHASE 4 – run_indexing.py")
    logger.info("=" * 60)
    logger.info(f"Modèle        : {model_name}")
    logger.info(f"Collection    : {collection}")
    logger.info(f"Persist dir   : {persist_dir}")
    logger.info(f"Overwrite     : {args.overwrite}")

    t_pipeline_start = time.perf_counter()

    # ── 1. Chargement des chunks ──────────────────────────────────────────────
    chunks_path = ROOT / "data" / "processed" / "chunks.json"
    logger.info(f"\nÉtape 1/4 – Chargement {chunks_path.name}")
    chunks = load_documents(chunks_path)
    logger.info(f"  {len(chunks):,} chunks chargés")

    # ── 2. Chargement du val set ──────────────────────────────────────────────
    val_path = ROOT / "data" / "eval" / "val_set.json"
    logger.info(f"\nÉtape 2/4 – Chargement {val_path.name}")
    with open(val_path, "r", encoding="utf-8") as f:
        val_set = json.load(f)
    logger.info(f"  {len(val_set)} paires val set chargées")

    # ── 3. Indexation ChromaDB ────────────────────────────────────────────────
    logger.info(f"\nÉtape 3/4 – Indexation ChromaDB")

    already_exists = index_exists(persist_dir, collection)
    if already_exists and not args.overwrite:
        logger.info(
            f"  Index '{collection}' existe déjà dans {persist_dir}. "
            f"Utilisation de l'index existant. (--overwrite pour recréer)"
        )
        t_index = 0.0
    else:
        t_idx_start = time.perf_counter()
        build_chroma_index(
            chunks          = chunks,
            model_name      = model_name,
            persist_dir     = persist_dir,
            collection_name = collection,
            overwrite       = args.overwrite,
            batch_size      = 500,
        )
        t_index = time.perf_counter() - t_idx_start
        logger.info(f"  Indexation terminée en {t_index:.1f}s")

    index_size_mb = _get_dir_size_mb(persist_dir)

    # ── 4. Évaluation recall@k via ChromaDB ───────────────────────────────────
    if args.skip_eval:
        logger.info("\nÉtape 4/4 – Évaluation skippée (--skip-eval)")
        recalls = {}
        eval_time = 0.0
        n_pairs   = 0
    else:
        logger.info(f"\nÉtape 4/4 – Calcul recall@k via ChromaDB (val set)")
        logger.info(f"  {len(val_set)} paires × retrieval intra-document...")

        eval_result = compute_recall_chroma(
            val_set         = val_set,
            model_name      = model_name,
            k_values        = [1, 3, 5],
            collection_name = collection,
            persist_dir     = persist_dir,
        )
        recalls   = eval_result["recalls"]
        eval_time = eval_result["eval_time_sec"]
        n_pairs   = eval_result["n_pairs"]

    t_pipeline_total = time.perf_counter() - t_pipeline_start

    # ── 5. Sauvegarde du rapport ──────────────────────────────────────────────
    model_info = get_model_info(model_name)

    report = {
        "phase":            "Phase 4",
        "model_name":       model_name,
        "model_dim":        model_info.get("dim"),
        "model_params_m":   model_info.get("params_m"),
        "model_size_mb":    model_info.get("size_mb"),
        "mteb_retrieval":   model_info.get("mteb_retrieval"),
        "collection_name":  collection,
        "persist_dir":      str(persist_dir),
        "n_chunks_indexed": len(chunks),
        "index_size_mb":    round(index_size_mb, 1),
        "indexing_time_sec": round(t_index, 1),
        "eval_time_sec":    round(eval_time, 1),
        "pipeline_time_sec": round(t_pipeline_total, 1),
        "n_pairs_evaluated": n_pairs,
        "recalls":          {str(k): round(v, 4) for k, v in recalls.items()},
        "baseline_recall5": 0.633,
        "delta_recall5":    round(recalls.get(5, 0) - 0.633, 4) if recalls else None,
    }

    out_path = ROOT / "data" / "processed" / "indexing_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"\nRapport sauvegardé → {out_path}")

    # ── 6. Rapport final ─────────────────────────────────────────────────────
    _print_final_report(report)

    return report


def _print_final_report(report: dict) -> None:
    """Affiche le rapport final formaté."""
    r = report
    print("\n" + "=" * 65)
    print("RAPPORT FINAL – PHASE 4 : EMBEDDINGS & INDEXATION ChromaDB")
    print("=" * 65)
    print(f"\n  Modèle d'embedding retenu : {r['model_name']}")
    print(f"  Dimensions des vecteurs   : {r['model_dim']}")
    print(f"  MTEB Retrieval (avg)      : {r['mteb_retrieval']}")
    print(f"\n  Vecteurs indexés          : {r['n_chunks_indexed']:,}")
    print(f"  Taille index sur disque   : {r['index_size_mb']} MB")
    print(f"  Temps d'indexation        : {r['indexing_time_sec']}s")

    if r.get("recalls"):
        print(f"\n  ── Recall@k (val set, {r['n_pairs_evaluated']} paires, filtre intra-doc) ──")
        print(f"  recall@1 = {r['recalls'].get('1', 0):.3f}")
        print(f"  recall@3 = {r['recalls'].get('3', 0):.3f}")
        print(f"  recall@5 = {r['recalls'].get('5', 0):.3f}")
        print(f"\n  Baseline Phase 3          : recall@5 = {r['baseline_recall5']:.3f}")
        delta = r.get("delta_recall5", 0) or 0
        sign  = "+" if delta >= 0 else ""
        print(f"  Delta vs baseline         : {sign}{delta:.3f}")

    print(f"\n  Temps pipeline total      : {r['pipeline_time_sec']}s")
    print(f"\n  Rapport JSON              : data/processed/indexing_report.json")
    print(f"  Index ChromaDB            : {r['persist_dir']}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
