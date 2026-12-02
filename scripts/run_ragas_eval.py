"""
scripts/run_ragas_eval.py – Évaluation RAGAS du pipeline RAG.

─────────────────────────────────────────────────────────────
UTILISATION NORMALE
─────────────────────────────────────────────────────────────

  # Test rapide (5 paires, val set)
  python scripts/run_ragas_eval.py --sample 5

  # Évaluation finale (50 paires, test set) — UNE SEULE FOIS
  python scripts/run_ragas_eval.py --test

  # Val set complet (150 paires) — pour calibration uniquement
  python scripts/run_ragas_eval.py --val

─────────────────────────────────────────────────────────────
GESTION LIMITE JOURNALIÈRE GROQ (--resume)
─────────────────────────────────────────────────────────────

  Quand la limite est atteinte, le script s'arrête automatiquement
  et affiche les instructions. Le checkpoint est dans :
      data/checkpoints/ragas_predictions_<set>.json

  ÉTAPES POUR REPRENDRE :
    1. Éditez .env → changez GROQ_API_KEY par une nouvelle clé
    2. Relancez avec --resume (même commande + --resume)

  Exemples de reprise :
    python scripts/run_ragas_eval.py --test --resume
    python scripts/run_ragas_eval.py --val  --resume
    python scripts/run_ragas_eval.py --sample 20 --resume

  Le script reprend EXACTEMENT là où il s'est arrêté — les paires
  déjà traitées ne sont PAS re-appelées.

─────────────────────────────────────────────────────────────
RÈGLE D'OR : test set utilisé UNE SEULE FOIS (évaluation finale)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from loguru import logger

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.api.rag_pipeline import RAGPipeline
from src.evaluation.ragas_evaluator import evaluate_ragas, _ckpt_path

VAL_SET_PATH  = _ROOT / "data" / "eval" / "val_set.json"
TEST_SET_PATH = _ROOT / "data" / "eval" / "test_set.json"
REPORT_PATH   = _ROOT / "data" / "processed" / "ragas_report.json"


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Évaluation RAGAS — avec checkpoint pour reprise après limite journalière"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--sample", type=int, metavar="N",
                       help="N paires du VAL set (test rapide)")
    group.add_argument("--val",  action="store_true",
                       help="VAL set complet (150 paires)")
    group.add_argument("--test", action="store_true",
                       help="TEST set (50 paires) — UNE SEULE FOIS")

    p.add_argument("--resume", action="store_true",
                   help="Reprendre depuis le checkpoint (après changement de clé API)")
    p.add_argument("--sleep", type=float, default=4.0,
                   help="Pause (s) entre appels pipeline [défaut: 4.0]")
    p.add_argument("--seed",  type=int, default=42)
    p.add_argument("--report", type=str, default=str(REPORT_PATH))
    return p.parse_args()


def load_samples(path: Path, n: int | None, seed: int) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if n is not None:
        random.seed(seed)
        data = random.sample(data, min(n, len(data)))
    return data


def print_results(results: dict) -> None:
    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)
    for metric, target, threshold in [
        ("faithfulness",      "≥ 0.80", 0.80),
        ("answer_relevancy",  "≥ 0.70", 0.70),
        ("context_precision", "≥ 0.60", 0.60),
        ("context_recall",    "≥ 0.60", 0.60),
    ]:
        val    = results.get(metric, 0.0)
        status = "OK" if val >= threshold else "!!"
        print(f"  [{status}] {metric:<22} = {val:.4f}  (target {target})")
    print("-" * 60)
    print(f"  Samples evaluated : {results['n_samples']}")
    print(f"  Refused (by LLM)  : {results['n_refused']} "
          f"({results['n_refused'] / max(results['n_samples'], 1) * 100:.1f}%)")
    print(f"  Avg top score     : {results['avg_top_score']:.4f}")
    print(f"  Elapsed           : {results.get('elapsed_s', '?')}s")
    print("=" * 60 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── Chargement du dataset ─────────────────────────────────────────────────
    if args.test:
        if not args.resume:
            logger.warning("Using TEST SET — this should only happen ONCE.")
        samples  = load_samples(TEST_SET_PATH, None, args.seed)
        set_name = "test"
    elif args.val:
        samples  = load_samples(VAL_SET_PATH, None, args.seed)
        set_name = "val"
    else:
        n        = args.sample if args.sample else 5
        samples  = load_samples(VAL_SET_PATH, n, args.seed)
        set_name = f"sample_{len(samples)}_seed{args.seed}"

    ckpt = _ckpt_path(set_name)

    # ── Affichage du statut ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RAGAS EVALUATION")
    print("=" * 60)
    print(f"  Set      : {set_name} ({len(samples)} samples)")
    print(f"  Sleep    : {args.sleep}s between calls")
    print(f"  Checkpoint : {ckpt}")
    if args.resume:
        print("  Mode     : RESUME (loading checkpoint…)")
    else:
        print("  Mode     : FRESH START")
    print("=" * 60 + "\n")

    # ── Initialisation pipeline ───────────────────────────────────────────────
    print("Initializing RAGPipeline (~10s)…")
    pipeline = RAGPipeline(
        model_name="all-MiniLM-L6-v2",
        collection_name="cuad_chunks",
        k=5,
    )

    # ── Évaluation ───────────────────────────────────────────────────────────
    print("Starting evaluation…\n")
    results = evaluate_ragas(
        samples         = samples,
        pipeline        = pipeline,
        sleep_pipeline  = args.sleep,
        report_path     = Path(args.report),
        set_name        = set_name,
        resume          = args.resume,
    )

    print_results(results)
    print(f"Full report saved → {args.report}")
    print(f"Checkpoint        → {ckpt}  (safe to delete after success)\n")


if __name__ == "__main__":
    main()
