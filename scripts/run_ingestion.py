"""
scripts/run_ingestion.py – Script d'orchestration du pipeline d'ingestion Phase 2.

Usage :
    python scripts/run_ingestion.py
    python scripts/run_ingestion.py --skip-if-exists   # recharge documents.json si présent
    python scripts/run_ingestion.py --quiet            # supprime les rapports intermédiaires

Ce script :
    1. Configure le logging (loguru)
    2. Charge les variables d'environnement (.env)
    3. Lance le pipeline complet via src.ingestion.run_pipeline()
    4. Affiche le rapport final récapitulatif

Sorties produites :
    data/processed/documents.json  – 509 LangChain Documents sérialisés
    data/eval/val_set.json         – 150 paires Q/R (gold standard optimisation)
    data/eval/test_set.json        –  50 paires Q/R (gold standard évaluation finale)
"""

import sys
import argparse
from pathlib import Path

# ── Résolution du chemin racine ───────────────────────────────────────────────
# Le script peut être lancé depuis n'importe quel répertoire
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ── Imports ───────────────────────────────────────────────────────────────────
from dotenv import load_dotenv
from loguru import logger

load_dotenv(ROOT / ".env")

# ── Configuration du logger ───────────────────────────────────────────────────
# Supprimer le handler par défaut et configurer un format propre
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    level="INFO",
)
logger.add(
    ROOT / "logs" / "ingestion.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}",
    level="DEBUG",
    rotation="10 MB",
    retention="7 days",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline d'ingestion Phase 2 – RAG CUAD"
    )
    parser.add_argument(
        "--skip-if-exists",
        action="store_true",
        help="Recharge documents.json existant sans re-extraire/nettoyer",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Supprime les rapports intermédiaires (garde le rapport final)",
    )
    return parser.parse_args()


def print_final_report(result: dict) -> None:
    """Affiche le rapport final récapitulatif du pipeline."""
    elapsed  = result["elapsed_sec"]
    minutes  = int(elapsed // 60)
    seconds  = elapsed % 60

    corpus_mb = result["corpus_chars"] / 1e6

    # Catégories du val set
    from collections import Counter
    val_cats  = Counter(p["clause_category"] for p in result["val_set"])
    test_cats = Counter(p["clause_category"] for p in result["test_set"])

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║" + " RAPPORT FINAL – PIPELINE D'INGESTION PHASE 2 ".center(58) + "║")
    print("╠" + "═" * 58 + "╣")
    label_time = "Temps d'exécution total"
    print(f"║  {label_time:<30} {minutes}m {seconds:.1f}s".ljust(59) + "║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  {'Documents ingérés':<30} {result['n_documents']:>6}".ljust(59) + "║")
    print(f"║  {'Corpus nettoyé':<30} {corpus_mb:>9.1f} MB".ljust(59) + "║")
    print(f"║  {'Corpus nettoyé':<30} {result['corpus_chars']:>12,} chars".ljust(59) + "║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  {'Val set':<30} {result['n_val']:>6} paires".ljust(59) + "║")
    print(f"║  {'  → catégories couvertes':<30} {len(val_cats):>6}".ljust(59) + "║")
    print(f"║  {'Test set':<30} {result['n_test']:>6} paires".ljust(59) + "║")
    print(f"║  {'  → catégories couvertes':<30} {len(test_cats):>6}".ljust(59) + "║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  {'Sorties générées :':<58}║")
    print(f"║    data/processed/documents.json{'':>24}║")
    print(f"║    data/eval/val_set.json{'':>31}║")
    print(f"║    data/eval/test_set.json{'':>30}║")
    print("╚" + "═" * 58 + "╝\n")


def main() -> int:
    args = parse_args()

    logger.info("=" * 50)
    logger.info("Pipeline d'ingestion Phase 2 – démarrage")
    logger.info(f"Racine du projet : {ROOT}")
    logger.info("=" * 50)

    # Vérifications préalables
    train_path = ROOT / "data" / "raw" / "cuad" / "train.json"
    test_path  = ROOT / "data" / "raw" / "cuad" / "test.json"

    if not train_path.exists():
        logger.error(f"Fichier manquant : {train_path}")
        logger.error("Exécutez d'abord : python scripts/download_cuad.py")
        return 1

    if not test_path.exists():
        logger.error(f"Fichier manquant : {test_path}")
        return 1

    # Création des répertoires de sortie
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)

    # ── Pipeline ──────────────────────────────────────────────────────────────
    try:
        from src.ingestion import run_pipeline

        result = run_pipeline(
            base_dir       = ROOT,
            verbose        = not args.quiet,
            skip_if_exists = args.skip_if_exists,
        )

    except Exception as e:
        logger.exception(f"Erreur dans le pipeline : {e}")
        return 1

    # ── Rapport final ─────────────────────────────────────────────────────────
    print_final_report(result)

    logger.info("Pipeline d'ingestion terminé avec succès.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
