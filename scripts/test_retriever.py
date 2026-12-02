"""
scripts/test_retriever.py – 5 requêtes de démonstration depuis le val set.

Objectif : vérifier que le retriever ChromaDB fonctionne correctement
et afficher des exemples concrets de chunks retournés avec leurs scores.

Usage :
    python scripts/test_retriever.py

    # Avec un modèle spécifique
    python scripts/test_retriever.py --model all-MiniLM-L6-v2
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

# Supprime les avertissements de dépréciation LangChain (HuggingFaceEmbeddings)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*HuggingFaceEmbeddings.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loguru import logger
from src.retrieval.embedder import SUPPORTED_MODELS
from src.retrieval.retriever import retrieve


# ── Helpers ───────────────────────────────────────────────────────────────────

def _contains_answer(chunk_text: str, gold_answer: str) -> bool:
    """Vérifie si chunk_text contient gold_answer."""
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


def _truncate(text: str, n: int = 180) -> str:
    """Tronque le texte à n caractères."""
    return text[:n].replace("\n", " ") + ("..." if len(text) > n else "")


# ── Demo ──────────────────────────────────────────────────────────────────────

def run_demo(model_name: str, n_queries: int = 5) -> None:
    """
    Exécute n_queries requêtes de démonstration depuis le val set.
    Affiche pour chaque requête : question, chunks retournés, hit/miss.
    """
    # Chargement val set
    val_path = ROOT / "data" / "eval" / "val_set.json"
    with open(val_path, "r", encoding="utf-8") as f:
        val_set = json.load(f)

    # Sélection de 5 paires diverses (espacées dans le val set)
    step  = max(1, len(val_set) // n_queries)
    pairs = [val_set[i * step] for i in range(n_queries)]

    print("\n" + "=" * 72)
    print(f"TEST RETRIEVER – {model_name}")
    print(f"5 requêtes de démonstration depuis val_set.json")
    print("=" * 72)

    n_hits = 0

    for idx, pair in enumerate(pairs, 1):
        question = pair.get("question", "")
        gold     = pair.get("expected_answer", "")
        title    = pair.get("source_title", "")

        print(f"\n{'─' * 72}")
        print(f"Requête {idx}/5")
        print(f"Document : {title[:70]}")
        print(f"Question : {_truncate(question, 120)}")
        print(f"Gold     : {_truncate(gold, 120)}")
        print()

        # Retrieval avec filtre intra-document
        docs = retrieve(
            query        = question,
            model_name   = model_name,
            title_filter = title,
            k            = 5,
        )

        hit = False
        for rank, doc in enumerate(docs, 1):
            is_hit = _contains_answer(doc.page_content, gold)
            if is_hit:
                hit = True
            marker = "✅ HIT" if is_hit else "   "
            score  = doc.metadata.get("score", "?")
            chunk_title = doc.metadata.get("title", "")[:40]
            print(
                f"  [{rank}] {marker} score={score:.4f} | "
                f"chunk_idx={doc.metadata.get('chunk_index', '?'):>3} | "
                f"{_truncate(doc.page_content, 100)}"
            )

        result_label = "✅ HIT" if hit else "❌ MISS"
        print(f"\n  Résultat : {result_label}")
        if hit:
            n_hits += 1

    print(f"\n{'=' * 72}")
    print(f"RÉSUMÉ : {n_hits}/{n_queries} hits dans le top-5")
    print(f"recall@5 sur cet échantillon = {n_hits/n_queries:.2f}")
    print("=" * 72 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Test retriever ChromaDB – 5 requêtes de démonstration"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        choices=list(SUPPORTED_MODELS.keys()),
        help="Modèle d'embedding (doit correspondre à l'index ChromaDB existant)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5,
        help="Nombre de requêtes de démonstration (défaut: 5)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(model_name=args.model, n_queries=args.n)
