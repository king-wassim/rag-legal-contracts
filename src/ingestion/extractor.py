"""
extractor.py – Extraction et déduplication des documents uniques CUAD.

Concept :
    Le dataset CUAD contient 26 632 paires Q/R mais seulement ~510 contrats uniques.
    Chaque contrat apparaît N fois (une par question annotée). Indexer les paires
    brutes duplique les chunks dans la base vectorielle et biaise le retrieval.
    → On extrait les contextes uniques par hash SHA-256 du champ `context`.
"""

import json
import hashlib
from pathlib import Path
from typing import Optional
from loguru import logger


def _sha256(text: str) -> str:
    """Hash SHA-256 d'une chaîne UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_split(path: Path) -> list[dict]:
    """
    Charge un fichier CUAD (format JSONL HuggingFace).
    Structure : une ligne JSON par paire Q/R :
        {"id": ..., "title": ..., "context": ..., "question": ...,
         "answers": {"text": [...], "answer_start": [...]}}
    Retourne une liste de dicts {title, context, question, answers, id}.
    """
    logger.info(f"Chargement de {path.name} ({path.stat().st_size / 1e6:.1f} MB)…")
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError:
                logger.warning(f"Ligne JSON invalide ignorée dans {path.name}")

    logger.info(f"  → {len(records)} entrées chargées depuis {path.name}")
    return records


def extract_unique_documents(
    train_path: Path,
    test_path: Path,
    verbose: bool = True,
) -> list[dict]:
    """
    Charge train + test, déduplique par SHA-256 du context.

    Retourne une liste de dicts :
        {
            title          : str   – nom du contrat (depuis CUAD)
            context        : str   – texte brut du contrat
            context_hash   : str   – SHA-256 du context
            source_file    : str   – "train" ou "test"
            original_index : int   – index dans le split source
        }
    """
    seen_hashes: dict[str, dict] = {}  # hash → premier doc rencontré
    duplicates: list[tuple[str, str]] = []  # (title_dup, title_original)
    total_seen = 0

    for split_name, path in [("train", train_path), ("test", test_path)]:
        records = load_split(path)
        for idx, rec in enumerate(records):
            context = rec["context"]
            h = _sha256(context)
            total_seen += 1

            if h in seen_hashes:
                orig = seen_hashes[h]
                # N'enregistrer le doublon qu'une fois (même hash = même contenu)
                pair = (rec["title"], orig["title"])
                if pair not in duplicates:
                    duplicates.append(pair)
            else:
                seen_hashes[h] = {
                    "title": rec["title"],
                    "context": context,
                    "context_hash": h,
                    "source_file": split_name,
                    "original_index": idx,
                }
    documents = list(seen_hashes.values())

    # ── Rapport ──────────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("RAPPORT D'EXTRACTION – Tâche 2.1")
        print("=" * 60)
        print(f"Entrées totales parcourues  : {total_seen:>6}")
        print(f"Documents uniques extraits  : {len(documents):>6}")
        print(f"Doublons supprimés          : {len(duplicates):>6}")

        if duplicates:
            print("\nDoublons détectés :")
            for dup_title, orig_title in duplicates:
                print(f"  • '{dup_title}'")
                print(f"    → doublon de '{orig_title}'")

        # Répartition train/test
        from collections import Counter
        split_counts = Counter(d["source_file"] for d in documents)
        print(f"\nRépartition :")
        print(f"  train : {split_counts['train']:>4} documents")
        print(f"  test  : {split_counts['test']:>4} documents")

        # Aperçu des 3 premiers
        print("\n3 premiers documents extraits :")
        for i, doc in enumerate(documents[:3]):
            print(f"\n  [{i+1}] Titre  : {doc['title']}")
            print(f"       Source : {doc['source_file']} (index {doc['original_index']})")
            print(f"       Longueur : {len(doc['context']):,} chars")
            print(f"       Hash   : {doc['context_hash'][:16]}…")

        print("=" * 60 + "\n")

    return documents


# ── Point d'entrée autonome ──────────────────────────────────────────────────
if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2]
    docs = extract_unique_documents(
        train_path=base / "data" / "raw" / "cuad" / "train.json",
        test_path=base  / "data" / "raw" / "cuad" / "test.json",
    )
    print(f"✓ {len(docs)} documents prêts pour le nettoyage.")
