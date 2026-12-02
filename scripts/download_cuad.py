"""
download_cuad.py – Télécharge CUAD depuis HuggingFace et le place dans data/raw/cuad/

Usage :
    python scripts/download_cuad.py

Sortie :
    data/raw/cuad/train.json
    data/raw/cuad/test.json
    data/raw/cuad/metadata.json  ← statistiques du téléchargement
"""

import json
import os
import hashlib
from pathlib import Path

from datasets import load_dataset


# ── Chemins ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "raw" / "cuad"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    """Calcule le SHA-256 d'un fichier pour vérifier l'intégrité."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 60)
    print("CUAD Download Script")
    print("=" * 60)

    # ── 1. Téléchargement ────────────────────────────────────────────────────
    print("\n[1/3] Downloading CUAD from HuggingFace...")
    print("      Dataset: theatlas/cuad")
    print("      (This may take a few minutes on first run)\n")

    # theatticusproject/cuad-qa : version SQuAD-style avec Q/R annotées
    # (format idéal pour le RAG : chaque exemple a context + question + answer + answer_start)
    DATASET_ID = "theatticusproject/cuad-qa"

    try:
        ds = load_dataset(DATASET_ID, trust_remote_code=True)
    except Exception as e:
        print(f"ERROR: Could not load dataset: {e}")
        raise

    print(f"\nDataset loaded: {ds}")

    # ── 2. Sauvegarde en JSON ────────────────────────────────────────────────
    print("\n[2/3] Saving splits to data/raw/cuad/...")

    metadata = {"splits": {}}

    for split_name in ds.keys():
        out_path = OUTPUT_DIR / f"{split_name}.json"
        ds[split_name].to_json(str(out_path), force_ascii=False)

        file_size_mb = out_path.stat().st_size / (1024 * 1024)
        file_hash = sha256_file(out_path)
        n_examples = len(ds[split_name])

        metadata["splits"][split_name] = {
            "path": str(out_path),
            "n_examples": n_examples,
            "size_mb": round(file_size_mb, 2),
            "sha256": file_hash,
        }

        print(f"  ✓ {split_name:10s} → {n_examples:5d} examples  "
              f"({file_size_mb:.1f} MB)  SHA256: {file_hash[:16]}...")

    # ── 3. Métadonnées ───────────────────────────────────────────────────────
    metadata["dataset"] = "CUAD – Contract Understanding Atticus Dataset (QA version)"
    metadata["source"] = "https://huggingface.co/datasets/theatticusproject/cuad-qa"
    metadata["license"] = "CC BY 4.0"
    metadata["description"] = (
        "500 commercial contracts with 13,000+ expert-annotated Q/A pairs "
        "covering 41 legal clause categories."
    )

    meta_path = OUTPUT_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n[3/3] Metadata saved → {meta_path}")

    # ── Résumé ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)
    total = sum(v["n_examples"] for v in metadata["splits"].values())
    total_mb = sum(v["size_mb"] for v in metadata["splits"].values())
    print(f"  Total examples : {total:,}")
    print(f"  Total size     : {total_mb:.1f} MB")
    print(f"  Output dir     : {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
