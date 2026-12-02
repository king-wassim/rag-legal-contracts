"""
scripts/compare_configs.py – Comparaison Tâche 3.2 (configs A, B, C).

Lance : python scripts/compare_configs.py
"""

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents
from src.chunking.evaluator import evaluate_configs, CONFIGS

base = Path(__file__).resolve().parents[1]

# ── Chargement ────────────────────────────────────────────────────────────────
print("Chargement des documents…")
docs = load_documents(base / "data" / "processed" / "documents.json")
print(f"-> {len(docs)} documents\n")

print("Chargement du val set…")
with open(base / "data" / "eval" / "val_set.json", encoding="utf-8") as f:
    val_set = json.load(f)
print(f"-> {len(val_set)} paires Q/R\n")

# ── Comparaison A/B/C ─────────────────────────────────────────────────────────
t_start = time.perf_counter()
results = evaluate_configs(docs, val_set, configs=CONFIGS, verbose=True)
t_total = time.perf_counter() - t_start

print(f"Durée totale : {t_total:.0f}s")
print(f"\nConfig gagnante : {results[0].config.name} (recall@5={results[0].recall_at_5:.3f})")
