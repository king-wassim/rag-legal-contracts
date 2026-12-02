"""
scripts/test_recall_quick.py – Test rapide recall sur Config A uniquement.
Lance : python scripts/test_recall_quick.py
"""

import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents
from src.chunking.evaluator import compute_recall_at_k, chunk_documents, ChunkConfig, DEFAULT_SEPARATORS

base = Path(__file__).resolve().parents[1]
docs    = load_documents(base / "data" / "processed" / "documents.json")
with open(base / "data" / "eval" / "val_set.json", encoding="utf-8") as f:
    val_set = json.load(f)

print(f"Docs : {len(docs)} | Val set : {len(val_set)} paires\n")

# Config A uniquement
chunks = chunk_documents(docs, chunk_size=512, chunk_overlap=50, verbose=False)
print(f"Config A : {len(chunks):,} chunks")

t0 = time.perf_counter()
recalls, index_time, n = compute_recall_at_k(chunks, val_set)
elapsed = time.perf_counter() - t0

print(f"recall@1={recalls[1]:.3f}  recall@3={recalls[3]:.3f}  recall@5={recalls[5]:.3f}")
print(f"Indexation : {index_time:.1f}s | Total : {elapsed:.1f}s | {n} paires évaluées")
