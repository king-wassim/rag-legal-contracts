"""
scripts/run_chunking.py – Pipeline de chunking Phase 3 (config gagnante).

Config gagnante : chunk_size=1024, overlap=128, separateurs defaut (Config C)
Critere de selection : recall@5=0.633 sur val set (150 paires Q/R)

Usage :
    python scripts/run_chunking.py

Produit :
    data/processed/chunks.json  –  35 357 chunks LangChain (format identique a documents.json)
"""

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents, save_documents
from src.chunking.splitter import chunk_documents, DEFAULT_SEPARATORS
from src.chunking.evaluator import compute_recall_at_k, _get_embedding_model

# ── Chemins ───────────────────────────────────────────────────────────────────
BASE        = Path(__file__).resolve().parents[1]
DOCS_PATH   = BASE / "data" / "processed" / "documents.json"
CHUNKS_PATH = BASE / "data" / "processed" / "chunks.json"
VAL_PATH    = BASE / "data" / "eval"      / "val_set.json"

# ── Config gagnante ───────────────────────────────────────────────────────────
CHUNK_SIZE    = 1024
CHUNK_OVERLAP = 128
SEPARATORS    = DEFAULT_SEPARATORS

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("PIPELINE CHUNKING – Phase 3")
print("Config C : chunk_size=1024, overlap=128, separateurs defaut")
print("=" * 60)

t_start = time.perf_counter()

# ── Etape 1 : chargement ──────────────────────────────────────────────────────
print("\n[1/4] Chargement des documents...")
docs = load_documents(DOCS_PATH)
print(f"      {len(docs)} documents charges ({DOCS_PATH.stat().st_size / 1e6:.1f} MB)")

# ── Etape 2 : chunking ────────────────────────────────────────────────────────
print("\n[2/4] Chunking...")
t_chunk = time.perf_counter()
chunks = chunk_documents(
    docs,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=SEPARATORS,
    verbose=True,
)
t_chunk_elapsed = time.perf_counter() - t_chunk
print(f"      Chunking termine en {t_chunk_elapsed:.1f}s")

# ── Etape 3 : sauvegarde ──────────────────────────────────────────────────────
print("\n[3/4] Sauvegarde chunks.json...")
t_save = time.perf_counter()

CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
serialized = [
    {"page_content": c.page_content, "metadata": c.metadata}
    for c in chunks
]
with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
    json.dump(serialized, f, ensure_ascii=False, indent=2)

t_save_elapsed = time.perf_counter() - t_save
size_mb = CHUNKS_PATH.stat().st_size / 1e6
print(f"      {len(chunks):,} chunks -> {CHUNKS_PATH.name} ({size_mb:.1f} MB) en {t_save_elapsed:.1f}s")

# Validation : rechargement
print("      Validation rechargement...")
reloaded = load_documents(CHUNKS_PATH)
assert len(reloaded) == len(chunks), f"Erreur reload : {len(reloaded)} != {len(chunks)}"
sample = reloaded[0]
assert "chunk_index"   in sample.metadata, "metadata.chunk_index manquant"
assert "chunk_total"   in sample.metadata, "metadata.chunk_total manquant"
assert "parent_doc_id" in sample.metadata, "metadata.parent_doc_id manquant"
print(f"      OK – {len(reloaded):,} chunks recharges, metadonnees verifiees")

# ── Etape 4 : recall@5 final sur val set ─────────────────────────────────────
print("\n[4/4] Calcul recall@5 final sur val set (150 paires)...")
t_eval = time.perf_counter()

with open(VAL_PATH, encoding="utf-8") as f:
    val_set = json.load(f)

recalls, index_time, n_pairs = compute_recall_at_k(chunks, val_set)
t_eval_elapsed = time.perf_counter() - t_eval
print(f"      Evaluation terminee en {t_eval_elapsed:.0f}s")

# ── Rapport final ─────────────────────────────────────────────────────────────
t_total = time.perf_counter() - t_start

lengths = [len(c.page_content) for c in chunks]
avg_len = sum(lengths) / len(lengths)
min_len = min(lengths)
max_len = max(lengths)

print()
print("=" * 60)
print("RAPPORT FINAL – Phase 3 Chunking")
print("=" * 60)
print(f"Configuration gagnante : Config C")
print(f"  chunk_size    : {CHUNK_SIZE}")
print(f"  chunk_overlap : {CHUNK_OVERLAP}")
print(f"  separateurs   : defaut [\\n\\n, \\n, espace, '']")
print()
print(f"Corpus decoupé :")
print(f"  Documents source  : {len(docs)}")
print(f"  Chunks produits   : {len(chunks):,}")
print(f"  Taille moyenne    : {avg_len:.0f} chars")
print(f"  Taille min        : {min_len} chars")
print(f"  Taille max        : {max_len} chars")
print()
print(f"Evaluation recall@k (val set, {n_pairs} paires) :")
print(f"  recall@1  : {recalls[1]:.3f}")
print(f"  recall@3  : {recalls[3]:.3f}")
print(f"  recall@5  : {recalls[5]:.3f}")
print()
print(f"Sortie :")
print(f"  {CHUNKS_PATH}  ({size_mb:.1f} MB)")
print()
print(f"Temps total : {t_total:.0f}s")
print("=" * 60)
print("Phase 3 terminee. Prochain : Phase 4 – Embeddings.")
