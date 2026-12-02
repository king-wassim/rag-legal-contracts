"""
scripts/compare_config_d.py – Tâche 3.3 : Config D (séparateurs juridiques) vs Config C.

Lance : python scripts/compare_config_d.py
"""

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents
from src.chunking.evaluator import (
    evaluate_configs,
    ChunkConfig,
    DEFAULT_SEPARATORS,
    LEGAL_SEPARATORS,
    compute_recall_at_k,
    chunk_documents,
)

base = Path(__file__).resolve().parents[1]

# ── Chargement ────────────────────────────────────────────────────────────────
print("Chargement des documents...")
docs = load_documents(base / "data" / "processed" / "documents.json")
print(f"-> {len(docs)} documents\n")

print("Chargement du val set...")
with open(base / "data" / "eval" / "val_set.json", encoding="utf-8") as f:
    val_set = json.load(f)
print(f"-> {len(val_set)} paires Q/R\n")

# ── Config C (baseline gagnante) ──────────────────────────────────────────────
print("=" * 60)
print("Config C (baseline) : chunk=1024, overlap=128, defaut")
print("=" * 60)
config_c = ChunkConfig(
    name="Config C",
    chunk_size=1024,
    chunk_overlap=128,
    separators=DEFAULT_SEPARATORS,
    description="chunk=1024, overlap=128, separateurs defaut",
)
chunks_c = chunk_documents(docs, 1024, 128, DEFAULT_SEPARATORS, verbose=False)
print(f"Chunks produits : {len(chunks_c):,}")
recalls_c, t_c, n_c = compute_recall_at_k(chunks_c, val_set)
print(f"recall@1={recalls_c[1]:.3f}  recall@3={recalls_c[3]:.3f}  recall@5={recalls_c[5]:.3f}  [{t_c:.0f}s]")

# ── Config D (séparateurs juridiques) ─────────────────────────────────────────
print()
print("=" * 60)
print("Config D : chunk=1024, overlap=128, separateurs juridiques")
print("=" * 60)
print(f"Separateurs : {LEGAL_SEPARATORS}")
chunks_d = chunk_documents(docs, 1024, 128, LEGAL_SEPARATORS, verbose=True)
recalls_d, t_d, n_d = compute_recall_at_k(chunks_d, val_set)
print(f"recall@1={recalls_d[1]:.3f}  recall@3={recalls_d[3]:.3f}  recall@5={recalls_d[5]:.3f}  [{t_d:.0f}s]")

# ── Comparaison finale ────────────────────────────────────────────────────────
print()
print("=" * 60)
print("COMPARAISON C vs D")
print("=" * 60)
print(f"{'Config':<12} {'Description':<44} {'R@1':>6} {'R@3':>6} {'R@5':>6}")
print("-" * 72)

delta5 = recalls_d[5] - recalls_c[5]
delta1 = recalls_d[1] - recalls_c[1]

print(f"{'Config C':<12} {'chunk=1024, overlap=128, defaut':<44} {recalls_c[1]:>6.3f} {recalls_c[3]:>6.3f} {recalls_c[5]:>6.3f}")
print(f"{'Config D':<12} {'chunk=1024, overlap=128, juridiques':<44} {recalls_d[1]:>6.3f} {recalls_d[3]:>6.3f} {recalls_d[5]:>6.3f}")
print("-" * 72)
print(f"{'Delta D-C':<12} {'':44} {delta1:>+6.3f} {'':6} {delta5:>+6.3f}")
print()

# Verdict
if delta5 > 0.01:
    print(f"=> Config D GAGNE : +{delta5:.3f} recall@5 (separateurs juridiques aident)")
    print(f"   Config gagnante finale : Config D (recall@5={recalls_d[5]:.3f})")
elif delta5 < -0.01:
    print(f"=> Config C RESTE gagnante : delta={delta5:+.3f} recall@5")
    print(f"   Les separateurs juridiques ne sont pas presents assez souvent dans CUAD.")
    print(f"   Config gagnante finale : Config C (recall@5={recalls_c[5]:.3f})")
else:
    print(f"=> EGALITE (delta={delta5:+.3f}) — Config C retenue (plus simple, moins de risque de sur-adaptation)")
    print(f"   Config gagnante finale : Config C (recall@5={recalls_c[5]:.3f})")

# ── Inspection : combien de chunks commencent par un marqueur juridique ? ─────
print()
print("=" * 60)
print("INSPECTION : usage des separateurs juridiques dans Config D")
print("=" * 60)
markers = ["\nARTICLE ", "\nSection ", "\nSECTION ", "\n§"]
for marker in markers:
    # Compte les chunks dont le page_content contient ce marqueur
    count = sum(1 for c in chunks_d if marker.strip() in c.page_content)
    pct   = 100 * count / len(chunks_d) if chunks_d else 0
    print(f"  '{marker.strip()}' present dans {count:,} chunks ({pct:.1f}%)")
