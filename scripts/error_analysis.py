"""
scripts/error_analysis.py – Tâche 3.4 : analyse des échecs de Config C.

Pour chaque paire Q/R du val set où recall@5 = 0 (chunk gold absent du top-5),
on analyse : longueur de la réponse gold, catégorie de clause, position dans le doc.

Lance : python scripts/error_analysis.py
"""

import sys
import json
import numpy as np
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents
from src.chunking.splitter import chunk_documents, DEFAULT_SEPARATORS
from src.chunking.evaluator import (
    _contains_answer,
    _filter_chunks_for_val_set,
    _get_embedding_model,
)

base = Path(__file__).resolve().parents[1]

# ── Chargement ────────────────────────────────────────────────────────────────
docs = load_documents(base / "data" / "processed" / "documents.json")
with open(base / "data" / "eval" / "val_set.json", encoding="utf-8") as f:
    val_set = json.load(f)

# ── Config C : chunking + encodage ───────────────────────────────────────────
print("Chunking Config C (1024/128)...")
chunks = chunk_documents(docs, 1024, 128, DEFAULT_SEPARATORS, verbose=False)
relevant = _filter_chunks_for_val_set(chunks, val_set)
print(f"Chunks filtres : {len(relevant):,}\n")

embeddings = _get_embedding_model()
st_model   = embeddings.client

texts   = [c.page_content for c in relevant]
vectors = st_model.encode(
    texts, batch_size=64, normalize_embeddings=True,
    convert_to_numpy=True, show_progress_bar=True,
)
vectors = np.array(vectors, dtype="float32")

# Index title → indices
title_to_indices: dict[str, list[int]] = {}
for i, c in enumerate(relevant):
    t = c.metadata.get("title", "")
    title_to_indices.setdefault(t, []).append(i)

# Encodage des questions
questions = [p["question"] for p in val_set]
q_vectors = st_model.encode(
    questions, batch_size=64, normalize_embeddings=True,
    convert_to_numpy=True, show_progress_bar=False,
)
q_vectors = np.array(q_vectors, dtype="float32")

# ── Identification des échecs recall@5 ───────────────────────────────────────
failures = []
successes = []

for i, pair in enumerate(val_set):
    gold   = pair["expected_answer"]
    title  = pair["source_title"]
    cat    = pair.get("clause_category", "Unknown")

    doc_indices = title_to_indices.get(title, [])
    if not doc_indices:
        failures.append({**pair, "reason": "doc_not_in_corpus"})
        continue

    doc_vecs   = vectors[doc_indices]
    doc_scores = q_vectors[i] @ doc_vecs.T
    k          = min(5, len(doc_indices))
    top_local  = np.argpartition(doc_scores, -k)[-k:]
    top_local  = top_local[np.argsort(doc_scores[top_local])[::-1]]
    top5_chunks = [relevant[doc_indices[j]] for j in top_local]

    hit = any(_contains_answer(c.page_content, gold) for c in top5_chunks)

    # Calcul rang exact (où se trouve le chunk gold ?)
    gold_rank = None
    for rank, j in enumerate(np.argsort(doc_scores)[::-1]):
        if _contains_answer(relevant[doc_indices[j]].page_content, gold):
            gold_rank = rank + 1  # 1-indexed
            break

    info = {
        "question":       pair["question"][:120],
        "clause_category": cat,
        "source_title":   title[:60],
        "gold_len":       len(gold),
        "gold_text":      gold[:100],
        "n_doc_chunks":   len(doc_indices),
        "gold_rank":      gold_rank,
        "hit@5":          hit,
    }
    if hit:
        successes.append(info)
    else:
        failures.append(info)

print(f"\n{'='*70}")
print(f"BILAN : {len(successes)} hits / {len(failures)} echecs sur {len(val_set)} paires")
print(f"recall@5 = {len(successes)/len(val_set):.3f}")
print(f"{'='*70}\n")

# ── Analyse des échecs ────────────────────────────────────────────────────────

# 1. Distribution gold_len
gold_lens  = [f["gold_len"] for f in failures]
succ_lens  = [f["gold_len"] for f in successes]

print("=== DISTRIBUTION gold_len ===")
buckets = [(0,30,"<30 chars"), (30,100,"30-100"), (100,300,"100-300"),
           (300,600,"300-600"), (600,1024,"600-1024"), (1024,99999,">1024 (> chunk_size)")]
for lo, hi, label in buckets:
    n_fail = sum(1 for l in gold_lens  if lo <= l < hi)
    n_succ = sum(1 for l in succ_lens  if lo <= l < hi)
    total  = n_fail + n_succ
    fail_rate = n_fail / total if total else 0
    print(f"  {label:<22} : {n_fail:>3} echecs / {total:>3} total  ({100*fail_rate:.0f}% d'echecs)")

print(f"\n  Moyenne gold_len (echecs)  : {sum(gold_lens)/len(gold_lens):.0f} chars" if gold_lens else "")
print(f"  Moyenne gold_len (succes)  : {sum(succ_lens)/len(succ_lens):.0f} chars" if succ_lens else "")

# 2. Distribution par clause_category
print("\n=== TOP CATEGORIES D'ECHECS ===")
fail_cats = Counter(f["clause_category"] for f in failures)
succ_cats = Counter(f["clause_category"] for f in successes)
all_cats  = set(fail_cats) | set(succ_cats)
cat_rows  = []
for cat in all_cats:
    nf = fail_cats.get(cat, 0)
    ns = succ_cats.get(cat, 0)
    tot = nf + ns
    if tot > 0:
        cat_rows.append((cat, nf, ns, tot, nf/tot))
cat_rows.sort(key=lambda x: -x[4])  # tri par taux d'échec
for cat, nf, ns, tot, rate in cat_rows[:15]:
    bar = "#" * nf + "." * ns
    print(f"  {cat:<40} {nf:>2}/{tot:>2} ({100*rate:.0f}%)  {bar}")

# 3. Distribution gold_rank (où est la réponse ?)
ranks_known = [f["gold_rank"] for f in failures if f.get("gold_rank")]
no_rank     = sum(1 for f in failures if not f.get("gold_rank"))
print(f"\n=== RANG DU CHUNK GOLD (echecs) ===")
rank_buckets = [(6,10,"rang 6-10"), (11,20,"rang 11-20"), (21,50,"rang 21-50"),
                (51,200,"rang 51-200"), (201,9999,"rang >200")]
for lo, hi, label in rank_buckets:
    n = sum(1 for r in ranks_known if lo <= r < hi)
    print(f"  {label:<20} : {n}")
print(f"  absent (gold non trouve) : {no_rank}")

# 4. Table des 20 pires échecs (gold_rank le plus élevé)
print(f"\n=== TABLE DES 20 PIRES ECHECS ===")
failures_ranked = sorted(
    [f for f in failures if f.get("gold_rank")],
    key=lambda x: x["gold_rank"],
    reverse=True
)[:20]

header = f"{'Categorie':<35} {'gold_len':>8} {'rang':>5}  Hypothese"
print(header)
print("-" * 90)
for f in failures_ranked:
    # Hypothèse automatique
    gl = f["gold_len"]
    rk = f["gold_rank"]
    nc = f["n_doc_chunks"]

    if gl < 30:
        hyp = "Gold trop court (<30 chars) - ambigu dans le chunk"
    elif gl > 1024:
        hyp = "Gold depasse chunk_size - coupe entre 2 chunks"
    elif rk > nc * 0.8:
        hyp = "Gold en fin de doc - position bias de l'embedding"
    elif rk > 50:
        hyp = "Signal semantique faible - boilerplate ou clause generique"
    else:
        hyp = "Paraphrase eloignee question/texte"

    print(f"  {f['clause_category']:<33} {gl:>8} {rk:>5}  {hyp}")

# 5. Résumé des hypothèses
print(f"\n=== RESUME DES HYPOTHESES ===")
h_short  = sum(1 for f in failures if f.get("gold_rank") and f["gold_len"] < 30)
h_long   = sum(1 for f in failures if f.get("gold_rank") and f["gold_len"] > 1024)
h_sem    = sum(1 for f in failures if f.get("gold_rank") and f["gold_len"] >= 30
               and f["gold_len"] <= 1024 and f["gold_rank"] > 50)
h_other  = len(failures) - h_short - h_long - h_sem - no_rank

total_f = len(failures)
print(f"  Gold trop court (<30 chars)         : {h_short:>3} ({100*h_short/total_f:.0f}%)")
print(f"  Gold > chunk_size (>1024 chars)      : {h_long:>3} ({100*h_long/total_f:.0f}%)")
print(f"  Signal semantique faible (rang>50)   : {h_sem:>3} ({100*h_sem/total_f:.0f}%)")
print(f"  Paraphrase / autres                  : {h_other:>3} ({100*h_other/total_f:.0f}%)")
print(f"  Gold absent des chunks (oracle miss) : {no_rank:>3} ({100*no_rank/total_f:.0f}%)")
print(f"\n  Total echecs : {total_f}")
print(f"  => Principale cause : ", end="")

main = max(
    [("gold trop court", h_short), ("gold > chunk_size", h_long),
     ("signal faible", h_sem), ("autres", h_other)],
    key=lambda x: x[1]
)
print(f"{main[0]} ({main[1]} cas)")
