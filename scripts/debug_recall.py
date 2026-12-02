"""
scripts/debug_recall.py – Diagnostic du recall faible.

1. Oracle test : combien de réponses gold sont présentes dans les chunks (sans retrieval) ?
2. Sample : pour 5 paires avec hit oracle, le retriever les trouve-t-il ?
3. Affiche les 5 résultats les plus proches pour 2 questions.
"""

import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents
from src.chunking.splitter import chunk_documents
from src.chunking.evaluator import _contains_answer, _filter_chunks_for_val_set, _get_embedding_model

base = Path(__file__).resolve().parents[1]
docs = load_documents(base / "data" / "processed" / "documents.json")
with open(base / "data" / "eval" / "val_set.json", encoding="utf-8") as f:
    val_set = json.load(f)

chunks = chunk_documents(docs, chunk_size=512, chunk_overlap=50, verbose=False)
relevant = _filter_chunks_for_val_set(chunks, val_set)
print(f"Chunks filtrés : {len(relevant):,}")

# ── Oracle test ──────────────────────────────────────────────────────────────
# Pour chaque paire, cherche si la réponse gold est présente dans N'IMPORTE quel chunk
hits_oracle = 0
hits_per_doc = []
for pair in val_set:
    gold   = pair["expected_answer"]
    title  = pair["source_title"]
    doc_chunks = [c for c in relevant if c.metadata.get("title","") == title]
    found = any(_contains_answer(c.page_content, gold) for c in doc_chunks)
    hits_per_doc.append((found, title, gold))
    if found:
        hits_oracle += 1

print(f"\n=== ORACLE TEST (matching sans retrieval) ===")
print(f"Réponses gold trouvées dans les chunks : {hits_oracle}/{len(val_set)} = {hits_oracle/len(val_set):.3f}")
print()

# Montrer 3 cas où l'oracle échoue
misses = [(t, g) for found, t, g in hits_per_doc if not found]
print(f"Échecs oracle ({len(misses)} paires) — les 5 premiers :")
for title, gold in misses[:5]:
    print(f"  [{title[:60]}]")
    print(f"  gold ({len(gold)} chars): '{gold[:120]}'")
    print()

# ── Spot retrieval check ─────────────────────────────────────────────────────
# Pour 2 paires avec hit oracle, voir si le retriever les retrouve
hits_with_oracle = [(pair, chunks_found) for (found, t, g), pair 
                    in zip(hits_per_doc, val_set) 
                    if found
                    for chunks_found in [True]]

print("=== RETRIEVAL CHECK – 2 paires avec hit oracle ===")
embeddings = _get_embedding_model()
st_model = embeddings.client

sample_pairs = [p for p in val_set if any(
    _contains_answer(c.page_content, p["expected_answer"])
    for c in relevant if c.metadata.get("title","") == p["source_title"]
)][:2]

texts = [c.page_content for c in relevant]
vectors = st_model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
vectors = np.array(vectors, dtype="float32")

for pair in sample_pairs:
    q = pair["question"]
    gold = pair["expected_answer"]
    title = pair["source_title"]
    
    q_vec = st_model.encode([q], normalize_embeddings=True, convert_to_numpy=True)
    scores = (np.array(q_vec) @ vectors.T)[0]
    top5_idx = np.argsort(scores)[::-1][:5]
    
    # Vérifie si gold est dans le top-5
    hit = any(_contains_answer(relevant[i].page_content, gold) for i in top5_idx)
    
    print(f"\nQuestion : '{q[:100]}…'")
    print(f"Gold ({len(gold)} chars) : '{gold[:80]}…'")
    print(f"Top-5 hit : {'OUI' if hit else 'NON'}")
    for rank, idx in enumerate(top5_idx):
        c = relevant[idx]
        is_gold = _contains_answer(c.page_content, gold)
        marker = " ← GOLD" if is_gold else ""
        print(f"  [{rank+1}] score={scores[idx]:.3f} | {c.metadata.get('title','')[:50]} | '{c.page_content[:80]}…'{marker}")
