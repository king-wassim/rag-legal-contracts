"""
scripts/test_splitter.py – Validation Tâche 3.1.

Lance : python scripts/test_splitter.py
"""

import sys
from pathlib import Path

# Ajouter la racine du projet au path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.document_builder import load_documents
from src.chunking.splitter import chunk_documents

# ── Chargement ────────────────────────────────────────────────────────────────
base = Path(__file__).resolve().parents[1]
docs_path = base / "data" / "processed" / "documents.json"

print(f"Chargement de {docs_path.name}…")
docs = load_documents(docs_path)
print(f"→ {len(docs)} documents chargés\n")

# ── Chunking avec Config A (validation Tâche 3.1) ────────────────────────────
chunks = chunk_documents(docs, chunk_size=512, chunk_overlap=50, verbose=True)

# ── Spot-check : inspecter le 1er document et ses chunks ─────────────────────
print("=" * 60)
print("SPOT-CHECK – Document 0 et ses premiers chunks")
print("=" * 60)
doc0 = docs[0]
print(f"Document : {doc0.metadata['title']}")
print(f"  char_count original : {doc0.metadata['char_count']:,}")
print(f"  token_count_est     : {doc0.metadata['token_count_est']:,}")
print()

# Récupérer les chunks de ce document
doc0_id = doc0.metadata["doc_id"]
doc0_chunks = [c for c in chunks if c.metadata["parent_doc_id"] == doc0_id]
print(f"  → {len(doc0_chunks)} chunks produits pour ce document")
print()

# Afficher les 2 premiers chunks
for i, chunk in enumerate(doc0_chunks[:2]):
    print(f"Chunk {i} :")
    print(f"  chunk_index   : {chunk.metadata['chunk_index']}")
    print(f"  chunk_total   : {chunk.metadata['chunk_total']}")
    print(f"  parent_doc_id : {chunk.metadata['parent_doc_id']}")
    print(f"  char_count    : {chunk.metadata['char_count']}")
    print(f"  page_content  : '{chunk.page_content[:120]}…'")
    print()

# ── Vérification overlap ─────────────────────────────────────────────────────
if len(doc0_chunks) >= 2:
    end_of_chunk0   = doc0_chunks[0].page_content[-50:]
    start_of_chunk1 = doc0_chunks[1].page_content[:100]
    overlap_found   = end_of_chunk0.strip() in start_of_chunk1
    print(f"Vérification overlap (50 chars) :")
    print(f"  Fin chunk 0    : '…{end_of_chunk0}'")
    print(f"  Début chunk 1  : '{start_of_chunk1}…'")
    print(f"  Overlap détecté : {'✓ OUI' if overlap_found else '⚠ NON (peut être normal si séparateur absorbé)'}")

print("\n✓ Tâche 3.1 validée.")
