"""
src/chunking/__init__.py – API publique du module de chunking.

Usage minimal :
    from src.chunking import chunk_documents
    chunks = chunk_documents(docs, chunk_size=1024, chunk_overlap=128)

Usage pipeline complet :
    from src.chunking import run_chunking_pipeline
    result = run_chunking_pipeline(base_dir=Path("."))
"""

from src.chunking.splitter import (
    chunk_documents,
    DEFAULT_SEPARATORS,
    LEGAL_SEPARATORS,
)

__all__ = [
    "chunk_documents",
    "DEFAULT_SEPARATORS",
    "LEGAL_SEPARATORS",
    "run_chunking_pipeline",
]


def run_chunking_pipeline(
    base_dir,
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
    separators=None,
    save: bool = True,
    verbose: bool = True,
):
    """
    Pipeline de chunking complet (config gagnante Phase 3 par defaut).

    Charge documents.json, decoupe avec Config C (chunk=1024, overlap=128),
    sauvegarde dans data/processed/chunks.json si save=True.

    Retourne :
        list[Document]  – chunks LangChain enrichis
    """
    import json
    from pathlib import Path
    from src.ingestion.document_builder import load_documents

    base_dir   = Path(base_dir)
    docs_path  = base_dir / "data" / "processed" / "documents.json"
    chunks_path = base_dir / "data" / "processed" / "chunks.json"

    if separators is None:
        separators = DEFAULT_SEPARATORS

    docs   = load_documents(docs_path)
    chunks = chunk_documents(docs, chunk_size, chunk_overlap, separators, verbose=verbose)

    if save:
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = [
            {"page_content": c.page_content, "metadata": c.metadata}
            for c in chunks
        ]
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(serialized, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"Chunks sauvegardes -> {chunks_path} ({chunks_path.stat().st_size / 1e6:.1f} MB)")

    return chunks
