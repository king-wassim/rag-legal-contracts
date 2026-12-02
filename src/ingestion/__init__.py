"""
src/ingestion/__init__.py – API publique du module d'ingestion.

Pipeline :
    extractor → cleaner → metadata_builder → document_builder → eval_set_builder

Usage minimal :
    from src.ingestion import run_pipeline
    result = run_pipeline(base_dir=Path("."))

Usage modulaire :
    from src.ingestion import extract, clean, build_metadata, build_documents, build_eval_sets
"""

from pathlib import Path
from typing import Optional

from src.ingestion.extractor        import extract_unique_documents
from src.ingestion.cleaner          import clean_documents
from src.ingestion.metadata_builder import build_metadata_for_all
from src.ingestion.document_builder import build_and_save, load_documents
from src.ingestion.eval_set_builder import build_eval_sets, verify_coverage

# Alias courts pour usage externe
extract        = extract_unique_documents
clean          = clean_documents
build_metadata = build_metadata_for_all
build_documents = build_and_save


def run_pipeline(
    base_dir: Path,
    verbose: bool = True,
    skip_if_exists: bool = False,
) -> dict:
    """
    Exécute le pipeline d'ingestion complet.

    extractor → cleaner → metadata_builder → document_builder → eval_set_builder

    Paramètres :
        base_dir       : racine du projet (contient data/, src/)
        verbose        : afficher les rapports intermédiaires
        skip_if_exists : si True et que documents.json existe déjà, sauter les
                         étapes 1-4 et recharger directement

    Retourne un dict de résultats :
        {
            "documents"      : list[Document],
            "val_set"        : list[dict],
            "test_set"       : list[dict],
            "n_documents"    : int,
            "n_val"          : int,
            "n_test"         : int,
            "corpus_chars"   : int,
            "elapsed_sec"    : float,
        }
    """
    import time

    # Chemins
    train_path   = base_dir / "data" / "raw"       / "cuad" / "train.json"
    test_path    = base_dir / "data" / "raw"       / "cuad" / "test.json"
    docs_output  = base_dir / "data" / "processed" / "documents.json"
    val_output   = base_dir / "data" / "eval"      / "val_set.json"
    test_output  = base_dir / "data" / "eval"      / "test_set.json"

    t_start = time.perf_counter()

    # ── Étapes 1-4 : documents ───────────────────────────────────────────────
    if skip_if_exists and docs_output.exists():
        from loguru import logger
        logger.info(f"documents.json déjà présent — rechargement (skip_if_exists=True)")
        lc_docs = load_documents(docs_output)
    else:
        raw_docs  = extract_unique_documents(train_path, test_path, verbose=verbose)
        cleaned   = clean_documents(raw_docs,  verbose=verbose)
        enriched  = build_metadata_for_all(cleaned, verbose=verbose)
        lc_docs   = build_and_save(enriched, docs_output, verbose=verbose)

    # ── Étape 5 : eval sets ──────────────────────────────────────────────────
    val_set, test_set = build_eval_sets(
        test_path   = test_path,
        val_output  = val_output,
        test_output = test_output,
        verbose     = verbose,
    )

    # Vérification couverture (silencieuse si documents.json vient d'être créé)
    if docs_output.exists():
        verify_coverage(val_set, docs_output)

    t_end = time.perf_counter()

    corpus_chars = sum(len(d.page_content) for d in lc_docs)

    return {
        "documents":    lc_docs,
        "val_set":      val_set,
        "test_set":     test_set,
        "n_documents":  len(lc_docs),
        "n_val":        len(val_set),
        "n_test":       len(test_set),
        "corpus_chars": corpus_chars,
        "elapsed_sec":  t_end - t_start,
    }


__all__ = [
    "run_pipeline",
    "extract",
    "clean",
    "build_metadata",
    "build_documents",
    "build_eval_sets",
    "load_documents",
    "verify_coverage",
]
