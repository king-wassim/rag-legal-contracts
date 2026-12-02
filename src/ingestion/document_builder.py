"""
document_builder.py – Création et sérialisation des LangChain Documents.

Concept :
    langchain_core.documents.Document est l'unité atomique du pipeline LangChain :
        Document(page_content=str, metadata=dict)

    Cette abstraction est critique pour 3 raisons :
    1. Interface universelle : tous les composants LangChain (splitters, vector
       stores, retrievers) consomment et produisent des Documents.
    2. Découplage : en sérialisant les documents ici, les phases 3-7 n'ont plus
       besoin de retourner aux fichiers CUAD bruts (1.4 GB).
    3. Reproductibilité : documents.json est le point de départ garanti et stable
       de tout le pipeline aval.

Format de sérialisation JSON :
    [{"page_content": "...", "metadata": {...}}, ...]
    → Compatible avec langchain_core.documents.Document(**d) pour reconstruction.
"""

import json
from pathlib import Path
from loguru import logger

try:
    from langchain_core.documents import Document
except ImportError:
    # Fallback minimal si langchain_core n'est pas disponible (tests unitaires)
    class Document:  # type: ignore
        def __init__(self, page_content: str, metadata: dict):
            self.page_content = page_content
            self.metadata = metadata

        def __repr__(self):
            return (
                f"Document(page_content='{self.page_content[:60]}...', "
                f"metadata={self.metadata})"
            )


# ── Conversion ───────────────────────────────────────────────────────────────

def build_documents(enriched_docs: list[dict]) -> list[Document]:
    """
    Convertit les dicts enrichis (cleaner + metadata_builder) en LangChain Documents.

    Paramètre :
        enriched_docs : liste de dicts contenant les champs :
            - context  : str  (texte nettoyé)
            - metadata : dict (depuis metadata_builder)

    Retourne :
        Liste de langchain_core.documents.Document
    """
    documents = []
    for doc in enriched_docs:
        lc_doc = Document(
            page_content=doc["context"],
            metadata=doc["metadata"],
        )
        documents.append(lc_doc)
    return documents


# ── Sérialisation ─────────────────────────────────────────────────────────────

def serialize_documents(documents: list[Document]) -> list[dict]:
    """
    Convertit une liste de Documents en liste de dicts JSON-sérialisables.
    Format : [{"page_content": str, "metadata": dict}, ...]
    """
    return [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in documents
    ]


def deserialize_documents(data: list[dict]) -> list[Document]:
    """
    Reconstruit une liste de LangChain Documents depuis des dicts JSON.
    Usage : charger documents.json et reconstruire les objets Document.
    """
    return [
        Document(page_content=d["page_content"], metadata=d["metadata"])
        for d in data
    ]


def save_documents(documents: list[Document], output_path: Path) -> None:
    """
    Sauvegarde les Documents dans un fichier JSON.

    Paramètre :
        output_path : chemin du fichier de sortie (créé si inexistant)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = serialize_documents(documents)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serialized, f, ensure_ascii=False, indent=2)
    logger.info(f"Documents sauvegardés → {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")


def load_documents(input_path: Path) -> list[Document]:
    """
    Charge documents.json et retourne une liste de LangChain Documents.
    Point d'entrée pour toutes les phases aval (chunking, indexation, etc.).
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    documents = deserialize_documents(data)
    logger.info(f"Chargés {len(documents)} documents depuis {input_path.name}")
    return documents


# ── Pipeline complet ──────────────────────────────────────────────────────────

def build_and_save(
    enriched_docs: list[dict],
    output_path: Path,
    verbose: bool = True,
) -> list[Document]:
    """
    Construit les Documents, les sauvegarde, affiche un rapport.

    Retourne la liste des Documents créés.
    """
    from collections import Counter

    documents = build_documents(enriched_docs)
    save_documents(documents, output_path)

    if verbose:
        # Métriques
        total_chars = sum(len(d.page_content) for d in documents)
        split_counts = Counter(d.metadata.get("split", "?") for d in documents)

        print("\n" + "=" * 60)
        print("RAPPORT DOCUMENT BUILDER – Tâche 2.4")
        print("=" * 60)
        print(f"Documents créés              : {len(documents):>6}")
        print(f"Taille totale du corpus      : {total_chars:>12,} chars")
        print(f"                             : {total_chars / 1e6:>11.1f} MB")
        print(f"Répartition train/test :")
        print(f"  train : {split_counts.get('train', 0):>4}")
        print(f"  test  : {split_counts.get('test',  0):>4}")
        print(f"Sauvegardé dans : {output_path}")

        # Validation : recharger et vérifier
        print("\nValidation – rechargement depuis JSON :")
        loaded = load_documents(output_path)
        assert len(loaded) == len(documents), "Erreur : nombre de documents différent après reload !"
        sample = loaded[0]
        print(f"  ✓ {len(loaded)} documents rechargés avec succès")
        print(f"  ✓ Type : {type(sample).__name__}")
        print(f"  ✓ page_content (60 chars) : '{sample.page_content[:60]}…'")
        print(f"  ✓ metadata : {sample.metadata}")

        print("=" * 60 + "\n")

    return documents


# ── Point d'entrée autonome ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.ingestion.extractor         import extract_unique_documents
    from src.ingestion.cleaner           import clean_documents
    from src.ingestion.metadata_builder  import build_metadata_for_all

    base = Path(__file__).resolve().parents[2]

    docs     = extract_unique_documents(
        base / "data" / "raw" / "cuad" / "train.json",
        base / "data" / "raw" / "cuad" / "test.json",
        verbose=False,
    )
    cleaned  = clean_documents(docs, verbose=False)
    enriched = build_metadata_for_all(cleaned, verbose=False)

    output = base / "data" / "processed" / "documents.json"
    lc_docs = build_and_save(enriched, output)
    print(f"✓ {len(lc_docs)} LangChain Documents prêts.")
