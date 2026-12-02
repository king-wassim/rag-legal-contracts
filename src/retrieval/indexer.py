"""
src/retrieval/indexer.py – Construction et chargement de l'index ChromaDB persistant.

Concept : collection persistante vs mémoire
────────────────────────────────────────────
Phase 3 utilisait ChromaDB en mémoire (via LangChain Chroma) pour tester 4 configs.
Phase 4 construit une collection **persistante** dans data/vectorstore/chroma/.

Avantages de la persistance :
- L'encodage (~3-5 min sur CPU) n'est fait qu'une seule fois.
- Le retriever en Phase 5 charge directement l'index depuis le disque (~1 sec).
- L'index survit aux redémarrages du processus.

Architecture ChromaDB :
    PersistentClient(path=...)       ← client avec persistence sur disque
        └─ collection "cuad_chunks"  ← contient tous les vecteurs + métadonnées
              ├─ embedding: [0.12, -0.44, ...]   (dim 384 ou 768)
              ├─ document:  "ARTICLE 7..."        (page_content)
              └─ metadata:  {title, doc_id, ...}  (filtrable avec where=)

Distance metric :
    cosine (défaut ChromaDB) → cohérent avec les vecteurs normalisés L2.

Usage :
    from src.retrieval.indexer import build_chroma_index, load_chroma_index

    # Construction (une seule fois)
    collection = build_chroma_index(chunks, model_name="BAAI/bge-base-en-v1.5")

    # Chargement (phases suivantes)
    vectorstore = load_chroma_index(model_name="BAAI/bge-base-en-v1.5")
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from loguru import logger

try:
    import chromadb
    from chromadb.config import Settings
except ImportError as e:
    raise ImportError(
        "Dépendances manquantes : pip install chromadb"
    ) from e

try:
    # langchain-chroma (paquet séparé) → fallback sur langchain-community
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma  # type: ignore[no-redef]

from langchain_core.documents import Document

from src.retrieval.embedder import get_embedding_model


# ── Constantes ────────────────────────────────────────────────────────────────

#: Répertoire de persistence par défaut
DEFAULT_PERSIST_DIR = Path(__file__).resolve().parents[2] / "data" / "vectorstore" / "chroma"

#: Nom de collection par défaut
DEFAULT_COLLECTION = "cuad_chunks"

#: Taille de batch pour l'indexation (robustesse mémoire)
INDEX_BATCH_SIZE = 500


# ── Construction de l'index ───────────────────────────────────────────────────

def build_chroma_index(
    chunks: list[Document],
    model_name: str,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    overwrite: bool = False,
    batch_size: int = INDEX_BATCH_SIZE,
) -> Chroma:
    """
    Construit une collection ChromaDB persistante depuis une liste de chunks.

    Paramètres :
        chunks          : liste de langchain_core.documents.Document
        model_name      : modèle d'embedding à utiliser
        persist_dir     : répertoire de persistence sur disque
        collection_name : nom de la collection ChromaDB
        overwrite       : si True, supprime et recrée la collection existante
        batch_size      : taille de batch pour l'indexation (robustesse mémoire)

    Retourne :
        Chroma vectorstore LangChain (prêt pour le retrieval)

    Note sur overwrite :
        ChromaDB 0.5.x lève une erreur si on essaie d'ajouter des documents
        à une collection existante avec les mêmes IDs. `overwrite=True` supprime
        proprement la collection avant recréation.
    """
    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embedding_model = get_embedding_model(model_name)

    # Client persistant ChromaDB 0.5.x (API non-dépréciée)
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    # Gestion overwrite
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        if overwrite:
            logger.info(f"overwrite=True → suppression collection '{collection_name}'")
            client.delete_collection(collection_name)
        else:
            logger.warning(
                f"Collection '{collection_name}' existe déjà. "
                f"Utilisez overwrite=True pour la recréer. "
                f"Chargement de l'existante."
            )
            return load_chroma_index(
                model_name=model_name,
                persist_dir=persist_dir,
                collection_name=collection_name,
            )

    logger.info(
        f"Indexation : {len(chunks):,} chunks → collection '{collection_name}' "
        f"| modèle={model_name} | persist={persist_dir}"
    )

    t_start = time.perf_counter()
    n_batches = (len(chunks) + batch_size - 1) // batch_size
    vectorstore = None

    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end   = min(start + batch_size, len(chunks))
        batch = chunks[start:end]

        logger.info(
            f"  Batch {batch_idx + 1}/{n_batches} : "
            f"chunks {start}–{end-1} ({len(batch)} chunks)"
        )

        if vectorstore is None:
            # Premier batch : crée la collection avec le client existant
            vectorstore = Chroma.from_documents(
                documents        = batch,
                embedding        = embedding_model,
                collection_name  = collection_name,
                client           = client,
                collection_metadata = {"hnsw:space": "cosine"},
            )
        else:
            # Batches suivants : ajoute à la collection existante
            vectorstore.add_documents(batch)

    t_total = time.perf_counter() - t_start

    # Rapport post-indexation
    n_indexed = vectorstore._collection.count()
    index_size_mb = _get_dir_size_mb(persist_dir)

    logger.info(
        f"Indexation terminée en {t_total:.1f}s | "
        f"{n_indexed:,} vecteurs | {index_size_mb:.1f} MB sur disque"
    )
    _print_index_report(
        collection_name = collection_name,
        model_name      = model_name,
        n_chunks        = len(chunks),
        n_indexed       = n_indexed,
        t_total         = t_total,
        index_size_mb   = index_size_mb,
        persist_dir     = persist_dir,
    )

    return vectorstore


# ── Chargement de l'index ─────────────────────────────────────────────────────

def load_chroma_index(
    model_name: str,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> Chroma:
    """
    Charge une collection ChromaDB persistante existante.

    Paramètres :
        model_name      : modèle d'embedding utilisé lors de la construction
        persist_dir     : répertoire de persistence
        collection_name : nom de la collection

    Retourne :
        Chroma vectorstore LangChain

    Raises :
        FileNotFoundError si le répertoire n'existe pas.
        ValueError si la collection n'existe pas.
    """
    persist_dir = Path(persist_dir)
    if not persist_dir.exists():
        raise FileNotFoundError(
            f"Répertoire ChromaDB introuvable : {persist_dir}\n"
            f"Lancez d'abord : python scripts/run_indexing.py"
        )

    embedding_model = get_embedding_model(model_name)

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    existing = [c.name for c in client.list_collections()]
    if collection_name not in existing:
        raise ValueError(
            f"Collection '{collection_name}' introuvable dans {persist_dir}.\n"
            f"Collections disponibles : {existing}"
        )

    vectorstore = Chroma(
        client          = client,
        collection_name = collection_name,
        embedding_function = embedding_model,
    )

    n = vectorstore._collection.count()
    logger.info(
        f"Index chargé : '{collection_name}' | {n:,} vecteurs | modèle={model_name}"
    )
    return vectorstore


# ── Utilitaires ───────────────────────────────────────────────────────────────

def _get_dir_size_mb(path: Path) -> float:
    """Calcule la taille totale d'un répertoire en MB."""
    total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    return total / 1_000_000


def _print_index_report(
    collection_name: str,
    model_name: str,
    n_chunks: int,
    n_indexed: int,
    t_total: float,
    index_size_mb: float,
    persist_dir: Path,
) -> None:
    """Affiche le rapport d'indexation."""
    print("\n" + "=" * 60)
    print("RAPPORT INDEXATION ChromaDB")
    print("=" * 60)
    print(f"Collection       : {collection_name}")
    print(f"Modèle embedding : {model_name}")
    print(f"Chunks soumis    : {n_chunks:>8,}")
    print(f"Vecteurs indexés : {n_indexed:>8,}")
    print(f"Temps total      : {t_total:>8.1f}s")
    print(f"Vitesse          : {n_chunks/t_total:>8.0f} chunks/s")
    print(f"Taille sur disque: {index_size_mb:>8.1f} MB")
    print(f"Persist dir      : {persist_dir}")
    print("=" * 60 + "\n")


def index_exists(
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> bool:
    """Vérifie si une collection ChromaDB persistante existe."""
    persist_dir = Path(persist_dir)
    if not persist_dir.exists():
        return False
    try:
        client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        existing = [c.name for c in client.list_collections()]
        return collection_name in existing
    except Exception:
        return False
