"""
src/chunking/splitter.py – Découpage des Documents LangChain en chunks.

Concept : RecursiveCharacterTextSplitter (RCTS)
─────────────────────────────────────────────────
Le RCTS descend une cascade de séparateurs par ordre de priorité :
    ["\n\n", "\n", " ", ""]  (défaut)

Pour chaque segment :
  1. Essaie de couper au séparateur le plus fort (ex : \n\n = frontière paragraphe).
  2. Si le morceau résultant dépasse chunk_size, descend au séparateur suivant.
  3. Continue jusqu'à ce que tous les morceaux soient ≤ chunk_size.

Résultat : les coupures respectent les frontières naturelles du texte.
           On ne coupe jamais au milieu d'un mot sauf si absolument nécessaire.

chunk_overlap :
    Les N derniers caractères du chunk précédent sont répétés en début du suivant.
    Préserve le contexte de frontière (crucial pour les clauses juridiques qui
    référencent le paragraphe précédent : "as defined above", "pursuant to Section 3").

Usage :
    from src.chunking.splitter import chunk_documents
    chunks = chunk_documents(docs, chunk_size=512, overlap=50)
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional

from loguru import logger

try:
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as e:
    raise ImportError(
        "Dépendances manquantes. Exécute : pip install langchain-core langchain-text-splitters"
    ) from e


# ── Séparateurs ───────────────────────────────────────────────────────────────

#: Séparateurs par défaut — ordre décroissant de priorité sémantique.
DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", " ", ""]

#: Séparateurs juridiques — ajoutent des frontières spécifiques aux contrats.
#: Priorité : structure d'article/section > paragraphe > ligne > mot.
LEGAL_SEPARATORS: list[str] = [
    "\nARTICLE ",
    "\nSection ",
    "\nSECTION ",
    "\n§",
    "\n\n",
    "\n",
    " ",
    "",
]


# ── Fonction principale ───────────────────────────────────────────────────────

def chunk_documents(
    docs: list[Document],
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[list[str]] = None,
    verbose: bool = True,
) -> list[Document]:
    """
    Découpe une liste de LangChain Documents en chunks.

    Chaque chunk hérite de toutes les métadonnées du document parent et reçoit
    3 champs supplémentaires pour la traçabilité :
        - chunk_index   : position du chunk dans son document parent (0-indexé)
        - chunk_total   : nombre total de chunks du document parent
        - parent_doc_id : doc_id du document parent (= doc_id avant chunking)

    Paramètres :
        docs          : liste de langchain_core.documents.Document
        chunk_size    : taille cible d'un chunk en caractères
        chunk_overlap : overlap entre chunks consécutifs en caractères
        separators    : liste de séparateurs (défaut : DEFAULT_SEPARATORS)
        verbose       : afficher le rapport de chunking

    Retourne :
        Liste de langchain_core.documents.Document (chunks enrichis)

    Exemple :
        chunks = chunk_documents(docs, chunk_size=512, chunk_overlap=50)
        # → Document(page_content="...", metadata={..., chunk_index=0, chunk_total=12})
    """
    if not docs:
        logger.warning("chunk_documents : liste de documents vide, retour []")
        return []

    if separators is None:
        separators = DEFAULT_SEPARATORS

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        # keep_separator=True : préserve le séparateur dans le chunk (utile pour
        # les séparateurs sémantiques comme "\nSection " → la section garde son titre)
        keep_separator=True,
        # length_function=len : mesure en caractères (cohérent avec char_count)
        length_function=len,
    )

    all_chunks: list[Document] = []

    for doc in docs:
        # Découpage du document en sous-textes
        raw_chunks = splitter.split_text(doc.page_content)
        n_chunks = len(raw_chunks)

        for idx, chunk_text in enumerate(raw_chunks):
            # Héritage des métadonnées parent + enrichissement
            chunk_metadata = {
                **doc.metadata,                          # title, doc_id, source, split, ...
                "chunk_index":   idx,                    # position dans le doc (0-indexé)
                "chunk_total":   n_chunks,               # nb chunks du doc parent
                "parent_doc_id": doc.metadata["doc_id"], # traçabilité doc → chunk
                "chunk_size_cfg": chunk_size,            # config utilisée (utile pour debug)
            }
            # Mise à jour du char_count et token_count_est pour ce chunk
            chunk_metadata["char_count"]      = len(chunk_text)
            chunk_metadata["token_count_est"] = len(chunk_text) // 4

            all_chunks.append(Document(
                page_content=chunk_text,
                metadata=chunk_metadata,
            ))

    if verbose:
        _print_chunking_report(all_chunks, chunk_size, chunk_overlap, separators)

    logger.info(
        f"chunk_documents : {len(docs)} docs → {len(all_chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return all_chunks


# ── Rapport ───────────────────────────────────────────────────────────────────

def _print_chunking_report(
    chunks: list[Document],
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
) -> None:
    """Affiche les statistiques de chunking."""
    lengths = [len(c.page_content) for c in chunks]
    n = len(lengths)

    if n == 0:
        print("Aucun chunk produit.")
        return

    avg_len  = sum(lengths) / n
    min_len  = min(lengths)
    max_len  = max(lengths)

    # Distribution en percentiles
    lengths_sorted = sorted(lengths)
    p25 = lengths_sorted[n // 4]
    p50 = lengths_sorted[n // 2]
    p75 = lengths_sorted[3 * n // 4]

    # Docs parents
    parent_ids  = set(c.metadata["parent_doc_id"] for c in chunks)
    n_docs       = len(parent_ids)
    chunks_per_doc = Counter(c.metadata["parent_doc_id"] for c in chunks)
    avg_per_doc  = n / n_docs if n_docs else 0
    max_per_doc  = max(chunks_per_doc.values()) if chunks_per_doc else 0
    min_per_doc  = min(chunks_per_doc.values()) if chunks_per_doc else 0

    # Chunks < chunk_size/4 (très petits → potentiellement du bruit)
    n_tiny = sum(1 for l in lengths if l < chunk_size // 4)

    sep_display = repr(separators[:4]) + ("…" if len(separators) > 4 else "")

    print("\n" + "=" * 60)
    print("RAPPORT CHUNKING")
    print("=" * 60)
    print(f"Configuration :")
    print(f"  chunk_size       : {chunk_size}")
    print(f"  chunk_overlap    : {chunk_overlap}")
    print(f"  séparateurs      : {sep_display}")
    print(f"\nDocuments traités : {n_docs}")
    print(f"Chunks produits   : {n:>7,}")
    print(f"\nTaille des chunks (chars) :")
    print(f"  Moyenne          : {avg_len:>8.1f}")
    print(f"  Min              : {min_len:>8,}")
    print(f"  Max              : {max_len:>8,}")
    print(f"  P25              : {p25:>8,}")
    print(f"  Médiane (P50)    : {p50:>8,}")
    print(f"  P75              : {p75:>8,}")
    print(f"  Chunks < {chunk_size//4} chars  : {n_tiny:>5} ({100*n_tiny/n:.1f}% — potentiellement du bruit)")
    print(f"\nChunks par document :")
    print(f"  Moyenne          : {avg_per_doc:>8.1f}")
    print(f"  Min              : {min_per_doc:>8,}")
    print(f"  Max              : {max_per_doc:>8,}")
    print("=" * 60 + "\n")
