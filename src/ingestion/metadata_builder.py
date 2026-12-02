"""
metadata_builder.py – Enrichissement des métadonnées pour chaque document CUAD.

Concept :
    Dans un RAG juridique, les métadonnées sont critiques pour 3 raisons :
    1. Citation    : title + doc_id permettent de citer la source exacte.
    2. Filtrage    : contract_type, year permettent des requêtes ciblées
                     ("clauses de licence signées après 2015 seulement").
    3. Traçabilité : doc_id stable (hash des 500 premiers chars) permet de
                     retrouver le document même si le texte est modifié en aval.

    Les métadonnées sont calculées UNE SEULE FOIS à l'ingestion.
    Les recalculer à chaque requête serait coûteux et inutile.

Champs produits :
    title            str   – nom du contrat (depuis CUAD)
    doc_id           str   – SHA-256 des 500 premiers chars du context nettoyé
    source           str   – "CUAD" (toujours)
    split            str   – "train" ou "test"
    char_count       int   – longueur après nettoyage
    token_count_est  int   – estimation tokens (chars // 4)
    contract_type    str   – type heuristique extrait du titre
    year             str   – année extraite du titre si présente (YYYY)
    is_long_doc      bool  – True si token_count_est > 8192
"""

import re
import hashlib
from loguru import logger


# ── Constantes ───────────────────────────────────────────────────────────────

TOKEN_THRESHOLD = 8192  # seuil is_long_doc

# Types de contrats CUAD (ordre de priorité : plus spécifique d'abord)
_CONTRACT_TYPES = [
    "LICENSE",
    "SUBLICENSE",
    "FRANCHISE",
    "DISTRIBUTION",
    "SUPPLY",
    "MANUFACTURING",
    "DEVELOPMENT",
    "CONSULTING",
    "SERVICES",
    "SERVICE",
    "MAINTENANCE",
    "SUPPORT",
    "PARTNERSHIP",
    "JOINT VENTURE",
    "COLLABORATION",
    "RESEARCH",
    "SPONSORSHIP",
    "ADVERTISING",
    "MARKETING",
    "AGENCY",
    "RESELLER",
    "OUTSOURCING",
    "STAFFING",
    "EMPLOYMENT",
    "SUBSCRIPTION",
    "MASTER",
    "MANAGEMENT",
    "OPERATING",
    "PURCHASE",
    "SALES",
    "LEASE",
    "RENTAL",
    "LOAN",
    "CREDIT",
    "INVESTMENT",
    "INDEMNIFICATION",
    "SETTLEMENT",
    "CONFIDENTIALITY",
    "NDA",
    "NON-DISCLOSURE",
    "ESCROW",
    "AMENDMENT",
    "ADDENDUM",
    "AGREEMENT",   # catch-all AGREEMENT en dernier
]

# Regex pour l'année : format YYYY dans le titre CUAD (ex: "2015_01_01")
_RE_YEAR = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")


# ── Fonctions utilitaires ────────────────────────────────────────────────────

def _doc_id(context_cleaned: str) -> str:
    """SHA-256 des 500 premiers caractères du context nettoyé."""
    snippet = context_cleaned[:500]
    return hashlib.sha256(snippet.encode("utf-8")).hexdigest()


def _extract_contract_type(title: str) -> str:
    """
    Extrait heuristiquement le type de contrat depuis le titre CUAD.
    Exemple : "BIRCHCOMMUNICATIONS_ServiceAgreement_2003" → "SERVICE"

    Retourne "OTHER" si aucun type reconnu.
    """
    title_upper = title.upper().replace("_", " ").replace("-", " ")

    for contract_type in _CONTRACT_TYPES:
        if contract_type in title_upper:
            return contract_type.replace(" ", "_")  # "JOINT VENTURE" → "JOINT_VENTURE"

    return "OTHER"


def _extract_year(title: str) -> str:
    """
    Extrait l'année depuis le titre CUAD.
    Les titres CUAD contiennent souvent des dates au format YYYY_MM_DD.
    Exemple : "ACMEINC_LicenseAgreement_2018_03_15" → "2018"

    Retourne "" si aucune année trouvée.
    """
    # Remplace les underscores par des espaces pour faciliter la détection
    title_normalized = title.replace("_", " ")
    match = _RE_YEAR.search(title_normalized)
    return match.group(1) if match else ""


# ── Fonction principale ──────────────────────────────────────────────────────

def build_metadata(document: dict) -> dict:
    """
    Construit le dict de métadonnées pour un document nettoyé.

    Paramètre :
        document : dict depuis cleaner.clean_documents()
                   Doit contenir : title, context (nettoyé), source_file

    Retourne :
        dict avec tous les champs de métadonnées documentés en en-tête.
    """
    context = document["context"]
    title   = document.get("title", "")
    split   = document.get("source_file", "")

    char_count      = len(context)
    token_count_est = char_count // 4
    contract_type   = _extract_contract_type(title)
    year            = _extract_year(title)
    is_long_doc     = token_count_est > TOKEN_THRESHOLD

    return {
        "title":           title,
        "doc_id":          _doc_id(context),
        "source":          "CUAD",
        "split":           split,
        "char_count":      char_count,
        "token_count_est": token_count_est,
        "contract_type":   contract_type,
        "year":            year,
        "is_long_doc":     is_long_doc,
    }


def build_metadata_for_all(
    documents: list[dict],
    verbose: bool = True,
) -> list[dict]:
    """
    Applique build_metadata() sur tous les documents.

    Retourne :
        La même liste avec un champ `metadata` ajouté à chaque doc.
    """
    from collections import Counter

    enriched = []
    for doc in documents:
        metadata = build_metadata(doc)
        enriched.append({**doc, "metadata": metadata})

    # ── Rapport ──────────────────────────────────────────────────────────────
    if verbose:
        all_meta = [d["metadata"] for d in enriched]

        type_counts  = Counter(m["contract_type"] for m in all_meta)
        year_counts  = Counter(m["year"] for m in all_meta if m["year"])
        long_docs    = sum(1 for m in all_meta if m["is_long_doc"])
        no_year      = sum(1 for m in all_meta if not m["year"])

        print("\n" + "=" * 60)
        print("RAPPORT MÉTADONNÉES – Tâche 2.3")
        print("=" * 60)
        print(f"Documents enrichis           : {len(enriched):>6}")
        print(f"Documents longs (> 8192 tok) : {long_docs:>6}  ({long_docs/len(enriched)*100:.1f}%)")
        print(f"Sans année détectée          : {no_year:>6}  ({no_year/len(enriched)*100:.1f}%)")

        print(f"\nTop 10 types de contrats :")
        for ctype, count in type_counts.most_common(10):
            bar = "█" * (count // 5)
            print(f"  {ctype:<20} {count:>4}  {bar}")

        print(f"\nTop 10 années :")
        for year, count in year_counts.most_common(10):
            bar = "█" * (count // 2)
            print(f"  {year}  {count:>4}  {bar}")

        print(f"\n5 exemples de métadonnées :")
        import json
        # Prendre des docs variés : 1er, dernier, et 3 du milieu
        indices = [0, len(enriched) // 4, len(enriched) // 2,
                   3 * len(enriched) // 4, len(enriched) - 1]
        for i in indices:
            meta = enriched[i]["metadata"]
            print(f"\n  [{i}] " + json.dumps(meta, indent=6, ensure_ascii=False))

        print("=" * 60 + "\n")

    return enriched


# ── Point d'entrée autonome ──────────────────────────────────────────────────
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.ingestion.extractor import extract_unique_documents
    from src.ingestion.cleaner   import clean_documents

    base = Path(__file__).resolve().parents[2]
    docs    = extract_unique_documents(
        base / "data" / "raw" / "cuad" / "train.json",
        base / "data" / "raw" / "cuad" / "test.json",
        verbose=False,
    )
    cleaned   = clean_documents(docs, verbose=False)
    enriched  = build_metadata_for_all(cleaned)
    print(f"✓ {len(enriched)} documents enrichis avec métadonnées.")
