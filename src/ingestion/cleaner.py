"""
cleaner.py – Nettoyage du texte des contrats CUAD.

Concept :
    Les contrats CUAD sont issus de PDFs OCRisés. Les artefacts dégradent les
    embeddings en deux façons :
    1. Fragmentation sémantique : sauts de ligne excessifs coupent des phrases.
    2. Bruit tokenomique : caractères parasites diluent le signal vectoriel.

    Principe de conservation : on ne supprime JAMAIS de contenu juridique.
    On normalise uniquement la forme, pas le fond.

Ordre des nettoyages (séquentiel, ordre important) :
    1. Suppression des caractères de contrôle (sauf \\n et \\t)
    2. Normalisation des guillemets et tirets typographiques → ASCII
    3. Suppression des numéros de page isolés (lignes = chiffre seul)
    4. Normalisation des espaces multiples et sauts de ligne excessifs
    5. Strip global
"""

import re
import unicodedata
from loguru import logger


# ── Tables de remplacement typographique ────────────────────────────────────

# Guillemets → ASCII double quote "
QUOTE_MAP = {
    "\u2018": "'",   # '  left single quotation mark
    "\u2019": "'",   # '  right single quotation mark
    "\u201a": "'",   # ‚  single low-9 quotation mark
    "\u201b": "'",   # ‛  single high-reversed-9 quotation mark
    "\u201c": '"',   # "  left double quotation mark
    "\u201d": '"',   # "  right double quotation mark
    "\u201e": '"',   # „  double low-9 quotation mark
    "\u201f": '"',   # ‟  double high-reversed-9 quotation mark
    "\u2039": "'",   # ‹  single left-pointing angle quotation mark
    "\u203a": "'",   # ›  single right-pointing angle quotation mark
    "\u00ab": '"',   # «  left-pointing double angle quotation mark
    "\u00bb": '"',   # »  right-pointing double angle quotation mark
}

# Tirets typographiques → ASCII hyphen-minus
DASH_MAP = {
    "\u2013": "-",   # –  en dash
    "\u2014": "-",   # —  em dash
    "\u2015": "-",   # ―  horizontal bar
    "\u2212": "-",   # −  minus sign
    "\u2010": "-",   # ‐  hyphen
    "\u2011": "-",   # ‑  non-breaking hyphen
    "\u2012": "-",   # ‒  figure dash
}

# Espaces typographiques → espace ASCII
SPACE_MAP = {
    "\u00a0": " ",   # non-breaking space
    "\u00ad": "",    # soft hyphen (supprimé)
    "\u200b": "",    # zero-width space (supprimé)
    "\u200c": "",    # zero-width non-joiner (supprimé)
    "\u200d": "",    # zero-width joiner (supprimé)
    "\u2007": " ",   # figure space
    "\u2008": " ",   # punctuation space
    "\u2009": " ",   # thin space
    "\u202f": " ",   # narrow no-break space
    "\u3000": " ",   # ideographic space
}

# Table de traduction globale (quotes + dashes + spaces)
_TRANS_TABLE = str.maketrans({**QUOTE_MAP, **DASH_MAP, **SPACE_MAP})

# Regex compilées
_RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RE_ISOLATED_PAGE_NUM = re.compile(r"^\s*\d{1,4}\s*$", re.MULTILINE)
_RE_MULTI_SPACES = re.compile(r"[ \t]{2,}")
_RE_EXCESSIVE_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """
    Applique la pipeline de nettoyage complète sur un texte.

    Étapes :
        1. Suppression des caractères de contrôle (conserve \\n et \\t)
        2. Normalisation des guillemets/tirets/espaces typographiques → ASCII
        3. Suppression des numéros de page isolés
        4. Normalisation des espaces multiples → 1 espace
        5. Normalisation des sauts de ligne excessifs (> 2) → 2 \\n
        6. Strip global
    """
    # Étape 1 : caractères de contrôle
    text = _RE_CONTROL_CHARS.sub("", text)

    # Étape 2 : typographie → ASCII
    text = text.translate(_TRANS_TABLE)

    # Étape 3 : numéros de page isolés (lignes contenant uniquement un entier)
    text = _RE_ISOLATED_PAGE_NUM.sub("", text)

    # Étape 4 : espaces multiples dans une ligne
    text = _RE_MULTI_SPACES.sub(" ", text)

    # Étape 5 : sauts de ligne excessifs (> 2 → 2)
    text = _RE_EXCESSIVE_NEWLINES.sub("\n\n", text)

    # Étape 6 : strip global
    text = text.strip()

    return text


def clean_documents(
    documents: list[dict],
    verbose: bool = True,
) -> list[dict]:
    """
    Applique clean_text() sur chaque document.

    Paramètre :
        documents : liste de dicts depuis extractor.extract_unique_documents()

    Retourne :
        La même liste avec un champ `context` nettoyé et un champ
        `context_raw_len` (longueur avant nettoyage) ajouté.
    """
    before_lengths = []
    after_lengths = []

    cleaned = []
    for doc in documents:
        raw = doc["context"]
        before_len = len(raw)
        cleaned_text = clean_text(raw)
        after_len = len(cleaned_text)

        before_lengths.append(before_len)
        after_lengths.append(after_len)

        cleaned.append({
            **doc,
            "context_raw_len": before_len,
            "context": cleaned_text,
        })

    # ── Rapport ──────────────────────────────────────────────────────────────
    if verbose:
        avg_before = sum(before_lengths) / len(before_lengths)
        avg_after  = sum(after_lengths)  / len(after_lengths)
        reduction  = (1 - avg_after / avg_before) * 100

        print("\n" + "=" * 60)
        print("RAPPORT DE NETTOYAGE – Tâche 2.2")
        print("=" * 60)
        print(f"Documents traités            : {len(cleaned):>6}")
        print(f"Longueur moyenne avant       : {avg_before:>10,.0f} chars")
        print(f"Longueur moyenne après       : {avg_after:>10,.0f} chars")
        print(f"Réduction moyenne            : {reduction:>9.2f} %")
        print(f"Total corpus avant           : {sum(before_lengths):>10,} chars")
        print(f"Total corpus après           : {sum(after_lengths):>10,} chars")

        # Trouver un doc "propre" (réduction < 1%) et un doc "bruyant" (réduction > 2%)
        deltas = [
            (abs(a - b), b, a, d["title"])
            for d, b, a in zip(cleaned, before_lengths, after_lengths)
        ]
        deltas.sort(key=lambda x: x[0])

        print("\nExemple – document propre (faible réduction) :")
        _, b, a, t = deltas[0]
        print(f"  Titre   : {t[:60]}")
        print(f"  Avant   : {b:,} chars  |  Après : {a:,} chars  |  Δ = {b-a:,}")

        print("\nExemple – document bruyant (forte réduction) :")
        _, b, a, t = deltas[-1]
        print(f"  Titre   : {t[:60]}")
        print(f"  Avant   : {b:,} chars  |  Après : {a:,} chars  |  Δ = {b-a:,}")

        # Aperçu avant/après du doc bruyant (200 premiers chars)
        bruyant = next(d for d in cleaned if d["title"] == t)
        raw_preview = bruyant["context"][:200]
        print(f"\n  Aperçu après nettoyage (200 chars) :\n  {repr(raw_preview)}")

        print("=" * 60 + "\n")

    return cleaned


# ── Point d'entrée autonome ──────────────────────────────────────────────────
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.ingestion.extractor import extract_unique_documents

    base = Path(__file__).resolve().parents[2]
    docs = extract_unique_documents(
        train_path=base / "data" / "raw" / "cuad" / "train.json",
        test_path=base  / "data" / "raw" / "cuad" / "test.json",
        verbose=False,
    )
    cleaned = clean_documents(docs)
    print(f"✓ {len(cleaned)} documents nettoyés.")
