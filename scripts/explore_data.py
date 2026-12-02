"""
explore_data.py – Rapport de qualité du corpus CUAD en console

Usage :
    python scripts/explore_data.py

Sortie :
    Rapport structuré dans la console
    data/processed/cuad_quality_report.txt  ← copie texte du rapport
"""

import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np

# ── Chemins ───────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data" / "raw" / "cuad"
OUT_DIR    = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT_DIR / "cuad_quality_report.txt"

CHARS_PER_TOKEN = 4.0   # heuristique BPE anglais
LLM_CONTEXT_LIMIT = 8192  # tokens


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_quality(text: str) -> dict:
    """Heuristiques de qualité sur un texte extrait de PDF."""
    n_chars = len(text)
    n_words = len(text.split())
    alpha_ratio     = sum(c.isalpha() for c in text) / max(n_chars, 1)
    lines           = text.split("\n")
    short_lines     = sum(1 for l in lines if 0 < len(l.strip()) < 5)
    short_ratio     = short_lines / max(len(lines), 1)
    non_ascii       = sum(1 for c in text if ord(c) > 127)
    non_ascii_ratio = non_ascii / max(n_chars, 1)
    exploitable = (
        n_words >= 50
        and alpha_ratio >= 0.60
        and short_ratio <= 0.30
        and non_ascii_ratio <= 0.05
    )
    return {
        "n_chars":         n_chars,
        "n_words":         n_words,
        "alpha_ratio":     alpha_ratio,
        "short_ratio":     short_ratio,
        "non_ascii_ratio": non_ascii_ratio,
        "exploitable":     exploitable,
    }


def section(title: str, width: int = 60) -> str:
    return f"\n{'─' * width}\n  {title}\n{'─' * width}"


def fmt(label: str, value, width: int = 38) -> str:
    return f"  {label:<{width}}: {value}"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    lines_out: list[str] = []

    def p(s: str = ""):
        print(s)
        lines_out.append(s)

    p("=" * 60)
    p("  CUAD – RAPPORT DE QUALITÉ DU CORPUS")
    p("=" * 60)

    # ── 1. Chargement ─────────────────────────────────────────────────────────
    p(section("1. Chargement des données"))
    train = load_jsonl(DATA_DIR / "train.json")
    test  = load_jsonl(DATA_DIR / "test.json")
    all_records = train + test
    p(fmt("Train Q/R pairs", f"{len(train):,}"))
    p(fmt("Test  Q/R pairs", f"{len(test):,}"))
    p(fmt("Total Q/R pairs", f"{len(all_records):,}"))

    # ── 2. Documents uniques ──────────────────────────────────────────────────
    p(section("2. Documents uniques"))
    docs: dict[str, str] = {}
    for r in all_records:
        if r["title"] not in docs:
            docs[r["title"]] = r["context"]

    qa_per_doc = Counter(r["title"] for r in all_records)
    p(fmt("Documents uniques", len(docs)))
    p(fmt("Moy. Q/R par document", f"{len(all_records)/len(docs):.1f}"))
    p(fmt("Min Q/R par document", min(qa_per_doc.values())))
    p(fmt("Max Q/R par document", max(qa_per_doc.values())))

    # ── 3. Réponses annotées ──────────────────────────────────────────────────
    p(section("3. Réponses annotées"))
    answered   = [r for r in all_records if r["answers"]["text"]]
    unanswered = [r for r in all_records if not r["answers"]["text"]]
    p(fmt("Avec réponse",    f"{len(answered):,}  ({100*len(answered)/len(all_records):.1f}%)"))
    p(fmt("Sans réponse (unanswerable)", f"{len(unanswered):,}  ({100*len(unanswered)/len(all_records):.1f}%)"))
    p(fmt("→ Utilisables pour refus explicite RAG", len(unanswered)))
    if answered:
        ans_lens = [len(r["answers"]["text"][0]) for r in answered]
        p(fmt("Moy. longueur réponse (chars)", f"{np.mean(ans_lens):.0f}"))
        p(fmt("Max longueur réponse (chars)",  np.max(ans_lens)))

    # ── 4. Longueur des documents ─────────────────────────────────────────────
    p(section("4. Longueur des documents"))
    lengths_c = [len(ctx) for ctx in docs.values()]
    lengths_t = [l / CHARS_PER_TOKEN for l in lengths_c]
    p(fmt("Moy. longueur (chars)",  f"{np.mean(lengths_c):,.0f}"))
    p(fmt("Méd. longueur (chars)",  f"{np.median(lengths_c):,.0f}"))
    p(fmt("Min longueur (chars)",   f"{np.min(lengths_c):,.0f}"))
    p(fmt("Max longueur (chars)",   f"{np.max(lengths_c):,.0f}"))
    p(fmt("Moy. longueur (tokens)", f"{np.mean(lengths_t):,.0f}"))
    p(fmt("Méd. longueur (tokens)", f"{np.median(lengths_t):,.0f}"))
    over_limit = sum(1 for t in lengths_t if t > LLM_CONTEXT_LIMIT)
    p(fmt(f"Docs > {LLM_CONTEXT_LIMIT} tokens (hors ctx LLM)",
          f"{over_limit} / {len(docs)}  ({100*over_limit/len(docs):.1f}%)"))
    p(fmt("→ Chunking obligatoire pour ces docs", over_limit))

    # ── 5. Détection de doublons ──────────────────────────────────────────────
    p(section("5. Détection de doublons"))
    hashes = {}
    for title, ctx in docs.items():
        h = sha256_text(ctx)
        hashes.setdefault(h, []).append(title)
    exact_dupes = {h: t for h, t in hashes.items() if len(t) > 1}
    p(fmt("Hashes distincts", len(hashes)))
    p(fmt("Groupes de doublons exacts", len(exact_dupes)))
    if exact_dupes:
        p("  Doublons détectés :")
        for h, titles in list(exact_dupes.items())[:3]:
            p(f"    {h[:12]}… → {titles}")
    else:
        p("  ✓ Aucun doublon exact détecté")

    ids = [r["id"] for r in all_records]
    id_dups = {id_: cnt for id_, cnt in Counter(ids).items() if cnt > 1}
    p(fmt("Q/R avec ID dupliqué", len(id_dups) if id_dups else "0  ✓"))

    # ── 6. Qualité du texte ───────────────────────────────────────────────────
    p(section("6. Qualité du texte"))
    quality_results = {t: text_quality(ctx) for t, ctx in docs.items()}

    exploitable_count = sum(1 for q in quality_results.values() if q["exploitable"])
    noisy_count       = len(quality_results) - exploitable_count

    alpha_vals     = [q["alpha_ratio"]     for q in quality_results.values()]
    short_vals     = [q["short_ratio"]     for q in quality_results.values()]
    nonascii_vals  = [q["non_ascii_ratio"] for q in quality_results.values()]

    p(fmt("Documents analysés",    len(quality_results)))
    p(fmt("Documents exploitables", f"{exploitable_count}  ({100*exploitable_count/len(quality_results):.1f}%)"))
    p(fmt("Documents bruyants",     f"{noisy_count}  ({100*noisy_count/len(quality_results):.1f}%)"))
    p("")
    p(fmt("Moy. alpha ratio     (cible ≥ 0.60)", f"{np.mean(alpha_vals):.3f}"))
    p(fmt("Moy. short-line ratio(cible ≤ 0.30)", f"{np.mean(short_vals):.3f}"))
    p(fmt("Moy. non-ASCII ratio (cible ≤ 0.05)", f"{np.mean(nonascii_vals):.4f}"))

    noisy_docs = [(t, q) for t, q in quality_results.items() if not q["exploitable"]]
    if noisy_docs:
        p(f"\n  Documents bruyants ({len(noisy_docs)}) :")
        for title, q in noisy_docs[:5]:
            p(f"    [{title[:50]}]")
            p(f"      alpha={q['alpha_ratio']:.2f}  short={q['short_ratio']:.2f}  "
              f"non_ascii={q['non_ascii_ratio']:.3f}  words={q['n_words']}")

    # ── 7. Résumé final ───────────────────────────────────────────────────────
    p("\n" + "=" * 60)
    p("  VERDICT GLOBAL")
    p("=" * 60)
    p(fmt("Qualité texte",        f"{100*exploitable_count/len(quality_results):.1f}% exploitable"))
    p(fmt("Doublons",             "Propre" if not exact_dupes else f"{len(exact_dupes)} groupes à traiter"))
    p(fmt("Besoin de chunking",   f"Oui — {over_limit}/{len(docs)} docs dépassent {LLM_CONTEXT_LIMIT} tokens"))
    p(fmt("Paires unanswerable",  f"{len(unanswered):,} → utiles pour évaluation refus"))
    p("")
    p("  ACTIONS RECOMMANDÉES POUR PHASE 2 (Ingestion) :")
    p("    1. Dédupliquer les 510 contextes uniques avant indexation")
    p("    2. Chunker les documents > 512 tokens (Phase 3)")
    p("    3. Conserver les paires unanswerable pour val set")
    p("=" * 60)

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out))
    print(f"\nRapport sauvegardé → {REPORT_PATH}")


if __name__ == "__main__":
    main()
