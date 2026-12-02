"""
scripts/evaluate_generation.py – Évaluation answer_in_context_rate sur val set.

Métriques calculées :
    answer_in_context_rate  : proportion de réponses générées contenant un extrait
                              du chunk gold (substring match, même méthode que recall@k)
    refusal_rate            : proportion de réponses où le LLM refuse de répondre
    avg_top_score           : score cosinus moyen du meilleur chunk retourné

Concept : recall@k vs answer_in_context_rate
─────────────────────────────────────────────
recall@k (retrieval)        : le bon chunk est-il dans le top-k ?
answer_in_context_rate (gen): la réponse générée contient-elle un extrait du gold ?

Les deux métriques sont complémentaires.
recall@5 = 0.633 → plafond théorique pour answer_in_context_rate :
  si le bon chunk n'est pas dans le top-5, le LLM ne peut pas citer ce qu'il n'a pas.

Usage :
    # Évaluation sur 20 paires (rapide, ~5 min)
    python scripts/evaluate_generation.py --sample 20

    # Évaluation complète sur 150 paires (~30-45 min selon rate limits Groq)
    python scripts/evaluate_generation.py

    # Avec seed différent pour la reproductibilité
    python scripts/evaluate_generation.py --sample 30 --seed 123

Sortie :
    data/processed/generation_report.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Racine du projet dans le path Python
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.rag_pipeline import RAGPipeline  # noqa: E402


# ── Paramètres ────────────────────────────────────────────────────────────────

DEFAULT_SAMPLE     = None   # None = val set complet (150 paires)
DEFAULT_SEED       = 42
INTER_CALL_SLEEP   = 1.5    # secondes entre chaque appel Groq (rate limit ~6k tok/min)
OUTPUT_PATH        = ROOT / "data" / "processed" / "generation_report.json"
VAL_SET_PATH       = ROOT / "data" / "eval" / "val_set.json"


# ── Détection answer_in_context ────────────────────────────────────────────────

def _contains_answer(generated: str, gold: str) -> bool:
    """
    Vérifie si la réponse générée contient un extrait du gold answer.

    Stratégie identique à compute_recall_chroma() (Phase 4) :
      - Normalisation espace/casse
      - Substring match sur le gold complet
      - Si gold > 40 chars : match sur les 40 premiers chars (robustesse)
      - Si gold > 20 chars : match sur les 20 premiers chars (fallback)

    Cette méthode est intentionnellement permissive : elle donne le bénéfice
    du doute au LLM. Une réponse qui cite partiellement le gold est comptée
    comme correcte.

    Paramètres :
        generated : réponse brute du LLM
        gold      : réponse attendue (expected_answer)

    Retourne :
        bool – True si la réponse contient un extrait du gold.
    """
    if not generated or not gold:
        return False

    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    gen_n  = norm(generated)
    gold_n = norm(gold)

    if gold_n in gen_n:
        return True
    if len(gold_n) >= 40 and gold_n[:40] in gen_n:
        return True
    if len(gold_n) >= 20 and gold_n[:20] in gen_n:
        return True
    return False


# ── Chargement et échantillonnage ─────────────────────────────────────────────

def load_val_set(path: Path, sample: int | None, seed: int) -> list[dict]:
    """
    Charge val_set.json et applique un échantillonnage aléatoire reproductible.

    Paramètres :
        path   : chemin vers val_set.json
        sample : nombre de paires à évaluer (None = toutes)
        seed   : graine pour la reproductibilité

    Retourne :
        list[dict] – paires {question, expected_answer, source_title, clause_category}
    """
    import random

    with open(path, encoding="utf-8") as f:
        val_set = json.load(f)

    # Filtrer les paires sans réponse attendue
    val_set = [p for p in val_set if p.get("expected_answer", "").strip()]

    if sample is not None and sample < len(val_set):
        random.seed(seed)
        val_set = random.sample(val_set, sample)

    return val_set


# ── Évaluation principale ─────────────────────────────────────────────────────

def evaluate(
    pipeline: RAGPipeline,
    val_set:  list[dict],
    verbose:  bool = True,
) -> dict:
    """
    Évalue le pipeline RAG sur val_set et retourne le rapport complet.

    Pour chaque paire :
      1. Appelle pipeline.answer() avec title_filter=source_title
      2. Vérifie si la réponse contient un extrait du gold
      3. Enregistre les métriques

    Respect du rate limit Groq :
      - sleep(INTER_CALL_SLEEP) entre chaque appel
      - Les erreurs individuelles sont loggées et comptées, pas bloquantes

    Paramètres :
        pipeline : instance RAGPipeline configurée
        val_set  : paires à évaluer
        verbose  : afficher la progression en temps réel

    Retourne :
        dict avec :
            n_total             : nb paires évaluées
            n_answered          : nb réponses (non-refus)
            n_refused           : nb refus
            n_in_context        : nb réponses contenant un extrait du gold
            n_errors            : nb appels en erreur
            answer_in_context_rate : n_in_context / n_total
            refusal_rate           : n_refused / n_total
            avg_top_score          : score cosinus moyen du meilleur chunk
            per_category           : métriques par clause_category
            per_pair               : détail de chaque paire (pour audit)
    """
    n_total      = len(val_set)
    n_refused    = 0
    n_in_context = 0
    n_errors     = 0
    top_scores   = []

    per_category: dict[str, dict] = {}
    per_pair:     list[dict]      = []

    SEPARATOR = "-" * 60

    if verbose:
        print(f"\nÉvaluation sur {n_total} paires | sleep={INTER_CALL_SLEEP}s/appel")
        print(SEPARATOR)

    for i, pair in enumerate(val_set):
        question   = pair.get("question", "")
        gold       = pair.get("expected_answer", "")
        title      = pair.get("source_title", "")
        category   = pair.get("clause_category", "Unknown")

        try:
            result = pipeline.answer(
                question     = question,
                title_filter = title,
            )

            answer    = result["answer"]
            refused   = result["refused"]
            top_score = result["top_score"]

            in_context = _contains_answer(answer, gold) if not refused else False

            # Accumulation métriques globales
            if refused:
                n_refused += 1
            if in_context:
                n_in_context += 1
            top_scores.append(top_score)

            # Métriques par catégorie
            if category not in per_category:
                per_category[category] = {
                    "n": 0, "refused": 0, "in_context": 0
                }
            per_category[category]["n"]          += 1
            per_category[category]["refused"]    += (1 if refused else 0)
            per_category[category]["in_context"] += (1 if in_context else 0)

            # Détail de la paire
            per_pair.append({
                "index":      i,
                "question":   question[:120],
                "gold":       gold[:120],
                "answer":     answer[:200],
                "source":     title,
                "category":   category,
                "top_score":  top_score,
                "refused":    refused,
                "in_context": in_context,
            })

            # Affichage temps réel
            if verbose:
                running_rate = n_in_context / (i + 1 - n_errors)
                status = "✓" if in_context else ("↷" if refused else "✗")
                print(
                    f"[{i+1:>3}/{n_total}] {status} "
                    f"score={top_score:.3f} | "
                    f"rate={running_rate:.3f} | "
                    f"{category[:30]}"
                )

        except Exception as e:
            n_errors += 1
            print(f"[{i+1:>3}/{n_total}] ERREUR : {e}")
            per_pair.append({
                "index":      i,
                "question":   question[:120],
                "gold":       gold[:120],
                "answer":     f"ERROR: {e}",
                "source":     title,
                "category":   category,
                "top_score":  0.0,
                "refused":    False,
                "in_context": False,
                "error":      str(e),
            })

        # Rate limit Groq : pause inter-appel
        if i < n_total - 1:
            time.sleep(INTER_CALL_SLEEP)

    # ── Calcul des métriques finales ──────────────────────────────────────────
    n_evaluated = n_total - n_errors
    n_answered  = n_evaluated - n_refused

    answer_in_context_rate = n_in_context / n_evaluated if n_evaluated > 0 else 0.0
    refusal_rate           = n_refused    / n_evaluated if n_evaluated > 0 else 0.0
    avg_top_score          = sum(top_scores) / len(top_scores) if top_scores else 0.0

    # Métriques par catégorie (taux de succès)
    for cat, stats in per_category.items():
        n = stats["n"]
        per_category[cat]["answer_in_context_rate"] = (
            stats["in_context"] / n if n > 0 else 0.0
        )
        per_category[cat]["refusal_rate"] = (
            stats["refused"] / n if n > 0 else 0.0
        )

    return {
        "n_total":                n_total,
        "n_evaluated":            n_evaluated,
        "n_answered":             n_answered,
        "n_refused":              n_refused,
        "n_in_context":           n_in_context,
        "n_errors":               n_errors,
        "answer_in_context_rate": round(answer_in_context_rate, 4),
        "refusal_rate":           round(refusal_rate, 4),
        "avg_top_score":          round(avg_top_score, 4),
        "per_category":           per_category,
        "per_pair":               per_pair,
    }


# ── Affichage du rapport final ────────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Affiche un résumé lisible du rapport d'évaluation."""
    SEP = "=" * 60
    print(f"\n{SEP}")
    print("RAPPORT PHASE 5 – GÉNÉRATION RAG")
    print(SEP)
    print(f"Paires évaluées      : {report['n_evaluated']} / {report['n_total']}")
    print(f"Réponses générées    : {report['n_answered']}")
    print(f"Refus LLM            : {report['n_refused']}")
    print(f"Erreurs API          : {report['n_errors']}")
    print()
    print(f"answer_in_context_rate : {report['answer_in_context_rate']:.1%}")
    print(f"refusal_rate           : {report['refusal_rate']:.1%}")
    print(f"avg_top_score          : {report['avg_top_score']:.4f}")
    print()

    # Objectifs Phase 5
    print("OBJECTIFS PHASE 5 :")
    aicr = report["answer_in_context_rate"]
    rr   = report["refusal_rate"]
    print(f"  answer_in_context_rate ≥ 80% : {'✓' if aicr >= 0.80 else f'✗ ({aicr:.1%})'}")
    print(f"  refusal_rate (global)        :   {rr:.1%}")

    # Top 5 catégories par answer_in_context_rate
    cats = report.get("per_category", {})
    if cats:
        print()
        print("TOP CATÉGORIES (answer_in_context_rate) :")
        sorted_cats = sorted(
            cats.items(),
            key=lambda x: x[1].get("answer_in_context_rate", 0),
            reverse=True,
        )
        for cat, stats in sorted_cats[:5]:
            print(
                f"  {cat[:35]:<35} : "
                f"{stats.get('answer_in_context_rate', 0):.1%} "
                f"(n={stats['n']})"
            )

    print(f"\nRapport sauvegardé : {OUTPUT_PATH}")
    print(SEP)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évaluation answer_in_context_rate sur le val set CUAD"
    )
    parser.add_argument(
        "--sample", type=int, default=DEFAULT_SAMPLE,
        help="Nb de paires à évaluer (défaut: toutes les 150)"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="Graine aléatoire pour l'échantillonnage (défaut: 42)"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Désactiver l'affichage par paire"
    )
    args = parser.parse_args()

    # ── Chargement ────────────────────────────────────────────────────────────
    val_set = load_val_set(VAL_SET_PATH, sample=args.sample, seed=args.seed)

    print(f"Val set chargé : {len(val_set)} paires")
    print(f"Durée estimée  : ~{len(val_set) * (INTER_CALL_SLEEP + 2):.0f}s "
          f"({len(val_set) * (INTER_CALL_SLEEP + 2) / 60:.1f} min)")

    # ── Pipeline ──────────────────────────────────────────────────────────────
    pipeline = RAGPipeline(
        model_name      = "all-MiniLM-L6-v2",
        collection_name = "cuad_chunks",
        k               = 5,
        llm_model       = "openai/gpt-oss-20b",
        temperature     = 0.0,
        max_tokens      = 1024,
    )

    # ── Évaluation ────────────────────────────────────────────────────────────
    import time as _time
    t0     = _time.perf_counter()
    report = evaluate(pipeline, val_set, verbose=not args.quiet)
    report["eval_time_sec"]   = round(_time.perf_counter() - t0, 1)
    report["sample_size"]     = args.sample
    report["seed"]            = args.seed
    report["model_embedding"] = "all-MiniLM-L6-v2"
    report["model_llm"]       = "openai/gpt-oss-20b"
    report["retrieval_k"]     = 5
    report["baseline_recall5"] = 0.633   # rappel Phase 4

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ── Affichage ─────────────────────────────────────────────────────────────
    print_report(report)


if __name__ == "__main__":
    main()
