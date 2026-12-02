"""
eval_set_builder.py – Construction du val set et test set pour l'évaluation RAG.

Concept – Gold Standard :
    Le gold standard est l'ensemble de référence qui permet de mesurer objectivement
    les performances du système. Il doit être construit AVANT d'entraîner ou tuner
    quoi que ce soit, pour éviter deux biais :

    1. Biais de sélection : choisir les questions APRÈS avoir vu les résultats
       conduit à sélectionner inconsciemment les cas favorables au système.
    2. Data leakage : si le test set influence les décisions de conception,
       les métriques finales sont optimistes et non généralisables.

    Séparation val / test :
    - Val set  (150 paires) : utilisé librement pour optimiser le pipeline
                               (chunking, retrieval, prompts, DSPy)
    - Test set  (50 paires) : touché UNE SEULE FOIS pour l'évaluation finale.
                               Le contaminer invalide les résultats d'entretien.

Sources :
    - Uniquement les paires answered=True du split "test" de CUAD
    - seed=42 pour reproductibilité
    - Minimum 20 catégories de clauses couvertes (robustesse de l'évaluation)

Format de sortie :
    [{
        "question"        : str,  – question annotée CUAD
        "expected_answer" : str,  – réponse gold (texte extrait du contrat)
        "source_title"    : str,  – titre du contrat source
        "clause_category" : str,  – catégorie de clause (depuis l'ID CUAD)
    }]
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from loguru import logger


# ── Extraction des catégories de clauses depuis les IDs CUAD ─────────────────
# Format ID CUAD : "BIRCHCOMMUNICATIONS_ServiceAgreement_v2__Exhibit10.11_20030101_...__Termination"
# La catégorie est le dernier segment après le double underscore (__)

def _extract_clause_category(qa_id: str) -> str:
    """
    Extrait la catégorie de clause depuis l'ID d'une paire Q/R CUAD.

    Format CUAD : "<title>__<ClauseCategory>"
    Exemple : "ACMEINC_Agreement__Governing Law" → "Governing Law"

    Retourne "Unknown" si le format ne correspond pas.
    """
    if "__" in qa_id:
        parts = qa_id.rsplit("__", 1)
        if len(parts) == 2:
            category = parts[1].strip()
            # Nettoyer les suffixes numériques de déduplication (ex: "Termination_1")
            # En pratique CUAD n'en a pas, mais sécurité
            return category if category else "Unknown"
    return "Unknown"


def _load_answered_pairs(test_path: Path) -> list[dict]:
    """
    Charge les paires Q/R du split test avec réponse annotée (answered=True).
    Format JSONL : {"id": ..., "title": ..., "context": ..., "question": ...,
                    "answers": {"text": [...], "answer_start": [...]}}

    Retourne une liste de dicts :
        {question, expected_answer, source_title, clause_category, qa_id}
    """
    logger.info(f"Chargement de {test_path.name} pour construction du gold standard…")

    pairs = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                qa = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Paire answered uniquement : answers.text non vide
            answers_obj = qa.get("answers", {})
            answer_texts = answers_obj.get("text", [])
            if not answer_texts:
                continue

            expected_answer = answer_texts[0].strip()
            if not expected_answer:
                continue

            qa_id    = qa.get("id", "")
            question = qa.get("question", "").strip()
            title    = qa.get("title", "")
            category = _extract_clause_category(qa_id)

            pairs.append({
                "question":        question,
                "expected_answer": expected_answer,
                "source_title":    title,
                "clause_category": category,
                "qa_id":           qa_id,
            })

    logger.info(f"  → {len(pairs)} paires answered extraites du split test")
    return pairs


def _stratified_sample(
    pairs: list[dict],
    n: int,
    min_categories: int,
    seed: int,
) -> list[dict]:
    """
    Échantillonne n paires en garantissant au moins min_categories catégories.

    Stratégie :
    1. Regrouper par clause_category
    2. Prendre floor(n / n_categories) paires par catégorie (round-robin)
    3. Compléter jusqu'à n avec un tirage aléatoire sur le reste
    4. Si une catégorie a moins de paires que le quota, prendre tout ce qu'elle a

    Cette approche garantit la diversité sans sur-représenter les catégories
    fréquentes (CUAD a 41 catégories, certaines très représentées).
    """
    rng = random.Random(seed)

    # Regrouper par catégorie
    by_category: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_category[p["clause_category"]].append(p)

    categories = sorted(by_category.keys())
    n_cats = len(categories)

    # Quota par catégorie
    quota = max(1, n // n_cats)

    sampled = []
    remaining_pool = []

    for cat in categories:
        cat_pairs = by_category[cat].copy()
        rng.shuffle(cat_pairs)
        taken = cat_pairs[:quota]
        sampled.extend(taken)
        remaining_pool.extend(cat_pairs[quota:])

    # Compléter si on est en dessous de n
    if len(sampled) < n:
        rng.shuffle(remaining_pool)
        needed = n - len(sampled)
        sampled.extend(remaining_pool[:needed])

    # Tronquer si on dépasse (ne devrait pas arriver avec quota=floor)
    rng.shuffle(sampled)
    return sampled[:n]


def build_eval_sets(
    test_path: Path,
    val_output: Path,
    test_output: Path,
    n_total: int = 200,
    n_val: int = 150,
    min_categories: int = 20,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """
    Construit le val set et le test set depuis le split test CUAD.

    Paramètres :
        test_path      : chemin vers data/raw/cuad/test.json
        val_output     : chemin de sortie pour val_set.json
        test_output    : chemin de sortie pour test_set.json
        n_total        : nombre total de paires à échantillonner (défaut 200)
        n_val          : nombre de paires pour le val set (défaut 150)
        min_categories : nombre minimum de catégories à couvrir
        seed           : graine aléatoire (défaut 42)

    Retourne :
        (val_set, test_set) – listes de dicts {question, expected_answer,
                               source_title, clause_category}
    """
    n_test = n_total - n_val  # 50

    # Chargement
    all_answered = _load_answered_pairs(test_path)

    # Vérification de faisabilité
    n_categories = len(set(p["clause_category"] for p in all_answered))
    logger.info(f"  {n_categories} catégories de clauses disponibles, {len(all_answered)} paires answered")

    if len(all_answered) < n_total:
        raise ValueError(
            f"Pas assez de paires answered ({len(all_answered)}) "
            f"pour échantillonner {n_total}."
        )
    if n_categories < min_categories:
        logger.warning(
            f"Seulement {n_categories} catégories disponibles "
            f"(minimum requis : {min_categories})"
        )

    # Échantillonnage stratifié
    sampled = _stratified_sample(all_answered, n_total, min_categories, seed)

    # Validation de la couverture
    covered_categories = set(p["clause_category"] for p in sampled)
    if len(covered_categories) < min_categories:
        logger.warning(
            f"Seulement {len(covered_categories)} catégories couvertes "
            f"(objectif : {min_categories})"
        )

    # Split val / test (déterministe avec seed)
    rng = random.Random(seed + 1)  # seed différent pour le split
    shuffled = sampled.copy()
    rng.shuffle(shuffled)

    val_set  = shuffled[:n_val]
    test_set = shuffled[n_val:n_val + n_test]

    # Nettoyer qa_id des sorties (interne uniquement)
    def _clean(pairs: list[dict]) -> list[dict]:
        return [
            {k: v for k, v in p.items() if k != "qa_id"}
            for p in pairs
        ]

    val_set_clean  = _clean(val_set)
    test_set_clean = _clean(test_set)

    # Sauvegarde
    val_output.parent.mkdir(parents=True, exist_ok=True)
    test_output.parent.mkdir(parents=True, exist_ok=True)

    with open(val_output, "w", encoding="utf-8") as f:
        json.dump(val_set_clean, f, ensure_ascii=False, indent=2)

    with open(test_output, "w", encoding="utf-8") as f:
        json.dump(test_set_clean, f, ensure_ascii=False, indent=2)

    logger.info(f"Val set  sauvegardé → {val_output}  ({len(val_set_clean)} paires)")
    logger.info(f"Test set sauvegardé → {test_output} ({len(test_set_clean)} paires)")

    # ── Rapport ──────────────────────────────────────────────────────────────
    if verbose:
        val_cats  = Counter(p["clause_category"] for p in val_set_clean)
        test_cats = Counter(p["clause_category"] for p in test_set_clean)

        print("\n" + "=" * 60)
        print("RAPPORT EVAL SET BUILDER – Tâche 2.5")
        print("=" * 60)
        print(f"Paires answered disponibles  : {len(all_answered):>6}")
        print(f"Paires échantillonnées       : {n_total:>6}")
        print(f"  → Val set                  : {len(val_set_clean):>6}")
        print(f"  → Test set                 : {len(test_set_clean):>6}")
        print(f"Catégories couvertes (val)   : {len(val_cats):>6}")
        print(f"Catégories couvertes (test)  : {len(len(test_cats)):>6}" if False else
              f"Catégories couvertes (test)  : {len(test_cats):>6}")

        print(f"\nDistribution catégories – Val set ({len(val_cats)} catégories) :")
        for cat, count in sorted(val_cats.items(), key=lambda x: -x[1]):
            bar = "█" * min(count, 20)  # max 20 blocs pour lisibilité
            print(f"  {cat:<35} {count:>3}  {bar}")

        print(f"\n3 exemples du val set :")
        for i, ex in enumerate(val_set_clean[:3]):
            print(f"\n  [{i+1}] Catégorie : {ex['clause_category']}")
            print(f"       Titre    : {ex['source_title'][:55]}")
            print(f"       Question : {ex['question'][:80]}")
            print(f"       Réponse  : {ex['expected_answer'][:80]}")

        print("=" * 60 + "\n")

    return val_set_clean, test_set_clean


def verify_coverage(
    val_set: list[dict],
    documents_path: Path,
) -> None:
    """
    Vérifie que les questions du val set couvrent des documents présents
    dans documents.json.

    Affiche le taux de couverture et les titres manquants éventuels.
    """
    with open(documents_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    doc_titles = {d["metadata"]["title"] for d in docs}
    val_titles = {p["source_title"] for p in val_set}

    covered     = val_titles & doc_titles
    not_covered = val_titles - doc_titles

    print(f"\nVérification couverture val set ↔ documents.json :")
    print(f"  Titres uniques dans val set  : {len(val_titles)}")
    print(f"  Titres couverts par corpus   : {len(covered)}")
    if not_covered:
        print(f"  ⚠ Titres manquants ({len(not_covered)}) :")
        for t in sorted(not_covered):
            print(f"    • {t}")
    else:
        print(f"  ✓ Tous les titres du val set sont présents dans documents.json")


# ── Point d'entrée autonome ───────────────────────────────────────────────────
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    base = Path(__file__).resolve().parents[2]

    val_set, test_set = build_eval_sets(
        test_path   = base / "data" / "raw"  / "cuad" / "test.json",
        val_output  = base / "data" / "eval" / "val_set.json",
        test_output = base / "data" / "eval" / "test_set.json",
    )

    docs_path = base / "data" / "processed" / "documents.json"
    if docs_path.exists():
        verify_coverage(val_set, docs_path)

    print(f"✓ Val set : {len(val_set)} paires | Test set : {len(test_set)} paires")
