# Phase 1 – Données : Résumé complet

> Phase terminée. Toutes les tâches sont validées.

---

## Objectif de la phase

Choisir un dataset open source adapté au cas d'usage (juridique/financier, anglais, avec Q/R de référence), le télécharger, l'explorer et documenter sa qualité.

---

## Décisions prises

### Dataset retenu : CUAD (Contract Understanding Atticus Dataset)

- **Source :** `theatticusproject/cuad-qa` sur HuggingFace
- **Licence :** CC BY 4.0 (libre, commercial OK)
- **Format :** SQuAD-style — chaque exemple contient `{id, title, context, question, answers}`
- **Alternatives écartées :**
  - FiNQA : réponses nécessitant du raisonnement numérique multi-étapes — inadapté au RAG pur
  - EDGAR 10-K : pas de Q/R annotées — évaluation RAGAS impossible sans annotation manuelle

---

## Métriques du corpus (mesurées, pas estimées)

| Métrique | Valeur |
|---|---|
| Total paires Q/R | 26 632 |
| Train / Test | 22 450 / 4 182 |
| Documents uniques | 510 |
| Moy. Q/R par document | 52.2 |
| Paires avec réponse | 12 424 (46.7%) |
| Paires unanswerable | 14 208 (53.3%) |
| Longueur moy. document | 52 563 chars / 13 141 tokens estimés |
| Longueur méd. document | 33 143 chars / 8 286 tokens estimés |
| Document le plus long | 338 211 chars (~84k tokens) |
| Docs > 8 192 tokens | 258 / 510 (50.6%) |
| Doublons exacts | 1 groupe (même contrat, 2 noms) |
| Documents exploitables | 491 / 510 (96.3%) |
| Documents bruyants | 19 / 510 (3.7%) |
| Catégories de clauses | 41 (standardisées par CUAD) |

---

## Implications pour la suite du projet

### Chunking (Phase 3) — priorité haute
50.6% des documents dépassent la fenêtre de contexte d'un LLM (8 192 tokens).
Le chunking n'est pas une optimisation, c'est une **nécessité fonctionnelle**.
Stratégies à tester : RecursiveCharacterTextSplitter avec séparateurs juridiques (`\nSection`, `\nArticle`).

### Évaluation (Phase 8) — baseline disponible
Les 12 424 paires avec réponse annotée forment un gold standard solide pour RAGAS.
Les 14 208 paires unanswerable permettront d'évaluer le refus explicite du système.

### Déduplications à faire en Phase 2
- Supprimer le doublon exact (ADUROBIOTECH consulting agreement)
- Indexer les 510 contextes uniques (pas les 26 632 paires)

---

## Fichiers créés

| Fichier | Description |
|---|---|
| `data/raw/cuad/train.json` | 22 450 paires Q/R (JSONL, 1.4 GB) |
| `data/raw/cuad/test.json` | 4 182 paires Q/R (JSONL, 191 MB) |
| `data/raw/cuad/metadata.json` | Stats du téléchargement + SHA-256 |
| `data/processed/cuad_exploration_summary.json` | Métriques consolidées du notebook |
| `data/processed/cuad_quality_report.txt` | Rapport console sauvegardé |
| `data/processed/doc_length_distribution.png` | Histogrammes longueurs (chars + tokens) |
| `data/processed/text_quality_metrics.png` | Histogrammes métriques qualité |
| `notebooks/01_data_exploration.ipynb` | Notebook d'exploration exécuté |
| `scripts/download_cuad.py` | Script de téléchargement reproductible |
| `scripts/explore_data.py` | Rapport qualité console standalone |

---

## Problèmes rencontrés

| Problème | Solution |
|---|---|
| `theatlas/cuad` introuvable sur HuggingFace | Identifiant corrigé : `theatticusproject/cuad-qa` |
| 449 catégories détectées au lieu de 41 | Parsing d'ID trop générique — les vrais types de clauses sont les 41 définis dans le papier CUAD |

---

## Questions d'entretien — Phase 1

**Q1 — "Pourquoi 53% de vos paires Q/R sont sans réponse ?"**
> Dans CUAD, chaque contrat est interrogé sur 41 types de clauses. Toutes les clauses ne sont pas présentes dans chaque contrat. Les paires unanswerable représentent les clauses absentes — elles sont précieuses pour évaluer la capacité du RAG à refuser de répondre plutôt qu'halluciner.

**Q2 — "Vous avez 510 documents mais 26 632 exemples dans votre dataset — comment expliquez-vous cette différence ?"**
> Le format SQuAD répète le texte complet du contrat (le `context`) pour chaque question. Les 26 632 lignes du fichier JSON ne représentent que 510 contrats uniques. Avant d'indexer dans ChromaDB, on déduplique pour n'ingérer chaque contrat qu'une seule fois.

**Q3 — "Qu'est-ce que l'alpha ratio et pourquoi l'utilisez-vous ?"**
> L'alpha ratio mesure la proportion de caractères alphabétiques dans un texte. Un ratio faible (< 0.60) indique souvent un texte avec beaucoup de tableaux, de numéros de page, ou d'artefacts d'extraction PDF. Sur CUAD, 96.3% des documents passent ce seuil — le corpus est de très bonne qualité, ce qui est attendu puisque le texte a déjà été pré-traité par l'Atticus Project.

**Q4 — "Pourquoi le chunking est-il obligatoire sur ce corpus ?"**
> La longueur moyenne d'un document est 13 141 tokens estimés, et 50.6% des contrats dépassent 8 192 tokens (limite typique d'un LLM). Sans chunking, on ne peut pas passer le document entier au modèle. Et même si on pouvait, on ne veut pas : le RAG consiste à retrouver les passages *pertinents*, pas à donner tout le document. Le chunking est à la fois une contrainte technique et une décision architecturale.

---

*Phase 1 complétée — Prochaine étape : Phase 2 (Ingestion)*
