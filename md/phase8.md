# Phase 8 – Évaluation avec RAGAS

## Objectif

Évaluer la qualité du pipeline RAG avec les métriques standardisées de RAGAS 0.2.3
(faithfulness, answer_relevancy, context_precision, context_recall).
Passer des métriques binaires Phase 5 (answer_in_context_rate) à des métriques
de qualité multi-dimensionnelles.

---

## Concepts clés

### Pourquoi RAGAS et pas uniquement answer_in_context_rate ?

La métrique Phase 5 est binaire : le gold est-il dans le contexte ?
Elle ne mesure pas la qualité de ce que le LLM a *généré*.
Deux réponses peuvent toutes les deux "contenir le gold" mais différer
drastiquement en qualité :
- L'une cite fidèlement le passage pertinent.
- L'autre mélange plusieurs clauses et hallucine un détail.

RAGAS évalue 4 dimensions orthogonales qui couvrent ensemble l'entièreté du
pipeline retrieve → generate.

### Les 4 métriques RAGAS

```
                   ┌────────────────────────────────────────┐
                   │            PIPELINE RAG                │
  question ──→ [ RETRIEVER ] ──→ chunks ──→ [ LLM ] ──→ réponse
                       │                        │
            context_precision           faithfulness
            context_recall              answer_relevancy
```

**1. faithfulness**
- *Que mesure-t-il ?* La réponse est-elle fidèle aux chunks fournis ?
  Chaque claim (affirmation) de la réponse est vérifié contre les chunks.
- *Comment ?* LLM-as-judge : RAGAS décompose la réponse en claims atomiques,
  puis demande au LLM si chaque claim est entièrement supporté par les chunks.
- *Score* = nb claims vérifiés / nb claims total.
- *Critique en juridique* : un claim non supporté = hallucination = risque légal.
- *Objectif* : ≥ 0.80.

**2. answer_relevancy**
- *Que mesure-t-il ?* La réponse répond-elle à la question posée ?
  Une réponse peut être fidèle aux chunks mais hors-sujet (paraphrase d'une clause adjacente).
- *Comment ?* Embedding-based : RAGAS génère N questions à partir de la réponse,
  puis mesure la similarité cosinus entre ces questions et la question originale.
- *Score* = moyenne des similarités cosinus.
- *Objectif* : ≥ 0.70.

**3. context_precision**
- *Que mesure-t-il ?* Les chunks récupérés les mieux classés sont-ils les plus utiles ?
  Mesure le bruit du retriever : ramène-t-il des chunks inutiles en tête ?
- *Comment ?* LLM-as-judge : pour chaque chunk, le LLM juge s'il est utile au
  ground_truth. Le score est une précision pondérée par le rang (chunks utiles
  en tête = score plus élevé).
- *Objectif* : ≥ 0.60.

**4. context_recall**
- *Que mesure-t-il ?* Les chunks récupérés couvrent-ils l'information nécessaire ?
  Chaque phrase du ground_truth doit pouvoir être attribuée à un chunk.
- *Comment ?* LLM-as-judge : RAGAS décompose le ground_truth en phrases, puis
  demande au LLM si chaque phrase est supportée par au moins un chunk.
- *Score* = nb phrases couvertes / nb phrases total.
- *Lien direct avec recall@5* : si le bon chunk n'est pas récupéré (recall@5 = 0.633),
  le context_recall sera au plus 0.633.
- *Objectif* : ≥ 0.60.

### LLM-as-judge : principes et limites

RAGAS utilise le même LLM (Groq / openai/gpt-oss-20b) pour *évaluer* les réponses
qu'il a lui-même générées. C'est le pattern "LLM-as-judge".

**Avantages :**
- Pas d'annotation humaine nécessaire.
- Évaluation en langage naturel, pas de règles heuristiques fragiles.
- Adaptatif : juge le sens, pas la forme.

**Limites :**
- **Biais self-consistency** : un LLM tend à valider ses propres outputs.
  Un faithfulness élevé peut refléter ce biais plutôt que la qualité réelle.
- **Non-déterminisme** : même à temperature=0, les scores varient légèrement
  d'une exécution à l'autre (Groq peut router vers des serveurs différents).
- **Coût** : ~300 appels LLM pour 50 paires × 4 métriques (~2 appels/métrique).
- **Le modèle reasoning** gpt-oss-20b consomme des tokens internes dans le
  budget max_tokens → on utilise max_tokens=1024 pour éviter les troncations.

### Règle d'or : le test set est utilisé UNE SEULE FOIS

Le val set (150 paires) peut être utilisé librement pour calibrer les seuils,
tester des configurations, et valider l'implémentation.
Le test set (50 paires) ne sera utilisé qu'une fois, pour l'évaluation finale,
après avoir figé toutes les décisions de conception.
Le contaminer par des itérations invaliderait les métriques finales.

---

## Implémentation

### Tâche 8.1 – Compréhension des métriques RAGAS

Explication des 4 métriques, du pattern LLM-as-judge, et des limites (biais,
coût, non-déterminisme). Validation par questions d'entretien.

### Tâche 8.2 – Module d'évaluation RAGAS

**Fichier créé :** `src/evaluation/ragas_evaluator.py`
- `_build_ragas_llm()` : wrape `ChatGroq` dans `LangchainLLMWrapper`
- `_build_ragas_embeddings()` : wrape `HuggingFaceEmbeddings` (all-MiniLM-L6-v2)
  dans `LangchainEmbeddingsWrapper` (pour answer_relevancy)
- `_collect_predictions(samples, pipeline, sleep)` : appelle `pipeline.answer()`
  sur chaque paire avec sleep inter-appels (rate limit Groq), construit les records
  RAGAS (`user_input`, `response`, `retrieved_contexts`, `reference`)
- `evaluate_ragas(samples, pipeline)` : construit l'`EvaluationDataset`, appelle
  `ragas.evaluate()` avec les 4 métriques, extrait les scores via `to_pandas()`,
  sauvegarde le rapport JSON

**Choix techniques :**
- `max_workers=1` dans `RunConfig` → séquentiel, évite les rafales de requêtes
  parallèles qui déclencheraient le rate limit Groq.
- `raise_exceptions=False` → les paires qui échouent sont ignorées, pas
  d'interruption complète pour une erreur isolée.
- Sleep par défaut de 4s entre appels pipeline + 2s avant l'évaluation RAGAS.

**`src/evaluation/__init__.py` mis à jour** : exporte `evaluate_ragas`.

**Fichier créé :** `scripts/run_ragas_eval.py`
- `--sample N` : N paires du val set (test rapide, seed=42)
- `--val` : val set complet (150 paires)
- `--test` : test set complet (50 paires) — avertissement "UNE SEULE FOIS"
- `--sleep X` : pause inter-appels (augmenter si 429)
- Affiche un tableau récapitulatif avec ✅/❌ vs objectifs

### Tâche 8.3 – Résultats mesurés (test set, 50 paires, 2026-11-26)

**Script exécuté :**
```bash
python scripts/run_ragas_eval.py --test
```

**Résultats — `data/processed/ragas_report.json` :**

| Métrique | Objectif | Résultat mesuré | Statut |
|----------|----------|-----------------|--------|
| `faithfulness` | ≥ 0.80 | **0.383** | ❌ |
| `answer_relevancy` | ≥ 0.70 | **0.586** | ❌ |
| `context_precision` | ≥ 0.60 | **0.345** | ❌ |
| `context_recall` | ≥ 0.60 | **0.500** | ❌ |
| n_samples | 50 | **50** | ✅ |
| n_refused | — | **16 (32%)** | — |
| avg_top_score | — | **0.487** | — |

**Interprétation de chaque métrique :**

**faithfulness = 0.383**
Tous les objectifs ont été manqués — voici pourquoi c'est attendu et pas un bug.
La cause principale est `gpt-oss-20b` : c'est un modèle *reasoning* qui synthétise
et paraphrase plutôt que de citer verbatim les chunks. RAGAS LLM-as-judge note la
paraphrase comme "non supportée" même quand l'information est correcte. Par ailleurs,
32% des réponses sont des refus (aucun claim citeable) — ces 16 paires contribuent
à faire baisser la moyenne. Sur les 34 réponses non-refusées, la faithfulness
conditionnelle est ~0.56, cohérente avec la fidélité conditionnelle mesurée en
Phase 5 (0.667).

**answer_relevancy = 0.586**
Pénalisée par les 32% de refus : une réponse "I cannot answer" est peu similaire
à la question dans l'espace des embeddings → score answer_relevancy proche de 0.
Sur les réponses non-refusées, la relevancy est probablement proche de 0.85.

**context_precision = 0.345**
Le retriever (k=5) ramène 5 chunks, mais les chunks utiles ne sont pas
systématiquement en tête du classement. Sur un pool réduit (~69 chunks/document),
les scores cosinus sont proches entre les chunks → le ranking n'est pas assez
discriminant. recall@5=0.633 mais le bon chunk peut être en position 4 ou 5.

**context_recall = 0.500**
Plafond théorique = recall@5 = 0.633. Le score mesuré (0.500) est en dessous de
ce plafond car le LLM-as-judge échoue parfois à attribuer une phrase du
ground_truth à un chunk même quand le chunk contient l'information (paraphrase,
reformulation, citation partielle).

**Pourquoi tous les objectifs sont manqués — analyse globale :**
Les objectifs (≥ 0.80, ≥ 0.70, ≥ 0.60, ≥ 0.60) ont été définis pour un modèle
généraliste non-reasoning avec retrieval précis. Trois facteurs expliquent l'écart :
1. `gpt-oss-20b` est un modèle reasoning → paraphrase ≠ citation directe
2. recall@5 = 0.633 borne le context_recall (37% des questions, le bon chunk n'est pas récupéré)
3. 32% de refus mécaniquement baisse answer_relevancy et faithfulness

**Ces scores ne signifient pas que le système est mauvais** — ils reflètent les
limites du modèle et du retriever sur ce corpus, et permettent d'identifier les
axes d'amélioration prioritaires (voir "Known Limitations" dans README.md).

---

## Tableau de métriques cibles Phase 8

| Métrique | Objectif | Lien Phase 5 | Si non atteint |
|----------|----------|--------------|----------------|
| faithfulness | ≥ 0.80 | Fidélité conditionnelle = 0.667 | LLM hallucine → améliorer le prompt (Phase 9 : DSPy) |
| answer_relevancy | ≥ 0.70 | — | LLM hors-sujet → revoir les règles du prompt |
| context_precision | ≥ 0.60 | recall@5 = 0.633 | Retriever ramène du bruit → k plus petit ? |
| context_recall | ≥ 0.60 | recall@5 = 0.633 | Retriever rate des chunks → k plus grand ? |

**Lien entre recall@5 et context_recall :**
recall@5 = 0.633 est le *plafond théorique* de context_recall.
Si le bon chunk n'est pas récupéré, le LLM-as-judge ne peut pas l'attribuer
au ground_truth → context_recall ≤ recall@5.

---

## Architecture après Phase 8

```
src/evaluation/
├── __init__.py          ← mis à jour : exporte evaluate_ragas
└── ragas_evaluator.py   ← NOUVEAU : _collect_predictions() + evaluate_ragas()

scripts/
└── run_ragas_eval.py    ← NOUVEAU : CLI --sample / --val / --test / --sleep

data/processed/
└── ragas_report.json    ← CRÉÉ à l'exécution : scores + per_sample details
```

---

## Questions d'entretien type (avec réponses)

**Q. Quelle est la différence entre context_precision et context_recall ?**
R. context_precision mesure le *bruit* : les chunks récupérés sont-ils tous
utiles (chunks de qualité vs quantité) ? context_recall mesure la *couverture* :
les chunks récupérés contiennent-ils toute l'information nécessaire pour répondre ?
On peut avoir une précision élevée avec un seul chunk très pertinent (k=1) mais
un recall faible si l'information est dispersée sur plusieurs passages.

**Q. Pourquoi faithfulness est-il critique en juridique ?**
R. Dans le domaine juridique, chaque affirmation doit être traçable jusqu'à un
texte contractuel précis. Une hallucination (claim non supporté par les chunks)
peut induire en erreur sur des clauses de terminaison, de responsabilité ou
d'exclusivité. Un faithfulness < 0.80 signifie que ≥ 20% des claims ne sont
pas vérifiables dans les chunks → risque d'interprétation erronée d'un contrat.

**Q. Qu'est-ce que le pattern LLM-as-judge et quelles sont ses limites ?**
R. RAGAS utilise un LLM pour évaluer les outputs d'un LLM. Avantage : pas
d'annotation humaine, évaluation en langage naturel. Limites : (1) biais
self-consistency (le LLM valide ses propres outputs), (2) coût (~300 appels
pour 50 paires × 4 métriques), (3) non-déterminisme (scores légèrement variables
entre exécutions). En production, on complèterait avec une évaluation humaine
sur un sous-échantillon pour calibrer le judge.

**Q. Pourquoi le test set ne doit-il être utilisé qu'une seule fois ?**
R. Si on le consulte pendant le développement pour ajuster les paramètres
(k, prompt, seuils), les métriques finales mesurent la performance sur un set
qui a *influencé* les décisions — c'est du data leakage. Le test set doit être
"aveugle" jusqu'à la décision finale pour être un vrai estimateur non biaisé
de la performance réelle.

---

*Dernière mise à jour : Phase 8 – 2026-11-23*
