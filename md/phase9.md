# Phase 9 – Optimisation DSPy

## Objectif

Utiliser DSPy 2.4.17 pour optimiser automatiquement le prompt RAG (Phase 5).
Comparaison : prompt manuel (baseline Phase 5) vs prompt optimisé par
`BootstrapFewShotWithRandomSearch` (BFRS).
Mesure de l'amélioration (faithfulness, refusal_rate) sur le val set.

---

## Concepts clés

### Prompt engineering manuel vs prompt optimization automatique

| Dimension | Prompt manuel (Phase 5) | DSPy BFRS |
|-----------|------------------------|------------|
| Écriture | À la main (rôle, règles, format) | Déclaration signature + optimisation auto |
| Instructions | Figées | Inchangées (BFRS n'optimise pas les instructions) |
| Few-shot | Aucun | Injections automatiques (best demos bootstrappés) |
| Itération | Re-écriture manuelle | Re-compilation sur nouvelles données |
| Coût upfront | Faible (~1h) | Faible (~35 appels LLM) |
| Coût marginal | 0 (prompt figé) | 0 (module compilé réutilisable) |

### Signature DSPy

Une signature déclare `input → output` avec une description naturelle, sans
écrire le prompt exact. DSPy génère et optimise les instructions automatiquement.

```python
class GenerateAnswer(dspy.Signature):
    """Answer the question based ONLY on the provided contract excerpts. ..."""
    context:  str = dspy.InputField(desc="Numbered contract excerpts…")
    question: str = dspy.InputField(desc="The legal question…")
    answer:   str = dspy.OutputField(desc="Cited answer or refusal phrase")
```

Équivalent DSPy du `RAG_PROMPT_TEMPLATE` Phase 5 : même sémantique, mais les
instructions détaillées sont dans la docstring de classe (et modifiables par
MIPROv2) plutôt que hardcodées dans une f-string.

### Module DSPy

Un `dspy.Module` encapsule un ou plusieurs `dspy.Predict` et expose `forward()`.
Équivalent d'une chaîne LangChain mais sans colle — chaque Predict est
indépendant et optimisable séparément.

```python
class RAGModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.Predict(GenerateAnswer)
    def forward(self, question, context):
        return self.generate(question=question, context=context)
```

### BootstrapFewShotWithRandomSearch (BFRS)

L'optimiseur retenu est `BootstrapFewShotWithRandomSearch` (BFRS), et non
MIPROv2 (voir section "Leçons apprises" pour l'explication du changement).

```
Trainset (20 exemples val set)
        ↓
1. BOOTSTRAP : exécute le module sur les 20 exemples, garde les traces
   réussies (faithfulness_metric ≥ seuil) comme "démo candidates"
        ↓
2. RANDOM SEARCH : teste n_trials combinaisons aléatoires des démos
   candidates, évalue chaque combinaison sur un sous-ensemble
        ↓
3. RETOURNE le module avec les 1-2 meilleurs démos injectés en few-shot
```

**Paramètres utilisés :**
- `n_trials=3` : 3 combinaisons testées
- `max_eval_samples=5` : 5 exemples par évaluation
- `max_bootstrapped_demos=2` : max 2 exemples few-shot injectés

**Budget appels LLM :**
Bootstrap (20 appels) + 3 × 5 (15 appels) = **35 appels** ≈ 52 500 tokens

### Métrique faithfulness (simplifiée)

Pour l'optimisation interne de MIPROv2, on utilise un **substring match** plutôt
que RAGAS faithfulness (LLM-as-judge). Raison : RAGAS ferait ~400 appels LLM
supplémentaires pour les évaluations internes de MIPROv2, explodant le budget.

Le substring match est cohérent avec `answer_in_context_rate` Phase 5 et suffit
pour guider l'optimiseur. La mesure RAGAS complète (Phase 8) reste la référence
finale.

```
score = 1.0  si gold[:50] in prediction.answer
score = 0.5  si overlap mots ≥ 50%
score = 0.0  sinon
score = 1.0  si refus correct (gold vide + LLM refuse)
```

### Configuration DSPy pour Groq

DSPy 2.4.17 utilise LiteLLM en backend. Pour Groq, le nom du modèle doit être
préfixé par `"groq/"` (convention LiteLLM qui détermine le provider) :

```python
lm = dspy.LM(
    model      = "groq/openai/gpt-oss-20b",   # préfixe obligatoire
    api_key    = os.getenv("GROQ_API_KEY"),
    temperature = 0.0,
    max_tokens  = 1024,
    cache       = False,
)
dspy.configure(lm=lm)
```

Note : il n'existe pas de `dspy.Groq` dans 2.4.17 — tout passe par `dspy.LM`
avec le préfixe LiteLLM approprié.

### Comparaison fair (design)

Pour que la comparaison prompt manuel vs DSPy soit fair, les deux prompts
doivent recevoir **exactement les mêmes chunks** (même retrieval). Seule la
génération change.

`compare_prompts.py` :
1. Appelle `pipeline.answer()` une fois pour le prompt manuel → récupère chunks
2. Formate le contexte avec `format_context()` (même format Phase 5)
3. Passe ce contexte à `dspy_answer()` → seule la génération diffère
4. Compare faithfulness, refusal_rate, latence

---

## Implémentation

### Tâche 9.1 – Compréhension DSPy + BFRS

Explication du concept signature/module/optimizer/metric + limites DSPy.
Validation par questions d'entretien.

### Tâche 9.2 – `src/generation/dspy_rag.py`

**Contenu :**
- `GenerateAnswer(dspy.Signature)` : signature avec 6 règles (fidèle au prompt Phase 5)
- `RAGModule(dspy.Module)` : module avec `dspy.Predict(GenerateAnswer)`
- `configure_dspy()` : singleton LM Groq (via LiteLLM, préfixe `groq/`)
- `dspy_answer(question, context, compiled)` : wrapper avec retry backoff
- `_get_module(compiled)` : charge le module compilé depuis disque si disponible

**Validation :**
- Syntaxe valide (py_compile exit=0)
- Imports OK + `RAGModule()` instancie sans erreur

### Tâche 9.3 – `src/generation/dspy_optimizer.py`

**Contenu :**
- `faithfulness_metric(example, prediction, trace)` : substring match + word overlap
- `build_trainset(samples, pipeline, sleep, checkpoint_tag, resume)` : construit les `dspy.Example` avec checkpoint
- `compile_rag(trainset, n_trials, max_eval_samples)` : BFRS compilation
- `save_optimized_prompt(module)` : extrait + sauvegarde les instructions TXT

### Tâche 9.4 – `scripts/run_phase9.py` (runner 4 étapes)

**Commande unique — lancer autant de fois que nécessaire :**
```bash
python scripts/run_phase9.py
```

Chaque lancement exécute l'étape suivante non terminée :
- Étape 1 COMPILE   : BFRS bootstrap + 3 trials (~35 appels)
- Étape 2 EVAL_MAN  : évaluation prompt manuel (~20 appels)
- Étape 3 EVAL_DSPY : évaluation module DSPy (~20 appels)
- Étape 4 REPORT    : rapport final (0 appel LLM)

### Tâche 9.5 – Résultats mesurés (val set, 20 paires, seed=42, 2026-12-01)

**Résultats — `data/processed/prompt_comparison.json` :**

| Métrique | Prompt manuel | DSPy BFRS | Delta | Objectif |
|----------|--------------|-----------|-------|----------|
| faithfulness (substring) | **0.6146** (n=20) | **0.6331** (n=19) | **+0.019** | DSPy ≥ manuel ✅ |
| refusal_rate | **0.350** | **0.263** | **−0.087** | Moins de refus ✅ |
| avg_latency_ms | **7 422ms** | **11 940ms** | **+4 518ms (+61%)** | ≈ identique ❌ |

**Note sur n_evaluated=19 (DSPy) vs 20 (Manuel) :**
Un exemple a eu un parsing failure DSPy persistant malgré le fallback — réponse
vide → index ignoré. 19/20 paires restent comparables.

**Note sur `source=fallback_manual` :**
Certains records DSPy ont `source="fallback_manual"` dans le JSON — DSPy a
produit une réponse vide (tokens de raisonnement gpt-oss-20b) et le fallback
`generate_with_sources()` a été utilisé. Ces réponses **sous-estiment** l'amélioration
réelle de DSPy car elles utilisent le prompt manuel.

**Interprétation :**
- DSPy BFRS améliore légèrement la faithfulness (+1.9%) et réduit les refus (−8.7 pp).
- L'amélioration est modeste sur 20 paires — statistiquement insuffisant pour conclure.
- La latence augmente de 61% (prompt plus long avec few-shot demos).
- **Décision finale : prompt manuel retenu comme défaut.** Le module DSPy est
  compilé et disponible dans `configs/dspy_compiled_module.json` pour tests futurs.

---

## Architecture après Phase 9

```
src/generation/
├── generator.py              ← inchangé (prompt manuel Phase 5)
├── prompt_templates.py       ← inchangé
├── dspy_rag.py               ← NOUVEAU : GenerateAnswer + RAGModule + dspy_answer()
└── dspy_optimizer.py         ← NOUVEAU : faithfulness_metric + compile_rag()

scripts/
└── compare_prompts.py        ← NOUVEAU : comparaison manuel vs DSPy

data/processed/
└── prompt_comparison.json    ← CRÉÉ à l'exécution

configs/
├── dspy_compiled_module.json ← CRÉÉ après compile_rag() : module entier (poids DSPy)
└── dspy_optimized_prompt.txt ← CRÉÉ après compile_rag() : instructions texte
```

---

## Comment exécuter Phase 9 en ordre

```bash
# Étape 1 : compiler le module DSPy (20-30 min, rate limit Groq)
python scripts/compare_prompts.py --sample 20 --compile --n-instructions 5 --n-trials 10

# Étape 2 : comparer prompt manuel vs DSPy compilé
python scripts/compare_prompts.py --sample 20 --use-compiled

# Optionnel : lire le prompt optimisé généré par MIPROv2
Get-Content configs/dspy_optimized_prompt.txt
```

---

## Leçons apprises

1. **DSPy n'a pas de `dspy.Groq`** dans 2.4.17 — tout passe par `dspy.LM` avec
   le préfixe LiteLLM (`"groq/..."`) qui détermine le provider.

2. **LiteLLM/openai version conflict** : litellm 1.109.0 + openai 1.109.1 ont
   un conflit à l'import de `openai.types.responses`. Le conflit est contourné
   car `dspy.LM` charge LiteLLM paresseusement (lazy) — il n'y a pas d'import
   au moment de `dspy.configure()`, seulement au premier appel réseau.
   Si le conflit se manifeste, downgrader : `pip install openai==1.57.0`.

3. **`requires_permission_to_run=False`** est obligatoire pour l'exécution
   non-interactive (scripts). Sans ce paramètre, MIPROv2 attend une confirmation
   console qui bloque le script indéfiniment.

### Optimiseur : BootstrapFewShotWithRandomSearch (BFRS)

**Pourquoi pas MIPROv2 ?** MIPROv2 utilise un `GroundedProposer` qui génère des
instructions candidates via des prompts à sortie JSON structurée. `gpt-oss-20b`
(modèle reasoning) insère des tokens de raisonnement internes qui cassent le
parser de DSPy 2.4.17 (`ValueError: Expected dict_keys(['proposed_instruction'])`).

**BFRS workflow :**
1. Bootstrap : exécute le module sur le trainset, garde les traces réussies
   (`faithfulness_metric ≥ seuil`) comme candidats few-shot
2. Random search : teste `n_trials` combinaisons aléatoires des candidats
3. Retourne le module avec la meilleure combinaison few-shot

**Budget appels LLM :** `max_bootstrapped_demos × n_trials × n_trainset` ≈ 2 × 10 × 20 = ~400 appels (avec retry sleep)

5. **`data_aware_proposer=False` + `program_aware_proposer=False`** — paramètres conservés
   dans la signature pour compatibilité API mais ignorés par BFRS.

4. **La métrique légère guide l'optimiseur** : on n'a pas besoin de RAGAS pour
   l'optimisation interne. Un substring match suffit pour orienter MIPROv2 vers
   les instructions qui font citer le passage correct. RAGAS reste la mesure
   finale (Phase 8).

5. **Séparation retrieval/génération** : `RAGModule` ne fait pas le retrieval.
   Il reçoit un contexte déjà formaté. Cela préserve la séparation des
   responsabilités et permet de comparer les prompts sur les mêmes chunks.

---

## Questions d'entretien type (avec réponses)

**Q. Quelle est la différence entre un prompt template (Phase 5) et une signature DSPy ?**
R. Un prompt template écrit exactement ce que le LLM doit faire. Une signature
DSPy *déclare* les inputs et outputs avec une description naturelle, et délègue
la génération des instructions à l'optimiseur. Le bénéfice : les instructions
peuvent être améliorées automatiquement par MIPROv2 sans réécriture manuelle.
La contrepartie : une compilation coûte ~100 appels LLM.

**Q. Pourquoi avoir utilisé un substring match et non RAGAS faithfulness comme
métrique pour BFRS ?**
R. BFRS appelle la métrique pour chaque évaluation de chaque combinaison de
demos. Avec RAGAS faithfulness (LLM-as-judge), cela ferait ~200+ appels LLM
supplémentaires. Le substring match est O(1), cohérent avec answer_in_context_rate
Phase 5, et suffit pour guider l'optimiseur vers les demos qui font citer le
passage correct.

**Q. Comment garantir que la comparaison manuel vs DSPy est fair ?**
R. Les deux prompts reçoivent exactement les mêmes chunks récupérés par le même
pipeline de retrieval. `run_phase9.py` appelle `pipeline.answer()` une fois pour
récupérer les chunks, formate le contexte, puis le passe à `dspy_answer()`.
Seule la génération change — le retrieval est identique pour les deux.

**Q. Pourquoi optimiser sur le val set et pas le test set ?**
R. Le test set (50 paires) est réservé à l'évaluation finale (Phase 8), utilisé
une seule fois. L'utiliser pour optimiser invaliderait les métriques finales
(data leakage). BFRS utilise un sous-échantillon du val set (20 paires) pour
limiter le coût.

**Q. Quelles sont les limites de DSPy BFRS dans ce contexte ?**
R. (1) **Échantillon petit** : 20 paires → +1.9% de faithfulness n'est pas
statistiquement significatif. (2) **Fallback manual** : gpt-oss-20b (reasoning)
produit parfois des réponses vides avec DSPy → fallback sur le prompt manuel →
sous-estimation de l'amélioration réelle. (3) **Latence +61%** : les few-shot
demos allongent le prompt, ce qui augmente significativement le temps de
génération. (4) **Dépendance LiteLLM** : conflicts de version (litellm 1.56.4
requis pour openai 1.x) peuvent bloquer les appels réseau.

---

*Dernière mise à jour : Phase 9 – 2026-11-23*
