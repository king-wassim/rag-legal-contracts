# Phase 5 – Pipeline RAG complet (Retrieval + Génération)

## Objectif

Assembler le pipeline RAG end-to-end : retrieve → prompt → generate → réponse citée.
Le pipeline doit produire des réponses qui citent la source (`title` du chunk),
refusent explicitement si la réponse n'est pas dans les chunks,
et sont strictement fidèles au contexte (pas d'hallucination paramétrique).

---

## Concepts clés

### LLM "open book" vs "closed book"

Un LLM **closed book** répond depuis sa mémoire paramétrique (poids figés).
Un LLM **open book** (RAG) reçoit les documents pertinents dans le prompt.
En juridique, le closed book est dangereux : le LLM "extrapole" des clauses standard
qui ne correspondent pas au contrat réel. Le RAG restreint la réponse au contenu indexé.

### Pourquoi `temperature=0` est obligatoire en juridique

La température contrôle l'entropie de l'échantillonnage.
À `temperature=0` : comportement déterministe, reproductible, auditable.
Une réponse stochastique sur une clause de résiliation peut changer le sens juridique.

### Context stuffing et "lost in the middle"

Augmenter k injecte plus de contexte mais aussi plus de bruit.
Le phénomène "lost in the middle" (Liu et al., 2023) dégrade l'attention
sur les chunks centraux d'une longue fenêtre.
Avec k=5 et chunks de ~256 tokens, le prompt total ≈ 1 300 tokens — bien dans la fenêtre.

### Le prompt template : brique la plus sous-estimée

Le prompt fait trois choses que le LLM ne ferait pas spontanément :
1. Interdit la connaissance paramétrique
2. Impose le format de citation
3. Prescrit le comportement de refus

Sans ces instructions, le LLM "aide" → hallucinations non détectables.

### Les 3 modes de défaillance du LLM en RAG

| Mode | Comportement | Dangerosité |
|------|-------------|-------------|
| (a) Ignore le contexte | Hallucine depuis la mémoire paramétrique | 🔴 Très haute |
| (b) Répond partiellement | Citation tronquée, information manquante | 🟡 Moyenne |
| (c) Refuse correctement | "Based on the provided documents, I cannot answer." | 🟢 Acceptable |

Le mode (c) est le seul comportement acceptable quand le gold n'est pas dans le top-k.

### recall@k vs answer_in_context_rate

| Métrique | Étape | Ce qu'elle mesure |
|----------|-------|-------------------|
| `recall@k` | Retrieval | Le bon chunk est-il dans le top-k ? |
| `answer_in_context_rate` | Génération | La réponse contient-elle un extrait du gold ? |

`recall@5 = 0.633` est le **plafond théorique** de `answer_in_context_rate` :
si le bon chunk n'est pas dans le top-5, le LLM ne peut pas citer ce qu'il n'a pas reçu.

---

## Architecture implémentée

```
src/generation/
├── __init__.py          ← generate_with_sources() + aliases publics
├── generator.py         ← ChatGroq singleton, generate(), generate_with_sources()
└── prompt_templates.py  ← RAG_PROMPT_TEMPLATE, format_context(), build_prompt()

src/api/
└── rag_pipeline.py      ← classe RAGPipeline (retrieve + generate + format)

scripts/
├── run_rag.py           ← 5 questions réelles + 1 hors-contexte, démonstration
├── test_generator.py    ← validation unitaire generate_with_sources()
└── evaluate_generation.py ← answer_in_context_rate + refusal_rate sur val set

configs/
└── generation.yaml      ← paramètres LLM centralisés

data/processed/
└── generation_report.json ← métriques Phase 5 (20 paires, seed=42)
```

---

## Résultats expérimentaux

### Validation end-to-end (run_rag.py — 2026-11-16)

| Question | Catégorie | refused | top_score | Résultat |
|----------|-----------|---------|-----------|----------|
| Competitive Restriction Exception | Val set | True | 0.546 | Retrieval miss → refus correct |
| **Insurance** | Val set | **False** | **0.695** | **Réponse citée ✓** |
| No-Solicit Of Customers | Val set | True | 0.507 | Retrieval miss → refus correct |
| Exclusivity | Val set | True | 0.554 | Retrieval miss → refus correct |
| Cap On Liability | Val set | True | 0.496 | Retrieval miss → refus correct |
| Météo Paris (hors-contexte) | — | True | **0.103** | Refus correct (score très bas) ✓ |

La réponse Insurance est exemplaire :
- 5 clauses extraites et structurées en tableau
- Chaque clause citée avec `[1]`, `[2]`, `[3]`
- Conclusion sur la partie bénéficiaire de l'assurance

### Évaluation answer_in_context_rate (20 paires, seed=42 — 2026-11-16)

| Métrique | Valeur | Objectif Phase 5 |
|----------|--------|-----------------|
| `answer_in_context_rate` | **40.0%** | ≥ 80% |
| `refusal_rate` | **40.0%** | — |
| `avg_top_score` | **0.499** | — |
| Fidélité conditionnelle | **66.7%** | — |
| Erreurs API Groq | **0** | 0 |

**Analyse :**
L'objectif ≥ 80% n'est pas atteint sur cet échantillon.
Raison identifiée : `avg_top_score=0.499` indique que cet échantillon contient
beaucoup de paires où le retrieval échoue (score cosinus < 0.55).
Le plafond théorique est `recall@5=0.633`.

**Fidélité conditionnelle = 66.7%** : quand le retrieval réussit (top_score ≥ 0.55),
le LLM cite fidèlement le gold dans 2/3 des cas. C'est la vraie mesure de la qualité
du prompt et du LLM — indépendante de la qualité du retrieval.

**Levier principal pour atteindre ≥ 80% :**
Améliorer le retrieval (Phase 6 : reranking cross-encoder, hybrid BM25 + vectoriel)
plutôt qu'ajuster le prompt — le prompt fonctionne bien quand les chunks sont pertinents.

---

## Décisions techniques

### Prompt template retenu

Structure en 4 zones (rôle → règles → contexte numéroté → question).
6 règles explicites dont :
- Répondre UNIQUEMENT depuis les sources fournies
- Citer avec le format "According to [<source_title>], ..."
- Refus exact : "Based on the provided documents, I cannot answer this question."

Alternative écartée : `RetrievalQA` LangChain avec prompt par défaut.
Raison : pas d'instruction de citation explicite, pas de refus prescrit → hallucinations.

### ChatGroq vs API Groq directe

`ChatGroq` expose `BaseChatModel` → swappable sans modifier le pipeline.
`temperature=0.0`, `max_tokens=1024` : déterminisme + budget tokens Groq respecté.

### Détection du refus

Substring match sur 8 marqueurs connus (insensible à la casse).
Robuste aux variations mineures de formulation du LLM.
`refused=True` permet aux scripts d'aval de traiter ces cas séparément.

### Backoff exponentiel sur RateLimitError

Délais : 1s, 2s, 4s avant chaque retry (max 3 tentatives).
Obligatoire sur plan gratuit Groq (~6 000 tokens/min).
`sleep(1.5)` inter-appels dans evaluate_generation.py.

---

## Commandes d'exécution

```bash
# Activer le venv (obligatoire — conda base interfère sinon)
.\venv\Scripts\Activate.ps1

# Démonstration end-to-end (5+1 questions)
python scripts/run_rag.py

# Évaluation rapide (20 paires, ~5 min)
python scripts/evaluate_generation.py --sample 20

# Évaluation complète val set (150 paires, ~45 min)
python scripts/evaluate_generation.py

# Validation unitaire du générateur
python scripts/test_generator.py
```

---

## Questions d'entretien

**Q1. Votre `answer_in_context_rate` est à 40% sur 20 paires, comment l'expliquez-vous ?**

> Deux raisons mesurées. Première : `avg_top_score=0.499` sur cet échantillon — les 20 paires
> tirées aléatoirement ont beaucoup de cas où le retrieval échoue (score cosinus bas).
> `recall@5=0.633` est le plafond théorique : sans le bon chunk, le LLM refuse, ce qui
> fait chuter le taux. Deuxième : la fidélité conditionnelle est 66.7% — quand le retrieval
> réussit, le LLM cite correctement 2/3 du temps. Le levier principal est donc le retrieval
> (Phase 6 : reranking), pas le prompt.

**Q2. Pourquoi mesurer `answer_in_context_rate` par substring match plutôt que par un LLM-judge ?**

> Le substring match est déterministe, reproductible, et ne coûte rien en tokens.
> Un LLM-judge (GPT-4 évalue si la réponse est fidèle) est plus précis sémantiquement
> mais coûteux, non reproductible (temperature > 0 du judge), et introduit un biais
> si on utilise le même LLM que celui évalué. Le substring match est la bonne métrique
> de Phase 5 car le gold answer est un extrait textuel du contrat — la réponse doit
> contenir cet extrait mot pour mot. RAGAS (Phase 8) ajoutera une évaluation sémantique.

**Q3. Qu'est-ce que la "fidélité conditionnelle" et pourquoi est-elle plus informative que l'`answer_in_context_rate` globale ?**

> La fidélité conditionnelle = `answer_in_context_rate` calculée uniquement sur les paires
> où le LLM n'a PAS refusé de répondre (retrieval réussi). Elle isole la qualité du LLM
> + prompt de la qualité du retrieval. Ici : 66.7% (8/12 non-refus contiennent le gold).
> Si on l'améliorait à 100% par un meilleur prompt, et que le retrieval reste à recall@5=0.633,
> l'`answer_in_context_rate` globale serait au maximum 63.3%. Comprendre ce plafond
> est essentiel pour prioriser les efforts d'amélioration.

---

## Livrables

- [x] `src/generation/prompt_templates.py` — RAG_PROMPT_TEMPLATE, format_context(), build_prompt()
- [x] `src/generation/generator.py` — ChatGroq singleton, generate(), generate_with_sources()
- [x] `src/generation/__init__.py` — interface publique complète
- [x] `src/api/rag_pipeline.py` — classe RAGPipeline (retrieve + generate)
- [x] `scripts/run_rag.py` — démonstration 5+1 questions end-to-end
- [x] `scripts/evaluate_generation.py` — évaluation answer_in_context_rate
- [x] `data/processed/generation_report.json` — métriques Phase 5
- [x] `configs/generation.yaml` — paramètres LLM centralisés
- [x] `DECISIONS.md` section 8 (génération) complétée

---

*Phase 5 complétée — 2026-11-16*
*Phase suivante : Phase 6 – Retrieval avancé (reranking + hybrid search)*
