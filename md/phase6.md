# Phase 6 – Retrieval avancé (Reranking + Hybrid Search)

## Objectif

Améliorer recall@5 au-delà de 0.633 (baseline Phase 4) en ajoutant des techniques
de retrieval avancées au-dessus du retriever vectoriel existant.
Chaque technique est mesurée séparément pour justifier son coût (latence + complexité).

**Résultat :** aucune technique n'a amélioré le recall. La baseline (0.633) reste
la meilleure configuration. Les 3 techniques ont été implémentées, mesurées,
analysées et documentées. Le code reste dans le repo pour reproductibilité.

---

## Concepts clés

### Recherche sémantique vs recherche lexicale

Le retrieval vectoriel (bi-encoder) encode question et chunks dans le même espace
sémantique. Il est excellent pour la similarité thématique mais échoue sur la
correspondance lexicale exacte ("clause 7.3" ≠ "Article 7.3" en sémantique).

BM25 (TF-IDF amélioré) capture les correspondances lexicales exactes mais rate
les synonymes ("end" ≠ "termination"). Les deux sont **complémentaires**.

### Bi-encoder vs Cross-encoder

Un bi-encoder encode la question et le chunk **séparément** puis calcule
cosine(vecteur_Q, vecteur_C). Rapide, indexable, mais le modèle ne voit jamais
la question et le chunk ensemble.

Un cross-encoder concatène [CLS] question [SEP] chunk [SEP] et passe le tout
dans le transformer. L'attention croisée permet de raisonner sur l'interaction
question↔chunk. Plus précis mais **non indexable** : il faut inférer pour chaque
paire au moment de la requête.

### Two-stage retrieval

```
Étape 1 (bi-encoder, rapide)   : retrieve top-20 depuis ChromaDB
Étape 2 (cross-encoder, précis) : rerank ces 20, garder top-5
```

Le recall brut (est-ce que le bon chunk est dans le top-20 ?) est inchangé.
La précision (est-ce que le bon chunk est dans le top-5 final ?) peut s'améliorer
si le cross-encoder repositionne le bon chunk plus haut.

### Reciprocal Rank Fusion (RRF)

RRF combine deux classements sans comparer les scores bruts (cosinus vs BM25
sont sur des échelles incomparables). Elle n'utilise que les **rangs** :

```
RRF_score(chunk) = 1/(k_rrf + rank_vectoriel) + 1/(k_rrf + rank_BM25)
```

avec k_rrf=60 par convention. Le chunk bien classé dans les deux systèmes
remonte fortement. Le chunk bon dans un seul monte modérément.

### Multi-query retrieval

Une question = un vecteur = une direction de recherche. En reformulant la question
sous plusieurs angles via le LLM, on génère plusieurs vecteurs → plusieurs
directions → meilleure couverture. Le coût est 1 appel LLM supplémentaire.

---

## Implémentation

### Tâche 6.1 – Compréhension conceptuelle

Explication des 3 techniques et de leur ordre de complexité croissante :
1. Reranking cross-encoder (re-tri précis)
2. Multi-query (reformulations LLM)
3. Hybrid BM25 (recherche lexicale complémentaire)

Validation : 3 questions d'entretien répondues correctement.

### Tâche 6.2 – Reranking cross-encoder

**Fichier créé :** `src/retrieval/reranker.py`
- `get_reranker()` : singleton CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `rerank(query, docs, top_n)` : score chaque paire, trie par rerank_score décroissant

**RAGPipeline mis à jour :** paramètre `use_reranker=False` (k_fetch=20 → rerank → top-5)

**Résultat mesuré (150 paires) :**
- recall@5 = 0.533 (−0.100 vs baseline 0.633)
- latence : 687ms (+598ms)

**Cause d'échec :** domain mismatch. Le cross-encoder MS MARCO est entraîné sur
des requêtes courtes. Les questions CUAD (200+ tokens, boilerplate) dispersent
l'attention. Le bon chunk est dans le top-20 mais le cross-encoder le reclasse mal.

### Tâche 6.3 – Multi-query retrieval

**Fichier créé :** `src/retrieval/multi_query.py`
- `generate_queries(question, n)` : appelle le LLM Groq (temperature=0.7) pour
  générer n reformulations. Note : max_tokens=1024 nécessaire car le modèle
  openai/gpt-oss-20b est un modèle reasoning qui consomme ~200 tokens de raisonnement.
- `retrieve_multi_query(question, ...)` : génère reformulations → 4 retrieve(k) →
  dédup par hash du contenu → trie par score max → top-k

**RAGPipeline mis à jour :** paramètre `use_multi_query=False` (n_queries=3)

**Résultat mesuré (150 paires) :**
- recall@5 = 0.580 (−0.053 vs baseline 0.633)
- latence : 1679ms (+1590ms, dont 1 appel LLM par requête)

**Cause d'échec :** les questions CUAD sont déjà précises et détaillées. Les
reformulations sont sémantiquement proches → ~50-60% de chunks en commun.
La fusion par max score dilue le ranking original.

### Tâche 6.4 – Hybrid BM25 + vectoriel

**Fichier créé :** `src/retrieval/hybrid.py`
- `BM25Index` : index BM25 en mémoire depuis chunks.json (~2.4s pour 35k chunks),
  avec filtrage intra-document (title → indices)
- `retrieve_hybrid(query, ...)` : vectoriel top-20 + BM25 top-20 → fusion RRF → top-5
- `_rrf_fuse()` : fusion par rang, k_rrf=60

**RAGPipeline mis à jour :** paramètre `use_hybrid=False` (k_fetch=20, rrf_k=60)

**Résultat mesuré (150 paires) :**
- recall@5 = 0.607 (−0.027 vs baseline 0.633)
- latence : 826ms (+737ms)

**Cause d'échec :** corrélation BM25/vectoriel. Avec le filtre intra-document,
la recherche se fait dans ~69 chunks/document. Les deux systèmes retrouvent
les mêmes chunks (`both=5` à chaque requête). La fusion RRF ne fait que re-ordonner
ces chunks communs, et le nouvel ordre est légèrement moins bon.

---

## Tableau comparatif final

| Configuration | recall@1 | recall@3 | recall@5 | latence moy | Δ recall@5 |
|---------------|----------|----------|----------|-------------|------------|
| **baseline** ✅ | **0.380** | **0.533** | **0.633** | **89ms** | — |
| + reranker | 0.333 | 0.467 | 0.533 | 687ms | −0.100 |
| + multi-query | 0.340 | 0.500 | 0.580 | 1679ms | −0.053 |
| + hybrid BM25 | 0.320 | 0.500 | 0.607 | 826ms | −0.027 |

**Méthode :** val set complet, 150 paires, seed=42, all-MiniLM-L6-v2, ChromaDB,
filtre intra-document activé. Date : 2026-11-23.

---

## Décision finale

**Configuration retenue : baseline (vectoriel seul, k=5, filtre intra-document)**

La baseline gagne sur tous les critères :
- recall@5 le plus élevé (0.633)
- latence la plus faible (89ms)
- complexité minimale (pas d'index BM25, pas de cross-encoder, pas d'appel LLM)

Le code des 3 techniques reste dans le repo (`use_reranker`, `use_multi_query`,
`use_hybrid` = False par défaut dans `RAGPipeline`) pour reproductibilité et
documentation.

---

## Leçons apprises

1. **Mesurer avant de conclure :** 3 techniques populaires (reranker, multi-query,
   hybrid) ont toutes échoué sur ce corpus. Sans mesure, on aurait pu les intégrer
   "par défaut" et dégrader les performances.

2. **Le contexte compte plus que la technique :** les 3 échecs s'expliquent par le
   contexte CUAD (questions longues et formulaires, filtre intra-document réduisant
   le pool de recherche), pas par des défauts des techniques elles-mêmes.

3. **Un résultat négatif est un résultat :** le fait de tester et rejeter des
   techniques sur la base de données mesurées est plus crédible en entretien que
   d'appliquer des techniques "à la mode" sans mesure.

4. **Le filtre intra-document change la donne :** il limite le pool à ~69 chunks,
   ce qui rend BM25 et vectoriel corrélés (hybrid inutile) et donne déjà au
   bi-encoder un bon recall@5 (0.633) qui est dur à améliorer par re-ranking.

5. **Les modèles reasoning ont des contraintes :** openai/gpt-oss-20b consomme
   des tokens de raisonnement dans le budget max_tokens. max_tokens=256 tronquait
   la sortie → corrigé à 1024.

---

## Architecture après Phase 6

```
src/retrieval/
├── __init__.py          ← mis à jour (exports reranker, multi_query, hybrid)
├── embedder.py          ← inchangé
├── indexer.py           ← inchangé
├── retriever.py         ← inchangé
├── reranker.py          ← NOUVEAU : cross-encoder singleton + rerank()
├── multi_query.py       ← NOUVEAU : generate_queries() + retrieve_multi_query()
└── hybrid.py            ← NOUVEAU : BM25Index + retrieve_hybrid() + RRF

src/api/
└── rag_pipeline.py      ← mis à jour : use_reranker, use_multi_query, use_hybrid

scripts/
└── compare_retrieval.py ← NOUVEAU : comparaison 4 configs avec métriques

data/processed/
└── retrieval_comparison.json ← NOUVEAU : rapport Phase 6

configs/
└── retrieval.yaml       ← mis à jour : sections reranker, multi_query, hybrid
```

---

## Questions d'entretien type (avec réponses)

**Q. Pourquoi ne pas utiliser un cross-encoder pour tout le corpus ?**
R. Le cross-encoder n'est pas indexable : il faut inférer le modèle pour chaque
paire (question, chunk) au moment de la requête. Sur 35k chunks × ~10ms = 6 min
par question. C'est pourquoi on l'utilise en second étage, sur 20 candidats déjà
filtrés par le bi-encoder.

**Q. Vous avez testé 3 techniques et toutes ont échoué. Est-ce un échec du projet ?**
R. Non, c'est un résultat scientifique. J'ai mesuré chaque technique sur le val set
complet, analysé la cause d'échec de chacune (domain mismatch, reformulations
similaires, corrélation BM25/vectoriel), et documenté le tout dans DECISIONS.md.
Le baseline à 0.633 avec filtre intra-document est solide. Les pistes d'amélioration
sont identifiées : augmenter k, chunking structurel, ou fine-tuning d'embedding.

**Q. Dans quel cas le hybrid BM25 serait-il pertinent ?**
R. Quand BM25 et vectoriel divergent : corpus large, sans filtre intra-document,
avec des termes rares ou des noms propres. Ici, le filtre réduit le pool à ~69
chunks, les deux systèmes convergent et la fusion n'ajoute que du bruit.

**Q. Pourquoi le multi-query échoue sur CUAD mais marcherait sur des questions naturelles ?**
R. Les questions CUAD sont longues et formulaires ("Highlight the parts...").
Reformuler une question déjà précise donne des reformulations sémantiquement
proches. Une question naturelle courte et ambiguë laisse au LLM de la marge
pour explorer des angles vraiment différents.

---

*Dernière mise à jour : Phase 6 – 2026-11-23*
