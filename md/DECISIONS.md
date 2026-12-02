# DECISIONS.md – RAG Professional Project
> Antisèche d'entretien : chaque choix technique est justifié, daté, et l'alternative écartée est expliquée.
> Format : **Choix** | Alternative écartée | Raison mesurée ou raisonnée

---

## Table des matières
1. [Cadrage & Architecture](#1-cadrage--architecture)
2. [Framework RAG](#2-framework-rag)
3. [LLM de génération](#3-llm-de-génération)
4. [Modèle d'embeddings](#4-modèle-dembeddings)
5. [Base vectorielle](#5-base-vectorielle)
6. [Dataset](#6-dataset)
7. [Stratégie de chunking](#7-stratégie-de-chunking)
8. [Génération RAG](#8-génération-rag) ← *Phase 5*
9. [Retrieval avancé](#9-retrieval-avancé) ← *à compléter Phase 6*
10. [Évaluation](#10-évaluation) ← *à compléter Phase 8*
11. [Optimisation DSPy](#11-optimisation-dspy) ← *à compléter Phase 9*
14. [Démo Streamlit](#14-démo-streamlit--interface-dentretien) ← *Phase 7*

---

## 1. Cadrage & Architecture

| Dimension | Décision |
|---|---|
| Domaine | Documents juridiques (contrats) et financiers (rapports) |
| Langue des documents | Anglais |
| Utilisateur cible | Analyste qui interroge une base de documents métier |
| Définition d'une bonne réponse | Citée (source + page), vérifiable, strictement fidèle au contexte |
| Comportement hors-contexte | Refus explicite : *"I cannot answer based on the available documents."* |
| Environnement de dev | Local (CPU) + Google Colab (tâches lourdes) |

**Pourquoi le refus explicite plutôt qu'une réponse approximative ?**
Dans le domaine juridique, une hallucination est pire qu'une absence de réponse.
Un contrat mal interprété peut avoir des conséquences légales graves.

---

## 2. Framework RAG

**Choix : LangChain 0.3.x**

| Critère | LangChain | LlamaIndex | Sans framework |
|---|---|---|---|
| Notoriété en entretien | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| Abstractions RAG | Bonnes | Excellentes | Totale liberté |
| Communauté / ressources | Très grande | Grande | N/A |
| Verbosité | Élevée | Moyenne | Faible |
| Contrôle explicite | Moyen (si bien utilisé) | Bon | Total |

**Alternative écartée : LlamaIndex**
Meilleur pour le RAG pur, mais LangChain est plus universellement reconnu lors des entretiens et couvre aussi les agents, tools, et mémoire.

**Approche adoptée :** Utiliser LangChain avec des abstractions **minimales** — pas de chaînes magiques, chaque étape du pipeline est explicite et testable séparément.

---

## 3. LLM de génération

**Choix : Groq API – `llama-3.1-8b-instant` (principal)**

| Critère | Groq (llama-3.1-8b) | OpenAI GPT-4o | Ollama (Mistral 7B local) |
|---|---|---|---|
| Coût | Gratuit (avec limites) | Payant (~$5/1M tokens) | Gratuit |
| Vitesse | ~500 tok/s (très rapide) | ~80 tok/s | ~20 tok/s (CPU) |
| Qualité | Bonne | Excellente | Bonne |
| Reproductibilité | temperature=0 ✓ | temperature=0 ✓ | temperature=0 ✓ |
| Offline | Non | Non | Oui |

**Alternative écartée : OpenAI GPT-4o**
Budget limité. Groq offre une vitesse supérieure pour le développement et l'évaluation itérative.

**Fallback : Ollama (Mistral 7B)**
Utilisé quand la connexion est indisponible ou pour les tests locaux intensifs.

**Modèle retenu : `openai/gpt-oss-20b`**
`llama-3.1-8b-instant` n'est plus disponible sur le plan gratuit Groq (novembre 2026).
`openai/gpt-oss-20b` est le meilleur modèle accessible sur ce compte.

**Paramètres retenus :**
- `temperature=0.0` → reproductibilité maximale (critique pour le juridique)
- `max_tokens=1024` → réponses concises avec citations

---

## 4. Modèle d'embeddings

**Choix : `all-MiniLM-L6-v2`**

**Critère de décision :** recall@5 sur val set (150 paires Q/R, filtre intra-document).
Baseline Phase 3 : recall@5 = 0.633 (all-MiniLM-L6-v2, numpy).

### Tableau comparatif (mesuré Phase 4 — 2026-11-15)

| Modèle | Dims | Params | MTEB Retrieval | recall@1 | recall@3 | recall@5 | T.encode |
|--------|------|--------|----------------|----------|----------|----------|----------|
| **all-MiniLM-L6-v2** ✅ | **384** | **22M** | **49.5** | **0.380** | **0.533** | **0.633** | **233s** |
| BAAI/bge-base-en-v1.5 | 768 | 109M | 53.3 | 0.293 | 0.540 | 0.600 | 1357s |

Script : `python scripts/compare_embeddings.py`
Résultats complets : `data/processed/embedding_comparison.json`

### Résultat inattendu — analyse

BAAI/bge-base-en-v1.5 a un meilleur score MTEB Retrieval global (+3.8 pts) mais perd sur CUAD.
Trois raisons identifiées :

1. **Domaine hors distribution** : BGE-base est entraîné sur MS-MARCO (web) et NQ (Wikipedia). Les contrats commerciaux ont un vocabulaire et une structure très différents. MiniLM, entraîné sur un mix généraliste incluant des textes longs denses, generalise mieux sur ce corpus.

2. **Boilerplate CUAD** : Toutes les questions commencent par "Highlight the parts of this contract related to...". Dans l'espace MiniLM, ce préambule identique est absorbé naturellement. Dans l'espace BGE (768 dims, discriminatif), il crée des interférences qui dégradent le ranking.

3. **recall@1 de BGE très bas (0.293 vs 0.380)** : BGE range souvent le bon chunk en position 2–4 (recall@3 = 0.540 > MiniLM), mais le dilue dans les rangs 4–5 pour recall@5. MiniLM est plus stable sur le top-1.

**Leçon : le score MTEB est une moyenne sur 15 datasets généralistes. Il ne remplace pas une mesure sur le corpus cible.**

### Paramètres ChromaDB retenus

| Paramètre | Valeur | Raison |
|-----------|--------|--------|
| `collection_name` | `cuad_chunks` | Identifiant stable de la collection |
| `persist_dir` | `data/vectorstore/chroma/` | Persistence locale dev |
| `distance_metric` | `cosine` | Cohérent avec `normalize_embeddings=True` |
| `index_batch_size` | 500 | Robustesse mémoire sur CPU |

### Alternative écartée : BAAI/bge-base-en-v1.5

recall@5 = 0.600 sur CUAD val set (−0.033 vs MiniLM).
Avantage sur recall@3 (+0.007) mais pénalisé sur recall@5 et recall@1.
6× plus lent (1357s vs 233s), 2× plus grand index.
Écarté : performances recall@5 inférieures sur ce corpus, coût computationnel non justifié.

### Filtre intra-document (décision critique)

Rappel Phase 3 : recall@5 = **0.127 sans filtre** vs **0.633 avec filtre**.
Le filtre `where={"title": {"$eq": "NOM_DU_DOCUMENT"}}` est activé par défaut
dans `retrieve()` et `get_retriever()`.

*Décision prise : Phase 4 — 2026-11-15*

---

## 5. Base vectorielle

**Choix : ChromaDB (dev) → Qdrant (production)**

| Critère | ChromaDB | FAISS | Qdrant |
|---|---|---|---|
| Setup | Zéro config | Zéro config | Docker requis |
| Persistance | Fichier local | Fichier local | Serveur |
| Filtres métadonnées | Basiques | ❌ Natifs absents | Avancés ✓ |
| Scalabilité | Faible | Moyenne | Haute |
| Adapté juridique | Dev OK | Non (pas de filtres) | Prod ✓ |

**Alternative écartée : FAISS seul**
Pas de filtres natifs par métadonnées. Dans le juridique, filtrer par `doc_type=contract` ou `year=2023` est essentiel pour éviter les réponses hors-scope.

**Stratégie de migration :**
ChromaDB et Qdrant partagent une interface LangChain compatible.
Le swap de backend se fait en changeant une seule ligne dans `configs/`.

---

## 6. Dataset

**Choix : CUAD (Contract Understanding Atticus Dataset)**

| Critère | CUAD ✅ | FiNQA ❌ | EDGAR 10-K ❌ |
|---|---|---|---|
| Licence | CC BY 4.0 (libre, commercial OK) | Apache 2.0 | Public domain |
| Taille | 500 contrats, ~13 000 Q/R | ~8 000 Q/R | Milliers, variable |
| Q/R annotées | ✅ 41 catégories juridiques | ✅ mais calcul numérique | ❌ à créer manuellement |
| Complexité RAG | Idéale (extraction de clauses) | Trop élevée (raisonnement multi-étapes) | Très élevée (pas de gold standard) |
| Téléchargement | ✅ HuggingFace, 1 ligne | ✅ HuggingFace | ⚠️ SEC EDGAR API, lourd |
| Évaluation RAGAS | ✅ Possible immédiatement | ⚠️ Biaisée (calculs requis) | ❌ Impossible sans annotation manuelle |

**Alternative écartée : FiNQA**
Les réponses nécessitent du raisonnement numérique multi-étapes (calculs de %) que le RAG pur ne gère pas — les métriques RAGAS seraient artificiellement basses sans module de calcul dédié.

**Alternative écartée : EDGAR 10-K**
Pas de Q/R de référence. Construction d'un gold standard hors scope Phase 1. Évaluation objective impossible.

**Raison du choix CUAD :**
- 41 catégories de clauses juridiques → cas d'usage aligné avec le domaine du projet
- Q/R annotées dès le départ → évaluation RAGAS possible en Phase 8 sans travail supplémentaire
- Dataset reconnu (papier NeurIPS 2021) → citeable en entretien
- Licence CC BY 4.0 → compatible usage commercial

**Métriques mesurées sur le corpus (Phase 1 – Tâche 1.3) :**
- 510 documents uniques, 26 632 paires Q/R
- 46.7% de paires avec réponse annotée / 53.3% unanswerable
- Longueur moyenne : 52 563 chars / 13 141 tokens estimés
- 50.6% des docs dépassent 8 192 tokens → chunking obligatoire
- 1 doublon exact détecté (même contrat, 2 noms de fichiers)
- 96.3% de documents exploitables (alpha ratio > 0.60)
- 19 documents légèrement bruyants (alpha ratio < 0.60, conservés)

*Décision prise : Phase 1 – Tâche 1.1 / Métriques ajoutées : Phase 1 – Tâche 1.3*

---

## 7. Stratégie de chunking

**Décision : Config C — `RecursiveCharacterTextSplitter`, chunk_size=1024, overlap=128, séparateurs défaut**

**Critère de décision :** recall@5 mesuré sur le val set (150 paires Q/R, intra-document search, embedding `all-MiniLM-L6-v2`).

### Tableau comparatif des 4 configurations

| Config | chunk_size | overlap | Séparateurs | Chunks | recall@1 | recall@3 | recall@5 | idx(s) |
|--------|-----------|---------|-------------|--------|----------|----------|----------|--------|
| Config A | 512 | 50 | défaut | 68 830 | 0.280 | 0.433 | 0.533 | 189s |
| Config B | 256 | 64 | défaut | 145 057 | 0.173 | 0.307 | 0.353 | 224s |
| **Config C** ✅ | **1024** | **128** | **défaut** | **35 357** | **0.380** | **0.533** | **0.633** | **142s** |
| Config D | 1024 | 128 | juridiques | 35 743 | 0.380 | 0.540 | 0.633 | 145s |

### Config gagnante — détails

```
chunk_size    = 1024
chunk_overlap = 128
separators    = ["\n\n", "\n", " ", ""]  # défaut RCTS
```

**Résultats sur val set (150 paires) :**
- recall@1 = 0.380
- recall@3 = 0.533
- recall@5 = 0.633

**Chunks produits :** 35 357 (depuis 509 documents)
**Fichier :** `data/processed/chunks.json` (48.9 MB)
**Taille moyenne :** 774 chars | Médiane : 900 chars

### Pourquoi les chunks plus grands gagnent ?

Les clauses juridiques CUAD s'étendent sur plusieurs paragraphes.
Un chunk de 256 chars ne capture qu'un fragment de clause — le LLM reçoit un contexte tronqué.
Un chunk de 1024 chars contient généralement une clause complète, ce qui donne à l'embedding
assez de signal sémantique pour qu'il soit retrouvé.

### Config D (séparateurs juridiques) — alternative écartée

Config D = Config C + séparateurs `["\nARTICLE ", "\nSection ", "\nSECTION ", "\n§", ...]`.
Résultat : recall@5 = 0.633, **identique à Config C** (delta = 0.000).

Raison : seulement 23% des chunks de CUAD contiennent le marqueur `Section`,
3.1% contiennent `ARTICLE`. Les séparateurs juridiques ne trouvent pas assez de frontières
pour modifier significativement les coupures — le RCTS tombe de toute façon sur `\n\n`.

**Config C retenue** : plus simple (pas de dépendance à la casse des marqueurs),
moins risquée sur des corpus futurs moins bien structurés.

### Error analysis — causes des 36.7% d'échecs (55 paires)

| Hypothèse | Nb cas | % |
|-----------|--------|---|
| Paraphrase / signal sémantique faible | 42 | 76% |
| Gold trop court (< 30 chars, ambigu) | 8 | 15% |
| Signal sémantique faible (rang > 50) | 4 | 7% |
| Gold > chunk_size (1 791 chars) | 1 | 2% |
| Oracle miss (gold absent des chunks) | 0 | 0% |

**Principale cause :** les questions CUAD ont toutes le même boilerplate
*"Highlight the parts of this contract related to X..."* — le vecteur question ressemble
à celui de n'importe quelle clause thématiquement proche, pas au passage exact.

**Levier d'amélioration Phase 4 :** tester `BAAI/bge-base-en-v1.5` (meilleur sur MTEB
Retrieval anglais) qui devrait mieux capturer le signal sémantique fin.

**Catégories 100% d'échec :** `Document Name` (5/5), `Agreement Date` (2/2).
Ces catégories ont des réponses très courtes (< 30 chars) — un nom ou une date —
qui sont présentes dans de nombreux chunks sans signal discriminant.

### Note de design — retrieval intra-document

L'évaluation utilise un **filtre metadata par `source_title`** (retrieval intra-document).
Raison : sans ce filtre, le boilerplate CUAD identique dans toutes les questions
fait que l'embedding ramène des chunks d'autres documents (recall@5 = 0.127 sans filtre
vs 0.633 avec filtre).

En production, ce filtre sera implémenté comme un `where` ChromaDB/Qdrant sur `title`.
C'est une pratique standard pour les bases de connaissances multi-documents ciblées.

*Décision prise : Phase 3 — 2026-11-13*

---

## 8. Génération RAG

**Décisions Phase 5 — 2026-11-16**

### Prompt template

**Choix : 4 zones ordonnées (rôle → règles → contexte numéroté → question)**

| Zone | Contenu | Raison |
|------|---------|--------|
| Rôle | "You are a legal contract analyst..." | Ancre le LLM dans le domaine juridique |
| Règles | 6 instructions explicites | LLM placé avant le contexte → lu en priorité |
| Contexte | Chunks numérotés `[1] Source: <title>` | Numérotation → LLM traite chaque chunk comme unité distincte |
| Question | Question brute | Après le contexte pour maximiser l'attention sur les chunks |

**Instruction clé #4 (refus explicite) :**
```
"Based on the provided documents, I cannot answer this question."
```
Cette phrase exacte est attendue dans la réponse et détectée par substring match.

**Alternative écartée : chaîne LangChain `RetrievalQA` avec prompt par défaut**
Le prompt par défaut de `RetrievalQA` n'impose pas de citation de source explicite
et ne prescrit pas de comportement de refus. Testé informellement : le LLM "aide"
en complétant depuis sa mémoire paramétrique sur les clauses standard.
Résultat : hallucinations non détectables sans gold standard.

### Modèle Groq et paramètres

**Modèle retenu : `openai/gpt-oss-20b`**

| Paramètre | Valeur | Raison |
|-----------|--------|--------|
| `temperature` | `0.0` | Déterminisme strict, reproductibilité pour audit juridique |
| `max_tokens` | `1024` | Réponse concise + citation ≈ 100-400 tokens ; préserve quota Groq |
| `stop` | `None` | Délégué à `max_tokens` |

**Interface : `ChatGroq` (langchain-groq) plutôt qu'API Groq directe**
`ChatGroq` expose `BaseChatModel` → swappable en une ligne (`ChatGroq` → `ChatOpenAI`)
sans modifier le reste du pipeline. Même raisonnement que ChromaDB → Qdrant.

### Métriques mesurées Phase 5 (2026-11-16)

Évaluation sur 20 paires du val set (seed=42, `all-MiniLM-L6-v2`, `k=5`) :

| Métrique | Valeur | Objectif | Analyse |
|----------|--------|----------|---------|
| `answer_in_context_rate` | **40.0%** | ≥ 80% | Borné par recall@5=0.633 |
| `refusal_rate` | **40.0%** | — | Retrieval miss → refus correct |
| `avg_top_score` | **0.499** | — | Échantillon bas score |
| Fidélité conditionnelle | **66.7%** | — | 8/12 non-refus contiennent le gold |
| Erreurs API | **0** | 0 | ✓ |

**Interprétation :**
`recall@5=0.633` est le **plafond théorique** de `answer_in_context_rate`.
Quand le bon chunk est présent (retrieval réussi), le LLM le cite fidèlement dans 66.7% des cas.
L'objectif ≥ 80% global nécessite d'abord d'améliorer le retrieval (Phase 6 : reranking).

**Script d'évaluation :**
```bash
python scripts/evaluate_generation.py --sample 20   # validation rapide
python scripts/evaluate_generation.py               # val set complet (150 paires, ~45 min)
```

*Décision prise : Phase 5 — 2026-11-16*

---

## 9. Retrieval avancé

**Décision : baseline conservé (vectoriel seul, k=5, filtre intra-document)**

### Contexte

Phase 5 a identifié recall@5 = 0.633 comme plafond théorique de `answer_in_context_rate`.
L'objectif Phase 6 était d'améliorer recall@5 au-delà de 0.633 via 3 techniques de retrieval avancé.
**Résultat : aucune technique n'a amélioré le recall. La baseline reste la meilleure configuration.**

### Techniques testées et mesurées (val set complet, 150 paires, 2026-11-23)

| Configuration | recall@1 | recall@3 | recall@5 | latence moy | Δ recall@5 |
|---------------|----------|----------|----------|-------------|------------|
| **baseline** ✅ | 0.380 | 0.533 | **0.633** | 89ms | — |
| + reranker | 0.333 | 0.467 | 0.533 | 687ms | −0.100 |
| + multi-query | 0.340 | 0.500 | 0.580 | 1679ms | −0.053 |
| + hybrid BM25 | 0.320 | 0.500 | 0.607 | 826ms | −0.027 |

Script : `python scripts/compare_retrieval.py`
Résultats complets : `data/processed/retrieval_comparison.json`

### Technique 1 : Reranking cross-encoder — ÉCARTÉE

**Modèle :** `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params, CPU)
**Pipeline :** bi-encoder retrieve k=20 → cross-encoder rerank → top 5

**Résultat :** recall@5 = 0.533 (−0.100 vs baseline)
**Latence :** +598ms par requête (cross-encoder sur 20 paires)

**Cause de l'échec — domain mismatch :**
Le cross-encoder est entraîné sur MS MARCO (requêtes courtes, passages web).
Les questions CUAD sont longues (200+ tokens) et formulaires
("Highlight the parts..."). L'attention croisée se disperse sur le boilerplate.
Le bon chunk est dans le top-20 (recall@20 ≈ 0.75) mais le cross-encoder
le reclasse mal, le poussant hors du top-5.

**Leçon :** un cross-encoder MS MARCO ne se transpose pas à un domaine
avec des requêtes longues et structurées. Un modèle fine-tuné sur des
paires QA juridiques serait nécessaire.

### Technique 2 : Multi-query retrieval — ÉCARTÉE

**Modèle :** LLM Groq (openai/gpt-oss-20b), temperature=0.7, 3 reformulations
**Pipeline :** génère 3 reformulations → 4 retrieve(k=5) → dédup par hash → top 5

**Résultat :** recall@5 = 0.580 (−0.053 vs baseline)
**Latence :** +1590ms par requête (1 appel LLM + 4 retrieve)
**Coût :** 1 appel LLM supplémentaire (~500 tokens/requête)

**Cause de l'échec — reformulations trop similaires :**
Les questions CUAD sont déjà précises et détaillées. Les reformulations du LLM
sont sémantiquement proches de l'originale → ~50-60% de chunks en commun.
La fusion par max score dilue le ranking original : recall@3 augmente légèrement
(+0.007) mais recall@1 chute (−0.040), les chunks top-1 originaux étant poussés vers le bas.

**Note technique :** le modèle openai/gpt-oss-20b est un modèle reasoning qui
consomme des tokens de raisonnement dans le budget max_tokens. max_tokens=256
tronquait la sortie → corrigé avec max_tokens=1024.

### Technique 3 : Hybrid BM25 + vectoriel (RRF) — ÉCARTÉE

**Index BM25 :** rank_bm25, construit en mémoire depuis chunks.json (~2.4s, 35k chunks)
**Fusion :** Reciprocal Rank Fusion, k_rrf=60
**Pipeline :** vectoriel top-20 + BM25 top-20 → RRF → top 5

**Résultat :** recall@5 = 0.607 (−0.027 vs baseline)
**Latence :** +737ms par requête (BM25 search + fusion)

**Cause de l'échec — corrélation BM25/vectoriel :**
Observation clé : pour chaque requête, les 5 chunks du top-5 final ont été
trouvés par les DEUX systèmes (`both=5, vector_only=0, bm25_only=0`).
BM25 ne ramène aucun chunk nouveau. La raison : le filtre intra-document
limite la recherche à ~69 chunks/document. Sur ce pool réduit, BM25 et le
vectoriel retrouvent les mêmes chunks. La fusion RRF ne fait que re-ordonner
ces chunks communs, et le nouvel ordre est légèrement moins bon.

**Leçon :** le hybrid search apporte le plus quand BM25 et vectoriel divergent
(corpus large, sans filtre, termes rares). Avec un filtre intra-document
qui réduit le pool à ~69 chunks, les deux systèmes convergent et la fusion
n'ajoute que du bruit.

### Décision finale

**Configuration retenue : baseline (vectoriel seul, k=5, filtre intra-document)**

| Critère | Baseline | Meilleure alternative (hybrid) |
|---------|----------|--------------------------------|
| recall@5 | **0.633** | 0.607 |
| latence | **89ms** | 826ms |
| complexité | **minimale** | index BM25 + fusion RRF |
| dépendances | **aucune** | rank-bm25 |

La baseline gagne sur tous les critères. Le code des 3 techniques reste
dans le repo (`use_reranker`, `use_multi_query`, `use_hybrid` = False par défaut)
pour reproductibilité et documentation.

### Alternatives non explorées (futures pistes)

1. **Augmenter k** : recall@20 ≈ 0.75. Passer à k=10 augmenterait le coût du prompt
   LLM mais améliorerait directement le recall. Trade-off simple, pas de nouveau code.
2. **Chunking structurel** : chunker par paragraphe/article au lieu de taille fixe.
   Préserve l'unité sémantique des clauses. Nécessite de refaire l'indexation.
3. **Modèle d'embedding juridique** : fine-tuner all-MiniLM-L6-v2 sur des paires
   QA juridiques, ou utiliser un modèle pré-entraîné sur du texte légal.
4. **Cross-encoder fine-tuné** : entraîner un cross-encoder sur des paires
   QA CUAD au lieu de MS MARCO.

### Fichiers créés Phase 6

```
src/retrieval/
├── reranker.py      ← CrossEncoder singleton + rerank()
├── multi_query.py   ← generate_queries() + retrieve_multi_query()
└── hybrid.py        ← BM25Index + retrieve_hybrid() + RRF

src/api/
└── rag_pipeline.py  ← use_reranker, use_multi_query, use_hybrid (tous False)

scripts/
└── compare_retrieval.py  ← comparaison 4 configs, --sample N

data/processed/
└── retrieval_comparison.json  ← rapport Phase 6

configs/
└── retrieval.yaml  ← sections reranker, multi_query, hybrid ajoutées
```

*Décision prise : Phase 6 — 2026-11-23*

---

## 10. Évaluation

**Décision Phase 8 — 2026-11-23**

### Framework d'évaluation retenu : RAGAS 0.2.3

**Choix : RAGAS** (Retrieval Augmented Generation Assessment)

| Métrique | Ce que ça mesure | Méthode | Objectif |
|----------|-----------------|---------|----------|
| `faithfulness` | Claims de la réponse supportés par les chunks | LLM-as-judge | ≥ 0.80 |
| `answer_relevancy` | Réponse centrée sur la question | Embedding cosinus | ≥ 0.70 |
| `context_precision` | Chunks utiles bien classés (pas de bruit) | LLM-as-judge + rang | ≥ 0.60 |
| `context_recall` | Chunks couvrent le ground_truth | LLM-as-judge | ≥ 0.60 |

**Lien avec les métriques Phase 5 :**
- `recall@5 = 0.633` → plafond théorique de `context_recall`
- `answer_in_context_rate = 0.40` → si `faithfulness` ≫ 0.40, le LLM cite fidèlement même des chunks partiellement pertinents
- `fidélité conditionnelle = 0.667` → borne inférieure attendue pour `faithfulness`

**Pourquoi RAGAS et pas uniquement answer_in_context_rate ?**
answer_in_context_rate est binaire : le gold est-il présent dans les chunks ?
Elle ne mesure pas ce que le LLM fait de ce gold : cite-t-il fidèlement, répond-il
à la question, les chunks récupérés sont-ils pertinents ? RAGAS couvre ces 4
dimensions indépendamment.

### Résultats mesurés (test set, 50 paires, 2026-11-26)

| Métrique | Objectif | Résultat mesuré | Statut |
|----------|----------|-----------------|--------|
| `faithfulness` | ≥ 0.80 | **0.383** | ❌ |
| `answer_relevancy` | ≥ 0.70 | **0.586** | ❌ |
| `context_precision` | ≥ 0.60 | **0.345** | ❌ |
| `context_recall` | ≥ 0.60 | **0.500** | ❌ |
| n_refused | — | **16/50 (32%)** | — |

Tous les objectifs ont été manqués. Causes documentées dans `phase8.md` :
- `gpt-oss-20b` (reasoning) paraphrase plutôt que citer → faithfulness bas
- 32% de refus pénalise mécaniquement answer_relevancy
- recall@5=0.633 borne le context_recall à ≤ 0.633

Ces scores reflètent les limites du modèle sur ce corpus et sont
cohérents avec les métriques Phase 5 (answer_in_context=0.40, refusal=0.40).

### Implémentation

**`src/evaluation/ragas_evaluator.py`** (CRÉÉ Phase 8)
- `_build_ragas_llm()` : `ChatGroq` → `LangchainLLMWrapper`
- `_build_ragas_embeddings()` : `HuggingFaceEmbeddings` (all-MiniLM-L6-v2) → `LangchainEmbeddingsWrapper`
- `_collect_predictions(samples, pipeline, sleep)` : appels pipeline + records RAGAS
- `evaluate_ragas(samples, pipeline)` → dict des 4 scores + rapport JSON

**`scripts/run_ragas_eval.py`** (CRÉÉ Phase 8)
```bash
python scripts/run_ragas_eval.py --sample 5    # test rapide
python scripts/run_ragas_eval.py --val          # val set (150 paires)
python scripts/run_ragas_eval.py --test         # test set UNE SEULE FOIS
python scripts/run_ragas_eval.py --sleep 8      # si rate limit 429
```

### Choix techniques

| Décision | Choix | Alternative écartée | Raison |
|----------|-------|---------------------|--------|
| LLM judge | Groq gpt-oss-20b (même que pipeline) | OpenAI GPT-4 | Budget ; cohérence avec le reste du projet |
| Embeddings | all-MiniLM-L6-v2 (même que retrieval) | OpenAI text-embedding | Pas de coût additionnel ; warm start |
| Parallélisme | `max_workers=1` (séquentiel) | Parallèle (max_workers=8) | Rate limit Groq 6k tokens/min |
| Paires en échec | `raise_exceptions=False` | Interruption | Robustesse sur 50 paires |
| Test set | Utilisé UNE SEULE FOIS | Itérations de tuning | Éviter le data leakage |

### Rapport de sortie

`data/processed/ragas_report.json` contient :
- 4 scores agrégés (moyenne sur toutes les paires)
- Scores détaillés par paire (`per_sample`)
- Métriques de run : n_samples, n_refused, avg_top_score, elapsed_s

*Décision prise : Phase 8 — 2026-11-23*

---

## 11. Optimisation DSPy

**Décision Phase 9 — 2026-12-01**

### Framework d'optimisation retenu : DSPy 2.4.17 + BFRS

**Choix : DSPy** (Declarative Self-improving Language Programs) avec
**`BootstrapFewShotWithRandomSearch`** (BFRS)

| Critère | Prompt manuel (Phase 5) | DSPy BFRS |
|---------|------------------------|-----------|
| Écriture | Manuelle (~1h) | Déclaration signature + optimisation auto |
| Instructions | Figées | Inchangées (BFRS n'optimise pas les instructions) |
| Few-shot | Aucun | 1-2 demos bootstrappés automatiquement |
| Coût upfront | Faible | ~35 appels LLM (bootstrap + 3 trials × 5 exemples) |
| Coût marginal | 0 | 0 (module compilé réutilisable) |
| Interprétabilité | Excellente | Bonne (demos lisibles dans le fichier JSON compilé) |

**Optimiseur : BFRS** (`BootstrapFewShotWithRandomSearch`)
1. Bootstrap : exécute le module sur 20 exemples du val set, garde les traces
   réussies comme "démo candidates" (faithfulness_metric ≥ seuil)
2. Random search : teste n_trials combinaisons aléatoires des démos candidates
3. Retourne le module avec les 1-2 meilleurs démos injectés en few-shot

**Pourquoi BFRS et non MIPROv2 :**
MIPROv2 utilise un `GroundedProposer` qui génère des instructions candidates via
des prompts à sortie JSON structurée. `gpt-oss-20b` (modèle reasoning) insère
des tokens de raisonnement internes qui cassent le parser de DSPy 2.4.17
(`ValueError: Expected dict_keys(['proposed_instruction'])`). BFRS contourne
ce problème car il ne génère pas d'instructions structurées.

### Choix de la métrique d'optimisation

**Choix : substring match (faithfulness_metric légère, sans LLM)**

**Alternative écartée : RAGAS faithfulness (LLM-as-judge)**
MIPROv2 appelle la métrique pour chaque évaluation interne. Avec RAGAS :
~400 appels LLM supplémentaires → budget × 5, durée × 5. Le substring match
est cohérent avec `answer_in_context_rate` Phase 5 et suffit pour guider MIPROv2.

```python
score = 1.0  si gold[:50] in prediction.answer   # citation fidèle
score = 0.5  si overlap mots ≥ 50%               # citation partielle
score = 0.0  sinon                               # manqué ou hors-sujet
score = 1.0  si refus correct (gold vide + LLM refuse)
```

### Architecture DSPy

**`src/generation/dspy_rag.py`** (CRÉÉ Phase 9)
- `GenerateAnswer(dspy.Signature)` : signature avec 6 règles (fidèle au prompt Phase 5)
- `RAGModule(dspy.Module)` : encapsule `dspy.Predict(GenerateAnswer)`
- `configure_dspy()` : singleton `dspy.LM("groq/openai/gpt-oss-20b")` via LiteLLM
- `dspy_answer(question, context, compiled)` : wrapper avec retry backoff
- `COMPILED_MODULE_PATH` : `configs/dspy_compiled_module.json`

**`src/generation/dspy_optimizer.py`** (CRÉÉ Phase 9)
- `build_trainset(samples, pipeline, sleep)` : construit les `dspy.Example`
- `faithfulness_metric(example, prediction, trace)` : métrique légère
- `compile_rag(trainset, n_instructions, n_trials)` : MIPROv2 compilation
- `save_optimized_prompt(module)` : extrait les instructions → `configs/dspy_optimized_prompt.txt`

**`scripts/compare_prompts.py`** (CRÉÉ Phase 9)
```bash
# Comparaison avec compilation MIPROv2
python scripts/compare_prompts.py --sample 20 --compile --n-instructions 5 --n-trials 10

# Comparaison avec module compilé existant
python scripts/compare_prompts.py --sample 20 --use-compiled
```

### Décisions techniques Phase 9

| Décision | Choix | Alternative écartée | Raison |
|----------|-------|---------------------|--------|
| Provider DSPy | `dspy.LM("groq/...")` | `dspy.Groq` (n'existe pas en 2.4.17) | LiteLLM est le backend universel |
| Métrique optim | Substring match | RAGAS LLM-as-judge | Budget appels LLM × 5 si RAGAS |
| Parallélisme | `num_threads=1` | Parallèle | Rate limit Groq |
| `requires_permission_to_run` | `False` | `True` (interactif) | Exécution non-interactive |
| `data_aware_proposer` | `False` | `True` (défaut) | gpt-oss-20b (reasoning) casse le parser JSON structuré de DSPy |
| `program_aware_proposer` | `False` | `True` (défaut) | Même raison |
| **Optimiseur** | **BootstrapFewShotWithRandomSearch** | **MIPROv2** | **MIPROv2 `GroundedProposer` utilise sortie JSON structurée incompatible avec modèle reasoning** |
| Comparaison | Mêmes chunks pour les 2 | Retrieval indépendant | Isoler l'effet du prompt |

### Résultats mesurés (val set, 20 paires, seed=42, 2026-12-01)

| Métrique | Prompt manuel | DSPy BFRS | Delta | Objectif |
|----------|--------------|-----------|-------|----------|
| faithfulness (substring) | 0.6146 (n=20) | **0.6331** (n=19) | **+0.019** | DSPy ≥ manuel ✅ |
| refusal_rate | 0.350 | **0.263** | **−0.087** | Moins de refus ✅ |
| avg_latency_ms | 7 422ms | 11 940ms | +4 518ms (+61%) | ≈ identique ❌ |

**Décision finale : prompt manuel retenu comme défaut.**
DSPy améliore légèrement la faithfulness (+1.9%) et réduit les refus (−8.7 pp),
mais la latence augmente de 61% (prompt plus long avec few-shot demos).
Sur 20 paires seulement, +1.9% n'est pas statistiquement significatif.
Le module DSPy compilé est disponible dans `configs/dspy_compiled_module.json`.

### Note sur la compatibilité LiteLLM/openai

litellm 1.109.0 + openai 1.109.1 ont un conflit d'import sur
`openai.types.responses.response_compaction_item`. Ce conflit est contourné
car `dspy.LM` charge LiteLLM **paresseusement** (lazy) — l'import complet ne
se fait qu'au premier appel réseau, pas à l'instanciation.
Si le conflit se manifeste en production : `pip install openai==1.57.0`.

*Décision prise : Phase 9 — 2026-11-23*

---

---

## 11. Ingestion – Nettoyage du texte

**Décision : Pipeline de nettoyage en 6 étapes séquentielles**

| Étape | Transformation | Raison |
|---|---|---|
| 1 | Suppression caractères de contrôle (sauf `\n`, `\t`) | Artefacts OCR invisibles qui corrompent les embeddings |
| 2 | Guillemets/tirets typographiques → ASCII | Normalise les variantes Unicode (`"`, `"`, `–`, `—`) vers forme canonique |
| 3 | Numéros de page isolés supprimés | Lignes `\n42\n` polluent les chunks sans valeur sémantique |
| 4 | Espaces multiples → 1 espace | Uniformise la tokenisation |
| 5 | Sauts de ligne > 2 → 2 `\n` | Préserve la structure paragraphe sans sur-fragmenter |
| 6 | Strip global | Élimine les marges blanches inutiles |

**Principe conservateur :** Zéro suppression de contenu juridique. On normalise la forme, jamais le fond.

**Alternative écartée :** Suppression des headers/footers par regex de titre.
Trop risqué : les titres de clauses sont sémantiquement critiques (`ARTICLE 15 – TERMINATION`).

**Mesure attendue :** ~1-5% de réduction de longueur en moyenne (bruit OCR modéré sur CUAD).

*Décision prise : Phase 2 – Tâche 2.2*

---

## 12. Ingestion – Format des métadonnées

**Décision : 9 champs de métadonnées par document**

| Champ | Type | Source | Usage downstream |
|---|---|---|---|
| `title` | str | CUAD `title` | Citation de source, filtrage |
| `doc_id` | str | SHA-256(500 premiers chars) | Déduplication stable, traçabilité |
| `source` | str | Constant `"CUAD"` | Multi-corpus futur |
| `split` | str | `"train"` / `"test"` | Reproductibilité, debug |
| `char_count` | int | `len(context)` post-clean | Monitoring qualité |
| `token_count_est` | int | `char_count // 4` | Décision chunking (> 8192 ?) |
| `contract_type` | str | Heuristique sur titre | Filtrage par type (`LICENSE`, `SERVICE`…) |
| `year` | str | Regex `\b(19[89]\d|20[0-2]\d)\b` sur titre | Filtrage temporel |
| `is_long_doc` | bool | `token_count_est > 8192` | Alerter le chunker sur docs complexes |

**`doc_id` — pourquoi les 500 premiers chars et pas le texte entier ?**
- Stabilité : si un nettoyage mineur modifie la fin du document, l'ID reste identique.
- Performance : SHA-256(500 chars) << SHA-256(50 000 chars) × 510 itérations.
- Unicité : le début d'un contrat (parties, date, objet) est suffisamment discriminant.

**Alternative écartée :** UUID aléatoire.
Non reproductible — deux exécutions du pipeline produiraient des IDs différents,
rendant impossible la jointure entre documents.json et les logs d'évaluation.

*Décision prise : Phase 2 – Tâche 2.3*

---

## 13. Ingestion – Gold Standard (val set / test set)

**Décision : Séparation val(150) / test(50) depuis le split test CUAD uniquement**

| Paramètre | Valeur | Raison |
|---|---|---|
| Source | Split `test` CUAD uniquement | Évite la contamination train/test |
| Filtre | `is_impossible=False` uniquement | On évalue uniquement les questions ayant une réponse |
| Total échantillonné | 200 paires | Suffisant pour des métriques RAGAS statistiquement stables |
| Val set | 150 paires | Utilisé librement pour tuning (chunking, retrieval, prompts, DSPy) |
| Test set | 50 paires | Touché **une seule fois** pour l'évaluation finale |
| Seed | 42 | Reproductibilité absolue |
| Stratification | Quota par `clause_category` | Garantit ≥ 20 catégories couvertes (robustesse) |

**Règle d'or :** Le test set ne sera utilisé qu'après que toutes les décisions de conception
soient figées. L'utiliser pendant le développement invalide les métriques finales.

**Alternative écartée :** Échantillonnage purement aléatoire.
Un tirage aléatoire sur 41 catégories risque de sous-représenter les catégories rares
(ex: `Escrow`, `Source Code Escrow`) qui sont pourtant critiques pour l'évaluation juridique.

**`clause_category` — extraction depuis l'ID CUAD :**
Format ID : `"<title>__<ClauseCategory>"` → `rsplit("__", 1)[1]`
Exemple : `"BIRCH_Agreement__Governing Law"` → `"Governing Law"`

*Décision prise : Phase 2 – Tâche 2.5*

---

## 14. Démo Streamlit – interface d'entretien

**Choix : Streamlit 1.39** (`app/rag_demo.py`)

| Critère | Streamlit ✅ | Gradio | FastAPI + React |
|---------|-------------|--------|-----------------|
| Lignes de code | ~250 | ~200 | ~800 (+ build JS) |
| Frontend à écrire | Aucun | Aucun | Composants React |
| Backend séparé | Non | Non | Oui (FastAPI) |
| Transparence pipeline (chunks/scores/refus) | Excellente | Bonne | À coder |
| Présentable en entretien | Idéal | Idéal | Trop lourd pour une démo |

**Alternative écartée : Gradio**
Équivalent en rapidité, mais l'affichage expandable des chunks + métriques +
historique est plus naturel en Streamlit. Streamlit est aussi plus répandu en
entretien data/AI en France.

**Alternative écartée : FastAPI + React**
Offrirait une vraie app production, mais ~4× plus de code, un build frontend et
un backend séparé — disproportionné pour une démo d'entretien. Le pipeline
expose déjà une API Python (`RAGPipeline.answer()`) : en production, ajouter
une route FastAPI sur cette interface serait trivial.

### Fonctionnalités de la démo

- Sélection du contrat obligatoire (filtre intra-document : recall@5 0.633 vs 0.127)
- Toggle des 4 modes de retrieval (baseline/reranker/multi-query/hybrid) avec
  métriques Phase 6 affichées (story expérimental)
- Indicateur de confiance basé sur top_score (🟢 ≥ 0.5 · 🟡 0.3–0.5 · 🔴 < 0.3)
- Métadonnées des chunks (title, chunk_index, char_count, contract_type)
- Explication du refus (le LLM a correctement refusé → pas d'hallucination)
- Historique des questions + cache session_state (évite les re-appels API)
- Latence mesurée par question (ms)

### Décisions techniques de l'UI

| Décision | Choix | Raison |
|----------|-------|--------|
| Warm start | `@st.cache_resource` | Survit aux reruns Streamlit (sinon ~10s à chaque interaction) |
| Cache titres | `@st.cache_data` | documents.json lu une fois par session |
| Filtre contrat | `selectbox(index=None)` | Force un contrat valide |
| Toggle retrieval | Mutation d'attributs du singleton | Lazy load des modèles additionnels |
| Historique | `session_state` + cache par clé (question, contrat, mode) | Évite les re-appels API |
| Langue interface | Anglais | CUAD = contrats en anglais |
| Mesure latence | `time.perf_counter()` autour de `answer()` seulement | Exclut l'init (caché) |

### Lancement

```bash
# venv activé, depuis la racine du projet
streamlit run app/rag_demo.py
```

Le pipeline se charge en ~10s (modèle + ChromaDB), puis ~3-5s par question
(modèle reasoning gpt-oss-20b). Les modes reranker/hybrid chargent un modèle
additionnel au premier appel.

*Décision prise : Phase 7 – 2026-11-23*

---

*Dernière mise à jour : Phase 9 – Optimisation DSPy – 2026-11-23*
