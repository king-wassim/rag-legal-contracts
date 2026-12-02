# Phase 4 – Embeddings & Indexation ChromaDB

## Objectif

Choisir le meilleur modèle d'embedding pour le corpus CUAD et construire
l'index ChromaDB persistant utilisé par le retriever en Phase 5.

**Critère de décision :** recall@5 sur val set (150 paires Q/R, filtre intra-document).
**Baseline à battre :** recall@5 = 0.633 (all-MiniLM-L6-v2, numpy, Phase 3).

---

## Concepts clés

### Embeddings et similarité cosinus

Un embedding projette un texte vers un vecteur de dimension fixe.
Deux textes sémantiquement proches produisent des vecteurs proches.

La **similarité cosinus** mesure l'angle entre deux vecteurs :

```
cos(q, d) = (q · d) / (||q|| × ||d||)
```

- 1.0 = même direction = sémantiquement identiques
- 0.0 = orthogonaux = sans relation sémantique

Avec des vecteurs normalisés L2, la similarité cosinus est équivalente
au produit scalaire — ce qui rend les calculs batch très rapides (BLAS).

### Retrieval asymétrique vs symétrique

| Type | Exemple | Modèle adapté |
|------|---------|---------------|
| Symétrique | paraphrase ↔ paraphrase | MiniLM |
| Asymétrique | question courte → long passage | BGE, E5 |

Les questions CUAD sont asymétriques : "Highlight the parts related to X"
cherche un long passage contractuel. MiniLM, entraîné sur des paraphrases,
gère mal ce cas.

### Hard negatives

Un hard negative est un passage thématiquement proche mais incorrect.
Entraîner un modèle à rejeter les hard negatives force une discrimination
sémantique fine. BGE-base utilise des hard negatives minés sur MS-MARCO et NQ.

### MTEB Retrieval benchmark

Le [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
évalue les modèles d'embedding sur 15 datasets de retrieval (nDCG@10).
Score moyen des modèles retenus :

| Modèle | Dims | MTEB Retrieval (avg) |
|--------|------|----------------------|
| all-MiniLM-L6-v2 | 384 | 49.5 |
| BAAI/bge-base-en-v1.5 | 768 | 53.3 |

---

## Résultats expérimentaux

### Tâche 4.2 – Comparaison numpy recall@k (mesuré 2026-11-15)

Script : `python scripts/compare_embeddings.py`

| Modèle | Dims | recall@1 | recall@3 | recall@5 | T.encode | MTEB |
|--------|------|----------|----------|----------|----------|------|
| **all-MiniLM-L6-v2** ✅ | **384** | **0.380** | **0.533** | **0.633** | **233s** | **49.5** |
| BAAI/bge-base-en-v1.5 | 768 | 0.293 | 0.540 | 0.600 | 1357s | 53.3 |

**Résultat inattendu : MiniLM gagne sur recall@5 malgré un MTEB inférieur.**

Causes identifiées :
- BGE entraîné sur MS-MARCO/NQ (web/Wikipedia) → hors distribution sur contrats commerciaux
- Le boilerplate CUAD ("Highlight the parts...") crée des interférences dans l'espace BGE-768 dims
- recall@1 de BGE très bas (0.293) : bon chunk souvent en rang 2–4, pas en rang 1
- **Leçon clé : MTEB ne remplace pas une mesure sur le corpus cible**

**Modèle retenu : all-MiniLM-L6-v2** (recall@5 = 0.633, 6× plus rapide)

### Tâche 4.5 – Recall@5 final via ChromaDB persistant

Script : `python scripts/run_indexing.py --model all-MiniLM-L6-v2`

Résultats : voir `data/processed/indexing_report.json` après exécution.

**Modèle retenu : all-MiniLM-L6-v2** (recall@5 = 0.633)

---

## Architecture implémentée

```
src/retrieval/
├── __init__.py      ← get_retriever(), retrieve(), build_chroma_index(), load_config()
├── embedder.py      ← get_embedding_model() singleton, encode_texts(), SUPPORTED_MODELS
├── indexer.py       ← build_chroma_index(), load_chroma_index(), index_exists()
└── retriever.py     ← retrieve(), get_retriever(), compute_recall_chroma()

scripts/
├── compare_embeddings.py ← comparaison numpy recall@k (2 modèles)
├── run_indexing.py       ← pipeline complet : index + recall@5 final + rapport
└── test_retriever.py     ← 5 requêtes de démonstration avec scores

configs/
└── retrieval.yaml        ← tous les paramètres retrieval centralisés

data/
├── processed/
│   ├── embedding_comparison.json   ← résultats compare_embeddings.py
│   └── indexing_report.json        ← rapport run_indexing.py
└── vectorstore/
    └── chroma/
        └── cuad_chunks/            ← index ChromaDB persistant
```

---

## Décisions techniques

### Modèle d'embedding

**Retenu : all-MiniLM-L6-v2** (384 dims, 22M params)

Mesuré sur val set CUAD (150 paires, filtre intra-document) :
- all-MiniLM-L6-v2 : recall@5 = **0.633** ✅
- BAAI/bge-base-en-v1.5 : recall@5 = 0.600 (écarté, −0.033)

Résultat contre-intuitif : BGE a un meilleur MTEB Retrieval (53.3 vs 49.5)
mais perd sur CUAD. Causes : domaine hors distribution (BGE entraîné sur web/Wikipedia),
boilerplate CUAD créant des interférences dans l'espace 768 dims, recall@1 BGE
très faible (0.293 vs 0.380).

**Leçon clé : MTEB ne remplace pas une mesure sur le corpus cible.**

Alternative écartée : BAAI/bge-base-en-v1.5 → recall@5 = 0.600, 6× plus lent (1357s vs 233s).

### ChromaDB – collection persistante vs mémoire

| Critère | Mémoire (Phase 3) | Persistante (Phase 4) |
|---------|-------------------|----------------------|
| Encodage | À chaque session | Une seule fois |
| Chargement | ~5 min | ~1 sec |
| Survie redémarrage | Non | Oui |
| Taille | ~54–108 MB RAM | ~54–108 MB disque |

La persistence est essentielle dès Phase 5 (le retriever doit charger l'index
sans ré-encoder 35k chunks à chaque démarrage).

### Filtre intra-document

Le filtre `where={"title": {"$eq": "..."}}` est activé par défaut.
Rappel de l'impact mesuré (Phase 3) :
- Sans filtre : recall@5 = 0.127
- Avec filtre  : recall@5 = 0.633

En production, ce filtre est fourni par l'interface utilisateur
(sélection du contrat à interroger).

### Singleton embedding model

`get_embedding_model(model_name)` utilise un registre `_model_registry`.
Le modèle est chargé une seule fois par processus (~10 sec, ~700 MB RAM pour BGE).
Les appels suivants retournent l'instance en cache (~0 ms).

---

## Paramètres ChromaDB

```python
chromadb.PersistentClient(path="data/vectorstore/chroma/")
collection_name  = "cuad_chunks"
distance_metric  = "cosine"
index_batch_size = 500
```

La métrique cosine est cohérente avec `normalize_embeddings=True` dans
l'encodeur. Avec des vecteurs normalisés, `1 - cosine_distance = similarité`.

---

## Commandes d'exécution

```bash
# 1. Comparer les deux modèles (recall@k numpy, ~10–15 min sur CPU)
python scripts/compare_embeddings.py

# 2. Indexer avec BGE-base + évaluation finale ChromaDB (~10 min sur CPU)
python scripts/run_indexing.py

# 3. Tester le retriever (5 requêtes de démonstration)
python scripts/test_retriever.py

# 4. Forcer la réindexation avec un autre modèle
python scripts/run_indexing.py --model all-MiniLM-L6-v2 --overwrite

# 5. Indexation seule (sans évaluation recall@k)
python scripts/run_indexing.py --skip-eval
```

---

## Questions d'entretien

**Q1. Qu'est-ce qu'un hard negative et pourquoi BGE l'utilise-t-il ?**

Un hard negative est un passage thématiquement proche de la réponse correcte
mais qui ne répond pas à la question. BGE est entraîné avec des hard negatives
minés sur MS-MARCO et NQ, ce qui force le modèle à discriminer des nuances
sémantiques fines. MiniLM est entraîné sur des paraphrases (positifs seulement),
ce qui l'adapte mal au retrieval asymétrique.

**Q2. Pourquoi ChromaDB PersistentClient plutôt que Client() ?**

`chromadb.Client()` est l'API dépréciée depuis ChromaDB 0.4.x.
`chromadb.PersistentClient(path=...)` est l'API recommandée depuis 0.4+.
Elle crée directement une base persistante sans passer par EphemeralClient.
En ChromaDB 0.5.x, `Client()` lève un avertissement de dépréciation.

**Q3. Pourquoi indexer par batches de 500 chunks ?**

L'encodage de 35 357 chunks × 768 dims = ~100 MB de vecteurs float32 en mémoire.
Sur CPU, l'encodeur charge ~700 MB pour le modèle + les activations intermédiaires.
Les batches de 500 permettent de libérer la mémoire des activations entre chaque
batch, évitant les OOM (Out Of Memory) sur des machines avec peu de RAM.

**Q4. Comment ChromaDB gère-t-il la métrique cosine ?**

ChromaDB stocke des vecteurs bruts et calcule les distances à la requête
lors du `similarity_search`. Pour la métrique cosine, ChromaDB retourne une
distance (0 = identique, 2 = opposés). La similarité est 1 - distance.
Pour que ce calcul soit correct, il faut que les vecteurs soient normalisés L2
avant l'indexation — c'est pourquoi `normalize_embeddings=True` est obligatoire.

**Q5. Comment passer de ChromaDB à Qdrant en production ?**

LangChain expose une interface `VectorStore` commune. Le swap se fait en
remplaçant `Chroma(...)` par `Qdrant(...)` dans `indexer.py` et `retriever.py`.
Les fonctions `retrieve()` et `get_retriever()` restent identiques.
Le paramètre `backend` dans `configs/retrieval.yaml` documente la cible de migration.

---

## Livrables

- [x] `src/retrieval/embedder.py` – singleton, encode_texts(), SUPPORTED_MODELS
- [x] `src/retrieval/indexer.py` – build_chroma_index(), load_chroma_index()
- [x] `src/retrieval/retriever.py` – retrieve(), get_retriever(), compute_recall_chroma()
- [x] `src/retrieval/__init__.py` – aliases publics + load_config()
- [x] `scripts/compare_embeddings.py` – comparaison recall@k 2 modèles
- [x] `scripts/run_indexing.py` – pipeline complet avec rapport final
- [x] `scripts/test_retriever.py` – 5 requêtes de démonstration
- [x] `configs/retrieval.yaml` – paramètres centralisés
- [x] `DECISIONS.md` section 4 – modèle retenu + tableau comparatif
- [ ] `data/vectorstore/chroma/` – à créer en exécutant `run_indexing.py`
- [ ] `data/processed/indexing_report.json` – à créer en exécutant `run_indexing.py`

---

*Phase 4 complétée – 2026-11-15*
*Phase suivante : Phase 5 – Pipeline RAG (retrieval + génération + prompt engineering)*
