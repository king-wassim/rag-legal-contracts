# Phase 3 – Chunking

> Résumé complet de la Phase 3 : concepts, implémentation, métriques, questions d'entretien.

---

## Objectif

Découper les 509 Documents LangChain (Phase 2) en chunks optimaux pour le retrieval.
Le critère de décision : **recall@5 sur le val set (150 paires Q/R)**.

---

## Ce qui a été construit

```
src/chunking/
├── __init__.py      ← run_chunking_pipeline() + alias publics
├── splitter.py      ← chunk_documents() avec métadonnées enrichies
└── evaluator.py     ← recall@k intra-document, tableau comparatif

scripts/
├── run_chunking.py  ← pipeline complet (4 étapes, rapport final)
├── compare_configs.py    ← comparaison A/B/C
├── compare_config_d.py   ← Config D vs Config C
└── error_analysis.py     ← analyse des 55 échecs

data/processed/
├── documents.json   ← 509 Documents LangChain (Phase 2, inchangé)
└── chunks.json      ← 35 357 chunks, Config C, 48.9 MB
```

---

## Concept 1 — RecursiveCharacterTextSplitter

Le RCTS découpe en cascade de séparateurs, du plus fort au plus faible :

```
["\n\n", "\n", " ", ""]   ← séparateurs défaut

Pour chunk_size=1024 :
  1. Essaie de couper en \n\n (frontière paragraphe)
  2. Si le segment > 1024 : descend à \n
  3. Si encore > 1024 : descend à espace
  4. Dernier recours : coupe au caractère
```

**Résultat :** les coupures respectent les frontières naturelles du texte.
On ne coupe jamais au milieu d'un mot sauf cas extrême.

**chunk_overlap :** les N derniers chars du chunk précédent sont répétés en début du suivant.
Préserve le contexte de frontière — une clause qui référence "the preceding paragraph"
garde ce contexte dans son chunk.

---

## Concept 2 — recall@k

```
Pour chaque paire (question, réponse_gold) du val set :
  1. Chercher les k chunks les plus proches (cosine similarity)
  2. Vérifier si au moins un chunk CONTIENT la réponse gold
  3. recall@k = nb_hits / total_paires

recall@1  → le retriever doit retourner LE bon chunk en premier
recall@5  → il suffit qu'il soit dans le top-5 (mesure de couverture)
```

**Pourquoi recall et pas precision ?** En RAG, rater la réponse (faux négatif) est fatal :
le LLM hallucine. Un faux positif dans le top-5 est gérable : le LLM peut l'ignorer.

---

## Résultats — tableau comparatif des 4 configs

| Config | chunk | overlap | Séparateurs | Chunks | R@1 | R@3 | **R@5** | idx(s) |
|--------|-------|---------|-------------|--------|-----|-----|---------|--------|
| Config B | 256 | 64 | défaut | 145 057 | 0.173 | 0.307 | 0.353 | 224s |
| Config A | 512 | 50 | défaut | 68 830 | 0.280 | 0.433 | 0.533 | 189s |
| Config D | 1024 | 128 | juridiques | 35 743 | 0.380 | 0.540 | 0.633 | 145s |
| **Config C** ✅ | **1024** | **128** | **défaut** | **35 357** | **0.380** | **0.533** | **0.633** | **142s** |

**Config C retenue** : recall@5 maximal, la plus simple, la plus rapide à indexer.

---

## Config gagnante — Config C

```python
RecursiveCharacterTextSplitter(
    chunk_size    = 1024,
    chunk_overlap = 128,
    separators    = ["\n\n", "\n", " ", ""],
    keep_separator = True,
    length_function = len,
)
```

**Métriques finales (val set, 150 paires) :**
- recall@1 = 0.380
- recall@3 = 0.533
- recall@5 = **0.633**

**Corpus produit :**
- 35 357 chunks depuis 509 documents
- Taille moyenne : 774 chars | Médiane : 900 chars | Min : 1 | Max : 1 024

---

## Structure d'un chunk LangChain (chunks.json)

```python
Document(
    page_content = "ARTICLE 7 – TERMINATION\n7.1 Either party may...",
    metadata = {
        # Hérités du document parent
        "title":           str,   # ex: "LIMEENERGYCO_09_09_1999-EX-10-..."
        "doc_id":          str,   # SHA-256 du doc parent
        "source":          "CUAD",
        "split":           "train" | "test",
        "contract_type":   str,
        "year":            str,
        "is_long_doc":     bool,
        # Ajoutés par le chunker
        "chunk_index":     int,   # position dans le doc (0-indexé)
        "chunk_total":     int,   # nb chunks du doc parent
        "parent_doc_id":   str,   # = doc_id du parent (traçabilité)
        "chunk_size_cfg":  int,   # = 1024 (config utilisée)
        "char_count":      int,   # longueur de ce chunk
        "token_count_est": int,   # chars // 4
    }
)
```

---

## Concept 3 — Séparateurs juridiques (Config D)

Séparateurs prioritaires pour les contrats :
```python
["\nARTICLE ", "\nSection ", "\nSECTION ", "\n§", "\n\n", "\n", " ", ""]
```

**Hypothèse :** couper aux frontières d'articles/sections produit des chunks plus cohérents.

**Résultat mesuré :** recall@5 = 0.633, identique à Config C (delta = 0.000).

**Pourquoi ça n'aide pas ici ?**
- Seulement 23% des chunks contiennent `Section`, 3.1% contiennent `ARTICLE`
- 77% des chunks n'ont pas ces marqueurs → le RCTS tombe de toute façon sur `\n\n`
- Les séparateurs juridiques n'ont pas assez de frontières à exploiter dans CUAD

**Conclusion :** les séparateurs juridiques sont utiles sur des corpus très bien structurés
(ex: code légal officiel, règlements avec numérotation stricte). Sur CUAD (contrats
commerciaux divers), la structure est trop hétérogène.

---

## Concept 4 — Error analysis

**55 échecs sur 150 paires (recall@5 = 0).**

| Hypothèse | Cas | % |
|-----------|-----|---|
| Paraphrase / signal sémantique faible | 42 | 76% |
| Gold trop court (< 30 chars) | 8 | 15% |
| Signal faible (rang > 50) | 4 | 7% |
| Gold > chunk_size | 1 | 2% |
| Oracle miss | 0 | 0% |

**Insight clé :** oracle = 100% (toutes les réponses gold sont dans les chunks).
Le problème n'est pas le chunking — c'est l'embedding qui ne mappe pas bien
les questions CUAD (boilerplate "Highlight the parts...") aux passages exacts.

**Catégories 100% d'échec :**
- `Document Name` (5/5) : réponses très courtes (nom du fichier), aucun signal sémantique
- `Agreement Date` (2/2) : réponses = une date, présente dans de nombreux chunks

**Rang des chunks gold (echecs) :**
- 10 cas en rang 6-10 → presque bons, un reranker suffirait
- 12 cas en rang 11-20
- 19 cas en rang 21-50

**Principal levier Phase 4 :** tester `BAAI/bge-base-en-v1.5` (768 dims, meilleur MTEB
Retrieval anglais). Ce modèle est entraîné spécifiquement pour l'alignement question-passage.

---

## Note de design — retrieval intra-document

L'évaluation utilise un **filtre par `source_title`** (retrieval intra-document).

Sans filtre : recall@5 = **0.127** (toutes les questions boilerplate CUAD convergent
vers des chunks thématiquement similaires à travers le corpus entier).

Avec filtre : recall@5 = **0.633** (on cherche uniquement dans le bon document).

En production : filtre `where={"title": source_title}` dans ChromaDB/Qdrant.
C'est la pratique standard pour les bases de connaissances multi-documents.

---

## Questions d'entretien

### Q1 — Pourquoi RecursiveCharacterTextSplitter plutôt que CharacterTextSplitter ?

**Réponse :** `CharacterTextSplitter` coupe sur UN seul séparateur (ex: `\n\n`).
Si un paragraphe dépasse `chunk_size`, il coupe au caractère sans chercher de frontière
naturelle — résultat : mots coupés en deux, phrases tronquées.

`RecursiveCharacterTextSplitter` descend en cascade : il essaie `\n\n`, puis `\n`,
puis espace, puis caractère. Résultat : les coupures respectent toujours la frontière
naturelle la plus proche. Sur des documents juridiques avec de longs paragraphes,
c'est critique pour préserver l'intégrité des clauses.

### Q2 — Comment avez-vous choisi chunk_size=1024 ?

**Réponse :** Par mesure empirique, pas par intuition.
J'ai testé 3 configurations (256, 512, 1024) et mesuré recall@5 sur un val set de
150 paires Q/R. Config C (1024) donne recall@5=0.633 vs 0.533 pour 512 et 0.353 pour 256.

La raison : les clauses juridiques CUAD s'étendent typiquement sur 400-800 chars.
Un chunk de 256 chars ne capture qu'un fragment — l'embedding n'a pas assez de contexte.
Un chunk de 1024 contient généralement une clause complète.

**En entretien :** cette réponse montre que vous mesurez avant de décider, ce qui
distingue un travail professionnel d'un travail intuitif.

### Q3 — Votre recall@5 est 0.633 — c'est suffisant pour la production ?

**Réponse :** Non, pas directement. 0.633 signifie que dans 36.7% des cas, le
retriever rate la réponse — le LLM hallucinerait ou refuserait.

Mais c'est la **baseline embedding all-MiniLM-L6-v2** (modèle léger non spécialisé).
L'error analysis montre que 76% des échecs viennent du signal sémantique faible
entre les questions CUAD boilerplate et les passages — problème d'embedding, pas de chunking.

Le plan d'amélioration en Phase 4 est de tester `BAAI/bge-base-en-v1.5` (meilleur
MTEB Retrieval), et en Phase 6 d'ajouter du reranking (10 cas en rang 6-10 seraient
récupérés par un cross-encoder). L'objectif production est recall@5 ≥ 0.80.

### Q4 — Pourquoi avez-vous écarté les séparateurs juridiques (Config D) ?

**Réponse :** Mesure : recall@5 = 0.633, identique à Config C (delta = 0.000).
Inspection des chunks : seulement 23% contiennent `Section`, 3.1% `ARTICLE`.
Les contrats CUAD sont trop hétérogènes — certains utilisent "ARTICLE", d'autres "Section",
d'autres aucun marqueur. Les séparateurs juridiques n'ont pas assez de prises.

Principe Occam : à recall@5 égal, on choisit la config la plus simple.
Config D introduit une dépendance à la casse des marqueurs et pourrait sur-s'adapter
à CUAD sans généraliser à d'autres corpus juridiques.

---

## Métriques de synthèse

| Métrique | Valeur |
|----------|--------|
| Documents source | 509 |
| Chunks produits | 35 357 |
| Taille moyenne chunk | 774 chars |
| Médiane chunk | 900 chars |
| recall@1 (Config C) | 0.380 |
| recall@3 (Config C) | 0.533 |
| recall@5 (Config C) | **0.633** |
| Oracle recall (matching) | 1.000 |
| Temps chunking | 3.5s |
| Temps pipeline complet | 210s |
| Fichier produit | chunks.json (48.9 MB) |

---

*Phase 3 complétée — 2026-11-13*
*Prochaine étape : Phase 4 – Embeddings (comparaison all-MiniLM-L6-v2 vs BAAI/bge-base-en-v1.5)*
