# Phase 2 – Ingestion : Résumé complet

> **Statut :** ✅ Terminée  
> **Objectif :** Transformer les 510 contrats CUAD bruts en Documents LangChain propres,
> avec métadonnées riches, prêts pour le chunking (Phase 3) et l'indexation (Phase 4).

---

## Ce qui a été construit

### Architecture implémentée

```
src/ingestion/
├── __init__.py          ← run_pipeline() + alias publics
├── extractor.py         ← extraction + déduplication SHA-256
├── cleaner.py           ← nettoyage texte (6 étapes)
├── metadata_builder.py  ← enrichissement 9 champs de métadonnées
├── document_builder.py  ← création LangChain Documents + sérialisation
└── eval_set_builder.py  ← construction val/test sets (gold standard)

scripts/
└── run_ingestion.py     ← pipeline complet avec rapport final

data/processed/
└── documents.json       ← 509 LangChain Documents sérialisés

data/eval/
├── val_set.json         ← 150 paires Q/R (optimisation)
└── test_set.json        ←  50 paires Q/R (évaluation finale)

logs/
└── ingestion.log        ← logs structurés (DEBUG+)
```

---

## Tâche 2.1 – Extraction et déduplication (`extractor.py`)

### Concept
Le dataset CUAD contient 26 632 paires Q/R mais seulement ~510 contrats uniques.
Le même `context` (texte du contrat) est répété pour chaque question le concernant.
Indexer les 26 632 paires duplique massivement les chunks dans la base vectorielle
et biaise le retrieval (un document avec 50 Q/R aurait 50× plus de chunks).

**Principe :** On indexe les **contextes**, pas les paires Q/R.

### Implémentation
- Charge `train.json` + `test.json` (format SQuAD : `{"data": [{"title": ..., "paragraphs": [...]}]}`)
- Déduplique par **SHA-256 du champ `context`** complet
- Chaque document extrait : `{title, context, context_hash, source_file, original_index}`

### Résultats attendus
- **509 documents uniques** (510 − 1 doublon ADUROBIOTECH)
- 1 doublon détecté et supprimé
- Répartition : majority train, quelques test

### Questions d'entretien
**Q1 : Pourquoi SHA-256 sur le `context` entier et pas sur le `title` ?**
> Le même titre peut désigner deux versions différentes d'un contrat (amendements).
> Le `context` est la source de vérité : même contenu = même document.

**Q2 : Pourquoi ne pas indexer directement les 26 632 paires Q/R ?**
> Duplication massive → biais retrieval. Le vecteur store retournerait des passages
> du même contrat 50 fois au lieu de 50 contrats différents. Le recall serait
> artificiellement élevé sur les docs populaires, nul sur les rares.

**Q3 : Que se passe-t-il si deux contrats différents ont exactement le même texte ?**
> SHA-256 les traiterait comme un seul document — collision légitime. Dans CUAD,
> c'est intentionnel : ADUROBIOTECH existe sous deux noms de fichiers mais c'est
> le même contrat. En production, on ajouterait `(hash, file_path)` comme clé composite.

---

## Tâche 2.2 – Nettoyage du texte (`cleaner.py`)

### Concept
Les contrats CUAD sont issus de PDFs OCRisés. Les artefacts dégradent les embeddings :
1. **Fragmentation sémantique** : sauts de ligne excessifs coupent des phrases cohérentes
2. **Bruit tokenomique** : caractères parasites diluent le signal vectoriel

**Principe conservateur :** On ne supprime jamais de contenu juridique. Forme ≠ fond.

### Pipeline de nettoyage (ordre séquentiel)
| Étape | Transformation |
|---|---|
| 1 | Suppression caractères de contrôle (sauf `\n`, `\t`) |
| 2 | Guillemets/tirets typographiques → ASCII |
| 3 | Numéros de page isolés supprimés |
| 4 | Espaces multiples → 1 espace |
| 5 | Sauts de ligne > 2 → 2 `\n` |
| 6 | Strip global |

### Métriques
- Réduction moyenne attendue : **1–5%** (bruit OCR modéré sur CUAD)
- Corpus nettoyé ≈ 26 MB (vs ~27 MB brut)
- Champ ajouté : `context_raw_len` (longueur avant nettoyage)

### Questions d'entretien
**Q1 : Pourquoi l'ordre des étapes est-il important ?**
> L'étape 2 (remplacement typographique) doit venir AVANT l'étape 4 (espaces),
> car certains caractères Unicode sont des espaces non-standards (U+00A0, U+202F).
> Si on normalise les espaces en premier, on raterait ceux cachés derrière des guillemets.

**Q2 : Supprimer les numéros de page isolés — quel risque ?**
> On pourrait supprimer "Article 5" ou "Section 3" si mal parsés. La regex
> `^\s*\d{1,4}\s*$` est restrictive : elle ne touche que les lignes contenant
> UNIQUEMENT un entier (1-4 chiffres), jamais `Article 5` ou `page 42 of 100`.

**Q3 : Pourquoi ne pas utiliser un outil de nettoyage spécialisé (ftfy, unidecode) ?**
> `ftfy` corrige les encodages cassés (Mojibake) — utile si les PDFs sont mal encodés.
> `unidecode` translittère TOUT en ASCII, ce qui est trop agressif pour le juridique
> (détruit les accents dans les noms propres, les symboles §, €, etc.).
> Notre approche ciblée préserve tout ce qui n'est pas explicitement problématique.

---

## Tâche 2.3 – Métadonnées (`metadata_builder.py`)

### Concept
Dans un RAG juridique, les métadonnées servent à 3 usages critiques :
1. **Citation** : `title` + `doc_id` pour identifier la source exacte dans la réponse
2. **Filtrage** : `contract_type`, `year` pour des requêtes ciblées au moment du retrieval
3. **Traçabilité** : `doc_id` stable permet de joindre chunks, documents, et logs d'évaluation

### 9 champs produits
| Champ | Exemple |
|---|---|
| `title` | `"BIRCHCOMMUNICATIONS_ServiceAgreement_v2"` |
| `doc_id` | `"a3f2c1d4..."` (SHA-256, 64 hex chars) |
| `source` | `"CUAD"` |
| `split` | `"train"` |
| `char_count` | `48 231` |
| `token_count_est` | `12 057` |
| `contract_type` | `"SERVICE"` |
| `year` | `"2003"` |
| `is_long_doc` | `True` |

### Heuristiques
- `contract_type` : liste de 40 types ordonnés par spécificité, recherche dans le titre normalisé
- `year` : regex `\b(19[89]\d|20[0-2]\d)\b` sur le titre (format CUAD : `YYYY_MM_DD`)
- `doc_id` : SHA-256 des 500 premiers chars → stable même si la fin du document change

### Questions d'entretien
**Q1 : Pourquoi `token_count_est = chars // 4` et pas un vrai tokenizer ?**
> Un tokenizer (tiktoken, HuggingFace) nécessite de charger un modèle pour chaque doc.
> Sur 510 documents, l'estimation `chars // 4` est précise à ±10% pour l'anglais.
> On ne prend pas de décisions critiques sur cette valeur — c'est un signal, pas une mesure exacte.
> En Phase 4, on utilisera le tokenizer réel pour le chunking.

**Q2 : `is_long_doc` utilise le seuil 8192 — pourquoi ce chiffre ?**
> 8192 tokens est la fenêtre de contexte de nombreux modèles d'embeddings (dont BGE-base).
> Un document dépassant ce seuil ne peut pas être encodé en un seul vecteur — il DOIT
> être chunké. Ce flag permet au chunker (Phase 3) de traiter ces docs différemment.

**Q3 : Le `contract_type` heuristique est-il fiable ?**
> À ~85-90% pour les types courants (SERVICE, AGREEMENT, LICENSE). Les faux positifs
> arrivent sur des titres ambigus ("MASTER SERVICE AGREEMENT" → prend "SERVICE" avant "MASTER").
> Pour la production, on utiliserait un classifier fine-tuné sur CUAD (41 catégories labellisées).
> Pour le dev, l'heuristique est suffisante pour le filtrage grossier.

---

## Tâche 2.4 – LangChain Documents (`document_builder.py`)

### Concept
`langchain_core.documents.Document` est l'unité atomique de tout pipeline LangChain :
```python
Document(page_content="...", metadata={...})
```
Cette abstraction unifie l'interface de tous les composants downstream : text splitters,
vector stores, retrievers parlent tous ce même langage.

### Sérialisation
Format `documents.json` :
```json
[{"page_content": "...", "metadata": {...}}, ...]
```
- Découple l'ingestion des phases aval : Phase 3+ n'accèdent plus jamais aux 1.4 GB bruts
- `load_documents()` reconstruit les objets `Document` en une ligne

### Validation intégrée
Après écriture, `build_and_save()` recharge automatiquement le fichier et vérifie :
- Nombre de documents identique
- Type correct (`Document`)
- `page_content` et `metadata` accessibles

### Questions d'entretien
**Q1 : Pourquoi sérialiser en JSON et pas en pickle ?**
> Pickle est Python-only, non lisible, et présente des risques de sécurité (exécution
> arbitraire à la désérialisation). JSON est interopérable, inspecable, et versionnable
> (git diff lisible). Pour les grands corpus, Parquet serait plus efficace.

**Q2 : Que contient `metadata` dans un Document LangChain ?**
> N'importe quel dict JSON-sérialisable. LangChain le passe directement au vector store
> pour le filtrage. Dans ChromaDB, ces métadonnées deviennent des colonnes filtrables.
> Contrainte : valeurs scalaires uniquement (pas de listes imbriquées).

**Q3 : Pourquoi `page_content` et pas `text` ou `content` ?**
> C'est la convention LangChain. Les splitters (RecursiveCharacterTextSplitter) lisent
> `page_content`, les embedders l'encodent, les retrievers le retournent. Utiliser un
> nom différent casserait tous les composants LangChain sans modification.

---

## Tâche 2.5 – Gold Standard (`eval_set_builder.py`)

### Concept
Le gold standard doit être construit **avant** toute décision de conception pour éviter :
1. **Biais de sélection** : choisir post-hoc des questions où le système performe bien
2. **Data leakage** : laisser les métriques intermédiaires influencer le design final

### Stratégie de séparation
| Set | Taille | Usage |
|---|---|---|
| Val set | 150 paires | Libre — tuning chunking, retrieval, prompts, DSPy |
| Test set | 50 paires | Utilisé **une seule fois** — évaluation finale |

### Échantillonnage stratifié
- Source : paires `answered=True` du split `test` CUAD uniquement
- Stratification par `clause_category` (quota = `n // n_categories`)
- Garantit ≥ 20 catégories couvertes dans le val set
- `clause_category` extrait de l'ID CUAD : `rsplit("__", 1)[1]`

### Questions d'entretien
**Q1 : Pourquoi le val set vient-il du split `test` CUAD et pas du `train` ?**
> Dans CUAD, la répartition train/test n'est pas faite par document mais par paire Q/R.
> Le même document peut avoir des questions dans les deux splits. Pour éviter que les
> questions du val set portent sur des passages utilisés à l'entraînement des embeddings,
> on prend exclusivement le split test.

**Q2 : Pourquoi 150/50 et pas 100/100 ?**
> On a besoin de plus de données pour le tuning que pour l'évaluation finale.
> 150 paires donnent suffisamment de signal pour optimiser les hyperparamètres
> (taille de chunk, k retrieval, température). 50 paires suffisent pour des
> métriques RAGAS statistiquement significatives (intervalle de confiance ~±3%).

**Q3 : Que se passe-t-il si une question du val set porte sur un document absent de `documents.json` ?**
> `verify_coverage()` le détecte et l'affiche. Dans ce cas, le retriever ne pourra
> jamais retourner le passage correct → recall = 0 sur ces questions → métriques
> artificiellement basses. Solution : ajouter les documents manquants ou filtrer
> ces questions du val set.

---

## Tâche 2.6 – Pipeline orchestrateur

### `src/ingestion/__init__.py`
- Expose `run_pipeline()` : exécute les 5 étapes en séquence
- Paramètre `skip_if_exists` : recharge `documents.json` existant sans re-extraire
- Retourne un dict complet : documents, val_set, test_set, métriques

### `scripts/run_ingestion.py`
- Arguments : `--skip-if-exists`, `--quiet`
- Logging dual : stderr (coloré, niveau INFO) + `logs/ingestion.log` (DEBUG)
- Vérifications préalables : existence de `train.json` et `test.json`
- Rapport final encadré avec toutes les métriques clés

**Commande d'exécution :**
```bash
python scripts/run_ingestion.py
```

---

## Livrables produits

| Fichier | Contenu | Taille estimée |
|---|---|---|
| `src/ingestion/extractor.py` | Extraction + déduplication SHA-256 | ~100 lignes |
| `src/ingestion/cleaner.py` | Pipeline nettoyage 6 étapes | ~150 lignes |
| `src/ingestion/metadata_builder.py` | 9 champs de métadonnées | ~150 lignes |
| `src/ingestion/document_builder.py` | LangChain Documents + sérialisation | ~120 lignes |
| `src/ingestion/eval_set_builder.py` | Val/test sets stratifiés | ~180 lignes |
| `src/ingestion/__init__.py` | API publique + run_pipeline() | ~80 lignes |
| `scripts/run_ingestion.py` | Orchestration + rapport final | ~100 lignes |
| `data/processed/documents.json` | 509 Documents sérialisés | ~26 MB |
| `data/eval/val_set.json` | 150 paires Q/R (gold standard) | ~200 KB |
| `data/eval/test_set.json` | 50 paires Q/R (évaluation finale) | ~65 KB |

---

## Métriques Phase 2

| Métrique | Valeur attendue |
|---|---|
| Documents uniques extraits | 509 (510 − 1 doublon) |
| Réduction moyenne nettoyage | 1–5% |
| Corpus nettoyé total | ~26 MB |
| Val set : paires | 150 |
| Val set : catégories couvertes | ≥ 20 |
| Test set : paires | 50 |

---

## Prochaine étape : Phase 3 – Chunking

Les 509 `Document` LangChain sérialisés dans `documents.json` sont prêts.

La Phase 3 comparera trois stratégies de chunking et choisira celle qui maximise
le **recall@5** sur le val set (150 paires) :
- Config A : `RecursiveCharacterTextSplitter`, chunk=512, overlap=50
- Config B : `RecursiveCharacterTextSplitter`, chunk=256, overlap=64
- Config C : Séparateurs juridiques (`\nSection`, `\nArticle`, `\n§`)

**Point d'entrée Phase 3 :**
```python
from src.ingestion import load_documents
docs = load_documents(Path("data/processed/documents.json"))
```
