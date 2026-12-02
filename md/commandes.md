# Commandes du projet RAG — CUAD Legal Knowledge Base

> Toutes les commandes se lancent depuis la **racine du projet** :
> `c:\Users\wassi\Documents\38-RAG\`
>
> Le venv doit être activé :
> ```
> venv\Scripts\activate
> ```

---

## Table des matières

1. [Activation de l'environnement](#1-activation-de-lenvironnement)
2. [Vérification de l'environnement](#2-vérification-de-lenvironnement)
3. [Phase 2 — Ingestion](#3-phase-2--ingestion)
4. [Phase 3 — Chunking](#4-phase-3--chunking)
5. [Phase 4 — Embeddings & Indexation](#5-phase-4--embeddings--indexation)
6. [Phase 5 — Pipeline RAG complet](#6-phase-5--pipeline-rag-complet)
7. [Phase 6 — Retrieval avancé](#7-phase-6--retrieval-avancé)
8. [Phase 7 — Démo Streamlit](#8-phase-7--démo-streamlit)
9. [Phase 8 — Évaluation RAGAS](#9-phase-8--évaluation-ragas)
10. [Phase 9 — Optimisation DSPy](#10-phase-9--optimisation-dspy)
11. [Gestion de la limite journalière Groq](#11-gestion-de-la-limite-journalière-groq)
12. [Changer la clé API Groq](#12-changer-la-clé-api-groq)
13. [Fichiers de checkpoint](#13-fichiers-de-checkpoint)

---

## 1. Activation de l'environnement

```powershell
# Activer le venv (PowerShell)
venv\Scripts\activate

# Vérifier que le bon Python est utilisé
python --version        # doit afficher Python 3.11.x
which python            # doit pointer vers venv\Scripts\python.exe
```

---

## 2. Vérification de l'environnement

```powershell
# Vérifier que toutes les dépendances sont installées
python scripts/check_env.py

# Vérifier la clé API Groq
python -c "from dotenv import load_dotenv; import os; load_dotenv('.env'); print('API key:', bool(os.getenv('GROQ_API_KEY')))"
```

---

## 3. Phase 2 — Ingestion

> **Statut : déjà exécuté.** Résultat : `data/processed/documents.json` (509 documents).

```powershell
# Re-exécuter l'ingestion complète (si nécessaire)
python scripts/run_ingestion.py

# Résultat attendu :
#   data/processed/documents.json  ← 509 documents avec 9 champs de métadonnées
#   logs/ingestion.log
```

---

## 4. Phase 3 — Chunking

> **Statut : déjà exécuté.** Résultat : `data/processed/chunks.json` (35 357 chunks).

```powershell
# Re-exécuter le chunking (si nécessaire)
python scripts/run_chunking.py

# Résultat attendu :
#   data/processed/chunks.json     ← 35 357 chunks, Config C (1024 chars, overlap 128)
```

---

## 5. Phase 4 — Embeddings & Indexation

> **Statut : déjà exécuté.** Résultat : `data/vectorstore/chroma/` (index ChromaDB).

```powershell
# Re-indexer (si nécessaire, prend ~142s sur CPU)
python scripts/run_indexing.py

# Comparer les modèles d'embedding (all-MiniLM vs BGE)
python scripts/compare_embeddings.py

# Résultat attendu :
#   data/vectorstore/chroma/        ← index ChromaDB persistant
#   data/processed/indexing_report.json
#   data/processed/embedding_comparison.json
```

---

## 6. Phase 5 — Pipeline RAG complet

> **Statut : déjà exécuté.**

```powershell
# Tester le pipeline end-to-end (une question sur un contrat)
python scripts/run_rag.py

# Évaluer la génération sur 20 paires (val set, seed=42)
python scripts/evaluate_generation.py --sample 20

# Évaluer sur le val set complet (150 paires, ~45 min)
python scripts/evaluate_generation.py

# Résultat attendu :
#   data/processed/generation_report.json
#   answer_in_context_rate = 0.40, refusal_rate = 0.40
```

---

## 7. Phase 6 — Retrieval avancé

> **Statut : déjà exécuté.** Résultat : baseline retenue (recall@5 = 0.633).

```powershell
# Comparer les 4 configurations de retrieval (150 paires, ~20 min)
python scripts/compare_retrieval.py

# Test rapide sur 20 paires
python scripts/compare_retrieval.py --sample 20

# Résultat attendu :
#   data/processed/retrieval_comparison.json
#   baseline=0.633, reranker=0.533, multi-query=0.580, hybrid=0.607
```

---

## 8. Phase 7 — Démo Streamlit

```powershell
# Lancer la démo (ouvre le navigateur automatiquement sur http://localhost:8501)
streamlit run app/rag_demo.py

# Note : le premier chargement prend ~10s (modèle + ChromaDB)
# Chaque question prend ~3-5s (modèle reasoning gpt-oss-20b)
```

**Utilisation de la démo :**
1. Sélectionner un contrat dans la liste déroulante (sidebar gauche)
2. Taper une question dans la zone de texte
3. Cliquer sur **Ask**
4. Voir : réponse citée, badge vert/rouge, top score, 5 chunks récupérés

---

## 9. Phase 8 — Évaluation RAGAS

### Lancement normal

```powershell
# TEST RAPIDE — 5 paires du val set (vérifier que ça marche, ~2 min)
python scripts/run_ragas_eval.py --sample 5

# VAL SET — 20 paires pour calibration (~15 min)
python scripts/run_ragas_eval.py --sample 20

# VAL SET COMPLET — 150 paires (~60 min)
python scripts/run_ragas_eval.py --val

# ÉVALUATION FINALE — test set 50 paires, UNE SEULE FOIS (~30 min)
python scripts/run_ragas_eval.py --test

# Augmenter le sleep si erreur 429 (rate limit par minute)
python scripts/run_ragas_eval.py --test --sleep 8
```

### Reprise après limite journalière

```powershell
# 1. Changer GROQ_API_KEY dans .env  (voir section 12)
# 2. Relancer avec --resume (même commande + --resume)

python scripts/run_ragas_eval.py --test   --resume
python scripts/run_ragas_eval.py --val    --resume
python scripts/run_ragas_eval.py --sample 20 --resume
```

**Résultats :**
```
data/processed/ragas_report.json
data/checkpoints/ragas_predictions_<set>.json  ← checkpoint (supprimer après succès)
```

**Objectifs :**
| Métrique | Objectif |
|----------|----------|
| faithfulness | ≥ 0.80 |
| answer_relevancy | ≥ 0.70 |
| context_precision | ≥ 0.60 |
| context_recall | ≥ 0.60 |

---

## 10. Phase 9 — Optimisation DSPy

### Commande unique recommandée (nouvelle)

```powershell
# Lancer autant de fois que nécessaire — le script sait où il en est
python scripts/run_phase9.py
```

À chaque lancement, il affiche l'état :
```
[ ] COMPILE       TODO    ← fait lors du 1er lancement
[✓] COMPILE       DONE
[ ] EVAL_MAN      TODO    ← fait lors du 2ème lancement
[✓] EVAL_MAN      DONE
[ ] EVAL_DSPY     TODO    ← fait lors du 3ème lancement
[✓] EVAL_DSPY     DONE
[ ] REPORT        TODO    ← fait lors du 4ème lancement (0 appel LLM)
[✓] REPORT        DONE
```

Budget par lancement :
| Lancement | Étape | Appels LLM | Tokens |
|-----------|-------|-----------|--------|
| 1 | COMPILE | ~35 | ~52 500 |
| 2 | EVAL_MAN | ~20 | ~30 000 |
| 3 | EVAL_DSPY | ~20 | ~30 000 |
| 4 | REPORT | 0 | 0 |
| **Total** | | **~75** | **~112 500** |

```powershell
# Comparer prompt manuel vs DSPy base (10 paires, ~5 min)
python scripts/compare_prompts.py --sample 10

# Avec module compilé existant (si configs/dspy_compiled_module.json existe)
python scripts/compare_prompts.py --sample 20 --use-compiled
```

### Avec compilation BFRS (recommandé — 3 étapes séparées)

```powershell
# Étape 1 — Construire le trainset (checkpointé, reprend après limite journalière)
python scripts/compare_prompts.py --sample 20 --build-only

# Étape 2 — Compiler BFRS depuis le trainset sauvegardé
# Défaut : 3 trials × 5 exemples = 15 appels = ~22 500 tokens (bien dans la limite)
python scripts/compare_prompts.py --sample 20 --compile-only
# Si tu veux plus de qualité (encore dans la limite) :
python scripts/compare_prompts.py --sample 20 --compile-only --n-trials 5 --max-eval-samples 8
# Si BFRS est interrompu → même commande, le trainset est intact, seul BFRS recommence

# Étape 3 — Comparer les deux prompts (checkpointé, reprend après limite)
python scripts/compare_prompts.py --sample 20 --use-compiled
```

### En une seule commande (si tu ne t'attends pas à des interruptions)

```powershell
# Build + compile + compare en un seul run
python scripts/compare_prompts.py --sample 20 --compile --n-trials 10
```

### Reprise après limite journalière

```powershell
# 1. Changer GROQ_API_KEY dans .env  (voir section 12)

# 2a. Limite pendant build_trainset() (étape 1) :
python scripts/compare_prompts.py --sample 20 --build-only --resume-build

# 2b. Limite pendant BFRS (étape 2) — trainset intact, BFRS recommence :
python scripts/compare_prompts.py --sample 20 --compile-only

# 2c. Limite pendant evaluate_manual() (étape 3) :
python scripts/compare_prompts.py --sample 20 --use-compiled --resume-eval

# Note : garder le même --sample et --seed qu'au premier lancement !
```

**Résultats :**
```
data/processed/prompt_comparison.json
configs/dspy_compiled_module.json         ← module BFRS sauvegardé
configs/dspy_optimized_prompt.txt         ← instructions optimisées (texte)
data/checkpoints/compare_manual_<tag>.json  ← checkpoint eval (supprimer après succès)
data/checkpoints/dspy_trainset_<tag>.json   ← checkpoint build (supprimer après succès)
```

---

## 11. Gestion de la limite journalière Groq

### Comprendre les deux types de limites Groq

| Limite | Erreur | Solution |
|--------|--------|----------|
| **Par minute** (6 000 tokens/min) | `RateLimitError: try again in Xs` | Augmenter `--sleep` |
| **Journalière** (quota épuisé) | `RateLimitError: daily` / `quota` | Changer la clé API |

### Procédure complète quand la limite journalière est atteinte

```
Le script s'arrête et affiche :

  DAILY LIMIT REACHED at index 23 (23/50 done)
  Checkpoint saved → data/checkpoints/ragas_predictions_test.json
  1. Change GROQ_API_KEY in .env
  2. Re-run with --resume
```

**Étapes :**

1. Ouvrir `.env` et remplacer `GROQ_API_KEY` par une nouvelle clé
2. Relancer la commande avec `--resume` (ou `--resume-eval` / `--resume-build`)
3. Le script reprend exactement à l'index suivant — aucun appel refait

### Vérifier le contenu d'un checkpoint

```powershell
# Voir combien de paires sont déjà traitées
python -c "
import json
d = json.load(open('data/checkpoints/ragas_predictions_test.json'))
print('Done:', len(d['completed_indices']), '/', d['total'])
print('Records:', len(d['records']))
"
```

### Supprimer les checkpoints après succès

```powershell
# Supprimer tous les checkpoints (après une évaluation complète réussie)
Remove-Item data\checkpoints\*.json

# Ou supprimer un checkpoint spécifique
Remove-Item data\checkpoints\ragas_predictions_test.json
```

---

## 12. Changer la clé API Groq

### Méthode 1 — Éditer .env directement

Ouvrir `c:\Users\wassi\Documents\38-RAG\.env` et remplacer la ligne :
```
GROQ_API_KEY="gsk_ancienne_cle..."
```
par :
```
GROQ_API_KEY="gsk_nouvelle_cle..."
```

Pas besoin de redémarrer le venv — le script relit `.env` à chaque lancement.

### Méthode 2 — Depuis le terminal (temporaire, durée de la session)

```powershell
# PowerShell : définir la clé pour la session courante seulement
$env:GROQ_API_KEY = "gsk_nouvelle_cle..."

# Vérifier
python -c "import os; print(os.getenv('GROQ_API_KEY')[:10], '...')"
```

### Obtenir de nouvelles clés Groq gratuites

1. Aller sur https://console.groq.com/keys
2. Créer un compte avec une nouvelle adresse email (ou compte secondaire)
3. Générer une clé API
4. La coller dans `.env`

---

## 13. Fichiers de checkpoint

Tous les checkpoints sont dans `data/checkpoints/` :

| Fichier | Créé par | Contient |
|---------|----------|----------|
| `ragas_predictions_test.json` | `run_ragas_eval.py --test` | Prédictions collectées (Phase A RAGAS) |
| `ragas_predictions_val.json` | `run_ragas_eval.py --val` | Prédictions val set |
| `ragas_predictions_sample_N_seedX.json` | `run_ragas_eval.py --sample N` | Prédictions échantillon |
| `compare_manual_sampleN_seedX.json` | `compare_prompts.py` | Résultats evaluate_manual() |
| `dspy_trainset_sampleN_seedX.json` | `compare_prompts.py --compile` | Trainset DSPy construit |

**Format d'un checkpoint (exemple) :**
```json
{
  "set_name": "test",
  "total": 50,
  "completed_indices": [0, 1, 2, ..., 23],
  "records": [
    {"index": 0, "question": "...", "answer": "...", "contexts": [...], "ground_truth": "..."},
    ...
  ],
  "last_updated": "2026-11-25T14:30:00"
}
```

---

## Ordre d'exécution recommandé (projet complet)

```powershell
# Les phases 1-6 sont déjà exécutées et leurs résultats sont dans data/

# Phase 7 — Démo (peut être lancée maintenant)
streamlit run app/rag_demo.py

# Phase 8 — RAGAS : commencer par un test rapide
python scripts/run_ragas_eval.py --sample 5
# Si OK → évaluation finale
python scripts/run_ragas_eval.py --test

# Phase 9 — DSPy : commencer par la comparaison sans compilation
python scripts/compare_prompts.py --sample 10
# Si OK → avec compilation
python scripts/compare_prompts.py --sample 20 --compile --n-trials 10
```

---

*Dernière mise à jour : Phase 9 — 2026-11-25*
