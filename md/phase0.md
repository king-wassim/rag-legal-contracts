# Phase 0 – Cadrage & Setup ✅

**Statut : VALIDÉE**
**Date : Novembre 2026**

---

## Objectif
Définir le cas d'usage, l'environnement de travail, la structure du repo, et valider la connectivité de tous les outils avant d'écrire la moindre logique RAG.

---

## Décisions prises

| Dimension | Choix retenu |
|---|---|
| Cas d'usage | Base de connaissances juridique (contrats) + financière (rapports) |
| Langue des documents | Anglais |
| Framework RAG | LangChain 0.3.25 |
| LLM principal | Groq – `openai/gpt-oss-20b` |
| LLM fallback | Ollama (local) |
| Modèle d'embeddings | À confirmer Phase 4 (candidats : MiniLM, BGE) |
| Vector store dev | ChromaDB 0.5.23 |
| Vector store prod | Qdrant 1.12.0 |
| Évaluation | RAGAS 0.2.3 |
| Optimisation prompts | DSPy 2.4.17 |
| Définition bonne réponse | Citée (source + page), vérifiable, strictement fidèle |
| Comportement hors-contexte | Refus explicite |
| Environnement | Python 3.11.9, venv local + Colab pour tâches lourdes |

---

## Fichiers créés

```
38-RAG/
├── data/raw/  processed/  eval/      ← données (hors Git)
├── src/ingestion/ retrieval/
│       generation/ evaluation/ api/  ← modules Python
├── notebooks/                        ← analyses exploratoires
├── tests/                            ← tests unitaires
├── scripts/check_env.py              ← vérification d'env (14/14 ✓)
├── configs/
├── app/
├── logs/
├── DECISIONS.md                      ← antisèche d'entretien
├── README.md                         ← squelette professionnel
├── requirements.txt                  ← dépendances base
├── requirements-eval.txt             ← ragas + datasets
├── .env                              ← secrets (hors Git)
├── .env.example                      ← template documenté
└── .gitignore
```

---

## Stack installée et vérifiée

```
✓ Python 3.11.9
✓ langchain 0.3.25
✓ langchain-community 0.3.25
✓ chromadb 0.5.23
✓ sentence-transformers 3.4.1
✓ groq 1.7.0
✓ ragas 0.2.3
✓ dspy-ai 2.4.17
✓ fastapi 0.115.4
✓ python-dotenv 1.0.1
✓ Groq API connectée (modèle : openai/gpt-oss-20b)
```

---

## Problèmes rencontrés & solutions

| Problème | Cause | Solution |
|---|---|---|
| `unstructured==0.16.5` introuvable | Version yanked sur PyPI | → `0.16.21` |
| Packages bloqués | Python 3.14 trop récent, pas de wheels | → Recréer venv avec Python 3.11 |
| Conflits `huggingface-hub` | `ragas` veut `>=1.31`, `transformers<5` veut `<1.0` | → Upgrade `transformers>=4.47` + `sentence-transformers 3.4.1` |
| `llama-3.1-8b-instant` indisponible | Modèle retiré du plan gratuit Groq | → `openai/gpt-oss-20b` |
| `proxies` argument error | Conflit `groq==0.11` + `httpx` récent | → Upgrade `groq>=1.7.0` |

---

## Questions d'entretien (à répondre avant Phase 1)

**Q1.** Pourquoi pinner les versions dans `requirements.txt` plutôt que `langchain>=0.3` ?

**Q2.** Tu as eu des conflits de dépendances entre `sentence-transformers`, `transformers` et `huggingface-hub`. Comment tu expliques ce type de conflit à quelqu'un qui ne connaît pas le ML ?

**Q3.** Pourquoi le fichier `.env` ne doit jamais être commité dans Git, même dans un repo privé ?

---

## Livrable validé
- `python scripts/check_env.py` → 14/14 ✓
- Repo Git initialisé avec structure complète
- `DECISIONS.md` avec 5+ décisions tracées

---

## Prochaine étape → Phase 1 – Données
