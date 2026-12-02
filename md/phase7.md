# Phase 7 – Démo Streamlit

## Objectif

Créer une interface web interactive (Streamlit) qui permet de démontrer le
pipeline RAG en entretien : sélectionner un contrat, poser une question, voir
la réponse citée avec les chunks sources, leurs scores, le mode de retrieval,
et l'historique des questions.

**Résultat :** `app/rag_demo.py` fonctionnel, interface en anglais, 4 modes de
retrieval toggglables, indicateur de confiance, métadonnées des chunks,
explication des refus, historique + cache en session_state.

---

## Concepts clés

### Pourquoi Streamlit plutôt que Gradio ou FastAPI+React

| Critère | Streamlit ✅ | Gradio | FastAPI + React |
|---------|-------------|--------|-----------------|
| Lignes de code | ~250 | ~200 | ~800 (+ build JS) |
| Frontend à écrire | Aucun | Aucun | Composants React |
| Backend séparé | Non | Non | Oui (FastAPI) |
| Hot-reload live | Oui | Oui | Oui (Vite) |
| Transparence pipeline | Excellente (expanders, metrics) | Bonne | À coder |
| Présentable en entretien | Idéal | Idéal | Trop lourd pour une démo |

**Décision :** Streamlit. Une démo d'entretien doit se construire en heures, pas
en jours, et doit afficher *tout* le pipeline (chunks, scores, refus) — pas
seulement le résultat. Streamlit excelle sur ces deux axes.

### Warm start et le rerun model de Streamlit

Streamlit **relance tout le script à chaque interaction** (clic, toggle
d'expander, changement de mode). Deux conséquences majeures :

1. **Warm start obligatoire :** sans cache, chaque rerun rechargerait
   all-MiniLM-L6-v2 + l'index ChromaDB (~10s) → démo inutilisable. On utilise
   `@st.cache_resource` pour créer le `RAGPipeline` une seule fois (singleton).

2. **Persistance en `session_state` :** le résultat d'une question disparaîtrait
   au prochain rerun (le bouton "Ask" n'est plus "maintenu"). On persiste le
   dernier résultat, l'historique et le cache dans `st.session_state`.

### La démo doit raconter le pipeline, pas le masquer

Un principe directeur : afficher systématiquement le `top_score`, le badge
`refused`, le mode de retrieval actif (avec ses métriques Phase 6), et le
contenu des chunks. Une démo qui montre une réponse sans expliquer le
*reasoning* est moins convaincante qu'une démo qui montre les limites (score
faible, refus) avec explication. Le recruteur technique veut voir le pipeline
*en action*, pas une boîte noire.

---

## Implémentation

### Tâche 7.1 – Interface de base

**Fichier créé :** `app/rag_demo.py`
- `load_contract_titles()` (`@st.cache_data`) : charge les 509 titres depuis
  `documents.json` (champ `metadata["title"]`), déduplique et trie.
- `get_pipeline()` (`@st.cache_resource`) : singleton `RAGPipeline` (warm start).
- Sidebar : `selectbox(index=None, placeholder=…)` force la sélection d'un
  contrat (filtre intra-document OBLIGATOIRE — sans filtre recall@5 = 0.127).
- Zone principale : `text_input` + bouton "Ask" → `pipeline.answer(question, title_filter)`.
- Affichage : réponse, badge refus/succès (rouge/vert), sources (titres uniques),
  top-k chunks (expandable avec score), latence en ms mesurée par `time.perf_counter()`.

**Validation :** démo fonctionnelle, succès (badge vert) + refus (badge rouge)
+ 5 chunks visibles.

### Tâche 7.2 – Amélioration UX et métadonnées

Ajouts à `app/rag_demo.py` :
- **Indicateur de confiance** basé sur `top_score` :
  🟢 Haut (≥ 0.5) · 🟡 Moyen (0.3–0.5) · 🔴 Faible (< 0.3).
- **Toggle du mode de retrieval** (radio dans la sidebar) : baseline / reranker /
  multi-query / hybrid. Chaque option affiche ses métriques Phase 6 (recall@5 +
  latence) pour raconter le story. Le mode est appliqué en mutant les attributs
  `use_reranker`/`use_multi_query`/`use_hybrid` de l'instance pipeline (les
  modèles additionnels sont chargés paresseusement au premier appel).
- **Métadonnées des chunks** : `title`, `chunk_index`, `char_count`,
  `contract_type` affichés dans chaque expander.
- **Explication du refus** : expandable "ℹ️ Why was this refused?" expliquant
  que le LLM a correctement refusé (pas d'hallucination) + score de confiance +
  causes possibles.
- **Historique + cache** (`session_state`) : chaque question est stockée
  (question, contrat, mode, résultat, latence, timestamp). Re-cliquer sur une
  question de l'historique recharge son résultat **sans appel API**. Une
  question déjà posée (même contrat + même mode) est servie depuis le cache,
  évitant tout re-appel API.

**Validation :** 3+ questions testées, refus et succès, historique rechargeable
sans appel API.

### Tâche 7.3 – Documentation

- `DECISIONS.md` : nouvelle section "Démo Streamlit" (choix vs alternatives,
  fonctionnalités, lancement).
- `phase7.md` : ce fichier.

---

## Architecture après Phase 7

```
app/
└── rag_demo.py   ← NOUVEAU : interface Streamlit (~250 lignes)
```

Aucun changement au reste du repo : la démo consomme l'API publique de
`RAGPipeline` (`answer()`), elle n'ajoute aucune dépendance au pipeline.

---

## Décisions techniques

| Décision | Choix | Alternative écartée | Raison |
|----------|-------|---------------------|--------|
| Framework démo | Streamlit 1.39 | Gradio / FastAPI+React | Moins de code, transparence pipeline, hot-reload |
| Warm start | `@st.cache_resource` | `global` ad hoc | Idiomatic Streamlit, survit aux reruns |
| Cache titres | `@st.cache_data` | Relecture fichier | documents.json lu une fois par session |
| Filtre contrat | `selectbox(index=None)` | `text_input` libre | Force un contrat valide ; évite le recall@5=0.127 |
| Toggle retrieval | Mutation d'attributs | Re-créer le pipeline | Évite de recharger les modèles ; lazy load |
| Historique | `session_state["history"]` + cache par clé | Aucun | Évite les re-appels API ; reproductible en live |
| Langue interface | Anglais | Français | Les contrats CUAD sont en anglais |

---

## Leçons apprises

1. **Le rerun model est le piège n°1 :** sans `session_state`, le résultat
   disparaît dès qu'on toggle un expander. C'est contre-intuitif pour un
   développeur backend habitué aux serveurs stateful.

2. **Une démo vaut mille slides :** montrer le pipeline en action (chunks,
   scores, refus) est plus convaincant qu'une présentation statique. Le
   recruteur peut interagir et poser ses propres questions.

3. **Montrer les limites augmente la crédibilité :** afficher un refus avec
   explication ("top_score faible → retrieval probablement hors-sujet") est
   plus honnête et professionnel qu'une réponse approximative.

4. **Le toggle des modes raconte l'histoire Phase 6 :** en affichant les
   métriques (recall@5 + latence) à côté de chaque option, la démo devient une
   démonstration *visuelle* du raisonnement expérimental ("j'ai mesuré, j'ai
   écarté").

---

## Questions d'entretien type (avec réponses)

**Q. Pourquoi `@st.cache_resource` plutôt qu'instancier le pipeline dans `main()` ?**
R. Streamlit relance tout le script à chaque interaction. Sans cache, chaque
rerun rechargerait all-MiniLM-L6-v2 + ChromaDB (~10s). `@st.cache_resource` crée
l'objet une fois et le conserve en mémoire pour toute la session. C'est le
pattern singleton adapté au rerun model.

**Q. Pourquoi le filtre intra-document est-il obligatoire dans la démo ?**
R. Sans filtre, le retriever mélange les 509 contrats et recall@5 chute de 0.633
à 0.127 (mesuré Phase 3). En usage juridique, on interroge *un* contrat précis.
Rendre la sélection obligatoire évite qu'un utilisateur teste "sans filtre" et
conclue à tort que le système est mauvais.

**Q. Comment évitez-vous les re-appels API inutiles ?**
R. Un cache en `session_state` indexé par (question, contrat, mode). Si la même
question est reposée dans le même contexte, le résultat est servi depuis le
cache sans appel à Groq. L'historique latéral permet aussi de recharger une
question précédente instantanément.

**Q. Pourquoi avoir mis les métriques Phase 6 à côté de chaque mode de retrieval ?**
R. La démo doit raconter le raisonnement expérimental, pas seulement "ça marche".
En affichant recall@5 et latence pour chaque option, je démontre visuellement
que j'ai mesuré et écarté les techniques avancées sur la base de données — ce
qui est plus crédible que d'afficher un seul mode sans justification.

---

## Comment lancer la démo

```bash
# Depuis la racine du projet (venv activé)
streamlit run app/rag_demo.py
```

Le premier chargement prend ~10s (modèle + ChromaDB). Chaque question prend
~3-5s (modèle reasoning). Les modes reranker/hybrid ajoutent un chargement
ponctuel au premier appel (cross-encoder / index BM25).

---

*Dernière mise à jour : Phase 7 – 2026-11-23*
