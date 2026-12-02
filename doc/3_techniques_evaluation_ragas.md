# Guide complet des métriques et techniques d'évaluation RAGAS

Ce document récapitule le fonctionnement interne des **5 métriques principales de RAGAS** (*Retrieval-Augmented Generation Assessment*), basées sur l'approche **LLM-as-a-Judge** et les modèles d'embeddings.

---

## Vue d'ensemble des 5 métriques

| Métrique | Éléments comparés | Ce qu'elle mesure | Mécanisme principal |
| :--- | :--- | :--- | :--- |
| **1. Faithfulness** | Réponse générée $\rightarrow$ Chunks | Détection d'hallucinations | Extraction d'assertions + Cross-check |
| **2. Answer Relevancy** | Réponse générée $\leftrightarrow$ Question | Pertinence et absence de hors-sujet | Rétro-génération de questions + Cosinus |
| **3. Context Precision** | Chunks récupérés $\rightarrow$ *Ground Truth* + Rang | Qualité du classement (*ranking*) | Jugement binaire par chunk + MAP |
| **4. Context Recall** | *Ground Truth* $\rightarrow$ Chunks récupérés | Couverture des faits nécessaires | Découpage de la référence + Attribution |
| **5. Answer Correctness** | Réponse générée $\leftrightarrow$ *Ground Truth* | Exactitude globale de la réponse | Score F1 factuel (75 %) + Cosinus (25 %) |

---

## 1. Faithfulness (Fidélité)

**Objectif :** Vérifier que le LLM n'invente aucune information absente des chunks récupérés (détection d'hallucinations).

### Fonctionnement étape par étape
1. **Extraction des assertions (*Claims extraction*) :** Le LLM juge décompose la réponse générée en petites affirmations factuelles atomiques et indépendantes.
2. **Vérification croisée (*Cross-check*) :** Le LLM juge confronte chaque assertion une par une aux chunks fournis en contexte pour déterminer si elle est explicitement déductible.
3. **Calcul du score :**
   $$\text{Faithfulness} = \frac{\text{Nombre d'assertions validées par le contexte}}{\text{Nombre total d'assertions extraites}}$$

### Exemple concret
* **Réponse du RAG :** *"Le contrat a été signé en 2020 et prévoit un préavis de résiliation de 30 jours envoyé par courrier recommandé."*
* **Assertions extraites & vérifiées :**
  1. *Le contrat a été signé en 2020* $\rightarrow$ Présent dans Chunk 1 (**Validé**)
  2. *Le préavis de résiliation est de 30 jours* $\rightarrow$ Présent dans Chunk 2 (**Validé**)
  3. *Le préavis doit être envoyé par courrier recommandé* $\rightarrow$ Absent des chunks (**Rejeté — Hallucination**)
* **Score :** $\frac{2}{3} \approx 0.67$

---

## 2. Answer Relevancy (Pertinence de la réponse)

**Objectif :** Mesurer si la réponse répond directement et uniquement à la question posée, sans digression ni remplissage inutile.

### Fonctionnement étape par étape
1. **Rétro-génération de questions :** Le LLM juge lit uniquement la **réponse générée** (sans voir la question initiale) et génère $N$ questions (généralement 3) auxquelles cette réponse pourrait correspondre.
2. **Vectorisation & Similarité cosinus :** Un modèle d'embedding encode la question initiale et chacune des questions générées, puis calcule leur similarité cosinus (entre $0$ et $1$).
3. **Moyenne finale :**
   $$\text{Answer Relevancy} = \frac{1}{N} \sum_{i=1}^{N} \cos(E(Q_{\text{initiale}}), E(Q_i))$$

### Exemple concret
* **Question initiale :** *"Quel est le délai de préavis de résiliation ?"*
* **Réponse du RAG :** *"Le délai de préavis est de 30 jours, mais le contrat a été signé en 2020."*
* **Questions générées par le juge & scores cosinus :**
  1. *"Quelle est la durée du délai de préavis ?"* $\rightarrow 0.94$
  2. *"De combien de jours est le préavis ?"* $\rightarrow 0.91$
  3. *"En quelle année le contrat a-t-il été signé ?"* $\rightarrow 0.25$ *(pénalisé car hors-sujet)*
* **Score :** $\frac{0.94 + 0.91 + 0.25}{3} = 0.70$

---

## 3. Context Precision (Précision du contexte)

**Objectif :** Évaluer la capacité du *retriever* à remonter les chunks pertinents **tout en haut** du classement (avant les chunks inutiles).

### Fonctionnement étape par étape
1. **Étiquetage binaire par le LLM juge :** Pour chaque chunk récupéré (de rang $1$ à $K$), le LLM juge évalue s'il est utile ($v_k = 1$) ou inutile ($v_k = 0$) pour produire la *ground truth*.
2. **Calcul de la précision moyenne pondérée par le rang (*Average Precision*) :**
   $$\text{Context Precision}@K = \frac{\sum_{k=1}^{K} \left( \text{Precision}@k \times v_k \right)}{\text{Nombre total de chunks utiles dans le top } K}$$
   où $\text{Precision}@k = \frac{\text{Nombre de chunks utiles jusqu'au rang } k}{k}$.

### Exemple concret
Sur 4 chunks remontés :
* **Rang 1 :** Chunk A (préavis de 30 jours) $\rightarrow$ **Utile (1)** $\rightarrow \text{Precision}@1 = \frac{1}{1} = 1.00$
* **Rang 2 :** Chunk B (clause de confidentialité) $\rightarrow$ **Inutile (0)**
* **Rang 3 :** Chunk C (notification écrite) $\rightarrow$ **Utile (1)** $\rightarrow \text{Precision}@3 = \frac{2}{3} \approx 0.67$
* **Rang 4 :** Chunk D (modalités de paiement) $\rightarrow$ **Inutile (0)**

* **Score :** $\frac{1.00 + 0.67}{2} \approx 0.83$
* *(Note : Si les mêmes chunks utiles avaient été classés aux rangs 3 et 4, le score aurait chuté à $\frac{0.33 + 0.50}{2} \approx 0.42$. D'où l'intérêt d'un **Cross-Encoder / Reranker**).*

---

## 4. Context Recall (Rappel / Couverture du contexte)

**Objectif :** Vérifier si l'ensemble des chunks récupérés contient **toutes les informations nécessaires** pour répondre complètement à la question selon la *ground truth*.

### Fonctionnement étape par étape
1. **Décomposition de la *Ground Truth* :** Le LLM juge découpe la réponse de référence (écrite par un humain) en affirmations factuelles élémentaires.
2. **Attribution au contexte :** Le LLM juge vérifie pour chaque affirmation de la *ground truth* si elle peut être attribuée à au moins un des chunks récupérés.
3. **Calcul du ratio :**
   $$\text{Context Recall} = \frac{\text{Affirmations de la ground truth attribuées aux chunks}}{\text{Nombre total d'affirmations de la ground truth}}$$

### Exemple concret
* **Ground Truth :** *"Le préavis de résiliation est de 30 jours et doit être envoyé par lettre recommandée."*
* **Vérification dans les chunks récupérés :**
  1. *Le préavis de résiliation est de 30 jours* $\rightarrow$ Trouvé dans Chunk 2 (**Attribué**)
  2. *Doit être envoyé par lettre recommandée* $\rightarrow$ Absent des chunks récupérés (**Non attribué**)
* **Score :** $\frac{1}{2} = 0.50$

---

## 5. Answer Correctness (Exactitude de la réponse)

**Objectif :** Mesurer la qualité globale de la réponse générée en la comparant directement à la *ground truth* sur les plans **factuel** et **sémantique**.

### Fonctionnement étape par étape
RAGAS combine deux composantes via une moyenne pondérée (par défaut **75 % factuel / 25 % sémantique**) :

1. **Composante factuelle (Score F1 via LLM juge — poids $0.75$) :**
   Le LLM juge extrait les faits de la réponse générée et de la *ground truth*, puis les classe en :
   * **TP (*True Positives*) :** Faits présents dans la réponse **et** dans la *ground truth*.
   * **FP (*False Positives*) :** Faits présents dans la réponse **mais absents** de la *ground truth*.
   * **FN (*False Negatives*) :** Faits présents dans la *ground truth* **mais oubliés** dans la réponse.

   $$\text{F1}_{\text{factuel}} = \frac{\text{TP}}{\text{TP} + 0.5 \times (\text{FP} + \text{FN})}$$

2. **Composante sémantique (Similarité cosinus — poids $0.25$) :**
   Calcul de la similarité cosinus entre l'embedding de la réponse générée complète et celui de la *ground truth* complète.

3. **Formule finale :**
   $$\text{Answer Correctness} = (0.75 \times \text{F1}_{\text{factuel}}) + (0.25 \times \text{Similarité cosinus})$$

### Pourquoi cette combinaison ?
* La **similarité cosinus** valorise les formulations équivalentes utilisant des synonymes.
* Le **score F1 factuel** sanctionne sévèrement les erreurs critiques (ex. inverser *30 jours* et *60 jours*), là où la similarité cosinus resterait trompeusement élevée.
