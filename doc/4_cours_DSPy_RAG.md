# Cours --- DSPy : optimiser automatiquement les prompts d'un système RAG

> **Contexte :** mini-projet RAG juridique sur des contrats commerciaux
> en anglais. Stack du projet : Python 3.11, LangChain 0.3.25, ChromaDB
> 0.5.23, Groq API (`openai/gpt-oss-20b`) et DSPy 2.4.17. Ce cours suit
> la Phase 9 --- Optimisation DSPy de ton plan.

------------------------------------------------------------------------

## 1. Pourquoi utiliser DSPy ?

Dans la Phase 5, ton RAG utilise un prompt écrit manuellement. Il
contient généralement : 1. le rôle du modèle ; 2. les règles à respecter
; 3. le contexte extrait des contrats ; 4. la question de l'utilisateur.

Exemple simplifié :

``` text
You are a legal assistant.
Answer ONLY using the provided context.
Do not invent information.
If the answer is not in the context, refuse.

Context: {context}
Question: {question}
```

Ce prompt peut fonctionner, mais sa formulation a été choisie
manuellement. Une autre formulation pourrait produire des réponses plus
fidèles au contexte ou plus pertinentes.

**DSPy** est un framework qui permet de programmer le comportement
attendu du modèle, puis d'optimiser automatiquement certaines
instructions à partir d'exemples et d'une métrique.

### Prompt engineering manuel vs DSPy

  -----------------------------------------------------------------------
  Approche                Qui propose les         Comment choisit-on ?
                          instructions ?          
  ----------------------- ----------------------- -----------------------
  Prompt engineering      Le développeur          Tests et modifications
  manuel                                          manuels

  DSPy                    Le développeur définit  Évaluation avec une
                          la tâche ; DSPy explore métrique sur des
                          des variantes           exemples
  -----------------------------------------------------------------------

DSPy ne remplace pas le LLM et ne réentraîne pas automatiquement ses
poids. Dans notre cas, il cherche surtout une meilleure configuration
d'instructions pour le même modèle Groq.

------------------------------------------------------------------------

## 2. Les quatre notions fondamentales

### 2.1 Signature (*Signature*)

Une **signature** décrit les entrées et les sorties d'une tâche. Elle
indique à DSPy ce que le programme reçoit et ce qu'il doit produire.

Dans notre RAG : - entrée 1 : `question` ; - entrée 2 : `context` ; -
sortie : `answer`.

Exemple :

``` python
import dspy

class GenerateAnswer(dspy.Signature):
    question: str = dspy.InputField()
    context: str = dspy.InputField()
    answer: str = dspy.OutputField()
```

À retenir : - `InputField()` désigne une donnée fournie au module ; -
`OutputField()` désigne une donnée que le module doit produire ; - la
description de la signature aide à préciser le comportement attendu.

**Analogie :** la signature est le contrat d'une fonction : elle décrit
ce qui entre et ce qui doit sortir.

### 2.2 Module

Un **module** encapsule le comportement que l'on veut exécuter. Il
utilise une signature et un prédicteur DSPy.

Exemple simplifié :

``` python
class RAGModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.Predict(GenerateAnswer)

    def forward(self, question, context):
        prediction = self.generate(
            question=question,
            context=context
        )
        return prediction
```

Dans cet exemple : - `RAGModule` organise la tâche ; -
`dspy.Predict(...)` demande au modèle de réaliser la signature ; -
`forward()` définit le chemin d'exécution ; - `prediction.answer`
contient la réponse produite.

**Différence essentielle :** - Signature = quelles sont les entrées et
les sorties ? - Module = comment organise-t-on l'exécution de la tâche ?

### 2.3 Fonction de métrique (*Metric function*)

Un optimiseur ne peut pas choisir une meilleure instruction sans
critère. Il lui faut une fonction qui évalue les prédictions.

Dans notre cas, on souhaite notamment mesurer la **faithfulness** : la
réponse est-elle soutenue par le contexte fourni ?

Une métrique DSPy reçoit généralement : - `example` : l'exemple de
référence ; - `prediction` : la sortie du module ; - `trace` :
informations facultatives sur l'exécution.

Exemple conceptuel :

``` python
def faithfulness_metric(example, prediction, trace=None):
    question = example.question
    context = example.context
    answer = prediction.answer

    # À implémenter : ce n'est pas encore une métrique complète.
    score = evaluate_faithfulness(
        question=question,
        context=context,
        answer=answer
    )
    return score
```

Deux approches sont envisagées dans le projet :

**A. Substring match (approche très simple)**

On vérifie si une partie attendue de la réponse apparaît dans le
contexte.

Limites : - une réponse correcte peut être formulée avec d'autres mots
; - une phrase présente dans le contexte peut être utilisée dans un
mauvais sens ; - la présence de mots communs ne prouve pas la fidélité.

Cette approche peut servir de test rudimentaire, mais elle ne mesure pas
correctement toute la faithfulness.

**B. LLM-as-a-judge**

Un autre appel à un LLM examine le contexte et la réponse pour juger si
les affirmations de la réponse sont soutenues par le contexte.

Avantages : - peut reconnaître des paraphrases ; - peut examiner le sens
plutôt qu'une simple correspondance de texte.

Limites : - coût et latence supplémentaires ; - possibilité d'erreur ou
de biais du juge ; - résultats potentiellement variables.

Pour un système juridique, la fidélité est particulièrement importante :
une information inventée sur une clause, un délai ou une obligation peut
induire l'utilisateur en erreur.

### 2.4 Optimiseur --- MIPROv2

Un **optimizer** cherche une configuration qui obtient de meilleurs
résultats selon la métrique choisie.

Dans le projet, l'optimiseur étudié est **MIPROv2** (*Multi-prompt
Instruction Proposal Optimizer*).

Vue simplifiée de son fonctionnement : 1. il propose plusieurs
instructions candidates ; 2. il les teste sur des exemples du jeu de
validation ; 3. il utilise la métrique pour évaluer les prédictions ; 4.
il sélectionne une configuration performante.

Exemple purement illustratif :

  Instruction candidate                                            Score de faithfulness
  -------------------------------------------------------------- -----------------------
  A --- « Answer using the context »                                                0,65
  B --- « Use only facts explicitly supported by the context »                      0,90
  C --- « Answer using your knowledge and the context »                             0,40

Dans cet exemple fictif, B obtient le meilleur score. Ces valeurs ne
sont pas des résultats réels du projet et ne garantissent pas que DSPy
trouvera toujours une amélioration.

**À retenir :** MIPROv2 optimise les instructions et la configuration du
programme. Il ne réentraîne pas les poids de `openai/gpt-oss-20b`.

------------------------------------------------------------------------

## 3. Comment DSPy s'intègre à notre RAG ?

Notre pipeline de récupération reste celui de la Phase 6 : 1.
l'utilisateur pose une question ; 2. le retriever interroge ChromaDB ;
3. les cinq chunks retenus constituent le contexte ; 4. le générateur
produit une réponse.

La Phase 9 compare deux façons de générer cette réponse : - **Baseline
:** génération avec le prompt manuel de la Phase 5 ; - **DSPy :**
génération via un module DSPy dont les instructions ont été optimisées.

DSPy ne remplace donc pas, dans ce plan, ChromaDB, les embeddings ou le
retriever. L'expérience porte sur la génération et les instructions du
LLM.

``` text
                     Question
                         |
                  Retrieval ChromaDB
                         |
                    Top-5 chunks
                         |
                       Context
                         |
             +-----------+-----------+
             |                       |
       Prompt manuel            Module DSPy
        (Phase 5)             (prompt optimisé)
             |                       |
          Groq LLM                 Groq LLM
             |                       |
       Réponse A                 Réponse B
             |                       |
             +-----------+-----------+
                         |
                 Évaluation comparable
             faithfulness / answer relevancy
```

Pour que la comparaison soit juste, les deux approches doivent recevoir
les mêmes questions et les mêmes contextes, utiliser le même modèle et
être évaluées avec les mêmes critères.

------------------------------------------------------------------------

## 4. Les jeux de données : validation et test

Le projet possède : - `val_set.json` : 150 paires question/réponse ; -
`test_set.json` : 50 paires question/réponse.

La Phase 9 prévoit d'utiliser un échantillon du jeu de validation
(environ 20 à 30 exemples) pour l'optimisation, avec un test initial
limité à 5 exemples.

### Pourquoi ne pas optimiser sur le test set ?

Le jeu de test doit rester indépendant. Si l'on choisit le prompt en
fonction des résultats du test set, on finit par adapter le système à ce
jeu de questions. Le score final devient alors moins représentatif de sa
capacité à répondre à de nouvelles questions.

  -----------------------------------------------------------------------
  Jeu                                 Utilisation
  ----------------------------------- -----------------------------------
  Validation                          Optimiser et comparer les prompts
                                      pendant le développement

  Test                                Évaluation finale indépendante,
                                      après les choix de développement
  -----------------------------------------------------------------------

**Règle du projet :** ne jamais utiliser `test_set.json` pour compiler
ou optimiser DSPy.

------------------------------------------------------------------------

## 5. Les étapes prévues dans la Phase 9

### Étape 9.1 --- Comprendre DSPy et MIPROv2

Objectif : comprendre les notions de signature, module, métrique et
optimiseur avant de coder.

À savoir expliquer : - prompt manuel vs optimisation automatique ; -
rôle d'une signature ; - rôle d'un module ; - rôle d'une métrique ; -
fonctionnement général de MIPROv2 ; - différence entre validation et
test ; - limites : coût, latence et risque d'overfitting.

Aucun code n'est nécessaire pour cette étape.

### Étape 9.2 --- Définir la signature et le module

Fichier prévu : `src/generation/dspy_rag.py`

Il devra : 1. définir `GenerateAnswer` avec `question`, `context` et
`answer` ; 2. définir `RAGModule(dspy.Module)` ; 3. configurer DSPy pour
utiliser le modèle Groq ; 4. exposer une fonction
`dspy_answer(question, context)` ; 5. tester une question réelle.

La configuration exacte du client Groq doit être vérifiée avec la
version installée de DSPy. Le plan mentionne
`dspy.Groq(model="openai/gpt-oss-20b")`, mais il ne faut pas supposer
que cette forme est compatible sans la tester.

### Étape 9.3 --- Définir la métrique et l'optimiseur

Fichier prévu : `src/generation/dspy_optimizer.py`

Il devra : 1. définir `faithfulness_metric(example, prediction, trace)`
; 2. créer la configuration MIPROv2 ; 3. fournir un échantillon du
validation set ; 4. lancer une compilation/optimisation limitée ; 5.
sauvegarder les instructions optimisées dans
`configs/dspy_optimized_prompt.txt`.

La métrique doit être vérifiée avant de lancer une optimisation
coûteuse. Une métrique mal conçue peut pousser DSPy à optimiser le
mauvais comportement.

### Étape 9.4 --- Comparer le prompt manuel et DSPy

Script prévu : `scripts/compare_prompts.py`

Le script devra : 1. prendre le même échantillon du validation set pour
les deux approches ; 2. produire les réponses avec le prompt manuel ; 3.
produire les réponses avec le module DSPy optimisé ; 4. comparer au
minimum faithfulness et answer relevancy ; 5. mesurer la latence ; 6.
sauvegarder les résultats dans `data/processed/prompt_comparison.json`.

Exemple de tableau de résultats à obtenir :

  Métrique                           Prompt manuel   Prompt DSPy
  -------------------------------- --------------- -------------
  Faithfulness                           à mesurer     à mesurer
  Answer relevancy                       à mesurer     à mesurer
  Latence moyenne                        à mesurer     à mesurer
  Nombre d'appels d'optimisation                 0     à mesurer

Ne remplis pas ces cases avec des valeurs imaginées : elles doivent
venir de l'exécution réelle.

### Étape 9.5 --- Documenter et décider

Mettre à jour `DECISIONS.md`, section 11, puis créer `phase9.md`.

La décision finale doit être basée sur les mesures : - garder le prompt
manuel si DSPy n'apporte pas d'amélioration suffisante ; - retenir DSPy
si le gain est mesuré, reproductible et justifie son coût.

------------------------------------------------------------------------

## 6. Coût, latence et limites

L'optimisation DSPy peut déclencher de nombreux appels au LLM. Le projet
prévoit de limiter l'expérience initiale à environ 5 instructions
candidates et 20 exemples, soit un ordre de grandeur pouvant atteindre
100 évaluations/appels selon le fonctionnement et la configuration
retenus.

Ce nombre est une estimation de planification, pas une garantie exacte :
le nombre réel dépend des étapes internes de MIPROv2 et de ses
paramètres.

Points de vigilance : 1. **Rate limit Groq :** prévoir une stratégie de
temporisation et gérer les erreurs de limite de débit. 2. **Coût :**
chaque proposition et évaluation peut consommer des tokens. 3. **Latence
:** la compilation peut être longue ; elle est normalement effectuée
hors du chemin de réponse utilisateur. 4. **Overfitting :** un prompt
peut devenir très performant sur les exemples de validation sans
généraliser. 5. **Métrique imparfaite :** DSPy optimise ce que la
métrique récompense. Si elle est mauvaise, le résultat optimisé peut
l'être aussi. 6. **Compatibilité :** tester les versions DSPy, le
connecteur Groq et les dépendances avant une compilation complète.

------------------------------------------------------------------------

## 7. Structure des fichiers attendue

Après la Phase 9, l'architecture prévue est :

``` text
src/
└── generation/
    ├── generator.py                 # génération manuelle existante
    ├── prompt_templates.py          # prompt manuel existant
    ├── dspy_rag.py                  # signature + module DSPy
    └── dspy_optimizer.py            # métrique + MIPROv2

scripts/
└── compare_prompts.py               # comparaison des deux approches

configs/
└── dspy_optimized_prompt.txt        # instructions optimisées

data/
└── processed/
    └── prompt_comparison.json       # résultats de comparaison

DECISIONS.md                         # section 11
phase9.md                            # bilan de la Phase 9
```

------------------------------------------------------------------------

## 8. Exemple de raisonnement complet

Question :

> What is the termination notice period?

Le retriever fournit un contexte contenant :

> Either party may terminate this Agreement by providing thirty (30)
> days' written notice.

Deux prompts produisent des réponses : - Prompt A : « The notice period
is 30 days. » - Prompt B : « The notice period is 60 days. »

Une bonne évaluation de faithfulness doit favoriser A, car le contexte
soutient 30 jours et non 60 jours.

DSPy peut ensuite chercher des instructions qui favorisent des réponses
fondées sur les informations du contexte.

Attention : DSPy n'est pas un vérificateur juridique autonome. Même avec
un score élevé, il faut conserver les sources, les pages, les contrôles
et les règles de refus du pipeline RAG.

------------------------------------------------------------------------

## 9. Questions d'entretien avec corrections

### Q1. Quelle est la différence entre prompt engineering et DSPy ?

**Réponse :** avec le prompt engineering manuel, le développeur écrit et
ajuste directement les instructions. Avec DSPy, il définit la tâche, les
exemples et une métrique ; un optimiseur explore des
instructions/configurations et sélectionne celles qui obtiennent de
meilleurs résultats selon cette métrique.

### Q2. Quelle est la différence entre une signature et un module DSPy ?

**Réponse :** la signature décrit les entrées et les sorties attendues.
Le module encapsule le comportement et organise l'exécution de la tâche
à partir de cette signature.

### Q3. À quoi sert MIPROv2 ?

**Réponse :** MIPROv2 est un optimiseur qui propose des instructions
candidates, les évalue sur des exemples avec une métrique et recherche
une configuration performante.

### Q4. DSPy réentraîne-t-il le modèle Groq ?

**Réponse :** non, pas dans notre utilisation. Il optimise
principalement les instructions et la configuration du programme. Les
poids du modèle hébergé par Groq ne sont pas réentraînés.

### Q5. Pourquoi optimiser sur le validation set et garder le test set à part ?

**Réponse :** le validation set sert aux choix de développement. Le test
set reste indépendant afin de mesurer la performance finale sans avoir
servi à sélectionner le prompt.

### Q6. Que se passe-t-il si la métrique est mauvaise ?

**Réponse :** l'optimiseur peut apprendre à maximiser un critère qui ne
représente pas réellement la qualité recherchée. Il faut donc concevoir,
tester et comprendre la métrique avant de lancer l'optimisation.

### Q7. Pourquoi la faithfulness est-elle importante dans un RAG juridique ?

**Réponse :** parce que la réponse doit être strictement soutenue par
les clauses du contrat. Une affirmation inventée ou déformée peut
entraîner une mauvaise interprétation d'un délai, d'une obligation ou
d'un droit.

------------------------------------------------------------------------

## 10. Mini-test de compréhension

Essaie de répondre sans regarder les corrections.

1.  Dans notre RAG, quelles sont les deux entrées de `GenerateAnswer` ?
2.  Quel élément indique à DSPy si une réponse est bonne ?
3.  Quel composant propose et compare les instructions candidates ?
4.  Est-ce que DSPy remplace ChromaDB ?
5.  Quel jeu de données doit être utilisé pour l'optimisation ?
6.  Pourquoi faut-il mesurer le coût et la latence ?
7.  Si DSPy améliore la faithfulness mais dégrade fortement answer
    relevancy, peut-on conclure qu'il est meilleur ?

### Corrigé

1.  `question` et `context`.
2.  La fonction de métrique.
3.  L'optimiseur MIPROv2.
4.  Non. Dans ce projet, DSPy agit sur la génération/instructions, pas
    sur le stockage vectoriel.
5.  Le validation set.
6.  Parce que l'optimisation peut déclencher de nombreux appels LLM et
    prendre du temps.
7.  Pas automatiquement. Il faut analyser le compromis entre les
    métriques et décider selon les exigences du projet.

------------------------------------------------------------------------

## 11. Résumé à mémoriser

  -----------------------------------------------------------------------
  Élément                             À retenir
  ----------------------------------- -----------------------------------
  DSPy                                Framework pour programmer et
                                      optimiser des applications LLM

  Signature                           Décrit les entrées et les sorties

  Module                              Organise l'exécution d'une tâche

  Metric                              Évalue la qualité d'une prédiction

  Optimizer                           Recherche une meilleure
                                      configuration

  MIPROv2                             Optimiseur qui explore des
                                      instructions candidates

  Validation set                      Sert à optimiser et comparer
                                      pendant le développement

  Test set                            Sert à l'évaluation finale
                                      indépendante
  -----------------------------------------------------------------------

**Phrase à retenir pour un entretien :**

> « Dans mon projet RAG juridique, j'utilise DSPy pour comparer mon
> prompt manuel avec des instructions optimisées automatiquement par
> MIPROv2. Je définis une signature question-contexte-réponse, un module
> de génération et une métrique de faithfulness. L'optimisation se fait
> sur le jeu de validation, puis je compare les résultats avec les mêmes
> exemples et les mêmes critères. Le jeu de test reste indépendant pour
> l'évaluation finale. »

------------------------------------------------------------------------

## 12. Ordre de travail recommandé

1.  Comprendre les notions de ce cours, sans coder.
2.  Répondre aux questions d'entretien.
3.  Implémenter et tester `dspy_rag.py` sur une seule question.
4.  Définir et valider la métrique.
5.  Lancer MIPROv2 sur un petit échantillon de validation.
6.  Comparer prompt manuel et DSPy sur le même échantillon.
7.  Mesurer qualité, latence et appels LLM.
8.  Documenter la décision dans `DECISIONS.md` et `phase9.md`.

> **Principe important :** ne considère pas le prompt DSPy comme
> meilleur parce qu'il est optimisé automatiquement. Il est meilleur
> uniquement si les évaluations montrent un gain pertinent, sans
> dégrader les autres exigences du projet.
