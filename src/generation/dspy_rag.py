"""
src/generation/dspy_rag.py – Signature et module DSPy pour le pipeline RAG.

Concept : DSPy signature vs prompt manuel
─────────────────────────────────────────
Phase 5 a écrit un prompt à la main (4 zones : rôle → règles → contexte →
question). DSPy remplace ce prompt par une *signature* : une déclaration
input → output avec une description naturelle.

La différence fondamentale :
  Prompt manuel   : vous écrivez exactement ce que le LLM doit faire.
  Signature DSPy  : vous déclarez ce que le LLM reçoit et ce qu'il retourne,
                    et DSPy génère / optimise les instructions automatiquement.

Une signature DSPy a :
  - Une docstring (= les instructions globales, remplace le "rôle + règles")
  - Des InputField (= les variables {context}, {question} du template Phase 5)
  - Des OutputField (= la réponse attendue)

Un module DSPy encapsule un ou plusieurs Predict (appels LLM) et expose
une méthode forward() — équivalent d'une chaîne LangChain mais sans colle.

Lien avec le prompt Phase 5 :
  RAG_PROMPT_TEMPLATE  →  GenerateAnswer (signature DSPy)
  generate_with_sources()  →  RAGModule.forward()
  build_prompt()          →  géré automatiquement par dspy.Predict

Interface publique :
    RAGModule     : module DSPy prêt à l'appel direct
    dspy_answer(question, context) → str

Usage :
    from src.generation.dspy_rag import RAGModule, dspy_answer, configure_dspy

    configure_dspy()   # configure le LM Groq une seule fois
    answer = dspy_answer("What is the termination notice period?",
                         "ARTICLE 7. Either party may terminate with 30 days notice.")
    print(answer)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

import dspy
from loguru import logger

# Fix Windows console encoding for loguru (→ character causes cp1252 errors)
import sys as _sys
if _sys.platform == "win32":
    try:
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ── Configuration DSPy ────────────────────────────────────────────────────────

DEFAULT_MODEL      = "openai/gpt-oss-20b"
DEFAULT_MAX_TOKENS = 1024
_configured        = False   # flag singleton (configure une seule fois par processus)


def configure_dspy(
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> None:
    """
    Configure le LM global de DSPy (Groq via LiteLLM).

    DSPy utilise LiteLLM en backend. Pour Groq, le nom du modèle doit être
    préfixé par "groq/" (convention LiteLLM qui détermine le provider).
    Exemple : "openai/gpt-oss-20b" → "groq/openai/gpt-oss-20b".

    La clé API est lue depuis GROQ_API_KEY dans .env.
    Cette fonction est idempotente : elle ne reconfigure pas si déjà appelée.

    Paramètres :
        model_name : identifiant du modèle *sans* préfixe provider
        max_tokens : limite de tokens (1024 car gpt-oss-20b consomme des
                     tokens de raisonnement dans ce budget)
    """
    global _configured
    if _configured:
        return

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY non trouvée dans .env")

    litellm_model = f"groq/{model_name}"
    lm = dspy.LM(
        model      = litellm_model,
        api_key    = api_key,
        temperature = 0.0,
        max_tokens  = max_tokens,
        cache       = False,   # désactiver le cache LiteLLM en éval pour cohérence
    )
    dspy.configure(lm=lm)
    _configured = True
    logger.info(f"DSPy configured | model={litellm_model} | max_tokens={max_tokens}")


# ── Signature DSPy ────────────────────────────────────────────────────────────

class GenerateAnswer(dspy.Signature):
    """
    Answer the question based ONLY on the provided contract excerpts.

    Rules (follow without exception):
    1. Use ONLY information explicitly stated in the excerpts below.
    2. Do NOT use any prior knowledge not present in the excerpts.
    3. Cite the source: "According to [<source_title>], ..."
    4. If the answer is not found, respond EXACTLY:
       "Based on the provided documents, I cannot answer this question."
    5. Do not speculate or extrapolate beyond what is written.
    6. Be concise and quote the relevant passage directly when possible.
    """

    # Champs d'entrée — équivalents aux variables {context} et {question}
    # du RAG_PROMPT_TEMPLATE Phase 5
    context:  str = dspy.InputField(
        desc="Numbered contract excerpts with source titles, e.g. [1] Source: ACME.txt\n..."
    )
    question: str = dspy.InputField(
        desc="The legal question to answer based strictly on the provided context"
    )

    # Champ de sortie — la réponse générée
    answer: str = dspy.OutputField(
        desc=(
            "Cited answer starting with 'According to [<source_title>], ...' "
            "OR the exact refusal phrase if the answer is not in the context"
        )
    )


# ── Module DSPy ───────────────────────────────────────────────────────────────

class RAGModule(dspy.Module):
    """
    Module DSPy encapsulant le pipeline retrieve → generate.

    Il n'inclut PAS le retrieval (géré par RAGPipeline / retrieve()).
    Son rôle est uniquement la génération à partir d'un contexte déjà récupéré.
    C'est l'équivalent DSPy de generate_with_sources() de generator.py.

    Ce design préserve la séparation des responsabilités :
      retrieval  → retriever.py (inchangé)
      génération → RAGModule.forward() (optimisable par DSPy)

    Méthode forward() :
        question (str) : question de l'utilisateur
        context  (str) : contexte formaté (chunks numérotés avec sources)
        → Prediction.answer (str)
    """

    def __init__(self) -> None:
        super().__init__()
        # dspy.Predict prend la signature et génère les instructions automatiquement.
        # Après MIPROv2.compile(), self.generate contiendra les instructions optimisées.
        self.generate = dspy.Predict(GenerateAnswer)

    def forward(self, question: str, context: str) -> dspy.Prediction:
        """
        Génère une réponse à partir de la question et du contexte.

        Paramètres :
            question : question de l'utilisateur
            context  : contexte formaté (chunks numérotés, ex: "[1] Source: ...\n...")

        Retourne :
            dspy.Prediction avec attribut .answer (str)
        """
        return self.generate(question=question, context=context)


# ── Interface simplifiée ──────────────────────────────────────────────────────

# Instance globale du module (lazy, créée au premier appel de dspy_answer)
_module: RAGModule | None = None

# Chemin du module compilé sauvegardé (après MIPROv2.compile())
COMPILED_MODULE_PATH = _ROOT / "configs" / "dspy_compiled_module.json"


def _get_module(compiled: bool = False) -> RAGModule:
    """
    Retourne l'instance RAGModule (singleton, lazy init).

    Si compiled=True et que le module compilé existe, le charge depuis disque.
    Sinon retourne le module de base (prompt DSPy par défaut, non optimisé).
    """
    global _module
    configure_dspy()

    if compiled and COMPILED_MODULE_PATH.exists():
        m = RAGModule()
        m.load(str(COMPILED_MODULE_PATH))
        logger.info(f"Loaded compiled DSPy module from {COMPILED_MODULE_PATH}")
        return m

    if _module is None:
        _module = RAGModule()
        logger.info("RAGModule (base, non-compiled) initialized")
    return _module


def dspy_answer(
    question:    str,
    context:     str,
    compiled:    bool  = False,
    max_retries: int   = 3,
    sleep:       float = 2.0,
) -> str:
    """
    Génère une réponse via DSPy (module de base ou compilé).

    Wrapper simple autour de RAGModule.forward() avec retry backoff.

    Paramètres :
        question    : question de l'utilisateur
        context     : contexte formaté (chunks numérotés avec sources)
        compiled    : si True, charge le module MIPROv2 compilé (si disponible)
        max_retries : tentatives en cas d'erreur rate-limit Groq
        sleep       : pause entre tentatives (secondes)

    Retourne :
        str – texte de la réponse (citée ou refus)
    """
    module = _get_module(compiled=compiled)

    for attempt in range(1, max_retries + 1):
        try:
            pred = module.forward(question=question, context=context)
            return pred.answer
        except Exception as e:
            err = str(e).lower()
            is_rate = "429" in err or "rate" in err or "limit" in err
            if attempt < max_retries and is_rate:
                wait = sleep * attempt
                logger.warning(f"DSPy rate-limit on attempt {attempt}, waiting {wait}s")
                time.sleep(wait)
            else:
                logger.error(f"DSPy dspy_answer failed: {e}")
                raise

    raise RuntimeError("dspy_answer: all retries exhausted")
