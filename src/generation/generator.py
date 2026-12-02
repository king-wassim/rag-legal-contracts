"""
src/generation/generator.py – Module de génération LLM via Groq.

Concept : ChatGroq vs API Groq directe
────────────────────────────────────────
L'API Groq directe retourne un objet propriétaire (groq.types.chat.ChatCompletion).
ChatGroq (langchain-groq) expose une interface BaseChatModel standard :
  - swappable en une ligne (ChatGroq → ChatOpenAI → ChatOllama)
  - compatible avec tous les outils LangChain (chains, callbacks, tracing)
  - retourne un AIMessage uniforme, indépendant du provider

Paramètres LLM retenus (temperature=0, max_tokens=1024) :
  - temperature=0.0 : déterminisme strict, reproductibilité obligatoire en juridique
  - max_tokens=1024 : réponse concise, préserve le budget tokens du plan gratuit Groq
  - stop=None       : on fait confiance à max_tokens pour la coupure

Gestion d'erreurs :
  - RateLimitError / status 429 : backoff exponentiel (1s, 2s, 4s, max 3 tentatives)
  - Timeout                      : même stratégie
  - Autres erreurs               : propagées immédiatement

Interface publique :
    get_llm()                                    → ChatGroq singleton
    generate(prompt)                             → str
    generate_with_sources(question, docs)        → dict

Usage :
    from src.generation.generator import generate_with_sources
    from src.retrieval import retrieve

    docs = retrieve("What is the termination notice period?",
                    model_name="all-MiniLM-L6-v2",
                    title_filter="ACME_Corp_Agreement.txt")
    result = generate_with_sources("What is the termination notice period?", docs)
    print(result["answer"])
    print(result["sources"])
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from loguru import logger

try:
    from langchain_groq import ChatGroq
except ImportError as e:
    raise ImportError(
        "langchain-groq manquant : pip install langchain-groq"
    ) from e

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from src.generation.prompt_templates import (
    build_prompt,
    format_context,
    estimate_prompt_tokens,
)


# ── Configuration par défaut ──────────────────────────────────────────────────

DEFAULT_MODEL       = "openai/gpt-oss-20b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS  = 1024
MAX_RETRIES         = 3

# Singleton : le LLM est chargé une seule fois par processus
_llm_instance: ChatGroq | None = None


# ── Singleton LLM ─────────────────────────────────────────────────────────────

def get_llm(
    model_name:  str   = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens:  int   = DEFAULT_MAX_TOKENS,
) -> ChatGroq:
    """
    Retourne l'instance ChatGroq (singleton par processus).

    La clé API est lue depuis la variable d'env GROQ_API_KEY.
    Charge le fichier .env si python-dotenv est disponible.

    Paramètres :
        model_name  : identifiant du modèle Groq (ex: "openai/gpt-oss-20b")
        temperature : 0.0 pour le déterminisme strict
        max_tokens  : limite de la réponse générée

    Retourne :
        ChatGroq configuré et prêt à appeler.
    """
    global _llm_instance

    if _llm_instance is not None:
        return _llm_instance

    # Charger .env si présent
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).resolve().parents[2] / ".env"
        load_dotenv(env_path)
    except ImportError:
        pass  # python-dotenv optionnel

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY non trouvée. "
            "Ajoutez-la dans .env ou définissez la variable d'environnement."
        )

    _llm_instance = ChatGroq(
        model        = model_name,
        temperature  = temperature,
        max_tokens   = max_tokens,
        groq_api_key = api_key,
    )

    logger.info(
        f"ChatGroq initialisé | model={model_name} "
        f"| temperature={temperature} | max_tokens={max_tokens}"
    )
    return _llm_instance


# ── Appel LLM avec retry backoff ──────────────────────────────────────────────

def _call_with_retry(llm: ChatGroq, prompt: str) -> str:
    """
    Appelle le LLM avec backoff exponentiel sur RateLimitError / timeout.

    Stratégie :
        Tentative 1 → immédiat
        Tentative 2 → attendre 1s
        Tentative 3 → attendre 2s
        Tentative 4 → attendre 4s → propage l'erreur

    Paramètres :
        llm    : instance ChatGroq
        prompt : chaîne de caractères complète à envoyer

    Retourne :
        str – texte de la réponse brute du LLM.

    Lève :
        Exception – si toutes les tentatives échouent.
    """
    delays = [0, 1, 2, 4]  # délai avant chaque tentative (0 = immédiat)

    for attempt, delay in enumerate(delays, start=1):
        if delay > 0:
            logger.warning(
                f"Retry {attempt}/{MAX_RETRIES} dans {delay}s "
                f"(rate limit ou timeout)"
            )
            time.sleep(delay)

        try:
            messages  = [HumanMessage(content=prompt)]
            response  = llm.invoke(messages)
            answer    = response.content.strip()
            return answer

        except Exception as e:
            err_str = str(e).lower()
            is_rate_limit = "rate_limit" in err_str or "429" in err_str
            is_timeout    = "timeout" in err_str or "timed out" in err_str

            if attempt > MAX_RETRIES:
                logger.error(f"Toutes les tentatives épuisées : {e}")
                raise

            if is_rate_limit or is_timeout:
                logger.warning(f"Tentative {attempt} échouée ({type(e).__name__}) : {e}")
                continue  # prochain cycle = délai + retry

            # Erreur non récupérable (auth, modèle invalide, etc.)
            logger.error(f"Erreur non récupérable : {e}")
            raise

    raise RuntimeError("_call_with_retry : logique de retry épuisée sans résultat")


# ── Interface principale ──────────────────────────────────────────────────────

def generate(
    prompt:      str,
    model_name:  str   = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens:  int   = DEFAULT_MAX_TOKENS,
) -> str:
    """
    Appel synchrone au LLM : reçoit un prompt brut, retourne le texte de réponse.

    Paramètres :
        prompt      : chaîne de caractères complète (déjà formatée)
        model_name  : modèle Groq à utiliser
        temperature : entropie de génération
        max_tokens  : limite de la réponse

    Retourne :
        str – texte brut de la réponse du LLM.

    Usage :
        from src.generation.prompt_templates import build_prompt
        prompt = build_prompt(docs, question)
        answer = generate(prompt)
    """
    llm    = get_llm(model_name, temperature, max_tokens)
    answer = _call_with_retry(llm, prompt)
    logger.debug(f"generate : {len(prompt)} chars → {len(answer)} chars réponse")
    return answer


def generate_with_sources(
    question:    str,
    docs:        list[Document],
    model_name:  str   = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens:  int   = DEFAULT_MAX_TOKENS,
) -> dict:
    """
    Pipeline génération complet : formate le contexte → appelle le LLM → structure le résultat.

    Paramètres :
        question    : question de l'utilisateur
        docs        : list[Document] retourné par retrieve()
        model_name  : modèle Groq
        temperature : 0.0 pour déterminisme
        max_tokens  : limite réponse

    Retourne :
        dict avec keys :
            answer       (str)         : réponse générée par le LLM
            sources      (list[str])   : titres uniques des chunks utilisés
            context_used (list[Document]) : chunks injectés dans le prompt
            prompt_tokens (int)        : estimation nb tokens du prompt
            answer_tokens (int)        : estimation nb tokens de la réponse

    Logging :
        - question (tronquée à 80 chars)
        - nb de chunks en contexte
        - tokens estimés (prompt + réponse)
        - top score cosinus du premier chunk

    Usage :
        docs   = retrieve("What is the notice period?", model_name="all-MiniLM-L6-v2",
                          title_filter="ACME_Corp_Agreement.txt")
        result = generate_with_sources("What is the notice period?", docs)
        print(result["answer"])
        # → "According to [ACME_Corp_Agreement.txt], the notice period is 60 days..."
    """
    if not docs:
        logger.warning("generate_with_sources : aucun chunk fourni → refus automatique")
        return {
            "answer":        "Based on the provided documents, I cannot answer this question.",
            "sources":       [],
            "context_used":  [],
            "prompt_tokens": 0,
            "answer_tokens": 0,
        }

    # Estimation tokens avant appel
    token_est     = estimate_prompt_tokens(docs, question)
    prompt_tokens = token_est["total_tokens"]

    # Sources uniques (ordre de pertinence préservé)
    sources: list[str] = []
    seen: set[str]     = set()
    for doc in docs:
        t = doc.metadata.get("title", "Unknown Source")
        if t not in seen:
            sources.append(t)
            seen.add(t)

    top_score = docs[0].metadata.get("score", "N/A") if docs else "N/A"

    logger.info(
        f"generate_with_sources | "
        f"question='{question[:80]}...' | "
        f"n_chunks={len(docs)} | "
        f"prompt_tokens≈{prompt_tokens} | "
        f"top_score={top_score}"
    )

    # Construction et envoi du prompt
    prompt = build_prompt(docs, question)
    answer = _call_with_retry(get_llm(model_name, temperature, max_tokens), prompt)

    answer_tokens = len(answer) // 4

    logger.info(
        f"generate_with_sources | "
        f"answer_tokens≈{answer_tokens} | "
        f"sources={sources}"
    )

    return {
        "answer":        answer,
        "sources":       sources,
        "context_used":  docs,
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
    }
