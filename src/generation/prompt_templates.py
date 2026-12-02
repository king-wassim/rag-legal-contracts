"""
src/generation/prompt_templates.py – Templates de prompt pour le pipeline RAG.

Concept : anatomie d'un prompt RAG
────────────────────────────────────
Un prompt RAG efficace a 4 zones dans cet ordre :
  [1] RÔLE        : qui est le LLM et son domaine de compétence
  [2] RÈGLES      : ce qu'il doit / ne doit pas faire (avant le contexte !)
  [3] CONTEXTE    : chunks numérotés avec source
  [4] QUESTION    : la question de l'utilisateur

L'ordre est délibéré : les LLMs accordent plus d'attention aux premiers tokens.
Mettre les règles avant le contexte garantit qu'elles sont lues avant le contenu.

Interface publique :
    RAG_PROMPT_TEMPLATE  : PromptTemplate LangChain (variables : {context}, {question})
    format_context(docs) : formate list[Document] en bloc numéroté avec sources
    build_prompt(docs, question) : retourne le prompt complet prêt à envoyer au LLM

Usage :
    from src.generation.prompt_templates import format_context, build_prompt

    prompt_str = build_prompt(docs, "What is the termination notice period?")
    print(prompt_str)
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate


# ── Template principal ────────────────────────────────────────────────────────

_RAW_TEMPLATE = """\
You are a legal contract analyst. Your role is to answer questions \
strictly based on the contract excerpts provided below.

RULES (follow them without exception):
1. Answer ONLY using information explicitly stated in the provided excerpts.
2. Do NOT use any prior knowledge or information not present in the excerpts.
3. Always cite the source of your answer using the format:
   "According to [<source_title>], ..."
4. If the answer is not found in the provided excerpts, respond with exactly:
   "Based on the provided documents, I cannot answer this question."
5. Do not speculate, infer, or extrapolate beyond what is written.
6. Be concise and quote the relevant passage directly when possible.

CONTRACT EXCERPTS:
{context}

QUESTION:
{question}

ANSWER:"""

RAG_PROMPT_TEMPLATE: PromptTemplate = PromptTemplate(
    input_variables=["context", "question"],
    template=_RAW_TEMPLATE,
)


# ── Formatage du contexte ─────────────────────────────────────────────────────

def format_context(docs: list[Document]) -> str:
    """
    Formate une liste de chunks LangChain en bloc numéroté pour le prompt.

    Chaque chunk est présenté avec :
      - son numéro (1-indexé)
      - le titre du contrat source (metadata["title"])
      - le texte brut

    Format produit :
        [1] Source: ACME_Corp_Agreement.txt
        ARTICLE 7 – TERMINATION...

        [2] Source: ACME_Corp_Agreement.txt
        7.1 Either party may terminate...

    Paramètres :
        docs : list[Document] retourné par retrieve()
               Chaque doc doit avoir metadata["title"].

    Retourne :
        str – bloc de contexte formaté, prêt à être injecté dans {context}.

    Note : si metadata["title"] est absent, on utilise "Unknown Source".
    """
    if not docs:
        return "[No context available]"

    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        title = doc.metadata.get("title", "Unknown Source")
        text  = doc.page_content.strip()
        parts.append(f"[{i}] Source: {title}\n{text}")

    return "\n\n".join(parts)


# ── Construction du prompt complet ────────────────────────────────────────────

def build_prompt(docs: list[Document], question: str) -> str:
    """
    Construit le prompt RAG complet à partir des chunks et de la question.

    Combine format_context() + RAG_PROMPT_TEMPLATE pour produire
    la chaîne de caractères finale envoyée au LLM.

    Paramètres :
        docs     : list[Document] retourné par retrieve()
        question : question de l'utilisateur

    Retourne :
        str – prompt complet (rôle + règles + contexte + question).

    Usage :
        prompt = build_prompt(docs, "What is the termination notice period?")
        # → envoyer à ChatGroq ou tout LLM compatible
    """
    context = format_context(docs)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


# ── Estimation du nombre de tokens ────────────────────────────────────────────

def estimate_prompt_tokens(docs: list[Document], question: str) -> dict:
    """
    Estime le nombre de tokens du prompt complet (heuristique : chars / 4).

    Utile pour vérifier qu'on ne dépasse pas la fenêtre de contexte du LLM
    avant d'envoyer la requête.

    Retourne :
        dict avec keys : context_tokens, question_tokens, instructions_tokens,
                         total_tokens, n_chunks
    """
    context_chars      = sum(len(d.page_content) for d in docs)
    question_chars     = len(question)
    instructions_chars = len(_RAW_TEMPLATE) - len("{context}") - len("{question}")

    context_tokens      = context_chars      // 4
    question_tokens     = question_chars     // 4
    instructions_tokens = instructions_chars // 4

    return {
        "n_chunks":           len(docs),
        "context_tokens":     context_tokens,
        "question_tokens":    question_tokens,
        "instructions_tokens": instructions_tokens,
        "total_tokens":       context_tokens + question_tokens + instructions_tokens,
    }
