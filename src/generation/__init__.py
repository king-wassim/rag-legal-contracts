"""
src/generation/__init__.py – Interface publique du module generation (Phase 5).

Expose les fonctions et classes essentielles pour les phases suivantes.

Usage rapide :
    from src.generation import generate_with_sources, format_context, build_prompt

    # Génération avec sources depuis des chunks récupérés
    result = generate_with_sources(
        question = "What is the termination notice period?",
        docs     = docs,   # list[Document] retourné par retrieve()
    )
    print(result["answer"])
    print(result["sources"])

    # Formatage du contexte seul (pour debug ou prompt engineering)
    context_str = format_context(docs)
    prompt_str  = build_prompt(docs, question)
"""

from __future__ import annotations

# ── Prompt templates ──────────────────────────────────────────────────────────
from src.generation.prompt_templates import (
    RAG_PROMPT_TEMPLATE,
    format_context,
    build_prompt,
    estimate_prompt_tokens,
)

# ── Générateur LLM ────────────────────────────────────────────────────────────
from src.generation.generator import (
    get_llm,
    generate,
    generate_with_sources,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
)


__all__ = [
    # Prompt templates
    "RAG_PROMPT_TEMPLATE",
    "format_context",
    "build_prompt",
    "estimate_prompt_tokens",
    # Générateur
    "get_llm",
    "generate",
    "generate_with_sources",
    "DEFAULT_MODEL",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_MAX_TOKENS",
]
