"""
src/generation/dspy_optimizer.py – Optimisation BFRS du module RAG DSPy.

Checkpoint / reprise après limite journalière
──────────────────────────────────────────────
build_trainset() — phase la plus longue (1 appel pipeline par exemple) :
  - Sauvegarde chaque exemple immédiatement dans un fichier checkpoint.
  - En reprise (resume=True), les indices déjà traités sont sautés.
  - Checkpoint : data/checkpoints/dspy_trainset_<tag>.json

compile_rag() — phase bootstrap BFRS :
  - Non interruptible proprement (DSPy gère son propre état interne).
  - En pratique : si elle s'arrête, relancer compile_rag() avec le trainset
    déjà chargé depuis le checkpoint de build_trainset().

Interfaces publiques :
    build_trainset(samples, pipeline, sleep, checkpoint_tag, resume) → list[dspy.Example]
    faithfulness_metric(example, prediction, trace)                  → float
    compile_rag(trainset, ...)                                       → RAGModule
    save_optimized_prompt(module)                                    → str
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

import dspy
from loguru import logger   # noqa: F811 (double import intentionnel après dspy)

import sys as _sys
if _sys.platform == "win32":
    try:
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.generation.dspy_rag import (
    RAGModule,
    GenerateAnswer,
    configure_dspy,
    COMPILED_MODULE_PATH,
)
from src.generation.prompt_templates import format_context

# ── Chemins ───────────────────────────────────────────────────────────────────
OPTIMIZED_PROMPT_PATH = _ROOT / "configs" / "dspy_optimized_prompt.txt"
CHECKPOINT_DIR        = _ROOT / "data" / "checkpoints"


# ── Helpers checkpoint ────────────────────────────────────────────────────────

def _trainset_ckpt_path(tag: str) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    safe = tag.replace(" ", "_").replace("/", "_")
    return CHECKPOINT_DIR / f"dspy_trainset_{safe}.json"


def _load_trainset_checkpoint(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        done = len(data.get("completed_indices", []))
        total = data.get("total", "?")
        logger.info(f"Trainset checkpoint loaded: {done}/{total} done → {path}")
        return data
    return {"completed_indices": [], "examples_raw": []}


def _save_trainset_checkpoint(path: Path, tag: str, total: int,
                              completed_indices: list[int],
                              examples_raw: list[dict]) -> None:
    """
    Sauvegarde le checkpoint du trainset.

    examples_raw : version JSON-serialisable des dspy.Example
                   (dict avec question, context, answer)
    """
    data = {
        "tag":               tag,
        "total":             total,
        "completed_indices": completed_indices,
        "examples_raw":      examples_raw,
        "last_updated":      datetime.now().isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(path)


def _examples_from_raw(examples_raw: list[dict]) -> list[dspy.Example]:
    """Reconstruit les dspy.Example depuis leur forme JSON."""
    return [
        dspy.Example(
            question = e["question"],
            context  = e["context"],
            answer   = e["answer"],
        ).with_inputs("question", "context")
        for e in examples_raw
    ]


# ── Construction du trainset DSPy (avec checkpoint) ───────────────────────────

def build_trainset(
    samples:         list[dict],
    pipeline:        Any,
    sleep:           float = 3.0,
    checkpoint_tag:  str   = "default",
    resume:          bool  = False,
) -> list[dspy.Example]:
    """
    Construit le trainset DSPy à partir de paires Q/R du val set.

    Checkpoint : chaque exemple est sauvegardé immédiatement après l'appel API.
    Si resume=True, les indices déjà traités sont sautés.

    Paramètres :
        samples        : paires Q/R du val set
        pipeline       : RAGPipeline
        sleep          : pause entre appels (rate limit minute)
        checkpoint_tag : identifiant du checkpoint (ex: "sample_20_seed42")
        resume         : True = charger le checkpoint et reprendre

    Retourne :
        list[dspy.Example] complets (checkpoint + nouveaux)
    """
    n    = len(samples)
    path = _trainset_ckpt_path(checkpoint_tag)

    # ── Chargement checkpoint ─────────────────────────────────────────────────
    if resume:
        ckpt             = _load_trainset_checkpoint(path)
        done_indices     = set(ckpt.get("completed_indices", []))
        examples_raw     = list(ckpt.get("examples_raw", []))
        completed_indices = list(done_indices)
        if done_indices:
            print(f"\n  Trainset resume: {len(done_indices)}/{n} already built.")
            print(f"  Remaining: {n - len(done_indices)} calls.\n")
    else:
        done_indices      = set()
        examples_raw      = []
        completed_indices = []

    # ── Boucle principale ────────────────────────────────────────────────────
    for i, sample in enumerate(samples):
        if i in done_indices:
            continue

        question     = sample["question"]
        ground_truth = sample.get("expected_answer", "")
        title_filter = sample.get("source_title", None)

        logger.info(f"[{i+1}/{n}] Building trainset | title={title_filter}")
        print(f"  [{i+1}/{n}] {question[:60]}…")

        try:
            result  = pipeline.answer(question=question, title_filter=title_filter)
            context = format_context(result["chunks"])
        except Exception as e:
            err_str = str(e).lower()
            if "daily" in err_str or "day" in err_str or "quota" in err_str:
                print(
                    f"\n  DAILY LIMIT at index {i} ({i}/{n} done)\n"
                    f"  Checkpoint saved → {path}\n"
                    f"  Steps:\n"
                    f"    1. Change GROQ_API_KEY in .env\n"
                    f"    2. Re-run with --resume-build\n"
                )
                _save_trainset_checkpoint(path, checkpoint_tag, n,
                                          completed_indices, examples_raw)
                raise RuntimeError(
                    f"Daily limit at index {i}/{n}. "
                    "Change GROQ_API_KEY in .env and re-run with --resume-build."
                ) from e
            logger.warning(f"[{i+1}/{n}] pipeline.answer failed: {e} → skipping")
            completed_indices.append(i)
            _save_trainset_checkpoint(path, checkpoint_tag, n,
                                      completed_indices, examples_raw)
            if i < n - 1:
                time.sleep(sleep)
            continue

        examples_raw.append({
            "index":    i,
            "question": question,
            "context":  context,
            "answer":   ground_truth,
        })
        completed_indices.append(i)
        _save_trainset_checkpoint(path, checkpoint_tag, n,
                                  completed_indices, examples_raw)

        if i < n - 1:
            time.sleep(sleep)

    logger.info(f"Trainset built: {len(examples_raw)}/{n} examples")
    return _examples_from_raw(examples_raw)


# ── Métrique faithfulness (légère, sans LLM-as-judge) ─────────────────────────

def faithfulness_metric(
    example:    dspy.Example,
    prediction: dspy.Prediction,
    trace:      Any = None,
) -> float:
    """
    Substring match entre la réponse prédite et le ground_truth.
    Score 1.0 si match, 0.5 si overlap ≥ 50%, 0.0 sinon.
    Refus correct sur paire sans gold → 1.0.
    """
    gold = getattr(example,    "answer", "") or ""
    pred = getattr(prediction, "answer", "") or ""

    pred_lower = pred.lower()
    gold_lower = gold.lower().strip()

    _REFUSAL = [
        "cannot answer this question",
        "cannot answer based on",
        "not found in the provided",
        "no information",
    ]
    if any(m in pred_lower for m in _REFUSAL) and not gold_lower:
        return 1.0

    if gold_lower and len(gold_lower) >= 10:
        if gold_lower[:50] in pred_lower:
            return 1.0
        gold_words = set(gold_lower.split())
        pred_words = set(pred_lower.split())
        if gold_words and len(gold_words & pred_words) / len(gold_words) >= 0.5:
            return 0.5

    return 0.0


# ── Compilation BFRS ──────────────────────────────────────────────────────────

def compile_rag(
    trainset:              list[dspy.Example],
    n_instructions:        int   = 5,
    n_trials:              int   = 3,       # réduit à 3 par défaut (était 10)
    max_eval_samples:      int   = 5,       # NOUVEAU : nb max d'exemples par trial
    seed:                  int   = 42,
    save:                  bool  = True,
    data_aware_proposer:   bool  = False,
    program_aware_proposer: bool = False,
) -> RAGModule:
    """
    Compile le RAGModule avec BootstrapFewShotWithRandomSearch.

    Budget tokens = n_trials × max_eval_samples × ~1500 tokens
    Exemples :
      n_trials=3,  max_eval_samples=5  →  15 appels →  ~22 500 tokens  ← défaut
      n_trials=3,  max_eval_samples=10 →  30 appels →  ~45 000 tokens
      n_trials=10, max_eval_samples=20 → 200 appels → ~300 000 tokens  ← trop

    max_eval_samples contrôle combien d'exemples du trainset sont utilisés
    pendant les trials d'évaluation. Le trainset complet est quand même utilisé
    pour le bootstrap (trouver les démos candidates).
    """
    configure_dspy()

    if not trainset:
        raise ValueError("trainset vide — impossible de compiler")

    # Sous-ensemble pour les trials : prendre les max_eval_samples premiers
    import random as _random
    _random.seed(seed)
    eval_set = trainset[:max_eval_samples] if len(trainset) > max_eval_samples else trainset
    actual_tokens = n_trials * len(eval_set) * 1500
    logger.info(
        f"Starting BFRS | "
        f"trainset={len(trainset)} | eval_set={len(eval_set)} | "
        f"n_trials={n_trials} | "
        f"estimated_tokens≈{actual_tokens:,} / 200,000 daily limit"
    )
    print(f"\n  Token budget estimate: {actual_tokens:,} / 200,000 tokens/day")
    print(f"  ({n_trials} trials × {len(eval_set)} eval samples × ~1,500 tokens)\n")

    # Retry backoff sur RateLimitError (limite par minute)
    import dspy.clients.lm as _lm_module
    _orig = _lm_module.litellm_completion

    def _with_retry(request, cache={"no-cache": True, "no-store": True}):
        import litellm as _ll
        import re as _re
        for attempt in range(1, 13):   # 12 tentatives max (~2h d'attente cumulée)
            try:
                return _orig(request, cache=cache)
            except _ll.RateLimitError as e:
                err_str = str(e)
                # Groq indique le délai exact dans le message d'erreur.
                # Deux formats possibles :
                #   "try again in 37m18.192s"  → limite journalière (TPD)
                #   "try again in 3.3s"         → limite par minute (TPM)
                m_min = _re.search(r'try again in (\d+)m([\d.]+)s', err_str)
                m_sec = _re.search(r'try again in ([\d.]+)s', err_str)
                if m_min:
                    # Limite journalière : attendre les minutes + secondes + 30s marge
                    wait = int(m_min.group(1)) * 60 + float(m_min.group(2)) + 30.0
                    logger.warning(
                        f"Daily TPD limit — attempt {attempt}/12, "
                        f"sleeping {wait/60:.1f} min (as instructed by Groq)"
                    )
                elif m_sec:
                    # Limite par minute : attendre les secondes + 3s marge
                    wait = float(m_sec.group(1)) + 3.0
                    logger.warning(
                        f"Per-minute TPM limit — attempt {attempt}/12, "
                        f"sleeping {wait:.1f}s"
                    )
                else:
                    # Fallback : backoff exponentiel plafonné à 10 min
                    wait = min(15 * attempt, 600)
                    logger.warning(
                        f"Rate limit (unknown type) — attempt {attempt}/12, "
                        f"sleeping {wait:.0f}s"
                    )
                time.sleep(wait)
        return _orig(request, cache=cache)

    _lm_module.litellm_completion = _with_retry

    optimizer = dspy.BootstrapFewShotWithRandomSearch(
        metric                 = faithfulness_metric,
        max_bootstrapped_demos = 2,
        max_labeled_demos      = 4,
        num_candidate_programs = n_trials,
        num_threads            = 1,
        max_errors             = 50,
    )

    try:
        compiled = optimizer.compile(student=RAGModule(), trainset=eval_set)
    finally:
        _lm_module.litellm_completion = _orig
        logger.info("Restored litellm_completion")

    logger.info("BFRS compilation completed")

    if save:
        _save_compiled(compiled)

    return compiled


def _save_compiled(module: RAGModule) -> None:
    COMPILED_MODULE_PATH.parent.mkdir(parents=True, exist_ok=True)
    module.save(str(COMPILED_MODULE_PATH))
    logger.info(f"Compiled module saved → {COMPILED_MODULE_PATH}")
    save_optimized_prompt(module)


def save_optimized_prompt(module: RAGModule) -> str:
    try:
        instructions = module.generate.signature.instructions
    except AttributeError:
        instructions = str(module.generate.signature)

    prompt_text = (
        "# DSPy Optimized Prompt — BFRS\n"
        "# Compare with Phase 5 manual prompt: src/generation/prompt_templates.py\n\n"
        f"{instructions}\n"
    )

    try:
        demos = module.generate.demos
        if demos:
            prompt_text += f"\n# Few-shot demos ({len(demos)} examples):\n"
            for i, demo in enumerate(demos, 1):
                prompt_text += f"\n## Demo {i}\n"
                prompt_text += f"Question: {getattr(demo, 'question', '?')[:200]}\n"
                prompt_text += f"Answer: {getattr(demo, 'answer', '?')[:200]}\n"
    except Exception:
        pass

    OPTIMIZED_PROMPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OPTIMIZED_PROMPT_PATH, "w", encoding="utf-8") as f:
        f.write(prompt_text)
    logger.info(f"Optimized prompt saved → {OPTIMIZED_PROMPT_PATH}")
    return prompt_text
