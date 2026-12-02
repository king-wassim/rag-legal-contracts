"""
scripts/compare_prompts.py – Comparaison prompt manuel (Phase 5) vs DSPy optimisé.

─────────────────────────────────────────────────────────────
UTILISATION NORMALE
─────────────────────────────────────────────────────────────

  # Comparaison rapide (10 paires, prompt manuel vs DSPy base)
  python scripts/compare_prompts.py --sample 10

  # Avec compilation BFRS (20 paires, ~20-40 min)
  python scripts/compare_prompts.py --sample 20 --compile --n-trials 10

  # Avec module déjà compilé
  python scripts/compare_prompts.py --sample 20 --use-compiled

─────────────────────────────────────────────────────────────
WORKFLOW EN 3 ÉTAPES SÉPARÉES (recommandé pour gérer les limites)
─────────────────────────────────────────────────────────────

  Étape 1 — Construire le trainset (checkpointé, reprend après limite)
    python scripts/compare_prompts.py --sample 20 --build-only

  Étape 2 — Compiler BFRS depuis le trainset sauvegardé
    python scripts/compare_prompts.py --sample 20 --compile-only
    (si interrompu : même commande, BFRS reprend de 0 mais trainset est intact)

  Étape 3 — Comparer les deux prompts (checkpointé, reprend après limite)
    python scripts/compare_prompts.py --sample 20 --use-compiled

─────────────────────────────────────────────────────────────
GESTION LIMITE JOURNALIÈRE (--resume-eval / --resume-build)
─────────────────────────────────────────────────────────────

  Ce script a deux phases avec appels LLM :
    Phase EVAL   — evaluate_manual()  → 1 appel/paire  → checkpointé
    Phase BUILD  — build_trainset()   → 1 appel/paire  → checkpointé
    Phase BFRS   — compile_rag()      → ~70 appels     → NON checkpointé*

  * BFRS est une boucle interne DSPy non accessible depuis l'extérieur.
    Si la limite est atteinte pendant BFRS : changer la clé et relancer
    --compile-only (le trainset est intact, seul BFRS recommence).

  Checkpoints :
    data/checkpoints/compare_manual_<tag>.json   ← phase EVAL
    data/checkpoints/dspy_trainset_<tag>.json    ← phase BUILD

  ÉTAPES POUR REPRENDRE :
    1. Éditez .env → nouvelle GROQ_API_KEY
    2a. Limite pendant evaluate_manual() :
          python scripts/compare_prompts.py --sample 20 --resume-eval
    2b. Limite pendant build_trainset() :
          python scripts/compare_prompts.py --sample 20 --build-only --resume-build
    2c. Limite pendant BFRS :
          python scripts/compare_prompts.py --sample 20 --compile-only
          (BFRS recommence, mais le trainset est intact = seulement ~70 appels)

  Note : --sample N doit être le MÊME qu'au premier lancement (même seed).
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from loguru import logger

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.api.rag_pipeline import RAGPipeline
from src.generation.prompt_templates import format_context
from src.generation.dspy_rag import configure_dspy, dspy_answer, COMPILED_MODULE_PATH
from src.generation.dspy_optimizer import (
    build_trainset,
    compile_rag,
    faithfulness_metric,
    _trainset_ckpt_path,
    _load_trainset_checkpoint,
    _examples_from_raw,
    CHECKPOINT_DIR,
)
import dspy

VAL_SET_PATH  = _ROOT / "data" / "eval" / "val_set.json"
REPORT_PATH   = _ROOT / "data" / "processed" / "prompt_comparison.json"

_REFUSAL_MARKERS = [
    "cannot answer this question", "cannot answer based on",
    "not mentioned in", "not found in", "no information",
    "i cannot find", "does not contain", "not provided in",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_refusal(text: str) -> bool:
    return any(m in text.lower() for m in _REFUSAL_MARKERS)


def _faithfulness_score(pred: str, gold: str) -> float:
    p, g = pred.lower(), gold.lower().strip()
    if _is_refusal(pred) and not g:
        return 1.0
    if not g:
        return 0.0
    if g[:50] in p:
        return 1.0
    gw, pw = set(g.split()), set(p.split())
    if gw:
        return min(1.0, len(gw & pw) / len(gw))
    return 0.0


def _eval_ckpt_path(tag: str) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    safe = tag.replace(" ", "_").replace("/", "_")
    return CHECKPOINT_DIR / f"compare_manual_{safe}.json"


def _load_eval_checkpoint(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        logger.info(f"Eval checkpoint: {len(d.get('completed_indices',[]))}/{d.get('total','?')} done")
        return d
    return {"completed_indices": [], "records": []}


def _save_eval_checkpoint(path: Path, tag: str, total: int,
                           completed: list[int], records: list[dict]) -> None:
    data = {
        "tag": tag, "total": total,
        "completed_indices": completed, "records": records,
        "last_updated": datetime.now().isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare prompt manuel vs DSPy — avec checkpoint pour reprise"
    )
    p.add_argument("--sample",        type=int,   default=10)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--sleep",         type=float, default=3.0)
    p.add_argument("--compile",       action="store_true",
                   help="Lancer build_trainset() + compile_rag() avant la comparaison")
    p.add_argument("--build-only",    action="store_true",
                   help="Seulement build_trainset() sans compiler (étape 1/2)")
    p.add_argument("--compile-only",  action="store_true",
                   help="Seulement compile_rag() depuis le checkpoint (étape 2/2, reprend si BFRS interrompu)")
    p.add_argument("--use-compiled",  action="store_true",
                   help="Utiliser le module compilé existant pour la comparaison")
    p.add_argument("--n-instructions", type=int, default=5)
    p.add_argument("--n-trials",       type=int, default=3,
                   help="Nb de trials BFRS [défaut: 3] — chaque trial = max-eval-samples appels LLM")
    p.add_argument("--max-eval-samples", type=int, default=5,
                   help="Nb max d'exemples par trial [défaut: 5] — budget = n-trials × max-eval-samples × ~1500 tokens")
    p.add_argument("--report",        type=str,  default=str(REPORT_PATH))
    p.add_argument("--resume-eval",   action="store_true",
                   help="Reprendre evaluate_manual() depuis le checkpoint")
    p.add_argument("--resume-build",  action="store_true",
                   help="Reprendre build_trainset() depuis le checkpoint")
    return p.parse_args()


def load_samples(n: int, seed: int) -> list[dict]:
    with open(VAL_SET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    random.seed(seed)
    return random.sample(data, min(n, len(data)))


# ── evaluate_manual avec checkpoint ──────────────────────────────────────────

def evaluate_manual(
    samples:      list[dict],
    pipeline:     RAGPipeline,
    sleep:        float,
    ckpt_tag:     str,
    resume:       bool,
) -> dict:
    """
    Évalue le prompt manuel sur l'échantillon.
    Checkpoint : sauvegarde après chaque appel API.
    """
    n    = len(samples)
    path = _eval_ckpt_path(ckpt_tag)

    if resume:
        ckpt              = _load_eval_checkpoint(path)
        done_indices      = set(ckpt.get("completed_indices", []))
        records           = list(ckpt.get("records", []))
        completed_indices = list(done_indices)
        if done_indices:
            print(f"\n  Eval resume: {len(done_indices)}/{n} already done.")
    else:
        done_indices      = set()
        records           = []
        completed_indices = []

    for i, sample in enumerate(samples):
        if i in done_indices:
            continue

        q, gold, title = (
            sample["question"],
            sample.get("expected_answer", ""),
            sample.get("source_title", None),
        )

        print(f"  [Manual {i+1}/{n}] {title}")
        t0 = time.perf_counter()
        try:
            result = pipeline.answer(question=q, title_filter=title)
        except Exception as e:
            err = str(e).lower()
            if "daily" in err or "day" in err or "quota" in err:
                _save_eval_checkpoint(path, ckpt_tag, n, completed_indices, records)
                print(
                    f"\n  DAILY LIMIT at index {i} ({i}/{n} done)\n"
                    f"  Checkpoint saved → {path}\n"
                    f"  1. Change GROQ_API_KEY in .env\n"
                    f"  2. Re-run with --resume-eval (keep same --sample and --seed)\n"
                )
                raise RuntimeError(
                    f"Daily limit at index {i}/{n}. Re-run with --resume-eval."
                ) from e
            logger.warning(f"[Manual {i+1}/{n}] Error: {e} → skipping")
            completed_indices.append(i)
            _save_eval_checkpoint(path, ckpt_tag, n, completed_indices, records)
            if i < n - 1:
                time.sleep(sleep)
            continue

        latency_ms = (time.perf_counter() - t0) * 1000.0
        answer, refused, top_score = (
            result["answer"], result["refused"], result["top_score"]
        )
        fs = _faithfulness_score(answer, gold)

        records.append({
            "index":               i,
            "question":            q,
            "gold":                gold,
            "manual_answer":       answer,
            "manual_refused":      refused,
            "manual_top_score":    top_score,
            "manual_faithfulness": fs,
            "manual_latency_ms":   latency_ms,
        })
        completed_indices.append(i)
        _save_eval_checkpoint(path, ckpt_tag, n, completed_indices, records)

        if i < n - 1:
            time.sleep(sleep)

    scores     = [r["manual_faithfulness"] for r in records]
    latencies  = [r["manual_latency_ms"]   for r in records]
    top_scores = [r["manual_top_score"]     for r in records]
    refused_n  = sum(1 for r in records if r["manual_refused"])

    return {
        "faithfulness":   round(sum(scores)    / len(scores),    4) if scores    else 0.0,
        "refusal_rate":   round(refused_n       / max(n, 1),      4),
        "avg_top_score":  round(sum(top_scores) / len(top_scores), 4) if top_scores else 0.0,
        "avg_latency_ms": round(sum(latencies)  / len(latencies),  1) if latencies  else 0.0,
        "n_evaluated":    len(scores),
        "records":        records,
    }


# ── evaluate_dspy ─────────────────────────────────────────────────────────────

def evaluate_dspy(
    samples:        list[dict],
    pipeline:       RAGPipeline,
    sleep:          float,
    use_compiled:   bool,
    manual_records: list[dict],
) -> dict:
    """Évalue DSPy en réutilisant les mêmes chunks que evaluate_manual (fair)."""
    configure_dspy()
    n = len(samples)
    scores, latencies, refused_n = [], [], 0
    records = []

    for i, (sample, cached) in enumerate(zip(samples, manual_records)):
        q    = sample["question"]
        gold = sample.get("expected_answer", "")
        ctx  = cached.get("_context", "")

        if not ctx:
            title = sample.get("source_title", None)
            try:
                r   = pipeline.answer(question=q, title_filter=title)
                ctx = format_context(r["chunks"])
            except Exception as e:
                logger.warning(f"[DSPy {i+1}/{n}] fallback failed: {e}")
                continue

        t0 = time.perf_counter()
        try:
            answer = dspy_answer(question=q, context=ctx, compiled=use_compiled)
        except Exception as e:
            logger.warning(f"[DSPy {i+1}/{n}] dspy_answer failed: {e}")
            continue
        latency_ms = (time.perf_counter() - t0) * 1000.0

        refused = _is_refusal(answer)
        fs      = _faithfulness_score(answer, gold)
        scores.append(fs)
        latencies.append(latency_ms)
        if refused:
            refused_n += 1

        records.append({
            "dspy_answer":       answer,
            "dspy_refused":      refused,
            "dspy_faithfulness": fs,
            "dspy_latency_ms":   latency_ms,
        })

        if i < n - 1:
            time.sleep(sleep)

    return {
        "faithfulness":   round(sum(scores)   / len(scores),   4) if scores   else 0.0,
        "refusal_rate":   round(refused_n       / max(n, 1),    4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "n_evaluated":    len(scores),
        "records":        records,
    }


# ── Affichage ─────────────────────────────────────────────────────────────────

def print_comparison(manual: dict, dspy_res: dict, dspy_mode: str) -> None:
    print("\n" + "=" * 65)
    print(f"PROMPT COMPARISON: Manual (Phase 5) vs DSPy {dspy_mode}")
    print("=" * 65)
    print(f"  {'Metric':<23} {'Manual':>10} {'DSPy':>10} {'Delta':>10}")
    print("-" * 65)
    for label, mk in [
        ("faithfulness",   "faithfulness"),
        ("refusal_rate",   "refusal_rate"),
        ("avg_latency_ms", "avg_latency_ms"),
    ]:
        mv    = manual.get(mk, 0.0)
        dv    = dspy_res.get(mk, 0.0)
        delta = dv - mv
        unit  = " ms" if "latency" in mk else ""
        sign  = "+" if delta >= 0 else ""
        print(f"  {label:<23} {mv:>8.4f}{unit}  {dv:>8.4f}{unit}  {sign}{delta:>+.4f}{unit}")
    print("-" * 65)
    print(f"  Samples: manual={manual['n_evaluated']}  dspy={dspy_res['n_evaluated']}")
    print("=" * 65)
    verdict = ("DSPy > Manual" if dspy_res["faithfulness"] > manual["faithfulness"]
               else ("= Equal" if dspy_res["faithfulness"] == manual["faithfulness"]
                     else "DSPy <= Manual"))
    print(f"\n  Verdict: {verdict}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args    = parse_args()
    samples = load_samples(args.sample, args.seed)
    tag     = f"sample{len(samples)}_seed{args.seed}"

    print("\n" + "=" * 65)
    print("COMPARE PROMPTS")
    print("=" * 65)
    print(f"  Samples : {len(samples)} (seed={args.seed})")
    print(f"  Sleep   : {args.sleep}s")
    print(f"  Compile : {args.compile} | Use-compiled: {args.use_compiled}")
    print(f"  Resume eval: {args.resume_eval} | Resume build: {args.resume_build}")
    print("=" * 65 + "\n")

    print("Initializing RAGPipeline…")
    pipeline = RAGPipeline(
        model_name="all-MiniLM-L6-v2",
        collection_name="cuad_chunks",
        k=5,
    )

    # ── --build-only : juste construire le trainset et s'arrêter ─────────────
    if args.build_only:
        print(f"\n[BUILD-ONLY] Building trainset ({len(samples)} examples)…")
        trainset = build_trainset(
            samples        = samples,
            pipeline       = pipeline,
            sleep          = args.sleep,
            checkpoint_tag = tag,
            resume         = args.resume_build,
        )
        print(f"\n  Trainset saved → {_trainset_ckpt_path(tag)}")
        print(f"  {len(trainset)} examples ready.")
        print(f"\n  Next step — run compile:")
        print(f"    python scripts/compare_prompts.py --sample {args.sample} --seed {args.seed} --compile-only")
        return

    # ── --compile-only : compiler depuis le checkpoint du trainset ────────────
    if args.compile_only:
        path = _trainset_ckpt_path(tag)
        if not path.exists():
            print(f"\n  ERROR: No trainset checkpoint found at {path}")
            print(f"  Run build first:")
            print(f"    python scripts/compare_prompts.py --sample {args.sample} --build-only")
            return
        ckpt     = _load_trainset_checkpoint(path)
        trainset = _examples_from_raw(ckpt.get("examples_raw", []))
        total    = ckpt.get("total", "?")
        print(f"\n[COMPILE-ONLY] Loaded trainset from checkpoint: {len(trainset)}/{total} examples")
        print(f"  Compiling BFRS (n_trials={args.n_trials}, max_eval_samples={args.max_eval_samples})…")
        print(f"  Token budget estimate: {args.n_trials * args.max_eval_samples * 1500:,} / 200,000 tokens/day\n")
        compile_rag(
            trainset         = trainset,
            n_trials         = args.n_trials,
            max_eval_samples = args.max_eval_samples,
            save             = True,
        )
        print(f"\n  Module saved → {COMPILED_MODULE_PATH}")
        print(f"\n  Next step — run comparison:")
        print(f"    python scripts/compare_prompts.py --sample {args.sample} --seed {args.seed} --use-compiled")
        return

    # ── --compile : build + compile en une seule commande ────────────────────
    if args.compile:
        print(f"\n[BUILD] Building trainset ({len(samples)} examples)…")
        trainset = build_trainset(
            samples        = samples,
            pipeline       = pipeline,
            sleep          = args.sleep,
            checkpoint_tag = tag,
            resume         = args.resume_build,
        )
        print(f"  Trainset ready: {len(trainset)} examples")
        print(f"  Compiling BFRS (n_trials={args.n_trials})…")
        compile_rag(
            trainset          = trainset,
            n_instructions    = args.n_instructions,
            n_trials          = args.n_trials,
            max_eval_samples  = args.max_eval_samples,
            save              = True,
        )
        print(f"  Module saved → {COMPILED_MODULE_PATH}")
        args.use_compiled = True

    # Si --resume-build sans --compile : charger depuis checkpoint existant et compiler
    elif args.resume_build:
        path = _trainset_ckpt_path(tag)
        if path.exists():
            ckpt     = _load_trainset_checkpoint(path)
            trainset = _examples_from_raw(ckpt.get("examples_raw", []))
            print(f"\n[BUILD] Loaded trainset from checkpoint: {len(trainset)} examples")
            print(f"  Compiling BFRS (n_trials={args.n_trials})…")
            compile_rag(
                trainset         = trainset,
                n_trials         = args.n_trials,
                max_eval_samples = args.max_eval_samples,
                save             = True,
            )
            args.use_compiled = True
        else:
            print(f"  No trainset checkpoint found at {path} — skipping compile.")

    dspy_mode = "compiled" if args.use_compiled else "base"

    # ── Phase EVAL : evaluate_manual ─────────────────────────────────────────
    print(f"\n[1/2] Evaluating manual prompt on {len(samples)} samples…")
    manual_results = evaluate_manual(
        samples   = samples,
        pipeline  = pipeline,
        sleep     = args.sleep,
        ckpt_tag  = tag,
        resume    = args.resume_eval,
    )

    # Pré-calcul des contextes pour comparaison fair avec DSPy
    print("  Pre-fetching contexts for fair DSPy comparison…")
    for i, (sample, rec) in enumerate(zip(samples, manual_results["records"])):
        title = sample.get("source_title", None)
        try:
            r              = pipeline.answer(question=sample["question"], title_filter=title)
            rec["_context"] = format_context(r["chunks"])
        except Exception:
            rec["_context"] = ""
        if i < len(samples) - 1:
            time.sleep(args.sleep)

    # ── Phase DSPy ────────────────────────────────────────────────────────────
    print(f"\n[2/2] Evaluating DSPy module ({dspy_mode}) on {len(samples)} samples…")
    dspy_results = evaluate_dspy(
        samples        = samples,
        pipeline       = pipeline,
        sleep          = args.sleep,
        use_compiled   = args.use_compiled,
        manual_records = manual_results["records"],
    )

    # ── Affichage + rapport ───────────────────────────────────────────────────
    print_comparison(manual_results, dspy_results, dspy_mode)

    combined = []
    for m, d in zip(manual_results["records"], dspy_results["records"]):
        m.pop("_context", None)
        combined.append({**m, **d})

    report = {
        "n_samples": len(samples), "seed": args.seed, "dspy_mode": dspy_mode,
        "manual": {k: v for k, v in manual_results.items() if k != "records"},
        "dspy":   {k: v for k, v in dspy_results.items()  if k != "records"},
        "delta": {
            "faithfulness":   round(dspy_results["faithfulness"]   - manual_results["faithfulness"],   4),
            "refusal_rate":   round(dspy_results["refusal_rate"]   - manual_results["refusal_rate"],   4),
            "avg_latency_ms": round(dspy_results["avg_latency_ms"] - manual_results["avg_latency_ms"], 1),
        },
        "records": combined,
    }

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"Report saved → {args.report}")
    print(f"Checkpoints  → {CHECKPOINT_DIR}/")
    print("(Safe to delete checkpoints after a successful full run)\n")


if __name__ == "__main__":
    main()
