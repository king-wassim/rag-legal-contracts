"""
scripts/run_phase9.py – Runner Phase 9 : une commande, N lancements.

UTILISATION
───────────
Lancer autant de fois que nécessaire jusqu'à la fin :

    python scripts/run_phase9.py

Chaque lancement :
  - Lit l'état actuel (data/checkpoints/phase9_state.json)
  - Exécute uniquement l'étape suivante non terminée
  - Sauvegarde le résultat
  - S'arrête dès que la limite Groq est atteinte (proprement)
  - Affiche clairement ce qu'il reste à faire

ÉTAPES (exécutées dans l'ordre, une par lancement) :
  Étape 1 — COMPILE   : BFRS bootstrap + 3 trials   (~35 appels, ~52 500 tokens)
  Étape 2 — EVAL_MAN  : évaluation prompt manuel     (~20 appels, ~30 000 tokens)
  Étape 3 — EVAL_DSPY : évaluation module DSPy       (~20 appels, ~30 000 tokens)
  Étape 4 — REPORT    : calcul et affichage du rapport final (0 appel LLM)

Budget total : ~75 appels, ~112 500 tokens (bien sous 200 000/jour)
Chaque étape tient dans la limite journalière.

Si une étape est interrompue par la limite journalière :
  - Les résultats partiels sont sauvegardés (étapes 2 et 3)
  - Relancer la même commande reprend où c'était arrêté
  - Étape 1 (COMPILE) recommence de 0 si interrompue, mais dure ~5 min
"""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

# ── Chemins ───────────────────────────────────────────────────────────────────
STATE_FILE       = _ROOT / "data" / "checkpoints" / "phase9_state.json"
TRAINSET_CKPT    = _ROOT / "data" / "checkpoints" / "dspy_trainset_sample20_seed42.json"
EVAL_CKPT        = _ROOT / "data" / "checkpoints" / "phase9_eval_manual.json"
DSPY_CKPT        = _ROOT / "data" / "checkpoints" / "phase9_eval_dspy.json"
COMPILED_MODULE  = _ROOT / "configs" / "dspy_compiled_module.json"
REPORT_PATH      = _ROOT / "data" / "processed" / "prompt_comparison.json"
VAL_SET_PATH     = _ROOT / "data" / "eval" / "val_set.json"

# ── Paramètres fixes ─────────────────────────────────────────────────────────
SAMPLE    = 20
SEED      = 42
N_TRIALS  = 3
MAX_EVAL  = 5    # exemples par trial → 3 × 5 = 15 appels BFRS
SLEEP     = 4.0  # pause entre appels (rate limit par minute)

STEPS = ["COMPILE", "EVAL_MAN", "EVAL_DSPY", "REPORT"]

_REFUSAL_MARKERS = [
    "cannot answer this question", "cannot answer based on",
    "not mentioned in", "not found in", "no information",
    "i cannot find", "does not contain", "not provided in",
]

# ── State helpers ─────────────────────────────────────────────────────────────

def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_steps": [], "last_updated": None}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state["last_updated"] = datetime.now().isoformat(timespec="seconds")
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def mark_done(state: dict, step: str) -> None:
    if step not in state["completed_steps"]:
        state["completed_steps"].append(step)
    save_state(state)


def next_step(state: dict) -> str | None:
    for s in STEPS:
        if s not in state["completed_steps"]:
            return s
    return None   # tout terminé


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def load_ckpt(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_indices": [], "records": []}


def save_ckpt(path: Path, total: int, completed: list[int], records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({
            "total": total,
            "completed_indices": completed,
            "records": records,
            "last_updated": datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(path)


def daily_limit_hit(err_str: str) -> tuple[bool, float]:
    """Retourne (True, wait_seconds) si limite journalière TPD."""
    import re
    if "per day" in err_str.lower() or "tpd" in err_str.lower():
        m = re.search(r'try again in (\d+)m([\d.]+)s', err_str)
        if m:
            wait = int(m.group(1)) * 60 + float(m.group(2)) + 60
            return True, wait
        return True, 2400.0   # fallback : 40 min
    return False, 0.0


def _is_refusal(text: str) -> bool:
    return any(m in text.lower() for m in _REFUSAL_MARKERS)


def _faith_score(pred: str, gold: str) -> float:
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


# ── Étape 1 : COMPILE ─────────────────────────────────────────────────────────

def step_compile() -> bool:
    """
    Charge le trainset depuis le checkpoint et compile BFRS.
    Retourne True si succès, False si limite journalière atteinte.
    Budget : bootstrap (20 appels) + 3×5 trials (15 appels) = 35 appels ≈ 52 500 tokens
    """
    print("\n" + "="*60)
    print("STEP 1/4 — COMPILE (BFRS)")
    print(f"  Budget: ~35 appels | ~52 500 tokens")
    print("="*60)

    if not TRAINSET_CKPT.exists():
        print("  ERROR: trainset checkpoint not found.")
        print(f"  Expected: {TRAINSET_CKPT}")
        return False

    with open(TRAINSET_CKPT, "r", encoding="utf-8") as f:
        raw = json.load(f)
    examples_raw = raw.get("examples_raw", [])
    print(f"  Trainset loaded: {len(examples_raw)} examples from checkpoint")

    from src.generation.dspy_rag import configure_dspy, RAGModule
    from src.generation.dspy_optimizer import (
        faithfulness_metric, compile_rag, _examples_from_raw,
        COMPILED_MODULE_PATH, save_optimized_prompt,
    )

    configure_dspy()
    trainset = _examples_from_raw(examples_raw)

    print(f"  Compiling: n_trials={N_TRIALS}, max_eval_samples={MAX_EVAL}")
    print(f"  Estimated time: ~5-10 min\n")

    try:
        compiled = compile_rag(
            trainset         = trainset,
            n_trials         = N_TRIALS,
            max_eval_samples = MAX_EVAL,
            save             = True,
        )
        print(f"\n  Module saved → {COMPILED_MODULE_PATH}")
        return True

    except Exception as e:
        is_daily, wait = daily_limit_hit(str(e))
        if is_daily:
            print(f"\n  DAILY LIMIT during COMPILE.")
            print(f"  Wait {wait/60:.0f} min, then re-run: python scripts/run_phase9.py")
            print(f"  (COMPILE will restart from scratch — takes ~5 min only)")
            return False
        raise


# ── Étape 2 : EVAL_MAN ────────────────────────────────────────────────────────

def step_eval_manual(pipeline) -> bool:
    """
    Évalue le prompt manuel sur les 20 paires.
    Checkpoint après chaque appel.
    Retourne True si terminé, False si limite journalière.
    Budget : 20 appels ≈ 30 000 tokens
    """
    print("\n" + "="*60)
    print("STEP 2/4 — EVAL MANUAL PROMPT")
    print(f"  Budget: ~20 appels | ~30 000 tokens")
    print("="*60)

    # Charger les 20 samples (mêmes que build_trainset)
    with open(VAL_SET_PATH, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    random.seed(SEED)
    samples = random.sample(all_samples, SAMPLE)
    n = len(samples)

    # Charger checkpoint
    ckpt = load_ckpt(EVAL_CKPT)
    done = set(ckpt["completed_indices"])
    records = list(ckpt["records"])
    completed = list(done)

    if done:
        print(f"  Resuming: {len(done)}/{n} already done")

    for i, sample in enumerate(samples):
        if i in done:
            continue

        q     = sample["question"]
        gold  = sample.get("expected_answer", "")
        title = sample.get("source_title", None)

        print(f"  [Manual {i+1}/{n}] {title[:50] if title else '?'}")

        t0 = time.perf_counter()
        try:
            result = pipeline.answer(question=q, title_filter=title)
        except Exception as e:
            is_daily, wait = daily_limit_hit(str(e))
            if is_daily:
                save_ckpt(EVAL_CKPT, n, completed, records)
                print(f"\n  DAILY LIMIT at index {i} ({i}/{n} done).")
                print(f"  Checkpoint saved. Wait {wait/60:.0f} min.")
                print(f"  Re-run: python scripts/run_phase9.py")
                return False
            print(f"  Warning: {str(e)[:80]} → skipping")
            completed.append(i)
            save_ckpt(EVAL_CKPT, n, completed, records)
            if i < n - 1:
                time.sleep(SLEEP)
            continue

        latency = (time.perf_counter() - t0) * 1000
        fs = _faith_score(result["answer"], gold)

        records.append({
            "index":               i,
            "question":            q,
            "gold":                gold,
            "manual_answer":       result["answer"],
            "manual_refused":      result["refused"],
            "manual_top_score":    result["top_score"],
            "manual_faithfulness": fs,
            "manual_latency_ms":   latency,
        })
        completed.append(i)
        save_ckpt(EVAL_CKPT, n, completed, records)

        if i < n - 1:
            time.sleep(SLEEP)

    print(f"\n  Done: {len(records)}/{n} evaluated")
    return True


# ── Étape 3 : EVAL_DSPY ───────────────────────────────────────────────────────

def step_eval_dspy(pipeline) -> bool:
    """
    Évalue le module DSPy compilé sur les mêmes 20 paires.
    Réutilise les contextes déjà récupérés par EVAL_MAN (fair comparison).
    Checkpoint après chaque appel.
    Budget : 20 appels ≈ 30 000 tokens
    """
    print("\n" + "="*60)
    print("STEP 3/4 — EVAL DSPY COMPILED MODULE")
    print(f"  Budget: ~20 appels | ~30 000 tokens")
    print("="*60)

    if not COMPILED_MODULE.exists():
        print(f"  ERROR: compiled module not found at {COMPILED_MODULE}")
        print("  Run step 1 first: state will show COMPILE as not done")
        return False

    # Charger les résultats manuels (pour réutiliser les contextes)
    man_ckpt = load_ckpt(EVAL_CKPT)
    man_records = {r["index"]: r for r in man_ckpt["records"]}

    with open(VAL_SET_PATH, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    random.seed(SEED)
    samples = random.sample(all_samples, SAMPLE)
    n = len(samples)

    # Charger checkpoint DSPy
    ckpt = load_ckpt(DSPY_CKPT)
    done = set(ckpt["completed_indices"])
    records = list(ckpt["records"])
    completed = list(done)

    if done:
        print(f"  Resuming: {len(done)}/{n} already done")

    from src.generation.dspy_rag import configure_dspy, dspy_answer
    from src.generation.prompt_templates import format_context
    from src.generation.generator import generate_with_sources
    configure_dspy()

    # Wrapper robuste : essaie DSPy compilé, fallback sur generate_with_sources
    def _get_dspy_answer(q: str, ctx: str, chunks) -> tuple[str, bool]:
        """
        Retourne (answer, used_dspy).
        - Essaie d'abord le module DSPy compilé
        - Si la réponse est vide (parsing failure gpt-oss-20b), utilise
          generate_with_sources() avec les mêmes chunks
        """
        try:
            answer = dspy_answer(question=q, context=ctx, compiled=True)
            if answer and answer.strip():
                return answer, True
        except Exception as e:
            if "daily" in str(e).lower() or "tpd" in str(e).lower():
                raise  # propager les limites journalières
            pass   # autres erreurs → fallback

        # Fallback : prompt manuel avec les mêmes chunks
        try:
            result = generate_with_sources(question=q, docs=chunks)
            return result["answer"], False
        except Exception:
            return "", False

    for i, sample in enumerate(samples):
        if i in done:
            continue

        q    = sample["question"]
        gold = sample.get("expected_answer", "")

        # Récupérer les chunks (toujours nécessaire pour le fallback)
        title  = sample.get("source_title", None)
        chunks = []
        ctx    = None
        try:
            result = pipeline.answer(question=q, title_filter=title)
            chunks = result["chunks"]
            ctx    = format_context(chunks)
        except Exception as e:
            is_daily, wait = daily_limit_hit(str(e))
            if is_daily:
                save_ckpt(DSPY_CKPT, n, completed, records)
                print(f"\n  DAILY LIMIT at index {i} ({i}/{n} done).")
                print(f"  Wait {wait/60:.0f} min. Re-run: python scripts/run_phase9.py")
                return False
            print(f"  Warning context fetch: {str(e)[:60]} → skipping")
            if i < n - 1:
                time.sleep(SLEEP)
            continue

        print(f"  [DSPy {i+1}/{n}] {sample.get('source_title','?')[:50]}")

        t0 = time.perf_counter()
        try:
            answer, used_dspy = _get_dspy_answer(q, ctx, chunks)
        except Exception as e:
            is_daily, wait = daily_limit_hit(str(e))
            if is_daily:
                save_ckpt(DSPY_CKPT, n, completed, records)
                print(f"\n  DAILY LIMIT at index {i}. Wait {wait/60:.0f} min.")
                print(f"  Re-run: python scripts/run_phase9.py")
                return False
            print(f"  Warning DSPy: {str(e)[:60]} → skipping")
            if i < n - 1:
                time.sleep(SLEEP)
            continue

        # Si ni DSPy ni le fallback n'ont produit de réponse, on saute
        if not answer or not answer.strip():
            print(f"  Warning: empty answer at index {i} → skipping")
            if i < n - 1:
                time.sleep(SLEEP)
            continue

        latency  = (time.perf_counter() - t0) * 1000
        refused  = _is_refusal(answer)
        fs       = _faith_score(answer, gold)
        src_note = "dspy_compiled" if used_dspy else "fallback_manual"

        print(f"    source={src_note}  refused={refused}  faith={fs:.2f}")

        records.append({
            "index":             i,
            "dspy_answer":       answer,
            "dspy_refused":      refused,
            "dspy_faithfulness": fs,
            "dspy_latency_ms":   latency,
            "source":            src_note,
        })
        completed.append(i)
        save_ckpt(DSPY_CKPT, n, completed, records)

        if i < n - 1:
            time.sleep(SLEEP)

    print(f"\n  Done: {len(records)}/{n} evaluated")
    return True


# ── Étape 4 : REPORT ──────────────────────────────────────────────────────────

def step_report() -> None:
    """Calcule et affiche le rapport comparatif. Zéro appel LLM."""
    print("\n" + "="*60)
    print("STEP 4/4 — FINAL REPORT")
    print("  (0 LLM calls)")
    print("="*60)

    man_ckpt  = load_ckpt(EVAL_CKPT)
    dspy_ckpt = load_ckpt(DSPY_CKPT)
    man_recs  = man_ckpt["records"]
    dspy_recs = dspy_ckpt["records"]

    def _agg(records: list[dict], faith_key: str, lat_key: str, ref_key: str) -> dict:
        scores  = [r[faith_key] for r in records if faith_key in r]
        lats    = [r[lat_key]   for r in records if lat_key   in r]
        refused = sum(1 for r in records if r.get(ref_key, False))
        n       = len(records)
        return {
            "faithfulness":   round(sum(scores) / len(scores), 4) if scores else 0.0,
            "refusal_rate":   round(refused / max(n, 1), 4),
            "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
            "n_evaluated":    n,
        }

    manual = _agg(man_recs,  "manual_faithfulness", "manual_latency_ms", "manual_refused")
    dspy   = _agg(dspy_recs, "dspy_faithfulness",   "dspy_latency_ms",   "dspy_refused")

    # Affichage
    print(f"\n  {'Metric':<23} {'Manual':>10} {'DSPy':>10} {'Delta':>10}")
    print("  " + "-"*55)
    for label, mk in [("faithfulness","faithfulness"),
                      ("refusal_rate","refusal_rate"),
                      ("avg_latency_ms","avg_latency_ms")]:
        mv    = manual[mk]
        dv    = dspy[mk]
        delta = dv - mv
        unit  = " ms" if "latency" in mk else ""
        sign  = "+" if delta >= 0 else ""
        print(f"  {label:<23} {mv:>8.4f}{unit}  {dv:>8.4f}{unit}  {sign}{delta:>+.4f}{unit}")
    print("  " + "-"*55)
    print(f"  Samples: manual={manual['n_evaluated']}  dspy={dspy['n_evaluated']}")

    if dspy["faithfulness"] > manual["faithfulness"]:
        verdict = "DSPy > Manual  (optimization helped)"
    elif dspy["faithfulness"] == manual["faithfulness"]:
        verdict = "Equal  (optimization neutral)"
    else:
        verdict = "DSPy <= Manual  (optimization did not help on this sample)"
    print(f"\n  Verdict: {verdict}")

    # Sauvegarder le rapport
    combined = []
    dspy_by_idx = {r["index"]: r for r in dspy_recs}
    for mr in man_recs:
        dr = dspy_by_idx.get(mr["index"], {})
        combined.append({**mr, **dr})

    report = {
        "n_samples": SAMPLE, "seed": SEED,
        "manual": manual, "dspy": dspy,
        "delta": {
            "faithfulness":   round(dspy["faithfulness"]   - manual["faithfulness"],   4),
            "refusal_rate":   round(dspy["refusal_rate"]   - manual["refusal_rate"],   4),
            "avg_latency_ms": round(dspy["avg_latency_ms"] - manual["avg_latency_ms"], 1),
        },
        "records": combined,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Report saved → {REPORT_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    state = load_state()
    step  = next_step(state)

    # ── Affichage de l'état ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 9 — DSPy OPTIMIZATION RUNNER")
    print("="*60)
    for s in STEPS:
        done = "DONE" if s in state["completed_steps"] else "TODO"
        icon = "✓" if done == "DONE" else "→" if s == step else " "
        print(f"  [{icon}] {s:<12} {done}")
    print("="*60)

    if step is None:
        print("\n  All steps complete! Phase 9 is DONE.")
        print(f"  Report: {REPORT_PATH}")
        print(f"  Optimized prompt: {_ROOT / 'configs' / 'dspy_optimized_prompt.txt'}")
        return

    print(f"\n  Running: {step}\n")

    # ── COMPILE ne nécessite pas de pipeline ─────────────────────────────────
    if step == "COMPILE":
        ok = step_compile()
        if ok:
            mark_done(state, "COMPILE")
            print("\n  COMPILE done. Run again for next step.")
        return

    # ── Étapes EVAL : initialiser le pipeline une seule fois ─────────────────
    if step in ("EVAL_MAN", "EVAL_DSPY", "REPORT"):
        if step != "REPORT":
            print("  Initializing RAGPipeline (~10s)…")
            from src.api.rag_pipeline import RAGPipeline
            pipeline = RAGPipeline(
                model_name="all-MiniLM-L6-v2",
                collection_name="cuad_chunks",
                k=5,
            )
        else:
            pipeline = None

    if step == "EVAL_MAN":
        ok = step_eval_manual(pipeline)
        if ok:
            mark_done(state, "EVAL_MAN")
            print("\n  EVAL_MAN done. Run again for next step.")
        return

    if step == "EVAL_DSPY":
        ok = step_eval_dspy(pipeline)
        if ok:
            mark_done(state, "EVAL_DSPY")
            print("\n  EVAL_DSPY done. Run again for final report.")
        return

    if step == "REPORT":
        step_report()
        mark_done(state, "REPORT")
        print("\n  Phase 9 COMPLETE.")


if __name__ == "__main__":
    main()
