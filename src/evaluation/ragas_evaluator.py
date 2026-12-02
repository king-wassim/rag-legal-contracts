"""
src/evaluation/ragas_evaluator.py – Évaluation RAGAS 0.2.3 du pipeline RAG.

Concept : RAGAS et le "LLM-as-judge"
──────────────────────────────────────
Les métriques Phase 5 (answer_in_context_rate) sont binaires : le gold est-il
dans le contexte ? Elles ne mesurent pas la QUALITÉ de la réponse générée.
RAGAS évalue 4 dimensions orthogonales :

1. faithfulness      : réponse fidèle aux chunks (pas d'hallucination)
2. answer_relevancy  : réponse centrée sur la question
3. context_precision : chunks récupérés pertinents (pas de bruit)
4. context_recall    : chunks couvrent le ground_truth

LLM-as-judge budget : ~7 appels LLM par paire → 50 paires = ~350 appels Groq.

Système de checkpoint (reprise après limite journalière)
────────────────────────────────────────────────────────
La collecte des prédictions (phase A, ~50 appels) et l'évaluation RAGAS
(phase B, ~300 appels) sont toutes les deux interruptibles.

Phase A — collecte des prédictions :
  - Chaque prédiction est sauvegardée immédiatement dans le checkpoint.
  - En reprise (--resume), les indices déjà traités sont sautés.
  - Le checkpoint est en data/checkpoints/ragas_predictions_<set>.json

Phase B — évaluation RAGAS :
  - ragas.evaluate() est interruptible mais ne gère pas le checkpoint nativement.
  - On sauvegarde les résultats bruts dès qu'ils sont disponibles.
  - En cas d'interruption pendant RAGAS, relancer recalcule uniquement le scoring
    (phase B) depuis les prédictions déjà collectées (phase A terminée).

Interface publique :
    evaluate_ragas(samples, pipeline, checkpoint_path, resume) → dict
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

# ── Imports RAGAS 0.2.3 ───────────────────────────────────────────────────────
from ragas import evaluate
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

# ── Imports LangChain ─────────────────────────────────────────────────────────
from langchain_groq import ChatGroq

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Chargement .env ───────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    _ENV = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(_ENV)
except ImportError:
    pass

# ── Constantes ────────────────────────────────────────────────────────────────
DEFAULT_LLM_MODEL  = "openai/gpt-oss-20b"
DEFAULT_EMB_MODEL  = "all-MiniLM-L6-v2"
DEFAULT_SLEEP      = 4.0
DEFAULT_EVAL_SLEEP = 2.0
REPORT_PATH        = Path(__file__).resolve().parents[2] / "data" / "processed" / "ragas_report.json"
CHECKPOINT_DIR     = Path(__file__).resolve().parents[2] / "data" / "checkpoints"
OPTIMIZER_SLEEP    = 5.0


# ── Helpers checkpoint ────────────────────────────────────────────────────────

def _ckpt_path(set_name: str) -> Path:
    """Retourne le chemin du fichier checkpoint pour un set donné (val/test/sample)."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    # On nettoie set_name pour qu'il soit valide comme nom de fichier
    safe = set_name.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
    return CHECKPOINT_DIR / f"ragas_predictions_{safe}.json"


def _load_checkpoint(path: Path) -> dict:
    """
    Charge le checkpoint existant.

    Format du checkpoint :
        {
          "set_name": str,
          "total": int,
          "completed_indices": [0, 1, 3, ...],   ← indices déjà traités
          "records": [...],                        ← prédictions collectées
          "last_updated": "2026-11-25T10:30:00"
        }
    """
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(
            f"Checkpoint loaded: {len(data.get('completed_indices', []))} "
            f"/ {data.get('total', '?')} already done → {path}"
        )
        return data
    return {"completed_indices": [], "records": []}


def _save_checkpoint(path: Path, set_name: str, total: int,
                     completed_indices: list[int], records: list[dict]) -> None:
    """Sauvegarde atomique du checkpoint (write + rename)."""
    data = {
        "set_name":          set_name,
        "total":             total,
        "completed_indices": completed_indices,
        "records":           records,
        "last_updated":      datetime.now().isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(path)   # atomique sur même filesystem


# ── LLM / embeddings RAGAS ───────────────────────────────────────────────────

def _build_ragas_llm(model_name: str = DEFAULT_LLM_MODEL) -> LangchainLLMWrapper:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY non trouvée dans .env\n"
            "→ Changez la clé dans .env puis relancez avec --resume"
        )
    llm = ChatGroq(model=model_name, temperature=0.0, max_tokens=1024, groq_api_key=api_key)
    return LangchainLLMWrapper(llm)


def _build_ragas_embeddings(model_name: str = DEFAULT_EMB_MODEL) -> LangchainEmbeddingsWrapper:
    hf_emb = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return LangchainEmbeddingsWrapper(hf_emb)


# ── Collecte des prédictions (Phase A) ───────────────────────────────────────

def _collect_predictions(
    samples:         list[dict],
    pipeline:        Any,
    sleep_between:   float = DEFAULT_SLEEP,
    checkpoint_path: Path  = None,
    set_name:        str   = "unknown",
    resume:          bool  = False,
) -> list[dict]:
    """
    Appelle pipeline.answer() sur chaque paire Q/R et construit les records RAGAS.

    Checkpoint : chaque résultat est sauvegardé immédiatement après l'appel API.
    Si resume=True, les indices déjà dans le checkpoint sont sautés.

    Paramètres :
        samples         : paires Q/R du dataset
        pipeline        : RAGPipeline
        sleep_between   : pause entre appels (rate limit minute)
        checkpoint_path : fichier JSON de checkpoint (None = pas de checkpoint)
        set_name        : identifiant lisible (val/test/sample_N)
        resume          : si True, charge le checkpoint et reprend

    Retourne :
        list[dict] records complets (ceux du checkpoint + nouveaux)
    """
    n = len(samples)

    # ── Chargement du checkpoint si reprise ──────────────────────────────────
    if checkpoint_path is None:
        checkpoint_path = _ckpt_path(set_name)

    if resume:
        ckpt = _load_checkpoint(checkpoint_path)
        done_indices: set[int] = set(ckpt.get("completed_indices", []))
        records: list[dict]   = list(ckpt.get("records", []))
        if done_indices:
            print(f"\n  Resuming from checkpoint: {len(done_indices)}/{n} already done.")
            print(f"  Remaining: {n - len(done_indices)} calls to make.\n")
    else:
        done_indices = set()
        records      = []

    completed_indices = list(done_indices)   # liste pour sauvegarde JSON

    # ── Boucle principale ────────────────────────────────────────────────────
    for i, sample in enumerate(samples):
        if i in done_indices:
            continue   # déjà traité, on passe

        question     = sample["question"]
        ground_truth = sample.get("expected_answer", "")
        title_filter = sample.get("source_title", None)

        logger.info(f"[{i+1}/{n}] Collecting | title={title_filter}")
        print(f"  [{i+1}/{n}] Processing: {question[:60]}…")

        try:
            result   = pipeline.answer(question=question, title_filter=title_filter)
            answer   = result["answer"]
            contexts = [doc.page_content for doc in result["chunks"]]
        except Exception as e:
            # Détecter la limite journalière Groq
            err_str = str(e).lower()
            if "daily" in err_str or "day" in err_str or "quota" in err_str:
                print(
                    f"\n  ⚠️  DAILY LIMIT REACHED at index {i} ({i}/{n} done)\n"
                    f"  Checkpoint saved → {checkpoint_path}\n"
                    f"  Steps to resume:\n"
                    f"    1. Change GROQ_API_KEY in .env\n"
                    f"    2. Reload the venv (or just edit .env)\n"
                    f"    3. Re-run with --resume\n"
                )
                logger.warning(f"Daily limit at index {i}: {e}")
                # On sauvegarde l'état actuel et on arrête proprement
                _save_checkpoint(checkpoint_path, set_name, n, completed_indices, records)
                raise RuntimeError(
                    f"Daily API limit reached at index {i}/{n}. "
                    f"Change GROQ_API_KEY in .env and re-run with --resume."
                ) from e
            logger.warning(f"[{i+1}/{n}] pipeline.answer failed: {e} → skipping")
            # Erreur non-bloquante : on enregistre l'index comme "traité" (skipped)
            completed_indices.append(i)
            _save_checkpoint(checkpoint_path, set_name, n, completed_indices, records)
            if i < n - 1:
                time.sleep(sleep_between)
            continue

        records.append({
            "index":        i,
            "question":     question,
            "answer":       answer,
            "contexts":     contexts,
            "ground_truth": ground_truth,
            "refused":      result.get("refused", False),
            "top_score":    result.get("top_score", 0.0),
            "source_title": title_filter or "",
        })
        completed_indices.append(i)

        # Sauvegarde immédiate après chaque appel réussi
        _save_checkpoint(checkpoint_path, set_name, n, completed_indices, records)

        if i < n - 1:
            time.sleep(sleep_between)

    logger.info(f"Collected {len(records)}/{n} predictions")
    return records


# ── Évaluation RAGAS (Phase B) ────────────────────────────────────────────────

def evaluate_ragas(
    samples:         list[dict],
    pipeline:        Any,
    llm_model:       str   = DEFAULT_LLM_MODEL,
    emb_model:       str   = DEFAULT_EMB_MODEL,
    sleep_pipeline:  float = DEFAULT_SLEEP,
    sleep_eval:      float = DEFAULT_EVAL_SLEEP,
    save_report:     bool  = True,
    report_path:     Path  = REPORT_PATH,
    checkpoint_path: Path  = None,
    set_name:        str   = "unknown",
    resume:          bool  = False,
) -> dict:
    """
    Évalue le pipeline RAG avec les 4 métriques RAGAS.

    Workflow :
        Phase A — Collecter les prédictions (pipeline.answer × n_samples)
                  → checkpointée : reprend là où elle s'est arrêtée
        Phase B — Scorer avec ragas.evaluate() (LLM-as-judge)
                  → non-checkpointée : si interrompue ici, Phase A est déjà
                    terminée, relancer --resume sautera Phase A et ira direct Phase B

    Paramètres supplémentaires vs version précédente :
        checkpoint_path : chemin explicite du fichier checkpoint (optionnel)
        set_name        : identifiant du set pour nommer le checkpoint
        resume          : True = charger le checkpoint et reprendre Phase A
    """
    logger.info(f"evaluate_ragas | n_samples={len(samples)} | llm={llm_model} | resume={resume}")

    # ── Phase A : Collecte des prédictions ───────────────────────────────────
    records = _collect_predictions(
        samples         = samples,
        pipeline        = pipeline,
        sleep_between   = sleep_pipeline,
        checkpoint_path = checkpoint_path,
        set_name        = set_name,
        resume          = resume,
    )

    if not records:
        raise RuntimeError("Aucune prédiction collectée — vérifier le pipeline.")

    print(f"\n  Phase A complete: {len(records)} predictions collected.")
    print("  Starting Phase B: RAGAS scoring (LLM-as-judge)…\n")

    # ── Phase B : Construction du EvaluationDataset ───────────────────────────
    ragas_samples = [
        SingleTurnSample(
            user_input         = r["question"],
            response           = r["answer"],
            retrieved_contexts = r["contexts"],
            reference          = r["ground_truth"],
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=ragas_samples)
    logger.info(f"EvaluationDataset built | {len(dataset.samples)} samples")

    # ── Configuration LLM + embeddings ───────────────────────────────────────
    ragas_llm = _build_ragas_llm(llm_model)
    ragas_emb = _build_ragas_embeddings(emb_model)

    run_cfg = RunConfig(
        timeout     = 300,
        max_retries = 5,
        max_wait    = 90,
        max_workers = 1,
    )

    if sleep_eval > 0:
        logger.info(f"Sleeping {sleep_eval}s before RAGAS scoring…")
        time.sleep(sleep_eval)

    # ── Évaluation RAGAS ─────────────────────────────────────────────────────
    logger.info("Starting ragas.evaluate()…")
    t0 = time.perf_counter()

    ragas_result = evaluate(
        dataset          = dataset,
        metrics          = [faithfulness, answer_relevancy, context_precision, context_recall],
        llm              = ragas_llm,
        embeddings       = ragas_emb,
        run_config       = run_cfg,
        raise_exceptions = False,
        show_progress    = True,
    )

    elapsed = time.perf_counter() - t0
    logger.info(f"ragas.evaluate() completed in {elapsed:.1f}s")

    # ── Extraction des scores ─────────────────────────────────────────────────
    df = ragas_result.to_pandas()

    def _mean(col: str) -> float:
        if col not in df.columns:
            return 0.0
        vals = df[col].dropna()
        return float(vals.mean()) if len(vals) > 0 else 0.0

    scores = {
        "faithfulness":      _mean("faithfulness"),
        "answer_relevancy":  _mean("answer_relevancy"),
        "context_precision": _mean("context_precision"),
        "context_recall":    _mean("context_recall"),
    }

    n_refused     = sum(1 for r in records if r["refused"])
    avg_top_score = sum(r["top_score"] for r in records) / len(records)

    output = {
        **scores,
        "n_samples":     len(records),
        "n_refused":     n_refused,
        "avg_top_score": round(avg_top_score, 4),
        "elapsed_s":     round(elapsed, 1),
        "records":       records,
        "per_sample":    df.to_dict(orient="records"),
    }

    # ── Sauvegarde du rapport ─────────────────────────────────────────────────
    if save_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"RAGAS report saved → {report_path}")

    logger.info(
        f"RAGAS results | "
        f"faithfulness={scores['faithfulness']:.3f} | "
        f"answer_relevancy={scores['answer_relevancy']:.3f} | "
        f"context_precision={scores['context_precision']:.3f} | "
        f"context_recall={scores['context_recall']:.3f}"
    )

    return output
