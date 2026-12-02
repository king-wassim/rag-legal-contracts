"""
scripts/compare_embeddings.py – Comparaison expérimentale : all-MiniLM-L6-v2 vs BAAI/bge-base-en-v1.5

Objectif : choisir le modèle d'embedding sur la base du recall@5 mesuré sur le val set.
Méthode  : recall@k intra-document (même méthode que Phase 3, numpy, pas ChromaDB).

Usage :
    python scripts/compare_embeddings.py

Sortie :
    - Tableau comparatif recall@1/3/5, temps d'encodage, dimension
    - Conclusion : modèle retenu pour l'indexation ChromaDB
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

# Supprime les avertissements de dépréciation LangChain (HuggingFaceEmbeddings)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*LangChainDeprecationWarning.*")
warnings.filterwarnings("ignore", message=".*HuggingFaceEmbeddings.*")

import numpy as np

# ── Ajout du root au PYTHONPATH ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loguru import logger
from src.ingestion.document_builder import load_documents
from src.retrieval.embedder import encode_texts, get_model_info, SUPPORTED_MODELS


# ── Helpers repris de evaluator.py (inlined pour éviter dépendance circulaire) ─

def _contains_answer(chunk_text: str, gold_answer: str) -> bool:
    """Vérifie si chunk_text contient gold_answer (multi-niveaux, case-insensitive)."""
    if not gold_answer or not chunk_text:
        return False

    def normalize(s: str) -> str:
        return " ".join(s.lower().split())

    chunk_n = normalize(chunk_text)
    gold_n  = normalize(gold_answer)

    if gold_n in chunk_n:
        return True
    if len(gold_n) >= 40 and gold_n[:40] in chunk_n:
        return True
    if len(gold_n) >= 20 and gold_n[:20] in chunk_n:
        return True
    return False


def _filter_chunks_for_val_set(chunks, val_set):
    """Filtre les chunks aux documents présents dans le val set."""
    val_titles = {p["source_title"] for p in val_set if "source_title" in p}
    filtered = [c for c in chunks if c.metadata.get("title", "") in val_titles]
    logger.info(
        f"Filtrage : {len(chunks):,} chunks → {len(filtered):,} "
        f"({len(val_titles)} documents val set)"
    )
    return filtered


def compute_recall_numpy(
    chunks,
    val_set: list[dict],
    model_name: str,
    k_values: list[int] = [1, 3, 5],
) -> dict:
    """
    Calcule recall@k via numpy (pas ChromaDB) pour comparer deux modèles.

    Stratégie intra-document : pour chaque question, on ne cherche que parmi
    les chunks du document source. Élimine le bruit du boilerplate CUAD.

    Retourne :
        dict avec keys: recalls, encode_time_chunks, encode_time_queries,
                        total_time, n_pairs, vector_dim, model_name
    """
    max_k = max(k_values)

    # 1. Filtrer les chunks du val set
    relevant = _filter_chunks_for_val_set(chunks, val_set)
    if not relevant:
        logger.error("Aucun chunk trouvé pour le val set.")
        return {}

    # 2. Encoder les chunks
    logger.info(f"[{model_name}] Encodage {len(relevant):,} chunks...")
    t0 = time.perf_counter()
    chunk_texts = [c.page_content for c in relevant]
    chunk_vecs  = encode_texts(chunk_texts, model_name, show_progress=True)
    t_chunks = time.perf_counter() - t0
    logger.info(f"[{model_name}] Chunks encodés en {t_chunks:.1f}s")

    # 3. Index title → indices
    title_to_indices: dict[str, list[int]] = {}
    for i, c in enumerate(relevant):
        t = c.metadata.get("title", "")
        title_to_indices.setdefault(t, []).append(i)

    # 4. Préparer questions valides
    questions, answers, titles = [], [], []
    for p in val_set:
        q = p.get("question", "")
        a = p.get("expected_answer", "")
        s = p.get("source_title", "")
        if q and a:
            questions.append(q)
            answers.append(a)
            titles.append(s)

    # 5. Encoder les questions
    logger.info(f"[{model_name}] Encodage {len(questions)} questions...")
    t1 = time.perf_counter()
    q_vecs = encode_texts(questions, model_name, show_progress=False)
    t_queries = time.perf_counter() - t1

    # 6. Recall@k intra-document
    hits = {k: 0 for k in k_values}
    total = len(questions)

    for i, (gold, src_title) in enumerate(zip(answers, titles)):
        doc_indices = title_to_indices.get(src_title, [])
        if not doc_indices:
            continue

        doc_vecs   = chunk_vecs[doc_indices]
        scores     = q_vecs[i] @ doc_vecs.T          # cosine (vecs normalisés)
        actual_k   = min(max_k, len(doc_indices))
        top_local  = np.argpartition(scores, -actual_k)[-actual_k:]
        top_local  = top_local[np.argsort(scores[top_local])[::-1]]

        for k in k_values:
            top_chunks = [relevant[doc_indices[j]] for j in top_local[:k]]
            if any(_contains_answer(c.page_content, gold) for c in top_chunks):
                hits[k] += 1

    recalls = {k: hits[k] / total if total > 0 else 0.0 for k in k_values}
    total_time = t_chunks + t_queries
    dim = chunk_vecs.shape[1] if chunk_vecs.ndim == 2 else 0

    return {
        "model_name":          model_name,
        "recalls":             recalls,
        "encode_time_chunks":  t_chunks,
        "encode_time_queries": t_queries,
        "total_time":          total_time,
        "n_pairs":             total,
        "n_chunks_indexed":    len(relevant),
        "vector_dim":          dim,
    }


# ── Affichage ─────────────────────────────────────────────────────────────────

def print_comparison_table(results: list[dict]) -> None:
    """Affiche le tableau comparatif des deux modèles."""
    print("\n" + "=" * 80)
    print("COMPARAISON MODÈLES D'EMBEDDING – recall@k sur val set (150 paires)")
    print("=" * 80)

    header = (
        f"{'Modèle':<30} {'Dims':>5} "
        f"{'recall@1':>9} {'recall@3':>9} {'recall@5':>9} "
        f"{'T.encode':>9} {'MTEB':>6}"
    )
    print(header)
    print("-" * 80)

    best_r5 = max(r["recalls"].get(5, 0) for r in results)

    for r in results:
        info   = get_model_info(r["model_name"])
        r5     = r["recalls"].get(5, 0)
        marker = " ✅" if r5 == best_r5 else "   "
        print(
            f"{r['model_name']:<30} {r['vector_dim']:>5} "
            f"{r['recalls'].get(1, 0):>9.3f} "
            f"{r['recalls'].get(3, 0):>9.3f} "
            f"{r5:>9.3f}{marker} "
            f"{r['total_time']:>7.1f}s "
            f"{info.get('mteb_retrieval', 0):>5.1f}"
        )

    print("-" * 80)
    print(f"Baseline Phase 3 (all-MiniLM-L6-v2, numpy) : recall@5 = 0.633")
    print("=" * 80)

    # Conclusion
    winner = max(results, key=lambda r: r["recalls"].get(5, 0))
    print(f"\n→ Modèle retenu : {winner['model_name']}")
    print(f"  recall@5 = {winner['recalls'].get(5, 0):.3f}")
    gains = {
        r["model_name"]: winner["recalls"].get(5, 0) - r["recalls"].get(5, 0)
        for r in results if r["model_name"] != winner["model_name"]
    }
    for name, gain in gains.items():
        sign = "+" if gain >= 0 else ""
        print(f"  vs {name} : {sign}{gain:.3f}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    logger.info("=== compare_embeddings.py – Phase 4 ===")

    # Chemins
    chunks_path  = ROOT / "data" / "processed" / "chunks.json"
    val_path     = ROOT / "data" / "eval" / "val_set.json"

    # Chargement
    logger.info("Chargement chunks.json...")
    chunks = load_documents(chunks_path)
    logger.info(f"{len(chunks):,} chunks chargés")

    logger.info("Chargement val_set.json...")
    with open(val_path, "r", encoding="utf-8") as f:
        val_set = json.load(f)
    logger.info(f"{len(val_set)} paires val set chargées")

    # Modèles à comparer
    models = list(SUPPORTED_MODELS.keys())

    results = []
    for model_name in models:
        logger.info(f"\n{'─'*60}")
        logger.info(f"Évaluation : {model_name}")
        logger.info(f"{'─'*60}")
        result = compute_recall_numpy(
            chunks   = chunks,
            val_set  = val_set,
            model_name = model_name,
            k_values   = [1, 3, 5],
        )
        results.append(result)
        logger.info(
            f"{model_name} → recall@5={result['recalls'].get(5, 0):.3f} "
            f"({result['total_time']:.1f}s)"
        )

    # Tableau comparatif
    print_comparison_table(results)

    # Sauvegarde JSON pour run_indexing.py
    out_path = ROOT / "data" / "processed" / "embedding_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Résultats sauvegardés → {out_path}")

    # Retourne le nom du modèle gagnant pour usage programmatique
    winner = max(results, key=lambda r: r["recalls"].get(5, 0))
    logger.info(f"Modèle gagnant : {winner['model_name']}")
    return winner["model_name"]


if __name__ == "__main__":
    main()
