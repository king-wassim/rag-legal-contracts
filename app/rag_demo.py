"""
app/rag_demo.py – Interface Streamlit de démonstration du pipeline RAG.

Concept : pourquoi Streamlit pour une démo d'entretien
──────────────────────────────────────────────────────
Streamlit convertit un script Python en app web en quelques lignes, sans
HTML/CSS/JS ni backend séparé. Pour un entretien, c'est l'outil idéal car :

1. Rapidité : une démo fonctionnelle en ~250 lignes vs une SPA React+FastAPI.
2. Transparence : on affiche TOUT le pipeline (retrieval → génération), pas
   juste le résultat. Le recruteur voit les chunks, leurs scores, les refus.
3. Itératif : on modifie le code, Streamlit hot-reload → on répond aux
   questions du recruteur en live ("et si on change k ?").

Piège classique : une démo qui "marche" sans rien montrer est moins
convaincante qu'une démo qui montre les limites (refus, score faible) avec
explication. La démo doit raconter le pipeline, pas le masquer.

Fonctionnalités (Tâche 7.1 + 7.2) :
    - Sélection du contrat (filtre intra-document OBLIGATOIRE)
    - Toggle du mode de retrieval (baseline / reranker / multi-query / hybrid)
      avec les métriques Phase 6 affichées à côté de chaque option
    - Indicateur de confiance basé sur top_score
    - Affichage des métadonnées des chunks (title, chunk_index, char_count…)
    - Message explicatif quand refused=True
    - Historique des questions (session_state) + cache pour éviter les
      re-appels API sur une question déjà posée (même contrat + même mode)

Lancement (depuis la racine du projet) :
    streamlit run app/rag_demo.py

Le pipeline est chargé une seule fois (singleton @st.cache_resource → warm
start). Le modèle gpt-oss-20b est un modèle reasoning : la génération prend
~3-5s par question. Les modes reranker/hybrid chargent un modèle additionnel
au premier appel (cross-encoder ~2s, index BM25 ~3s).

NOTE : l'INTERFACE est en anglais (les contrats CUAD sont en anglais). Les
commentaires/docstrings restent en français (documentation interne).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

# ── Path setup : rendre `src` importable depuis app/ ──────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.api.rag_pipeline import RAGPipeline  # noqa: E402

# ── Constantes ───────────────────────────────────────────────────────────────
DOCUMENTS_PATH = _PROJECT_ROOT / "data" / "processed" / "documents.json"

# Modes de retrieval → (use_reranker, use_multi_query, use_hybrid)
# Les métriques Phase 6 (val set, 150 paires) sont affichées dans l'UI pour
# raconter le story : aucune technique n'améliore le recall sur CUAD.
RETRIEVAL_MODES: dict[str, dict] = {
    "baseline":   {"flags": (False, False, False),
                   "recall5": 0.633, "latency": "89 ms",
                   "label": "Baseline (vector-only, k=5)",
                   "note": "Retained — best recall, lowest latency"},
    "reranker":   {"flags": (True, False, False),
                   "recall5": 0.533, "latency": "687 ms",
                   "label": "+ Reranker (cross-encoder)",
                   "note": "Discarded — domain mismatch (MS MARCO)"},
    "multi-query": {"flags": (False, True, False),
                    "recall5": 0.580, "latency": "1679 ms",
                    "label": "+ Multi-query (LLM reformulation)",
                    "note": "Discarded — reformulations too similar"},
    "hybrid":     {"flags": (False, False, True),
                   "recall5": 0.607, "latency": "826 ms",
                   "label": "+ Hybrid (BM25 + vector, RRF)",
                   "note": "Discarded — BM25/vector correlated"},
}
MODE_ORDER = ["baseline", "reranker", "multi-query", "hybrid"]

# Seuils de l'indicateur de confiance (basés sur le score cosinus top-1).
# Valeurs empiriques : sur CUAD, un score > 0.5 indique un chunk pertinent ;
# < 0.3 indique un retrieval probablement hors-sujet.
CONF_HIGH, CONF_LOW = 0.5, 0.3


# ── Singletons Streamlit (warm start) ─────────────────────────────────────────

@st.cache_data
def load_contract_titles() -> list[str]:
    """Charge les titres uniques des 509 contrats depuis documents.json."""
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)
    titles = sorted({doc["metadata"]["title"] for doc in docs})
    return titles


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """
    Singleton RAGPipeline (warm start).

    Toujours instancié en baseline. Les modes avancés sont activés en
    mutant les attributs use_reranker/use_multi_query/use_hybrid de l'instance
    à chaque rerun (cf. apply_retrieval_mode). Les modèles additionnels
    (cross-encoder, BM25) sont chargés paresseusement au premier appel.
    """
    return RAGPipeline(
        model_name      = "all-MiniLM-L6-v2",
        collection_name = "cuad_chunks",
        k               = 5,
        use_reranker    = False,
        use_multi_query = False,
        use_hybrid      = False,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _chunk_score(metadata: dict) -> float:
    """Score d'un chunk : 'rerank_score' si reranker actif, sinon 'score'."""
    return float(metadata.get("rerank_score", metadata.get("score", 0.0)))


def _confidence_label(score: float) -> tuple[str, str]:
    """
    Retourne (emoji, texte) pour l'indicateur de confiance basé sur top_score.
    Seuils : ≥ 0.5 haut · 0.3–0.5 moyen · < 0.3 faible.
    """
    if score >= CONF_HIGH:
        return "🟢", f"High (score ≥ {CONF_HIGH})"
    if score >= CONF_LOW:
        return "🟡", f"Medium ({CONF_LOW} ≤ score < {CONF_HIGH})"
    return "🔴", f"Low (score < {CONF_LOW})"


def apply_retrieval_mode(pipeline: RAGPipeline, mode: str) -> None:
    """Active le mode de retrieval sur l'instance pipeline (mutation directe)."""
    r, mq, h = RETRIEVAL_MODES[mode]["flags"]
    pipeline.use_reranker    = r
    pipeline.use_multi_query = mq
    pipeline.use_hybrid      = h


# ── Interface principale ──────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="Legal RAG – CUAD", page_icon="⚖️", layout="wide")
    st.title("⚖️ Legal RAG – CUAD Knowledge Base")
    st.caption(
        "Pipeline: Retrieval (all-MiniLM-L6-v2 + ChromaDB) → "
        "Generation (Groq / openai/gpt-oss-20b)"
    )

    with st.spinner("Initializing pipeline (model + ChromaDB, ~10s)…"):
        pipeline = get_pipeline()

    # ── Sidebar ─────────────────────────────────────────────────────────────
    titles = load_contract_titles()
    st.sidebar.header("⚙️ Configuration")

    selected_contract = st.sidebar.selectbox(
        "Contract (intra-document filter)",
        options=titles, index=None,
        placeholder="— Select a contract —",
        help="Restricts the search to the chunks of the selected contract. "
             "Without it, recall@5 drops from 0.633 to 0.127 (Phase 3).",
    )
    st.sidebar.caption(f"{len(titles)} contracts available")

    st.sidebar.divider()
    st.sidebar.subheader("Retrieval mode")
    st.sidebar.caption("Phase 6 measured results (val set, 150 pairs):")
    mode = st.sidebar.radio(
        "Mode",
        options=MODE_ORDER,
        format_func=lambda m: RETRIEVAL_MODES[m]["label"],
        index=0,
        help="Switch modes to compare retrieval strategies live. "
             "Phase 6 proved none beat the baseline on CUAD.",
    )
    info = RETRIEVAL_MODES[mode]
    st.sidebar.markdown(
        f"recall@5 = **{info['recall5']}** · latency ≈ **{info['latency']}**  \n"
        f"_{info['note']}_"
    )

    apply_retrieval_mode(pipeline, mode)

    # Historique des questions (Tâche 7.2)
    _render_history()

    # ── Zone principale : question ──────────────────────────────────────────
    st.header("❓ Ask a question")
    question = st.text_input(
        "Question",
        placeholder="e.g. What is the termination notice period?",
        label_visibility="collapsed",
    )

    ask_disabled = (selected_contract is None) or (not question.strip())
    if selected_contract is None:
        st.info("👈 Select a contract in the sidebar first.")

    ask = st.button("Ask", type="primary", disabled=ask_disabled)

    # Cache : évite les re-appels API sur une question déjà posée
    # (même question + même contrat + même mode).
    cache: dict[tuple, dict] = st.session_state.setdefault("cache", {})

    if ask and not ask_disabled:
        q = question.strip()
        cache_key = (q, selected_contract, mode)
        if cache_key in cache:
            entry = cache[cache_key]
            st.session_state["last_result"] = entry["result"]
            st.session_state["last_latency"] = entry["latency_ms"]
            st.session_state["last_from_cache"] = True
            st.session_state["last_mode"] = entry["mode"]
        else:
            spinner_msg = {
                "baseline":   "Retrieval + generation (reasoning model, ~3-5s)…",
                "reranker":   "Retrieval + cross-encoder rerank + generation…",
                "multi-query":"Multi-query retrieval + generation (extra LLM call)…",
                "hybrid":     "Hybrid BM25 + vector retrieval + generation…",
            }[mode]
            with st.spinner(spinner_msg):
                t0 = time.perf_counter()
                result = pipeline.answer(question=q, title_filter=selected_contract)
                latency_ms = (time.perf_counter() - t0) * 1000.0

            entry = {
                "question": q, "contract": selected_contract, "mode": mode,
                "result": result, "latency_ms": latency_ms,
                "ts": datetime.now().strftime("%H:%M:%S"),
            }
            cache[cache_key] = entry
            st.session_state.setdefault("history", []).insert(0, entry)
            st.session_state["last_result"] = result
            st.session_state["last_latency"] = latency_ms
            st.session_state["last_from_cache"] = False
            st.session_state["last_mode"] = mode

    # ── Affichage du dernier résultat ────────────────────────────────────────
    if "last_result" in st.session_state:
        _render_result(
            st.session_state["last_result"],
            st.session_state["last_latency"],
            st.session_state.get("last_from_cache", False),
            st.session_state.get("last_mode", mode),
        )


def _render_result(result: dict, latency_ms: float, from_cache: bool, mode: str) -> None:
    """Affiche badge, confiance, réponse, explication refus, métriques, sources, chunks."""
    refused   = result["refused"]
    answer    = result["answer"]
    sources   = result["sources"]
    chunks    = result["chunks"]
    top_score = result["top_score"]

    st.divider()

    # ── Badge refus / succès ─────────────────────────────────────────────────
    if refused:
        st.error("🚫 Refused — the answer is not in the provided chunks")
    else:
        st.success("✅ Answer generated from context")

    # ── Réponse ──────────────────────────────────────────────────────────────
    st.subheader("Answer")
    st.write(answer if answer.strip() else "_(empty answer)_")

    # ── Métriques + indicateur de confiance ──────────────────────────────────
    emoji, conf_text = _confidence_label(top_score)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latency", f"{latency_ms:.0f} ms",
               help="Cached from a previous call — no API request made" if from_cache else None)
    m2.metric("Top score", f"{top_score:.4f}")
    m3.metric("Confidence", f"{emoji} {conf_text.split(' (')[0]}")
    m4.metric("Chunks", str(len(chunks)))
    if from_cache:
        st.caption("⚡ Result loaded from session cache (no API call).")

    # ── Explication du refus ────────────────────────────────────────────────
    if refused:
        with st.expander("ℹ️ Why was this refused?", expanded=False):
            st.markdown(
                "The LLM was instructed to answer **only** from the retrieved "
                "chunks. After reading them, it determined the answer was not "
                f"present, so it refused rather than hallucinate.\n\n"
                f"- **Top score = {top_score:.4f}**: the best retrieved chunk "
                f"has {'low' if top_score < CONF_LOW else 'moderate'} similarity "
                f"to the question.\n"
                f"- **Confidence: {emoji} {conf_text}**\n\n"
                "This is the **correct behavior** for a legal RAG system: a "
                "refusal is safer than a fabricated answer. Possible causes: "
                "the clause isn't in this contract, the retrieval missed the "
                "right chunk (recall ceiling = 0.633), or the question is "
                "out-of-scope."
            )

    # ── Sources ─────────────────────────────────────────────────────────────
    st.subheader("📚 Sources")
    if sources:
        for s in sources:
            st.markdown(f"- `{s}`")
    else:
        st.write("_(none)_")

    # ── Chunks récupérés avec métadonnées ────────────────────────────────────
    st.subheader("🔍 Retrieved chunks")
    for i, chunk in enumerate(chunks, start=1):
        score   = _chunk_score(chunk.metadata)
        title   = chunk.metadata.get("title", "?")
        cidx    = chunk.metadata.get("chunk_index", "?")
        nchars  = chunk.metadata.get("char_count", len(chunk.page_content))
        ctype   = chunk.metadata.get("contract_type", "?")
        header = (f"Chunk {i} · score={score:.4f} · chunk_index={cidx} · "
                  f"{nchars} chars")
        with st.expander(header, expanded=(i == 1)):
            md1, md2, md3 = st.columns(3)
            md1.markdown(f"**Source:** `{title}`")
            md2.markdown(f"**chunk_index:** `{cidx}`")
            md3.markdown(f"**char_count:** `{nchars}`")
            st.caption(f"contract_type: {ctype} · retrieval mode: {mode}")
            st.text(chunk.page_content)


def _render_history() -> None:
    """Affiche l'historique des questions dans la sidebar (clic = recharger)."""
    history: list[dict] = st.session_state.get("history", [])
    if not history:
        return
    st.sidebar.divider()
    st.sidebar.subheader("🕘 Question history")
    st.sidebar.caption(f"{len(history)} question(s) — click to reload (no API call)")
    for j, entry in enumerate(history[:10]):
        badge = "🚫" if entry["result"]["refused"] else "✅"
        label = f"{badge} {entry['question'][:42]}{'…' if len(entry['question'])>42 else ''}"
        if st.sidebar.button(label, key=f"hist_{j}", use_container_width=True,
                             help=f"{entry['ts']} · {entry['contract']} · "
                                  f"{entry['latency_ms']:.0f} ms · "
                                  f"score={entry['result']['top_score']:.4f}"):
            st.session_state["last_result"] = entry["result"]
            st.session_state["last_latency"] = entry["latency_ms"]
            st.session_state["last_from_cache"] = True
            st.session_state["last_mode"] = entry["mode"]
            st.rerun()


if __name__ == "__main__":
    main()
