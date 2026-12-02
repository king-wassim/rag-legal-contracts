# RAG Professional – Legal Contract Q&A (CUAD)

> A production-grade Retrieval-Augmented Generation system for legal contracts,
> built with LangChain 0.3, Groq, ChromaDB, and evaluated with RAGAS + DSPy.

---

## What it does

Ask questions about commercial contracts and get cited, verifiable answers.
If the answer is not in the contract, the system **explicitly refuses** rather than hallucinating.

```
Question: "What is the termination notice period?"
Answer:   "According to [ACME_Corp_Agreement.txt], either party may
           terminate with 30 days written notice (Section 7.1)."

Question: "What is the capital of France?"
Answer:   "Based on the provided documents, I cannot answer this question."
```

---

## Architecture

```
Documents (509 contracts)
        ↓
[ Ingestion + Cleaning ]   6-step text cleaning pipeline
        ↓
[ Chunking ]               RecursiveCharacterTextSplitter (1024 chars, overlap 128)
        ↓
[ Embedding + Index ]      all-MiniLM-L6-v2 → ChromaDB (dev) / Qdrant (prod)
        ↓
User Question
        ↓
[ Retrieval ]              Vector search with intra-document filter (k=5)
        ↓
[ Generation ]             Groq gpt-oss-20b, temperature=0, citation-enforced prompt
        ↓
Cited Answer + Sources + Refusal if out-of-context
```

---

## Measured Results

### Retrieval (Phase 3-4, val set 150 pairs)

| Configuration | recall@1 | recall@3 | recall@5 | Latency |
|---|---|---|---|---|
| **Baseline (retained)** | **0.380** | **0.533** | **0.633** | **89ms** |
| + Reranker (cross-encoder) | 0.333 | 0.467 | 0.533 | 687ms |
| + Multi-query (LLM) | 0.340 | 0.500 | 0.580 | 1679ms |
| + Hybrid BM25+vector | 0.320 | 0.500 | 0.607 | 826ms |

> No advanced technique improved recall on CUAD. Baseline retained.
> Root cause: intra-document filter reduces pool to ~69 chunks — BM25 and vector find the same chunks.

### Generation Quality — RAGAS (Phase 8, test set 50 pairs)

| Metric | Score | Target |
|---|---|---|
| faithfulness | 0.383 | ≥ 0.80 |
| answer_relevancy | 0.586 | ≥ 0.70 |
| context_precision | 0.345 | ≥ 0.60 |
| context_recall | 0.500 | ≥ 0.60 |
| refusal_rate | 32% | — |

> faithfulness is penalized by the reasoning model (gpt-oss-20b) which
> paraphrases rather than directly quotes — RAGAS LLM-as-judge scores
> paraphrase lower than verbatim citation.

### Prompt Optimization — DSPy BFRS (Phase 9, val set 20 pairs)

| Metric | Manual Prompt | DSPy Optimized | Delta |
|---|---|---|---|
| faithfulness | 0.615 | 0.633 | **+0.019** |
| refusal_rate | 0.350 | 0.263 | **-0.087** |
| avg_latency | 7 422ms | 11 940ms | +4 518ms |

> DSPy (BootstrapFewShotWithRandomSearch) added 1-2 few-shot demos to the prompt.
> Minor faithfulness improvement (+1.9%), fewer refusals (-8.7%), higher latency.
> Sample too small (20 pairs) for statistical significance — manual prompt retained as default.

---

## Dataset

**CUAD** (Contract Understanding Atticus Dataset) — [theatticusproject/cuad-qa](https://huggingface.co/datasets/theatticusproject/cuad-qa)
- 509 unique commercial contracts (after SHA-256 deduplication)
- 41 legal clause categories
- 46.7% answerable / 53.3% unanswerable pairs
- Average document: 52,563 chars (~13,141 estimated tokens)
- License: CC BY 4.0

---

## Technical Stack

| Component | Choice | Reason |
|---|---|---|
| Framework | LangChain 0.3.25 | Interview recognition, explicit pipeline control |
| LLM | Groq gpt-oss-20b | Free, fast, temperature=0 for reproducibility |
| Embeddings | all-MiniLM-L6-v2 | Best recall@5 on CUAD (measured, not assumed) |
| Vector store | ChromaDB 0.5.23 (dev) → Qdrant (prod) | Zero-config dev, metadata filters for intra-doc search |
| Evaluation | RAGAS 0.2.3 | Standardized RAG metrics (faithfulness, relevancy, precision, recall) |
| Optimization | DSPy 2.4.17 BFRS | Automated few-shot prompt optimization |

---

## Quick Start

```bash
# 1. Clone and activate environment
git clone <repo-url>
cd 38-RAG
venv\Scripts\activate   # Windows

# 2. Configure
copy .env.example .env
# Add GROQ_API_KEY to .env

# 3. Launch the demo
streamlit run app/rag_demo.py
```

---

## Project Structure

```
38-RAG/
├── app/
│   └── rag_demo.py           ← Streamlit demo (Phase 7)
├── src/
│   ├── ingestion/            ← Cleaning + metadata (Phase 2)
│   ├── chunking/             ← RecursiveCharacterTextSplitter (Phase 3)
│   ├── retrieval/            ← Embedder, indexer, retriever, reranker (Phase 4+6)
│   ├── generation/           ← Prompt templates, generator, DSPy (Phase 5+9)
│   ├── evaluation/           ← RAGAS evaluator (Phase 8)
│   └── api/                  ← RAGPipeline (Phase 5)
├── scripts/
│   ├── run_ragas_eval.py     ← RAGAS evaluation with checkpoint/resume
│   ├── run_phase9.py         ← DSPy optimization runner (4 steps)
│   └── compare_prompts.py    ← Manual vs DSPy comparison
├── data/
│   ├── raw/cuad/             ← Original CUAD dataset
│   ├── processed/            ← Chunks, reports, embeddings
│   │   ├── ragas_report.json         ← Phase 8 results
│   │   └── prompt_comparison.json   ← Phase 9 results
│   ├── eval/
│   │   ├── val_set.json      ← 150 pairs (tuning)
│   │   └── test_set.json     ← 50 pairs (final eval, used once)
│   └── vectorstore/chroma/   ← Persistent ChromaDB index
├── configs/
│   ├── retrieval.yaml
│   ├── generation.yaml
│   └── dspy_optimized_prompt.txt ← DSPy few-shot prompt
├── DECISIONS.md              ← Every technical choice justified
├── commandes.md              ← All execution commands
└── requirements.txt
```

---

## Key Design Decisions

See [DECISIONS.md](./DECISIONS.md) for full rationale.

**Critical decisions:**
- **Intra-document filter mandatory**: recall@5 drops from 0.633 → 0.127 without it
- **No advanced retrieval**: reranker/multi-query/hybrid all degrade recall on CUAD (measured)
- **Explicit refusal**: legal domain — hallucination is worse than no answer
- **temperature=0**: reproducibility required for legal audit trail
- **Test set used once**: 50 pairs, never touched during development

---

## Known Limitations

- **recall@5 ceiling = 0.633**: 36.7% of questions fail because the right chunk is not retrieved
  - Main cause: CUAD questions share identical boilerplate ("Highlight the parts...") — the embedding vector cannot distinguish between clause types
  - Fix: fine-tune embeddings on CUAD QA pairs, or use a larger k
- **faithfulness = 0.383**: gpt-oss-20b is a reasoning model — it synthesizes instead of quoting
  - Fix: use a non-reasoning model (llama-3.1-8b) or adjust RAGAS judge
- **ChromaDB in dev**: not suitable for production scale (>100k docs)
  - Migration path: swap to Qdrant (one config line change, same LangChain interface)

---

## License

MIT
