"""Validation finale Phase 5 — imports + fichiers."""
import json, yaml, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 1. generation.__init__
from src.generation import (
    generate_with_sources, format_context, build_prompt, RAG_PROMPT_TEMPLATE,
    get_llm, generate, estimate_prompt_tokens,
)
print("src.generation OK")

# 2. RAGPipeline
from src.api.rag_pipeline import RAGPipeline
print("src.api.rag_pipeline OK")

# 3. configs/generation.yaml
with open(ROOT / "configs" / "generation.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
model = cfg["llm"]["model_name"]
temp  = cfg["llm"]["temperature"]
print(f"generation.yaml OK | model={model} | temperature={temp}")

# 4. generation_report.json
rpt_path = ROOT / "data" / "processed" / "generation_report.json"
with open(rpt_path, encoding="utf-8") as f:
    report = json.load(f)
aicr = report["answer_in_context_rate"]
n    = report["n_evaluated"]
print(f"generation_report.json OK | answer_in_context_rate={aicr} | n_evaluated={n}")

# 5. phase5.md
p5 = ROOT / "phase5.md"
assert p5.exists(), "phase5.md manquant!"
print(f"phase5.md OK ({p5.stat().st_size} bytes)")

print("\nPhase 5 — tous les livrables valides")
