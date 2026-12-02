"""
Script de validation de src/generation/generator.py
Appel reel a Groq sur 1 paire du val set.
"""
import json
import sys
from pathlib import Path

# Racine du projet dans le path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.generator import get_llm, generate_with_sources
from src.retrieval import retrieve

# 1. Import check
print("Import OK")

# 2. Singleton check
llm1 = get_llm()
llm2 = get_llm()
assert llm1 is llm2, "Singleton broken!"
print(f"Singleton OK | model={llm1.model_name}")

# 3. Charger une paire depuis le val set (paire 1 : Insurance)
with open("data/eval/val_set.json", encoding="utf-8") as f:
    val_set = json.load(f)

pair = val_set[1]
print(f"Question : {pair['question'][:80]}...")
print(f"Source   : {pair['source_title']}")
print(f"Gold     : {pair['expected_answer'][:80]}...")

# 4. Retrieve les vrais chunks depuis ChromaDB
docs = retrieve(
    query        = pair["question"],
    model_name   = "all-MiniLM-L6-v2",
    title_filter = pair["source_title"],
    k            = 5,
)
print(f"\nChunks recuperes : {len(docs)}")
for i, d in enumerate(docs):
    print(f"  [{i+1}] score={d.metadata['score']} | {d.page_content[:80]}...")

# 5. Appel reel generate_with_sources
print("\n=== APPEL GROQ ===")
result = generate_with_sources(pair["question"], docs)

print("\n=== REPONSE GENEREE ===")
print(result["answer"])
print()
print(f"Sources      : {result['sources']}")
print(f"Tokens prompt: {result['prompt_tokens']}")
print(f"Tokens answer: {result['answer_tokens']}")
print()
print("OK - generator.py fonctionne correctement")
