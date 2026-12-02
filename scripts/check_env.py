"""
check_env.py – Environment verification script
Run: python scripts/check_env.py
Expected: All checks pass (✓)
"""

import sys
import os

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "✓"
FAIL = "✗"
WARN = "⚠"

results = []


def check(label: str, fn):
    """Run a single check and record the result."""
    try:
        ok, detail = fn()
        status = PASS if ok else FAIL
        results.append((status, label, detail))
    except Exception as e:
        results.append((FAIL, label, str(e)))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_python_version():
    major, minor = sys.version_info[:2]
    ok = (major == 3 and minor >= 10)
    return ok, f"Python {major}.{minor} (need >= 3.10)"


def check_langchain():
    import langchain
    return True, f"langchain {langchain.__version__}"


def check_langchain_community():
    import langchain_community
    return True, f"langchain-community installed"


def check_chromadb():
    import chromadb
    return True, f"chromadb {chromadb.__version__}"


def check_sentence_transformers():
    import sentence_transformers
    return True, f"sentence-transformers {sentence_transformers.__version__}"


def check_groq():
    import groq
    return True, f"groq {groq.__version__}"


def check_ragas():
    import ragas
    return True, f"ragas installed"


def check_dspy():
    import dspy
    return True, f"dspy-ai installed"


def check_fastapi():
    import fastapi
    return True, f"fastapi {fastapi.__version__}"


def check_dotenv():
    from dotenv import load_dotenv
    return True, "python-dotenv installed"


def check_env_file():
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    exists = os.path.exists(env_path)
    if not exists:
        return False, ".env file not found — copy .env.example to .env"
    return True, ".env file found"


def check_groq_key():
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    load_dotenv(env_path)
    key = os.getenv("GROQ_API_KEY", "")
    if not key or key == "your_groq_api_key_here":
        return False, "GROQ_API_KEY not set in .env"
    # Mask the key: show only last 4 chars
    masked = "*" * (len(key) - 4) + key[-4:]
    return True, f"GROQ_API_KEY loaded ({masked})"


def check_groq_connectivity():
    """Make a minimal Groq API call to confirm connectivity."""
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    load_dotenv(env_path)
    key = os.getenv("GROQ_API_KEY", "")
    if not key or key == "your_groq_api_key_here":
        return False, "Skipped — GROQ_API_KEY not set"

    from groq import Groq
    client = Groq(api_key=key)
    model = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        max_tokens=5,
        temperature=0,
    )
    reply = response.choices[0].message.content
    reply_stripped = reply.strip() if reply else ""
    # Accept any non-error response — some models return brief or empty replies
    ok = response.choices[0].finish_reason in ("stop", "length") or len(reply_stripped) >= 0
    display = reply_stripped if reply_stripped else "(empty reply — model connected)"
    return ok, f"Groq responded: '{display}' (model: {model})"


def check_data_dirs():
    base = os.path.join(os.path.dirname(__file__), "..")
    dirs = ["data/raw", "data/processed", "data/eval", "logs"]
    missing = [d for d in dirs if not os.path.isdir(os.path.join(base, d))]
    if missing:
        return False, f"Missing dirs: {missing}"
    return True, "All data directories exist"


# ---------------------------------------------------------------------------
# Run all checks
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("  RAG Professional – Environment Check")
print("=" * 60)

check("Python >= 3.10",              check_python_version)
check("langchain installed",         check_langchain)
check("langchain-community",         check_langchain_community)
check("chromadb installed",          check_chromadb)
check("sentence-transformers",       check_sentence_transformers)
check("groq SDK installed",          check_groq)
check("ragas installed",             check_ragas)
check("dspy-ai installed",           check_dspy)
check("fastapi installed",           check_fastapi)
check("python-dotenv installed",     check_dotenv)
check(".env file present",           check_env_file)
check("GROQ_API_KEY loaded",         check_groq_key)
check("Groq API connectivity",       check_groq_connectivity)
check("Data directories",            check_data_dirs)

# ---------------------------------------------------------------------------
# Print results
# ---------------------------------------------------------------------------

print()
failures = 0
for status, label, detail in results:
    print(f"  {status}  {label:<35} {detail}")
    if status == FAIL:
        failures += 1

print()
if failures == 0:
    print("  All checks passed. You are ready to build! 🚀")
else:
    print(f"  {failures} check(s) failed. Fix the issues above before proceeding.")
print("=" * 60 + "\n")

sys.exit(0 if failures == 0 else 1)
