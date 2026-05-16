"""3-minute connectivity test: each model answers one question."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = os.path.join(ROOT, "experiments")
if EXPERIMENTS not in sys.path:
    sys.path.insert(0, EXPERIMENTS)

from llm_factory import LLM_REGISTRY, make_llm  # noqa: E402

QUESTION = "Who wrote Pride and Prejudice? Answer in as few words as possible."


def main():
    for key in LLM_REGISTRY:
        print(f"\n--- {key} ---")
        try:
            llm = make_llm(key, max_tokens=64)
            resp = llm.invoke(QUESTION)
            print(f"  OK: {resp.content[:120]!r}")
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
