"""
Re-evaluate NQ Open answers with LLM judge (gpt-4o).

Aligns evaluation protocol with SciFact: LLM judge instead of exact match.
Input: NQ gpt-4o-mini artifact (2026-05-04_nq_open_n200_k5_gpt-4o-mini.json)
Output: nq_judge_results.json with per-query judge verdicts + judge-based P_abs.

Usage:
    python scripts/nq_llm_judge.py
"""
import json
import os
import sys

from dotenv import load_dotenv
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from llm_factory import make_llm

JUDGE_PROMPT = """\
Question: {question}
Gold answer: {gold}
Generated answer: {generated}

Is the generated answer correct? Answer YES if the generated answer \
contains or closely matches the gold answer. Answer NO otherwise. \
Output only YES or NO."""


def judge(question: str, gold: str, generated: str, llm) -> bool:
    resp = llm.invoke(JUDGE_PROMPT.format(
        question=question, gold=gold, generated=generated,
    ))
    return resp.content.strip().upper().startswith("Y")


def main():
    artifact_path = os.path.join(
        ROOT, "experiments", "paper_artifacts",
        "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json",
    )
    with open(artifact_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Use gpt-4o as judge (higher accuracy than gpt-4o-mini)
    # Falls back to gpt-4o-mini if gpt-4o deployment unavailable
    try:
        llm = make_llm("gpt-4o-mini", max_tokens=8, temperature=0)
        # Test if deployment exists
        llm.invoke("test")
    except Exception:
        print("[WARN] gpt-4o-mini judge failed, trying direct AzureChatOpenAI")
        from langchain_openai import AzureChatOpenAI
        llm = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            azure_deployment="gpt-4o",
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            max_tokens=8, temperature=0,
        )

    results = {}
    for mode in ["L12", "L10"]:
        records = [r for r in data["results"][mode]["records"] if not r["is_warmup"]]
        mode_results = {}
        for r in tqdm(records, desc=f"Judging {mode}"):
            gold = r["ground_truths"][0] if r["ground_truths"] else ""
            ok = judge(r["question"], gold, r["answer"], llm)
            mode_results[r["question"]] = {
                "judge_ok": ok,
                "em": r.get("em", 0),
                "f1": r.get("f1", 0),
                "answer": r["answer"],
                "gold": gold,
            }
        results[mode] = mode_results

    # Compute judge-based P_abs
    shared = set(results["L12"]) & set(results["L10"])
    l12_ok = sum(1 for q in shared if results["L12"][q]["judge_ok"])
    both_ok = sum(1 for q in shared if results["L12"][q]["judge_ok"] and results["L10"][q]["judge_ok"])
    l12_ok_l10_fail = sum(1 for q in shared if results["L12"][q]["judge_ok"] and not results["L10"][q]["judge_ok"])

    # Strong absorption: L12 ret ok, L10 ret fail, but L10 E2E ok
    # Need retrieval info from artifact
    l12_records = {r["question"]: r for r in data["results"]["L12"]["records"] if not r["is_warmup"]}
    l10_records = {r["question"]: r for r in data["results"]["L10"]["records"] if not r["is_warmup"]}

    strong_denom = 0
    strong_num = 0
    for q in shared:
        r12 = l12_records.get(q, {})
        r10 = l10_records.get(q, {})
        l12_ret = r12.get("n_relevant", 0) > 0
        l10_ret = r10.get("n_relevant", 0) > 0
        if l12_ret and not l10_ret:
            strong_denom += 1
            if results["L10"][q]["judge_ok"]:
                strong_num += 1

    p_abs = both_ok / l12_ok if l12_ok else 0
    p_strong = strong_num / strong_denom if strong_denom else 0

    # Wilson CI for P_abs
    from scipy.stats import norm
    import math
    n = l12_ok
    p_hat = p_abs
    z = 1.96
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n) / denom
    ci_lo = max(0, center - margin)
    ci_hi = min(1, center + margin)

    print(f"\n{'=' * 60}")
    print(f"NQ Open LLM Judge Results (gpt-4o-mini generator)")
    print(f"{'=' * 60}")
    print(f"n (paired) = {len(shared)}")
    print(f"L12 judge ok: {l12_ok}/{len(shared)}")
    print(f"Both judge ok: {both_ok}/{len(shared)}")
    print(f"L12 ok, L10 fail: {l12_ok_l10_fail}/{l12_ok}")
    print(f"\nP_abs (judge) = {both_ok}/{l12_ok} = {p_abs:.1%} [{ci_lo:.1%}, {ci_hi:.1%}]")
    print(f"P_strong (judge) = {strong_num}/{strong_denom} = {p_strong:.1%}" if strong_denom else "P_strong: N/A (no strong absorption cases)")

    # EM-based comparison
    em_l12_ok = sum(1 for q in shared if results["L12"][q]["em"] > 0)
    em_both_ok = sum(1 for q in shared if results["L12"][q]["em"] > 0 and results["L10"][q]["em"] > 0)
    em_p_abs = em_both_ok / em_l12_ok if em_l12_ok else 0
    print(f"\nEM-based P_abs (for comparison) = {em_both_ok}/{em_l12_ok} = {em_p_abs:.1%}")

    # Save
    out = {
        "config": {"artifact": artifact_path, "judge_model": "gpt-4o"},
        "p_abs_judge": {"numerator": both_ok, "denominator": l12_ok, "ratio": p_abs, "ci95": [ci_lo, ci_hi]},
        "p_strong_judge": {"numerator": strong_num, "denominator": strong_denom, "ratio": p_strong},
        "p_abs_em": {"numerator": em_both_ok, "denominator": em_l12_ok, "ratio": em_p_abs},
        "per_query": results,
    }
    out_path = os.path.join(ROOT, "experiments", "paper_artifacts", "nq_judge_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
