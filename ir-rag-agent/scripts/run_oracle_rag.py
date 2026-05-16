"""
Oracle RAG: feed gold passages from BEIR qrels to the LLM.

Proves the causal chain:
  - If Oracle RAG >> Closed-book -> LLM can use context, problem is retrieval quality
  - If Oracle RAG ~ Closed-book -> LLM ignores context regardless

Usage:
    python scripts/run_oracle_rag.py --llm gpt-4o-mini
"""
import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter

from dotenv import load_dotenv
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
EXP = os.path.join(ROOT, "experiments")
for p in [SRC, ROOT, EXP]:
    if p not in sys.path:
        sys.path.insert(0, p)

from llm_factory import make_llm  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

ARTIFACT_DIR = os.path.join(EXP, "paper_artifacts")


# -- Scoring (same as run_closed_book.py) --------------------------------

def _normalize_nq(text: str) -> str:
    text = (text or "").lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _exact_match_nq(pred: str, gold: str) -> float:
    if not gold:
        return 0.0
    return 1.0 if _normalize_nq(pred) == _normalize_nq(gold) else 0.0


def _token_f1_nq(pred: str, gold: str) -> float:
    if not gold:
        return 0.0
    pred_tokens = _normalize_nq(pred).split()
    gold_tokens = _normalize_nq(gold).split()
    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    overlap = sum((pred_counter & gold_counter).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_em(answer: str, gts: list) -> float:
    if not gts:
        return 0.0
    return max(_exact_match_nq(answer, gt) for gt in gts)


def best_f1(answer: str, gts: list) -> float:
    if not gts:
        return 0.0
    return max(_token_f1_nq(answer, gt) for gt in gts)


# -- Query normalization (Risk 1 fix) ------------------------------------

def normalize_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip().strip("?")).strip()


# -- Gold passage selection (Risk 2 fix) ----------------------------------

def pick_gold_passage(qid: str, qrels: dict, corpus: dict, ground_truths: list):
    """
    Prioritize gold passage that contains the ground truth answer.
    Fall back to highest relevance passage.
    """
    rel_docs = qrels.get(qid, {})
    if not rel_docs:
        return None, None

    sorted_docs = sorted(rel_docs.items(), key=lambda x: x[1], reverse=True)

    # Priority: passage contains any answer alias
    for doc_id, _ in sorted_docs:
        if doc_id not in corpus:
            continue
        text = corpus[doc_id].get("text", "").lower()
        for gt in ground_truths:
            if gt and gt.lower() in text:
                return doc_id, corpus[doc_id]["text"]

    # Fallback: highest relevance
    for doc_id, _ in sorted_docs:
        if doc_id in corpus and corpus[doc_id].get("text"):
            return doc_id, corpus[doc_id]["text"]

    return None, None


# -- Prompt ---------------------------------------------------------------

ORACLE_PROMPT = """\
Answer the question based on the context. \
Answer in as few words as possible. Respond with only the short answer, not a full sentence.

Context: {context}

Question: {question}"""


# -- Main -----------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Oracle RAG experiment")
    parser.add_argument("--llm", default="gpt-4o-mini", help="LLM model key")
    parser.add_argument("--n", type=int, default=200, help="Max queries to process")
    parser.add_argument("--artifact", default=None,
                        help="Path to RAG artifact (default: auto-detect)")
    args = parser.parse_args()

    # Load BEIR NQ corpus + qrels
    from beir.datasets.data_loader import GenericDataLoader

    beir_path = os.path.join(ROOT, "data", "beir", "nq")
    if not os.path.exists(beir_path):
        print("Downloading BEIR NQ...")
        from beir import util
        beir_path = util.download_and_unzip(
            "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip",
            os.path.join(ROOT, "data", "beir"),
        )

    corpus, queries, qrels = GenericDataLoader(beir_path).load(split="test")
    print(f"BEIR NQ: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")

    # Load existing RAG artifact to get the question list + ground truths
    artifact_path = args.artifact or os.path.join(
        ARTIFACT_DIR, "2026-05-04_nq_open_n200_k5_gpt-4o-mini.json"
    )
    with open(artifact_path, encoding="utf-8") as f:
        artifact = json.load(f)

    # Build question -> ground_truths map from L12 records (skip warmup)
    l12_records = [r for r in artifact["results"]["L12"]["records"] if not r["is_warmup"]]
    q2gt = {r["question"]: r["ground_truths"] for r in l12_records}
    used_questions = list(q2gt.keys())[:args.n]
    print(f"Questions from artifact: {len(used_questions)}")

    # Build two-level query lookup (Risk 1 fix)
    q_exact = {v: k for k, v in queries.items()}
    q_normalized = {normalize_q(v): k for k, v in queries.items()}

    def lookup_qid(q_text):
        return q_exact.get(q_text) or q_normalized.get(normalize_q(q_text))

    # Init LLM (Risk 3: same deployment as RAG experiments)
    llm = make_llm(args.llm, max_tokens=64, temperature=0)
    print(f"LLM: {args.llm}")

    # Run Oracle RAG
    records = []
    unmatched = []
    for q_text in tqdm(used_questions, desc="oracle-rag"):
        qid = lookup_qid(q_text)
        if qid is None:
            unmatched.append(q_text)
            continue

        gts = q2gt.get(q_text, [""])
        gold_doc_id, gold_passage = pick_gold_passage(qid, qrels, corpus, gts)

        if not gold_passage:
            unmatched.append(q_text)
            continue

        t0 = time.perf_counter()
        try:
            resp = llm.invoke(ORACLE_PROMPT.format(
                context=gold_passage[:1500],
                question=q_text,
            ))
            answer = resp.content.strip()
        except Exception as e:
            print(f"[ERROR] {q_text[:50]}: {e}")
            answer = ""
        elapsed = time.perf_counter() - t0

        em = best_em(answer, gts)
        f1 = best_f1(answer, gts)

        records.append({
            "question": q_text,
            "answer": answer,
            "em": em,
            "f1": f1,
            "ground_truths": gts,
            "gold_doc_id": gold_doc_id,
            "total_ms": elapsed * 1000,
        })

    # Diagnostics
    n = len(records)
    print(f"\n[DIAG] matched: {n}, unmatched: {len(unmatched)}")

    if n == 0:
        print("ERROR: No queries matched. Check artifact/BEIR alignment.")
        return

    # Aggregate
    import numpy as np
    em_vals = np.array([r["em"] for r in records])
    f1_vals = np.array([r["f1"] for r in records])

    def ci95(arr):
        if len(arr) < 2:
            return 0.0
        return 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))

    print(f"\n{'=' * 60}")
    print(f"Oracle RAG Results (n={n}, {args.llm})")
    print(f"{'=' * 60}")
    print(f"EM:  {em_vals.mean():.3f} +/- {em_vals.std(ddof=1):.3f} (95% CI: {ci95(em_vals):.3f})")
    print(f"F1:  {f1_vals.mean():.3f} +/- {f1_vals.std(ddof=1):.3f} (95% CI: {ci95(f1_vals):.3f})")

    # Compare with closed-book and RAG
    import datetime
    today = datetime.date.today().isoformat()
    cb_path = os.path.join(ARTIFACT_DIR, f"{today}_nq_open_n200_closedbook_{args.llm}.json")
    if not os.path.exists(cb_path):
        # Try previous dates
        import glob
        cbs = glob.glob(os.path.join(ARTIFACT_DIR, f"*_nq_open_n200_closedbook_{args.llm}.json"))
        if cbs:
            cb_path = sorted(cbs)[-1]

    if os.path.exists(cb_path):
        with open(cb_path, encoding="utf-8") as f:
            cb_data = json.load(f)
        cb_records = [r for r in cb_data["results"]["CB"]["records"] if not r["is_warmup"]]
        cb_f1 = np.mean([r["f1"] for r in cb_records])
        cb_em = np.mean([r["em"] for r in cb_records])
        print(f"\nComparison:")
        print(f"  Oracle RAG:   EM={em_vals.mean():.3f}  F1={f1_vals.mean():.3f}")
        print(f"  Closed-book:  EM={cb_em:.3f}  F1={cb_f1:.3f}")
        print(f"  Delta:        EM={em_vals.mean() - cb_em:+.3f}  F1={f1_vals.mean() - cb_f1:+.3f}")

    # Save
    out = {
        "config": {"llm": args.llm, "n": n, "unmatched": len(unmatched)},
        "results": {
            "ORACLE": {
                "agg": {
                    "n": int(n),
                    "em_mean": float(em_vals.mean()),
                    "em_std": float(em_vals.std(ddof=1)),
                    "em_ci95": float(ci95(em_vals)),
                    "f1_mean": float(f1_vals.mean()),
                    "f1_std": float(f1_vals.std(ddof=1)),
                    "f1_ci95": float(ci95(f1_vals)),
                },
                "records": records,
            }
        },
    }
    out_path = os.path.join(ARTIFACT_DIR, f"{today}_nq_oracle_rag_{args.llm}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")

    if unmatched:
        unmatched_path = os.path.join(ARTIFACT_DIR, f"{today}_nq_oracle_unmatched.json")
        with open(unmatched_path, "w", encoding="utf-8") as f:
            json.dump(unmatched, f, indent=2)
        print(f"Unmatched: {unmatched_path}")


if __name__ == "__main__":
    main()
