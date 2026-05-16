"""
Closed-book baseline: LLM answers without any retrieved context.

Measures pure parametric knowledge to establish the baseline for
parametric compensation analysis.

Usage:
    python experiments/run_closed_book.py --dataset nq_open --n 200 --llm gpt-4o-mini
"""
import argparse
import datetime
import json
import os
import re
import string
import sys
import time
from collections import Counter

from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for p in [SRC, ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from llm_factory import make_llm  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "paper_artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)


# -- Scoring (same as run_paper_experiment.py) --------------------------------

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


# -- SciFact scoring ---------------------------------------------------------

_SCIFACT_EQUIV = {
    "CONTRADICT": "CONTRADICT",
    "REFUTE": "CONTRADICT",
    "NOT_SUPPORTED": "CONTRADICT",
    "SUPPORT": "SUPPORT",
    "SUPPORTED": "SUPPORT",
    "INSUFFICIENT": "INSUFFICIENT",
    "NOT_ENOUGH_INFO": "INSUFFICIENT",
    "NEI": "INSUFFICIENT",
}


def _normalize_scifact(label: str) -> str:
    label = (label or "").upper().strip().translate(str.maketrans("", "", string.punctuation))
    return _SCIFACT_EQUIV.get(label, label)


def scifact_match(answer: str, gold_label: str) -> float:
    pred = _normalize_scifact(answer)
    gold = _normalize_scifact(gold_label)
    if not gold:
        return 0.0
    return 1.0 if pred == gold else 0.0


# -- Dataset loading (same as run_paper_experiment.py) ------------------------

def load_nq_samples(n: int, seed: int = 42) -> list[dict]:
    import random
    from beir.datasets.data_loader import GenericDataLoader

    beir_path = os.path.join(ROOT, "data", "beir", "nq")
    _, beir_queries, _ = GenericDataLoader(data_folder=beir_path).load(split="test")

    hf_ds = load_dataset("nq_open", split="validation")
    hf_exact = {}
    hf_norm = {}
    for item in hf_ds:
        q = item["question"]
        ans = [a for a in item["answer"] if a]
        if ans:
            hf_exact[q] = ans
            norm = q.rstrip("?").strip().lower()
            hf_norm[norm] = ans

    rng = random.Random(seed)
    qids = list(beir_queries.keys())
    rng.shuffle(qids)

    samples = []
    for qid in qids:
        if len(samples) >= n:
            break
        q_text = beir_queries[qid]
        answers = hf_exact.get(q_text)
        if not answers:
            norm = q_text.rstrip("?").strip().lower()
            answers = hf_norm.get(norm)
        if not answers:
            continue
        samples.append({
            "qid": qid,
            "question": q_text,
            "ground_truths": answers,
            "task_type": "single_hop",
        })

    print(f"Loaded {len(samples)} BEIR-NQ samples with HF answer aliases (seed={seed})")
    return samples


def load_scifact_samples(n: int, seed: int = 42) -> list[dict]:
    import random

    data_path = os.path.join(os.path.dirname(__file__), "data", "scifact_test_queries.json")
    if os.path.exists(data_path):
        with open(data_path, encoding="utf-8") as f:
            samples = json.load(f)
        print(f"Loaded {len(samples)} SciFact queries from cache: {data_path}")
    else:
        scifact_dir = os.path.join(os.path.dirname(ROOT), "scifact")
        queries_path = os.path.join(scifact_dir, "queries.jsonl")
        qrels_path = os.path.join(scifact_dir, "qrels", "test.tsv")

        test_qids = set()
        with open(qrels_path, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3 and int(parts[2]) > 0:
                    test_qids.add(parts[0])

        queries_meta = {}
        with open(queries_path, "r", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                if q["_id"] in test_qids:
                    queries_meta[q["_id"]] = q

        samples = []
        for qid, q in queries_meta.items():
            meta = q.get("metadata", {})
            if not meta:
                continue
            gold_label = None
            for doc_id, entries in meta.items():
                if entries and isinstance(entries, list):
                    gold_label = entries[0].get("label")
                    if gold_label:
                        break
            if not gold_label:
                continue
            samples.append({
                "qid": qid,
                "question": q["text"],
                "ground_truths": [gold_label],
                "task_type": "fact_checking",
            })

    rng = random.Random(seed)
    rng.shuffle(samples)
    samples = samples[:n]
    print(f"Loaded {len(samples)} SciFact samples (seed={seed})")
    return samples


# -- Closed-book prompt ------------------------------------------------------

CLOSED_BOOK_PROMPT = """\
Answer the question as concisely as possible. Answer in as few words as possible. \
Respond with only the short answer, not a full sentence.

Question: {question}"""

SCIFACT_CLOSED_BOOK_PROMPT = """\
You are a scientific fact-checker. Determine whether the claim is SUPPORTED, \
CONTRADICTED, or if there is NOT_ENOUGH_INFO to determine.

Answer with exactly one word: SUPPORT, CONTRADICT, or INSUFFICIENT.

Claim: {question}"""


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Closed-book baseline experiment")
    parser.add_argument("--dataset", default="nq_open", choices=["nq_open", "scifact"])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm", default="gpt-4o-mini", help="LLM model key from llm_factory")
    parser.add_argument("--warmup", type=int, default=0, help="Number of warmup queries (0 for closed-book)")
    args = parser.parse_args()

    # Load queries
    if args.dataset == "nq_open":
        samples = load_nq_samples(args.n, seed=args.seed)
        prompt_template = CLOSED_BOOK_PROMPT
        scoring = "nq"
    elif args.dataset == "scifact":
        samples = load_scifact_samples(args.n, seed=args.seed)
        prompt_template = SCIFACT_CLOSED_BOOK_PROMPT
        scoring = "scifact"
    else:
        raise ValueError(f"Closed-book not implemented for {args.dataset}")

    # Init LLM
    llm = make_llm(args.llm, max_tokens=64, temperature=0)
    print(f"LLM: {args.llm}")

    # Run closed-book generation
    records = []
    for i, sample in enumerate(tqdm(samples, desc="closed-book")):
        t0 = time.perf_counter()
        try:
            resp = llm.invoke(prompt_template.format(question=sample["question"]))
            answer = resp.content.strip()
        except Exception as e:
            print(f"[ERROR] query {i}: {e}")
            answer = ""
        elapsed = time.perf_counter() - t0

        if scoring == "scifact":
            em = scifact_match(answer, sample["ground_truths"][0])
            f1 = em  # binary match for SciFact
        else:
            em = best_em(answer, sample["ground_truths"])
            f1 = best_f1(answer, sample["ground_truths"])

        records.append({
            "query_idx": i,
            "qid": sample["qid"],
            "question": sample["question"],
            "ground_truths": sample["ground_truths"],
            "answer": answer,
            "em": em,
            "f1": f1,
            "task_type": sample["task_type"],
            "exit_mode": "CB",  # closed-book
            "total_ms": elapsed * 1000,
            "is_warmup": i < args.warmup,
        })

    # Aggregate (skip warmup)
    warm = [r for r in records if not r["is_warmup"]]
    n_warm = len(warm)
    em_vals = [r["em"] for r in warm]
    f1_vals = [r["f1"] for r in warm]

    import numpy as np
    em_arr = np.array(em_vals)
    f1_arr = np.array(f1_vals)

    def ci95(arr):
        if len(arr) < 2:
            return 0.0
        return 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))

    agg = {
        "n_warm": n_warm,
        "em_mean": float(em_arr.mean()),
        "em_std": float(em_arr.std(ddof=1)) if n_warm > 1 else 0.0,
        "em_ci95": float(ci95(em_arr)),
        "f1_mean": float(f1_arr.mean()),
        "f1_std": float(f1_arr.std(ddof=1)) if n_warm > 1 else 0.0,
        "f1_ci95": float(ci95(f1_arr)),
    }

    print(f"\n{'=' * 60}")
    print(f"Closed-Book Results ({args.dataset}, n={n_warm}, {args.llm})")
    print(f"{'=' * 60}")
    print(f"EM:  {agg['em_mean']:.3f} ± {agg['em_std']:.3f} (95% CI: {agg['em_ci95']:.3f})")
    print(f"F1:  {agg['f1_mean']:.3f} ± {agg['f1_std']:.3f} (95% CI: {agg['f1_ci95']:.3f})")

    # Save
    today = datetime.date.today().isoformat()
    out = {
        "config": vars(args),
        "results": {
            "CB": {
                "agg": agg,
                "records": records,
            }
        }
    }
    out_path = os.path.join(
        ARTIFACT_DIR,
        f"{today}_{args.dataset}_n{args.n}_closedbook_{args.llm}.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
