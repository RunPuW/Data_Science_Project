"""
Paper-grade experiment runner.

Configurable per dataset, deterministic seeds, full sub-span tracing.
Measures absorption_ratio across top-k values and LLMs.

Usage:
    python experiments/run_paper_experiment.py --dataset nq_open --n 200 --top_k 5
    python experiments/run_paper_experiment.py --dataset nq_open --n 200 --exits L12 L10
"""
import argparse
import datetime
import json
import os
import re
import string
import sys
import time
import uuid
from collections import Counter

import numpy as np
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for p in [SRC, ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from encoder import EXIT_L10, EXIT_L10_RAW, EXIT_L12, EXIT_L12_INT8, MultiExitEncoder  # noqa: E402
from retriever import build_retriever  # noqa: E402
from run_agent import clean_env_secret  # noqa: E402
from readiness.instrumented_agent import build_instrumented_agent  # noqa: E402
from readiness.telemetry import get_finished_spans, reset_spans, setup_tracer, spans_to_dict  # noqa: E402
from absorption import bootstrap_absorption_ci, compute_absorption  # noqa: E402
from llm_factory import LLM_REGISTRY, make_llm  # noqa: E402


load_dotenv(os.path.join(ROOT, ".env"))

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "paper_artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# Dataset -> Milvus collection mapping
DATASET_COLLECTIONS = {
    "nq_open": os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    "nq_open_base_bge": "open_domain_rag_base_bge",
    "scifact": "open_domain_rag_scifact",
}

# LLM -> Azure deployment env var mapping (legacy, kept for backward compat)
LLM_DEPLOYMENTS = {
    "gpt4o_mini": "AZURE_OPENAI_DEPLOYMENT",
    "gpt35": "AZURE_GPT35_DEPLOYMENT",
}

# Unified LLM names from llm_factory (includes DeepSeek, Kimi, Grok, o4-mini, etc.)
ALL_LLM_NAMES = list(LLM_REGISTRY.keys())

# NDCG@10 baselines from BEIR retrieval eval (per dataset)
NDCG_BASELINES = {
    "nq_open": {"L12": 0.5239, "L10": 0.4149},
    "nq_open_base_bge": {"L12": 0.5114, "L10_RAW": 0.0263, "L12_INT8": 0.5185},  # BEIR eval 2026-05-05
    "scifact": {"L12": 0.7162, "L10": 0.5940},  # BEIR eval 2026-05-06
}


# -- Scoring (NQ Open standard) ------------------------------------------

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


# -- SciFact scoring (fact-checking) ------------------------------------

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
    """Score SciFact answer against gold label. Returns 1.0 if match, 0.0 otherwise."""
    pred = _normalize_scifact(answer)
    gold = _normalize_scifact(gold_label)
    if not gold:
        return 0.0
    # Exact match on normalized label
    if pred == gold:
        return 1.0
    # Partial credit: if gold is SUPPORT/CONTRADICT and pred is INSUFFICIENT, 0
    # If gold is INSUFFICIENT and pred is SUPPORT/CONTRADICT, 0
    return 0.0


# -- Dataset adapters ----------------------------------------------------

def load_nq_samples(n: int, seed: int = 42) -> list[dict]:
    """Load NQ queries from BEIR test split, match HF nq_open for answer aliases.

    Uses BEIR queries so RAG and retrieval eval share the same query set.
    Falls back to normalized text matching when exact match fails.
    """
    import random

    # 1. Load BEIR NQ queries
    from beir.datasets.data_loader import GenericDataLoader
    beir_path = os.path.join(ROOT, "data", "beir", "nq")
    _, beir_queries, _ = GenericDataLoader(data_folder=beir_path).load(split="test")

    # 2. Load HF nq_open answer aliases
    hf_ds = load_dataset("nq_open", split="validation")
    hf_exact = {}  # exact text -> answers
    hf_norm = {}   # normalized text -> answers
    for item in hf_ds:
        q = item["question"]
        ans = [a for a in item["answer"] if a]
        if ans:
            hf_exact[q] = ans
            norm = q.rstrip("?").strip().lower()
            hf_norm[norm] = ans

    # 3. Match BEIR queries to HF answers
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
    """Load SciFact test queries with gold labels (SUPPORT/CONTRADICT).

    Labels extracted from query metadata in BEIR format.
    """
    import random

    data_path = os.path.join(os.path.dirname(__file__), "data", "scifact_test_queries.json")
    if os.path.exists(data_path):
        with open(data_path, encoding="utf-8") as f:
            samples = json.load(f)
        print(f"Loaded {len(samples)} SciFact queries from cache: {data_path}")
    else:
        # Build from raw BEIR files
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


DATASET_LOADERS = {
    "nq_open": load_nq_samples,
    "nq_open_base_bge": load_nq_samples,
    "scifact": load_scifact_samples,
}


# -- Build runtime --------------------------------------------------------

def build_llm(llm_name: str):
    if llm_name in LLM_REGISTRY:
        return make_llm(llm_name, max_tokens=64)
    # Legacy names
    env_var = LLM_DEPLOYMENTS.get(llm_name)
    if not env_var:
        raise ValueError(f"Unknown LLM: {llm_name}. Choose from {ALL_LLM_NAMES}")
    deployment = os.environ.get(env_var)
    if not deployment:
        raise RuntimeError(f"Env var {env_var} not set for LLM '{llm_name}'")
    from langchain_openai import AzureChatOpenAI
    return AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        azure_deployment=deployment,
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        api_key=clean_env_secret(os.environ["AZURE_OPENAI_API_KEY"]),
        max_tokens=int(os.getenv("READINESS_MAX_TOKENS", "256")),
    )


def build_runtime(dataset_name: str, top_k: int, llm_name: str,
                  model_path: str = None, l10_onnx_path: str = None,
                  l12_int8_path: str = None):
    encoder = MultiExitEncoder(
        model_path=model_path or os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=l10_onnx_path or os.environ.get("L10_ONNX_MODEL_PATH"),
        l12_int8_path=l12_int8_path or os.environ.get("L12_INT8_MODEL_PATH"),
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )
    collection = DATASET_COLLECTIONS[dataset_name]
    retriever = build_retriever(
        encoder,
        top_k=top_k,
        milvus_uri=os.getenv("MILVUS_URI", "http://43.136.72.230:19530"),
        collection=collection,
    )
    llm = build_llm(llm_name)
    agent = build_instrumented_agent(retriever, llm)
    encoder.warmup_trt_shapes()
    return agent, retriever


# -- Run loop -------------------------------------------------------------

def run_experiment(
    dataset_name: str,
    exit_mode: str,
    samples: list,
    agent,
    warmup_n: int = 20,
) -> tuple[list[dict], list[dict]]:
    records = []
    all_spans = []

    for idx, s in enumerate(tqdm(samples, desc=f"{dataset_name} [{exit_mode}]")):
        reset_spans()
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        t0 = time.perf_counter()
        try:
            result = agent.invoke(
                {
                    "original_question": s["question"],
                    "rewritten_question": "",
                    "retrieved_docs": [],
                    "relevant_docs": [],
                    "generation": "",
                    "rewrite_count": 0,
                    "exit_mode": exit_mode,
                    "task_type": s.get("task_type", "single_hop"),
                    "retrieval_ms": 0.0,
                },
                config=config,
            )
        except Exception as e:
            print(f"  [WARN] q={s['question'][:40]}: {e}")
            continue

        total_ms = (time.perf_counter() - t0) * 1000
        spans = spans_to_dict(get_finished_spans())
        all_spans.extend([{**sp, "query_idx": idx, "exit_mode": exit_mode} for sp in spans])

        answer = result.get("generation", "")
        task_type = s.get("task_type", "single_hop")
        if task_type == "fact_checking":
            em = scifact_match(answer, s["ground_truths"][0] if s["ground_truths"] else "")
            f1 = em  # binary match, no partial credit
        else:
            em = best_em(answer, s["ground_truths"])
            f1 = best_f1(answer, s["ground_truths"])

        gen_span = next((sp for sp in spans if sp["name"] == "rag.generate"), {})
        grade_span = next((sp for sp in spans if sp["name"] == "rag.grade"), {})
        encode_span = next((sp for sp in spans if sp["name"] == "rag.retrieve.encode"), {})
        search_span = next((sp for sp in spans if sp["name"] == "rag.retrieve.search"), {})

        gen_attrs = gen_span.get("attributes", {})
        enc_attrs = encode_span.get("attributes", {})
        srch_attrs = search_span.get("attributes", {})
        grade_attrs = grade_span.get("attributes", {})

        records.append({
            "query_idx": idx,
            "qid": s.get("qid", ""),
            "question": s["question"],
            "ground_truths": s["ground_truths"],
            "answer": answer,
            "em": em,
            "f1": f1,
            "task_type": s["task_type"],
            "exit_mode": exit_mode,
            "total_ms": total_ms,
            "encode_ms": enc_attrs.get("encode_ms", 0),
            "search_ms": srch_attrs.get("search_ms", 0),
            "grade_ms": grade_attrs.get("latency_ms", 0),
            "generate_ms": gen_attrs.get("latency_ms", 0),
            "n_retrieved": len(result.get("retrieved_docs", [])),
            "n_relevant": len(result.get("relevant_docs", [])),
            "rewrite_count": result.get("rewrite_count", 0),
            "cost_usd": gen_attrs.get("cost_usd", 0),
            "policy_passed": gen_attrs.get("policy_passed", True),
            "is_warmup": idx < warmup_n,
        })

    return records, all_spans


# -- Aggregate ------------------------------------------------------------

def aggregate(records: list, warmup_n: int = 20) -> dict:
    warm = [r for r in records if not r["is_warmup"]]
    n = len(warm)
    if n == 0:
        return {}

    em_arr = np.array([r["em"] for r in warm])
    f1_arr = np.array([r["f1"] for r in warm])

    e2e_lat = np.array([r["total_ms"] for r in warm])
    enc_lat = np.array([r["encode_ms"] for r in warm])
    src_lat = np.array([r["search_ms"] for r in warm])

    hit_k = np.mean([r["n_relevant"] > 0 for r in warm])

    return {
        "n_warm": n,
        "em_mean": float(em_arr.mean()),
        "em_std": float(em_arr.std()),
        "em_ci95": float(1.96 * em_arr.std() / np.sqrt(n)),
        "f1_mean": float(f1_arr.mean()),
        "f1_std": float(f1_arr.std()),
        "f1_ci95": float(1.96 * f1_arr.std() / np.sqrt(n)),
        "retrieval_hit_k": float(hit_k),

        "e2e_p50_ms": float(np.percentile(e2e_lat, 50)),
        "e2e_p95_ms": float(np.percentile(e2e_lat, 95)),
        "encode_p50_ms": float(np.percentile(enc_lat, 50)),
        "encode_p95_ms": float(np.percentile(enc_lat, 95)),
        "search_p50_ms": float(np.percentile(src_lat, 50)),
        "search_p95_ms": float(np.percentile(src_lat, 95)),

        "cost_per_query": float(np.mean([r["cost_usd"] for r in warm])),
        "policy_compliance": float(np.mean([r["policy_passed"] for r in warm])),
    }


# -- Main -----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Paper-grade dual-exit experiment")
    ap.add_argument("--dataset", choices=list(DATASET_LOADERS.keys()), required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--llm", default="gpt-4o-mini", choices=ALL_LLM_NAMES + list(LLM_DEPLOYMENTS))
    ap.add_argument("--warmup_n", type=int, default=20)
    ap.add_argument("--exits", nargs="+", default=["L12", "L10"])
    ap.add_argument("--model_path", default=None, help="Override BGE_MODEL_PATH")
    ap.add_argument("--l10_onnx_path", default=None, help="Override L10_ONNX_MODEL_PATH")
    ap.add_argument("--l12_int8_path", default=None, help="Override L12_INT8_MODEL_PATH")
    args = ap.parse_args()

    setup_tracer(verbose=False)

    samples = DATASET_LOADERS[args.dataset](args.n, seed=args.seed)
    print(f"Loaded {len(samples)} samples from {args.dataset}")

    # Save BEIR query IDs for eval --query_subset alignment
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    qid_path = os.path.join(data_dir, f"{args.dataset}_query_ids.txt")
    with open(qid_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.get("qid", s["question"]) + "\n")
    print(f"Saved {len(samples)} BEIR query IDs to {qid_path}")

    agent, retriever = build_runtime(
        args.dataset, args.top_k, args.llm,
        model_path=args.model_path,
        l10_onnx_path=args.l10_onnx_path,
        l12_int8_path=args.l12_int8_path,
    )

    all_results = {}
    for mode in args.exits:
        records, spans = run_experiment(args.dataset, mode, samples, agent, args.warmup_n)
        agg = aggregate(records, args.warmup_n)
        all_results[mode] = {"agg": agg, "records": records, "spans": spans}

    # Write artifacts
    date = datetime.date.today().isoformat()
    stamp = f"{date}_{args.dataset}_n{args.n}_k{args.top_k}_{args.llm}"
    main_out = os.path.join(ARTIFACT_DIR, f"{stamp}.json")
    span_out = os.path.join(ARTIFACT_DIR, f"{stamp}_spans.json")

    with open(main_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "results": {
                    m: {"agg": v["agg"], "records": v["records"]}
                    for m, v in all_results.items()
                },
            },
            f, ensure_ascii=False, indent=2, default=str,
        )

    spans_dump = []
    for m, v in all_results.items():
        spans_dump.extend(v["spans"])
    with open(span_out, "w", encoding="utf-8") as f:
        json.dump(spans_dump, f, ensure_ascii=False, indent=2, default=str)

    # Print comparison table
    print(f"\n{'=' * 70}")
    print(f"Dataset: {args.dataset} | n={args.n} (warm={args.n - args.warmup_n}) | k={args.top_k}")
    print(f"{'=' * 70}")
    print(f"{'metric':<25} | " + " | ".join(f"{m:>12}" for m in args.exits))
    print("-" * 70)
    keys_to_print = [
        "em_mean", "em_ci95", "f1_mean", "f1_ci95",
        "retrieval_hit_k",
        "encode_p50_ms", "encode_p95_ms",
        "search_p50_ms",
        "e2e_p50_ms", "e2e_p95_ms",
        "cost_per_query",
    ]
    for k in keys_to_print:
        row = f"{k:<25} | "
        for m in args.exits:
            v = all_results[m]["agg"].get(k, 0)
            row += f"{v:>12.4f} | "
        print(row)

    # Compute absorption ratio (NDCG-based with bootstrap CI)
    # Supports both L10 (probe) and L10_RAW (base BGE) as the early exit
    early_exit = "L10_RAW" if "L10_RAW" in all_results else "L10"
    if "L12" in all_results and early_exit in all_results:
        ndcg = NDCG_BASELINES.get(args.dataset, {})
        ndcg12 = ndcg.get("L12")
        ndcg10 = ndcg.get(early_exit)

        if ndcg12 is None or ndcg10 is None:
            print(f"\n[WARN] NDCG baselines missing for {args.dataset}. "
                  f"Run BEIR eval: python eval/eval_retrieval.py --dataset {args.dataset}")
            print("[WARN] Skipping absorption computation.")
        else:
            warm12 = [r for r in all_results["L12"]["records"] if not r["is_warmup"]]
            warm10 = [r for r in all_results[early_exit]["records"] if not r["is_warmup"]]
            em12_mean = np.mean([r["em"] for r in warm12])
            em10_mean = np.mean([r["em"] for r in warm10])

            point = compute_absorption(em12_mean, em10_mean, ndcg12, ndcg10)
            ci = bootstrap_absorption_ci(
                [r["em"] for r in warm12],
                [r["em"] for r in warm10],
                ndcg12, ndcg10,
            )

            print(f"\n  dEM(rel)   = {point['delta_em_rel'] * 100:+.1f}%")
            print(f"  dNDCG(rel) = {point['delta_ndcg_rel'] * 100:+.1f}%")
            print(f"  Absorption = {point['absorption']:.3f}  "
                  f"95% CI [{ci['ci95_low']:.3f}, {ci['ci95_high']:.3f}]")
            print(f"  Guard: {point['guard_status']}")
            if ci.get("guard_warnings"):
                print(f"  Bootstrap warnings: {ci['guard_warnings']}")

            # Write absorption into artifact
            absorption_data = {**point, **ci}
            for m in all_results:
                all_results[m]["absorption"] = absorption_data

            # Re-write artifact with absorption data
            with open(main_out, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "config": vars(args),
                        "absorption": absorption_data,
                        "results": {
                            m: {"agg": v["agg"], "records": v["records"]}
                            for m, v in all_results.items()
                        },
                    },
                    f, ensure_ascii=False, indent=2, default=str,
                )

    print(f"\nSaved: {main_out}")
    print(f"Saved: {span_out}")


if __name__ == "__main__":
    main()
