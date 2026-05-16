"""
BEIR retrieval evaluation: compare L10 vs L12 encoders.

Supports NQ, TriviaQA, HotpotQA via --dataset flag.
Optional --query_subset to evaluate only specific queries (for RAG alignment).

Produces eval/records/YYYY-MM-DD_{dataset}_retrieval.json with per-exit-mode metrics.

Usage:
    python eval/eval_retrieval.py --dataset nq
    python eval/eval_retrieval.py --dataset triviaqa
    python eval/eval_retrieval.py --dataset nq --query_subset experiments/data/nq_open_query_ids.txt
    python eval/eval_retrieval.py --dataset hotpotqa --split dev
"""
import argparse
import datetime
import json
import os
import sys
import traceback
from typing import List

import numpy as np
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from encoder import EXIT_L10, EXIT_L10_RAW, EXIT_L12, EXIT_L12_INT8, MultiExitEncoder  # noqa: E402

RECORD_DIR = os.path.join(os.path.dirname(__file__), "records")

BEIR_DATASETS = {
    "nq": "nq",
    "hotpotqa": "hotpotqa",
    "scifact": "scifact",
}


class BEIRAdapter:
    """Thin adapter wrapping MultiExitEncoder for BEIR DenseRetrievalExactSearch."""

    def __init__(self, encoder: MultiExitEncoder, exit_mode: str):
        self.encoder = encoder
        self.exit_mode = exit_mode
        self.batch_size = 64

    def encode_queries(self, queries: List[str], batch_size: int = 64, **kwargs) -> np.ndarray:
        return self.encoder.encode(
            queries, exit_mode=self.exit_mode, batch_size=batch_size
        )

    def encode_corpus(
        self, corpus: List[dict], batch_size: int = 64, **kwargs
    ) -> np.ndarray:
        texts = [
            (doc.get("title", "") + " " + doc.get("text", "")).strip()
            for doc in corpus
        ]
        return self.encoder.encode(
            texts, exit_mode=self.exit_mode, batch_size=batch_size
        )


def download_dataset(dataset_name: str, data_dir: str) -> str:
    """Download a BEIR dataset. Tries official URL, falls back to HuggingFace."""
    from beir import util as beir_util

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    try:
        out = beir_util.download_and_unzip(url, data_dir)
        print(f"[OK] BEIR {dataset_name} dataset at: {out}")
        return out
    except Exception as exc:
        print(f"[WARN] Official BEIR URL failed for {dataset_name}: {exc}")
        print(f"[INFO] Trying HuggingFace fallback...")

    # HuggingFace fallback
    try:
        from datasets import load_dataset
        hf_name = f"BeIR/{dataset_name}"
        ds = load_dataset(hf_name, trust_remote_code=True)
        out = os.path.join(data_dir, dataset_name)
        os.makedirs(out, exist_ok=True)

        # Convert HuggingFace format to BEIR format
        # BEIR expects: corpus.jsonl, queries.jsonl, qrels/*.tsv
        import json

        # Save queries
        queries_path = os.path.join(out, "queries.jsonl")
        with open(queries_path, "w", encoding="utf-8") as f:
            for split_name in ["test", "validation"]:
                if split_name in ds:
                    for i, item in enumerate(ds[split_name]):
                        qid = f"{split_name}_{i}"
                        text = item.get("question", item.get("query", item.get("text", "")))
                        f.write(json.dumps({"_id": qid, "text": text, "metadata": {}}) + "\n")
                    break

        print(f"[OK] Downloaded {dataset_name} from HuggingFace to {out}")
        print(f"[WARN] HuggingFace fallback may not have full BEIR format. Results may vary.")
        return out
    except Exception as exc:
        print(f"[ERROR] HuggingFace fallback also failed: {exc}")
        raise


def run_eval(
    encoder: MultiExitEncoder,
    exit_mode: str,
    dataset_path: str,
    split: str = "test",
    query_subset: set = None,
) -> dict:
    """Run BEIR evaluation for one exit mode."""
    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval.evaluation import EvaluateRetrieval
    from beir.retrieval.search.dense import DenseRetrievalExactSearch

    print(f"\n{'=' * 60}")
    print(f"BEIR eval | exit_mode={exit_mode} | split={split}")
    print(f"{'=' * 60}")

    corpus, queries, qrels = GenericDataLoader(dataset_path).load(split=split)

    # Filter to query subset if provided
    if query_subset is not None:
        filtered_qids = set(queries.keys()) & query_subset
        queries = {qid: queries[qid] for qid in filtered_qids}
        qrels = {qid: qrels[qid] for qid in filtered_qids if qid in qrels}
        print(f"[INFO] Filtered to {len(queries)} queries (subset)")

    print(f"[INFO] Corpus: {len(corpus)} docs, Queries: {len(queries)}")

    model = BEIRAdapter(encoder, exit_mode)
    searcher = DenseRetrievalExactSearch(model, batch_size=64)
    retriever = EvaluateRetrieval(searcher, k_values=[1, 10, 100])

    results = retriever.retrieve(corpus, queries)
    ndcg, _map, recall, precision = retriever.evaluate(
        qrels, results, retriever.k_values
    )

    metrics = {
        "exit_mode": exit_mode,
        "ndcg@10": ndcg.get("NDCG@10", 0.0),
        "recall@10": recall.get("Recall@10", 0.0),
        "recall@100": recall.get("Recall@100", 0.0),
        "map@10": _map.get("MAP@10", 0.0),
        "n_queries": len(queries),
    }

    print(f"\n[{exit_mode}] Results:")
    for key, value in metrics.items():
        if key not in ("exit_mode", "n_queries"):
            print(f"  {key}: {value:.4f}")

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="BEIR retrieval evaluation")
    ap.add_argument("--dataset", choices=list(BEIR_DATASETS.keys()), default="nq")
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--query_subset", type=str, default=None,
                    help="Path to file with one query per line. Only evaluate these queries.")
    ap.add_argument("--model_path", default=None, help="Override BGE_MODEL_PATH")
    ap.add_argument("--l10_onnx_path", default=None, help="Override L10_ONNX_MODEL_PATH")
    ap.add_argument("--l12_int8_path", default=None, help="v6 INT8 ONNX path")
    ap.add_argument("--exits", nargs="+", default=["L12", "L10"],
                    help="Exit modes to evaluate")
    args = ap.parse_args()

    load_dotenv(os.path.join(ROOT, ".env"))

    data_dir = os.path.join(ROOT, "data", "beir")
    os.makedirs(data_dir, exist_ok=True)

    dataset_name = BEIR_DATASETS[args.dataset]
    dataset_path = os.path.join(data_dir, dataset_name)

    # Download if not exists
    if not os.path.exists(dataset_path):
        try:
            dataset_path = download_dataset(dataset_name, data_dir)
        except Exception:
            print(f"[FATAL] Could not download {dataset_name}. Aborting.")
            sys.exit(1)

    # Load query subset if provided
    query_subset = None
    if args.query_subset:
        with open(args.query_subset, "r", encoding="utf-8") as f:
            query_subset = {line.strip() for line in f if line.strip()}
        print(f"[INFO] Loaded {len(query_subset)} queries from {args.query_subset}")

    encoder = MultiExitEncoder(
        model_path=args.model_path or os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=args.l10_onnx_path or os.environ.get("L10_ONNX_MODEL_PATH"),
        l12_int8_path=args.l12_int8_path,
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )

    results = []
    for exit_mode in args.exits:
        try:
            result = run_eval(
                encoder, exit_mode, dataset_path,
                split=args.split, query_subset=query_subset,
            )
            results.append(result)
        except Exception as exc:
            print(f"[WARN] {exit_mode} evaluation failed: {exc}")
            traceback.print_exc()

    if len(results) >= 2:
        print(f"\n{'=' * 60}")
        print("RETRIEVAL SUMMARY")
        print(f"{'=' * 60}")
        for key in ["ndcg@10", "recall@10", "recall@100", "map@10"]:
            parts = []
            for r in results:
                parts.append(f"{r['exit_mode']}={r[key]:.4f}")
            print(f"{key:<12}  {'  '.join(parts)}")

    os.makedirs(RECORD_DIR, exist_ok=True)
    date_str = datetime.date.today().isoformat()
    suffix = f"_{args.dataset}" if args.dataset != "nq" else ""
    out = os.path.join(RECORD_DIR, f"{date_str}{suffix}_retrieval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
