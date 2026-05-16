"""
Encode SciFact BEIR corpus with probe model (L12 + L10), upload to Milvus.

SciFact: 5183 docs, 301 test queries, scientific fact-checking domain.
Labels: SUPPORT / CONTRADICT (from query metadata).

Usage:
    python experiments/prep_scifact_milvus.py
    python experiments/prep_scifact_milvus.py --batch_size 64
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from tqdm import tqdm
from pymilvus import MilvusClient, DataType

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from encoder import EXIT_L12, EXIT_L10, MultiExitEncoder
from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

MILVUS_URI = os.getenv("MILVUS_URI", "http://43.136.72.230:19530")
TARGET_COLLECTION = "open_domain_rag_scifact"
DIM = 768
SCIFACT_DIR = os.path.join(os.path.dirname(ROOT), "scifact")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def load_scifact_corpus() -> list:
    """Load SciFact corpus from BEIR format."""
    corpus_path = os.path.join(SCIFACT_DIR, "corpus.jsonl")
    passages = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = (doc.get("title", "") + " " + doc.get("text", "")).strip()
            if not text or len(text) < 20:
                continue
            passages.append({
                "doc_id": doc["_id"],
                "title": doc.get("title", "").encode("utf-8")[:255].decode("utf-8", errors="ignore"),
                "content": text.encode("utf-8")[:1999].decode("utf-8", errors="ignore"),
            })
    print(f"Loaded {len(passages)} docs from SciFact corpus")
    return passages


def load_scifact_queries() -> list:
    """Load SciFact test queries with gold labels from metadata.

    Returns list of dicts with qid, question, ground_truths (SUPPORT/CONTRADICT).
    """
    queries_path = os.path.join(SCIFACT_DIR, "queries.jsonl")
    qrels_path = os.path.join(SCIFACT_DIR, "qrels", "test.tsv")

    # Load qrels (test split)
    test_qids = set()
    qrels = {}  # qid -> set of doc_ids
    with open(qrels_path, "r", encoding="utf-8") as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, doc_id, score = parts[0], parts[1], int(parts[2])
                if score > 0:
                    test_qids.add(qid)
                    qrels.setdefault(qid, set()).add(doc_id)

    # Load queries with metadata (labels)
    queries = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            qid = q["_id"]
            if qid not in test_qids:
                continue
            queries[qid] = {
                "qid": qid,
                "question": q["text"],
                "metadata": q.get("metadata", {}),
            }

    # Extract gold labels from metadata
    samples = []
    for qid, qdata in queries.items():
        meta = qdata["metadata"]
        if not meta:
            # No metadata = no gold label, skip
            continue

        # Metadata format: {doc_id: [{sentences: [...], label: "SUPPORT/CONTRADICT"}]}
        # Use the first label found
        gold_label = None
        for doc_id, entries in meta.items():
            if entries and isinstance(entries, list):
                gold_label = entries[0].get("label")
                if gold_label:
                    break

        if not gold_label:
            continue

        samples.append({
            "qid": qdata["qid"],
            "question": qdata["question"],
            "ground_truths": [gold_label],
            "task_type": "fact_checking",
        })

    print(f"Loaded {len(samples)} SciFact test queries with gold labels")
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--skip_l10", action="store_true")
    parser.add_argument("--skip_encode", action="store_true", help="Reuse saved .npy vectors")
    args = parser.parse_args()

    # Step 1: Load corpus
    passages = load_scifact_corpus()
    texts = [p["content"] for p in passages]

    l12_path = os.path.join(DATA_DIR, "scifact_l12.npy")
    l10_path = os.path.join(DATA_DIR, "scifact_l10.npy")

    if args.skip_encode and os.path.exists(l12_path):
        print("Loading saved vectors...")
        vecs_l12 = np.load(l12_path)
        vecs_l10 = np.load(l10_path) if os.path.exists(l10_path) and not args.skip_l10 else None
    else:
        # Step 2: Encode with probe model
        print("\n=== Encoding with probe model ===")
        encoder = MultiExitEncoder(
            model_path=os.environ["BGE_MODEL_PATH"],
            l10_onnx_path=os.environ.get("L10_ONNX_MODEL_PATH"),
            device=os.getenv("ENCODER_DEVICE", "cuda"),
        )

        print("Encoding L12...")
        vecs_l12 = encoder.encode(texts, exit_mode=EXIT_L12, batch_size=args.batch_size, show_progress_bar=True)

        vecs_l10 = None
        if not args.skip_l10:
            print("Encoding L10...")
            vecs_l10 = encoder.encode(texts, exit_mode=EXIT_L10, batch_size=args.batch_size, show_progress_bar=True)

        # Step 3: Save intermediate
        np.save(l12_path, vecs_l12)
        if vecs_l10 is not None:
            np.save(l10_path, vecs_l10)

    meta_path = os.path.join(DATA_DIR, "scifact_meta.jsonl")
    with open(meta_path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Save test queries with labels
    samples = load_scifact_queries()
    queries_path = os.path.join(DATA_DIR, "scifact_test_queries.json")
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(samples)} test queries to {queries_path}")

    # Step 4: Create Milvus collection
    print(f"\n=== Creating Milvus collection: {TARGET_COLLECTION} ===")
    client = MilvusClient(uri=MILVUS_URI)
    if client.has_collection(TARGET_COLLECTION):
        print(f"Dropping existing collection: {TARGET_COLLECTION}")
        client.drop_collection(TARGET_COLLECTION)

    schema = client.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("title", DataType.VARCHAR, max_length=256)
    schema.add_field("content", DataType.VARCHAR, max_length=2000)
    schema.add_field("vec_l12", DataType.FLOAT_VECTOR, dim=DIM)
    if vecs_l10 is not None:
        schema.add_field("vec_l10", DataType.FLOAT_VECTOR, dim=DIM)

    idx = client.prepare_index_params()
    idx.add_index("vec_l12", index_type="FLAT", metric_type="IP")
    if vecs_l10 is not None:
        idx.add_index("vec_l10", index_type="FLAT", metric_type="IP")
    client.create_collection(TARGET_COLLECTION, schema=schema, index_params=idx)

    print("Uploading to Milvus...")
    BATCH = 200
    for s in tqdm(range(0, len(passages), BATCH)):
        rows = []
        for i in range(s, min(s + BATCH, len(passages))):
            row = {
                "id": i,
                "doc_id": passages[i]["doc_id"][:64],
                "title": passages[i]["title"][:256],
                "content": passages[i]["content"][:2000],
                "vec_l12": vecs_l12[i].tolist(),
            }
            if vecs_l10 is not None:
                row["vec_l10"] = vecs_l10[i].tolist()
            rows.append(row)
        client.insert(TARGET_COLLECTION, data=rows)
        time.sleep(1.5)

    client.flush(TARGET_COLLECTION)
    stats = client.get_collection_stats(TARGET_COLLECTION)
    print(f"Done. Collection: {TARGET_COLLECTION}")
    print(f"Stats: {stats}")


if __name__ == "__main__":
    main()
