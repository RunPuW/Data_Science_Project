"""
Encode TriviaQA RC corpus and upload to a new Milvus collection.

Extracts evidence wikipedia paragraphs from TriviaQA RC dataset,
chunks them, encodes with BGE L12 + L10, and uploads to Milvus.

Usage:
    python experiments/prep_triviaqa_milvus.py
    python experiments/prep_triviaqa_milvus.py --max_passages 80000
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from pymilvus import MilvusClient, DataType

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder
from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

MILVUS_URI = os.getenv("MILVUS_URI", "http://43.136.72.230:19530")
COLLECTION = "open_domain_rag_triviaqa"
DIM = 768
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def build_corpus(max_passages: int = 80000) -> list[dict]:
    """Extract and chunk evidence passages from TriviaQA RC."""
    ds = load_dataset("trivia_qa", "rc.wikipedia", split="train")
    seen = set()
    passages = []
    for item in ds:
        for ev in item.get("entity_pages", {}).get("wiki_context", []):
            if not ev or len(ev) < 100:
                continue
            for i in range(0, len(ev), 350):
                chunk = ev[i:i + 450]
                if len(chunk) < 100:
                    continue
                key = chunk[:100]
                if key in seen:
                    continue
                seen.add(key)
                passages.append({
                    "doc_id": f"trivia_{len(passages)}",
                    "title": "",
                    "content": chunk,
                })
                if len(passages) >= max_passages:
                    return passages
    return passages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_passages", type=int, default=80000)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    print("Building TriviaQA corpus...")
    passages = build_corpus(args.max_passages)
    print(f"Got {len(passages)} passages")

    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )

    texts = [p["content"] for p in passages]

    print("Encoding L12...")
    vecs_l12 = encoder.encode(texts, exit_mode=EXIT_L12, batch_size=args.batch_size, show_progress_bar=True)
    print("Encoding L10...")
    vecs_l10 = encoder.encode(texts, exit_mode=EXIT_L10, batch_size=args.batch_size, show_progress_bar=True)

    # Save intermediate files
    np.save(os.path.join(DATA_DIR, "triviaqa_l12.npy"), vecs_l12)
    np.save(os.path.join(DATA_DIR, "triviaqa_l10.npy"), vecs_l10)
    meta_path = os.path.join(DATA_DIR, "triviaqa_meta.jsonl")
    with open(meta_path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Saved vectors + metadata to {DATA_DIR}/")

    # Create Milvus collection
    client = MilvusClient(uri=MILVUS_URI)
    if client.has_collection(COLLECTION):
        print(f"Dropping existing collection: {COLLECTION}")
        client.drop_collection(COLLECTION)

    schema = client.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("title", DataType.VARCHAR, max_length=256)
    schema.add_field("content", DataType.VARCHAR, max_length=2000)
    schema.add_field("vec_l12", DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field("vec_l10", DataType.FLOAT_VECTOR, dim=DIM)

    idx = client.prepare_index_params()
    idx.add_index("vec_l12", index_type="FLAT", metric_type="IP")
    idx.add_index("vec_l10", index_type="FLAT", metric_type="IP")
    client.create_collection(COLLECTION, schema=schema, index_params=idx)

    print("Uploading to Milvus...")
    BATCH = 200
    for s in tqdm(range(0, len(passages), BATCH)):
        rows = []
        for i in range(s, min(s + BATCH, len(passages))):
            rows.append({
                "id": i,
                "doc_id": passages[i]["doc_id"][:64],
                "title": passages[i]["title"][:256],
                "content": passages[i]["content"][:2000],
                "vec_l12": vecs_l12[i].tolist(),
                "vec_l10": vecs_l10[i].tolist(),
            })
        client.insert(COLLECTION, data=rows)
        time.sleep(1.5)

    client.flush(COLLECTION)
    stats = client.get_collection_stats(COLLECTION)
    print(f"Done. Collection: {COLLECTION}")
    print(f"Stats: {stats}")


if __name__ == "__main__":
    main()
