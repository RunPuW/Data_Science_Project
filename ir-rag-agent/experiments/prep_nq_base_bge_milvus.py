"""
Encode NQ BEIR corpus with base BGE and v6 INT8, upload to Milvus.

CRITICAL: Reuses the same 200K passage doc_ids as the existing open_domain_rag
collection to ensure cross-backbone comparability.

Three vector fields:
  vec_l12      - base BGE L12 (FP32 PyTorch)
  vec_l10_raw  - base BGE L10 raw hidden_states (FP32 PyTorch)
  vec_l12_int8 - v6 quantized L12 (INT8 ONNX)

Usage:
    python experiments/prep_nq_base_bge_milvus.py
    python experiments/prep_nq_base_bge_milvus.py --max_passages 200000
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

from encoder import EXIT_L12, EXIT_L10_RAW, EXIT_L12_INT8, MultiExitEncoder
from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))

MILVUS_URI = os.getenv("MILVUS_URI", "http://43.136.72.230:19530")
SOURCE_COLLECTION = os.getenv("MILVUS_COLLECTION", "open_domain_rag")
TARGET_COLLECTION = "open_domain_rag_base_bge"
DIM = 768
BEIR_DIR = os.path.join(ROOT, "data", "beir", "nq")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Paths
BASE_BGE_PATH = r"F:\models\bge\bge-base-en-v1.5"
V6_ONNX_PATH = r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq_sim.onnx"
DOC_ID_CACHE = os.path.join(DATA_DIR, "nq_open_doc_ids.json")


def get_existing_doc_ids() -> list:
    """Get doc_ids from existing Milvus collection to ensure same 200K passages."""
    # Try cache first
    if os.path.exists(DOC_ID_CACHE):
        with open(DOC_ID_CACHE, "r") as f:
            doc_ids = json.load(f)
        print(f"Loaded {len(doc_ids)} doc_ids from cache: {DOC_ID_CACHE}")
        return doc_ids

    # Query existing collection
    print(f"Querying doc_ids from existing collection: {SOURCE_COLLECTION}")
    client = MilvusClient(uri=MILVUS_URI)
    client.load_collection(SOURCE_COLLECTION)

    # Query all doc_ids using pagination
    all_doc_ids = []
    offset = 0
    page_size = 10000
    while True:
        results = client.query(
            collection_name=SOURCE_COLLECTION,
            filter="",
            output_fields=["doc_id"],
            limit=page_size,
            offset=offset,
        )
        if not results:
            break
        all_doc_ids.extend([r["doc_id"] for r in results])
        offset += page_size
        print(f"  Fetched {len(all_doc_ids)} doc_ids so far...")

    # Cache for future use
    with open(DOC_ID_CACHE, "w") as f:
        json.dump(all_doc_ids, f)
    print(f"Cached {len(all_doc_ids)} doc_ids to {DOC_ID_CACHE}")
    return all_doc_ids


def load_corpus_by_doc_ids(doc_ids: list) -> list:
    """Load raw text from BEIR NQ corpus for given doc_ids."""
    doc_id_set = set(doc_ids)
    corpus_path = os.path.join(BEIR_DIR, "corpus.jsonl")

    print(f"Loading {len(doc_id_set)} docs from BEIR NQ corpus...")
    passages = []
    found = 0
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Scanning corpus"):
            doc = json.loads(line)
            if doc["_id"] not in doc_id_set:
                continue
            text = (doc.get("title", "") + " " + doc.get("text", "")).strip()
            if not text or len(text) < 50:
                continue
            passages.append({
                "doc_id": doc["_id"],
                "title": doc.get("title", ""),
                "content": text.encode("utf-8")[:1999].decode("utf-8", errors="ignore"),
            })
            found += 1
            if found >= len(doc_id_set):
                break

    print(f"Found {len(passages)} / {len(doc_id_set)} docs in corpus")
    return passages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_passages", type=int, default=200000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--skip_v6", action="store_true", help="Skip v6 INT8 encoding")
    args = parser.parse_args()

    # Step 1: Get doc_ids from existing collection
    doc_ids = get_existing_doc_ids()
    if len(doc_ids) > args.max_passages:
        doc_ids = doc_ids[:args.max_passages]
        print(f"Truncated to {args.max_passages} passages")

    # Step 2: Load raw text
    passages = load_corpus_by_doc_ids(doc_ids)
    texts = [p["content"] for p in passages]

    # Step 3: Encode with base BGE
    print("\n=== Encoding with base BGE ===")
    encoder_base = MultiExitEncoder(
        model_path=BASE_BGE_PATH,
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )

    print("Encoding L12 (base BGE)...")
    vecs_l12 = encoder_base.encode(texts, exit_mode=EXIT_L12, batch_size=args.batch_size, show_progress_bar=True)

    print("Encoding L10_RAW (base BGE)...")
    vecs_l10_raw = encoder_base.encode(texts, exit_mode=EXIT_L10_RAW, batch_size=args.batch_size, show_progress_bar=True)

    # Step 4: Encode with v6 INT8
    vecs_l12_int8 = None
    if not args.skip_v6:
        print("\n=== Encoding with v6 INT8 ===")
        encoder_v6 = MultiExitEncoder(
            model_path=BASE_BGE_PATH,  # tokenizer from base BGE
            l12_int8_path=V6_ONNX_PATH,
            device=os.getenv("ENCODER_DEVICE", "cuda"),
        )
        print("Encoding L12_INT8 (v6)...")
        vecs_l12_int8 = encoder_v6.encode(texts, exit_mode=EXIT_L12_INT8, batch_size=args.batch_size, show_progress_bar=True)

    # Step 5: Save intermediate files
    np.save(os.path.join(DATA_DIR, "nq_base_bge_l12.npy"), vecs_l12)
    np.save(os.path.join(DATA_DIR, "nq_base_bge_l10_raw.npy"), vecs_l10_raw)
    if vecs_l12_int8 is not None:
        np.save(os.path.join(DATA_DIR, "nq_base_bge_l12_int8.npy"), vecs_l12_int8)
    meta_path = os.path.join(DATA_DIR, "nq_base_bge_meta.jsonl")
    with open(meta_path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Saved vectors + metadata to {DATA_DIR}/")

    # Step 6: Create Milvus collection and insert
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
    schema.add_field("vec_l10_raw", DataType.FLOAT_VECTOR, dim=DIM)
    if vecs_l12_int8 is not None:
        schema.add_field("vec_l12_int8", DataType.FLOAT_VECTOR, dim=DIM)

    idx = client.prepare_index_params()
    idx.add_index("vec_l12", index_type="FLAT", metric_type="IP")
    idx.add_index("vec_l10_raw", index_type="FLAT", metric_type="IP")
    if vecs_l12_int8 is not None:
        idx.add_index("vec_l12_int8", index_type="FLAT", metric_type="IP")
    client.create_collection(TARGET_COLLECTION, schema=schema, index_params=idx)

    print("Uploading to Milvus...")
    BATCH = 200
    for s in tqdm(range(0, len(passages), BATCH)):
        rows = []
        for i in range(s, min(s + BATCH, len(passages))):
            row = {
                "id": i,
                "doc_id": passages[i]["doc_id"][:64],
                "title": passages[i]["title"].encode("utf-8")[:255].decode("utf-8", errors="ignore"),
                "content": passages[i]["content"].encode("utf-8")[:1999].decode("utf-8", errors="ignore"),
                "vec_l12": vecs_l12[i].tolist(),
                "vec_l10_raw": vecs_l10_raw[i].tolist(),
            }
            if vecs_l12_int8 is not None:
                row["vec_l12_int8"] = vecs_l12_int8[i].tolist()
            rows.append(row)
        client.insert(TARGET_COLLECTION, data=rows)
        time.sleep(1.5)

    client.flush(TARGET_COLLECTION)
    stats = client.get_collection_stats(TARGET_COLLECTION)
    print(f"Done. Collection: {TARGET_COLLECTION}")
    print(f"Stats: {stats}")


if __name__ == "__main__":
    main()
