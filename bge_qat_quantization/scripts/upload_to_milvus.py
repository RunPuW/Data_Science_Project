import json
import os
import time

import numpy as np
from pymilvus import MilvusClient


MILVUS_URI = "http://localhost:19530"
COLLECTION = "open_domain_rag"
ENCODED_DIR = "data/encoded"
CHECKPOINT_FILE = "data/upload_checkpoint.txt"
BATCH_SIZE = 200
SLEEP_BETWEEN = 1.5


def truncate_varchar(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def main() -> None:
    client = MilvusClient(uri=MILVUS_URI)

    print("Loading encoded vectors...")
    vecs_l12 = np.load(os.path.join(ENCODED_DIR, "vecs_l12.npy"))
    vecs_l10 = np.load(os.path.join(ENCODED_DIR, "vecs_l10.npy"))

    with open(os.path.join(ENCODED_DIR, "meta.jsonl"), encoding="utf-8") as f:
        meta = [json.loads(line) for line in f]

    total = len(meta)
    print(f"Total records: {total}")
    print(f"L12 shape: {vecs_l12.shape}, L10 shape: {vecs_l10.shape}")

    if vecs_l12.shape[0] != total or vecs_l10.shape[0] != total:
        raise RuntimeError("Vector count does not match metadata count.")

    start_batch = 0
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            value = f.read().strip()
            start_batch = int(value) if value else 0
        print(f"[RESUME] Starting from batch {start_batch}")

    n_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

    failed = False
    for batch_idx in range(start_batch, n_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, total)

        batch_meta = meta[start:end]
        batch_l12 = vecs_l12[start:end]
        batch_l10 = vecs_l10[start:end]

        rows = []
        for i, item in enumerate(batch_meta):
            rows.append(
                {
                    "id": item["id"],
                    "doc_id": truncate_varchar(item["doc_id"], 64),
                    "title": truncate_varchar(item["title"], 512),
                    "content": truncate_varchar(item["content"], 2000),
                    "vec_l12": batch_l12[i].tolist(),
                    "vec_l10": batch_l10[i].tolist(),
                }
            )

        try:
            res = client.insert(collection_name=COLLECTION, data=rows)
            print(
                f"Batch {batch_idx + 1}/{n_batches} | rows {start}-{end - 1} | "
                f"inserted: {res['insert_count']} | total so far: {end}"
            )
        except Exception as exc:
            print(f"[ERROR] Batch {batch_idx} failed: {exc}")
            print("Upload paused. Re-run to resume from this batch.")
            failed = True
            break

        with open(CHECKPOINT_FILE, "w") as f:
            f.write(str(batch_idx + 1))

        time.sleep(SLEEP_BETWEEN)

    print("\nFlushing collection...")
    client.flush(COLLECTION)

    stats = client.get_collection_stats(COLLECTION)
    print(f"Collection stats: {stats}")

    if failed:
        raise RuntimeError("Upload stopped before all batches completed.")

    print("\nVerify with a random query...")
    test_vec = vecs_l12[0:1].tolist()
    res = client.search(
        collection_name=COLLECTION,
        data=test_vec,
        anns_field="vec_l12",
        limit=3,
        output_fields=["doc_id", "title"],
    )
    for hit in res[0]:
        print(
            f"  id={hit['id']}, score={hit['distance']:.4f}, "
            f"title={hit['entity']['title'][:60]}"
        )

    print("\nUpload complete.")


if __name__ == "__main__":
    main()
