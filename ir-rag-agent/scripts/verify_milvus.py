import os

from dotenv import load_dotenv
from pymilvus import MilvusClient
import numpy as np


load_dotenv()

MILVUS_URI = os.getenv("MILVUS_URI", "http://43.136.72.230:19530")
COLLECTION = os.getenv("MILVUS_COLLECTION", "open_domain_rag")


def main() -> None:
    print(f"[INFO] Milvus URI: {MILVUS_URI}")
    print(f"[INFO] Collection: {COLLECTION}")
    client = MilvusClient(uri=MILVUS_URI)

    stats = client.get_collection_stats(COLLECTION)
    print(f"[OK] Total docs in collection: {stats['row_count']}")

    dummy_l12 = np.random.randn(1, 768).astype(np.float32)
    dummy_l12 = dummy_l12 / np.linalg.norm(dummy_l12, axis=1, keepdims=True)

    res = client.search(
        collection_name=COLLECTION,
        data=dummy_l12.tolist(),
        anns_field="vec_l12",
        limit=3,
        output_fields=["doc_id", "title", "content"],
    )
    print("[OK] L12 search works:")
    for hit in res[0]:
        print(f"  score={hit['distance']:.4f}  title={hit['entity']['title'][:60]}")

    dummy_l10 = np.random.randn(1, 768).astype(np.float32)
    dummy_l10 = dummy_l10 / np.linalg.norm(dummy_l10, axis=1, keepdims=True)

    res = client.search(
        collection_name=COLLECTION,
        data=dummy_l10.tolist(),
        anns_field="vec_l10",
        limit=3,
        output_fields=["doc_id", "title", "content"],
    )
    print("[OK] L10 search works:")
    for hit in res[0]:
        print(f"  score={hit['distance']:.4f}  title={hit['entity']['title'][:60]}")

    print("\n[ALL PASS] Milvus is ready.")


if __name__ == "__main__":
    main()
