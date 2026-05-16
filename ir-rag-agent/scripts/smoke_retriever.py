import os
import sys

from dotenv import load_dotenv


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder  # noqa: E402
from retriever import build_retriever  # noqa: E402


def print_hits(mode: str, docs) -> None:
    print(f"\n[OK] {mode} retrieved {len(docs)} docs")
    for idx, doc in enumerate(docs, start=1):
        print(
            f"  {idx}. score={doc.metadata['retrieval_score']} "
            f"title={doc.metadata['title'][:80]}"
        )


def main() -> None:
    load_dotenv(os.path.join(ROOT, ".env"))
    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )
    retriever = build_retriever(
        encoder,
        top_k=3,
        milvus_uri=os.getenv("MILVUS_URI", "http://43.136.72.230:19530"),
        collection=os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    )

    query = "Who wrote Pride and Prejudice?"
    for mode in (EXIT_L12, EXIT_L10):
        retriever.switch_to(mode)
        print_hits(mode, retriever.invoke(query))


if __name__ == "__main__":
    main()
