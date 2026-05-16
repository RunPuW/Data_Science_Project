import os
import sys

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from agent.graph import build_agent  # noqa: E402
from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder  # noqa: E402
from retriever import build_retriever  # noqa: E402
from run_agent import clean_env_secret, init_state  # noqa: E402


def main() -> None:
    load_dotenv(os.path.join(ROOT, ".env"))

    question = os.getenv("SMOKE_QUESTION", "Who wrote Pride and Prejudice?")
    exit_mode = os.getenv("SMOKE_EXIT_MODE", EXIT_L12).upper()
    if exit_mode not in (EXIT_L10, EXIT_L12):
        raise ValueError(f"SMOKE_EXIT_MODE must be {EXIT_L10} or {EXIT_L12}, got {exit_mode}")

    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )
    retriever = build_retriever(
        encoder,
        top_k=int(os.getenv("TOP_K", "5")),
        milvus_uri=os.getenv("MILVUS_URI", "http://43.136.72.230:19530"),
        collection=os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    )
    llm = AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        api_key=clean_env_secret(os.environ["AZURE_OPENAI_API_KEY"]),
        max_tokens=512,
    )
    agent = build_agent(retriever, llm)

    result = agent.invoke(
        init_state(question, exit_mode),
        config={"configurable": {"thread_id": "smoke-agent-once"}},
    )

    print(f"[OK] question={question}")
    print(f"[OK] exit_mode={exit_mode}")
    print(f"[OK] retrieval_ms={result['retrieval_ms']}")
    print(f"[OK] rewritten={result['rewritten_question']}")
    print(f"[OK] retrieved={len(result['retrieved_docs'])}")
    print(f"[OK] relevant={len(result['relevant_docs'])}")
    if result["retrieved_docs"]:
        top = result["retrieved_docs"][0]
        print(
            f"[OK] top_doc={top.metadata['title']} "
            f"score={top.metadata['retrieval_score']}"
        )
    print("[OK] answer:")
    print(result["generation"])


if __name__ == "__main__":
    main()
