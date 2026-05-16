import os
import uuid

from agent.graph import build_agent
from dotenv import load_dotenv
from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder
from langchain_openai import AzureChatOpenAI
from retriever import build_retriever


def clean_env_secret(value: str) -> str:
    value = value.strip()
    if value.lower().startswith("key ="):
        return value.split("=", 1)[1].strip()
    return value


def init_state(question: str, mode: str) -> dict:
    return {
        "original_question": question,
        "rewritten_question": "",
        "retrieved_docs": [],
        "relevant_docs": [],
        "generation": "",
        "rewrite_count": 0,
        "exit_mode": mode,
        "retrieval_ms": 0.0,
    }


def main() -> None:
    load_dotenv()

    encoder = MultiExitEncoder(
        model_path=os.environ["BGE_MODEL_PATH"],
        l10_onnx_path=os.environ["L10_ONNX_MODEL_PATH"],
        device=os.getenv("ENCODER_DEVICE", "cuda"),
    )

    llm = AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        api_key=clean_env_secret(os.environ["AZURE_OPENAI_API_KEY"]),
        max_tokens=1024,
    )

    retriever = build_retriever(
        encoder,
        top_k=int(os.getenv("TOP_K", "5")),
        milvus_uri=os.getenv("MILVUS_URI", "http://43.136.72.230:19530"),
        collection=os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    )
    agent = build_agent(retriever, llm)

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    exit_mode = EXIT_L12

    print("=" * 60)
    print("IR RAG Agent  |  probe_l10_qdq_int8")
    print("Commands: /l10  /l12  /info  q")
    print(f"Current exit: {exit_mode}")
    print("=" * 60)

    while True:
        user_input = input("\nQuestion: ").strip()
        if not user_input:
            continue

        if user_input == "q":
            break

        if user_input == "/l12":
            exit_mode = EXIT_L12
            print("[Switched] exit_mode = L12  (NDCG@10 baseline: 0.6523)")
            continue

        if user_input == "/l10":
            exit_mode = EXIT_L10
            print("[Switched] exit_mode = L10  (QDQ INT8 ONNX, corpus field: vec_l10)")
            continue

        if user_input == "/info":
            print(f"exit_mode : {exit_mode}")
            print(f"thread_id : {thread_id}")
            print(f"onnx_ep   : {encoder.ort_session.get_providers()}")
            continue

        result = agent.invoke(init_state(user_input, exit_mode), config=config)

        print(f"\n[Exit: {exit_mode}]  retrieval: {result['retrieval_ms']} ms")
        print(f"Rewritten : {result['rewritten_question']}")
        print(
            f"Retrieved : {len(result['retrieved_docs'])} docs  "
            f"Relevant  : {len(result['relevant_docs'])} docs  "
            f"Rewrites  : {result['rewrite_count']}"
        )

        if result["retrieved_docs"]:
            top = result["retrieved_docs"][0]
            print(
                f"Top doc   : [{top.metadata['exit_mode']}] "
                f"score={top.metadata['retrieval_score']}  "
                f"title={top.metadata['title'][:50]}"
            )

        print(f"\nAnswer:\n{result['generation']}")
        print("-" * 60)


if __name__ == "__main__":
    main()
