import datetime
import json
import logging
import os
import sys

import lm_eval
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from agent.graph import build_agent  # noqa: E402
from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder  # noqa: E402
from lm_eval_wrapper import IRRAGAgentLM  # noqa: E402
from retriever import build_retriever  # noqa: E402
from run_agent import clean_env_secret  # noqa: E402


load_dotenv(os.path.join(ROOT, ".env"))
logging.basicConfig(level=logging.WARNING)

RECORD_DIR = os.path.join(os.path.dirname(__file__), "records")
N_SAMPLES = int(os.getenv("NQ_EVAL_SAMPLES", "100"))


def build_agent_lm(exit_mode: str) -> IRRAGAgentLM:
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
        max_tokens=64,
    )
    retriever = build_retriever(
        encoder,
        top_k=int(os.getenv("TOP_K", "5")),
        milvus_uri=os.getenv("MILVUS_URI", "http://43.136.72.230:19530"),
        collection=os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    )
    agent = build_agent(retriever, llm)
    return IRRAGAgentLM(agent=agent, exit_mode=exit_mode)


def extract_metrics(task_result: dict) -> dict:
    em = (
        task_result.get("exact_match,get-answer")
        or task_result.get("exact_match")
        or 0.0
    )
    f1 = (
        task_result.get("f1,get-answer")
        or task_result.get("f1")
        or 0.0
    )
    return {"exact_match": float(em), "f1": float(f1)}


def run_eval(exit_mode: str) -> dict:
    print(f"\n{'=' * 60}")
    print(f"lm-eval | exit_mode={exit_mode} | task=nq_open | n={N_SAMPLES}")
    print(f"{'=' * 60}")

    lm = build_agent_lm(exit_mode)
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=["nq_open"],
        num_fewshot=0,
        limit=N_SAMPLES,
        log_samples=False,
    )

    task_result = results["results"].get("nq_open", {})
    print(f"Raw result keys: {list(task_result.keys())}")

    m = extract_metrics(task_result)
    metrics = {
        "exit_mode": exit_mode,
        "n_samples": N_SAMPLES,
        "exact_match": m["exact_match"],
        "f1": m["f1"],
    }
    print(f"Exact Match: {metrics['exact_match']:.4f}")
    print(f"Token F1   : {metrics['f1']:.4f}")
    return metrics


def main() -> None:
    date_str = datetime.date.today().isoformat()
    os.makedirs(RECORD_DIR, exist_ok=True)

    all_metrics = []
    for exit_mode in [EXIT_L12, EXIT_L10]:
        all_metrics.append(run_eval(exit_mode))

    s12 = next(metric for metric in all_metrics if metric["exit_mode"] == "L12")
    s10 = next(metric for metric in all_metrics if metric["exit_mode"] == "L10")

    print(f"\n{'=' * 60}")
    print(f"END-TO-END SUMMARY (NQ open, 0-shot, {N_SAMPLES} samples)")
    print(f"{'=' * 60}")
    print(f"{'Metric':<15} {'L12':>8} {'L10':>8} {'Delta':>8}")
    print("-" * 44)
    for key in ["exact_match", "f1"]:
        delta = s10[key] - s12[key]
        print(f"{key:<15} {s12[key]:>8.4f} {s10[key]:>8.4f} {delta:>+8.4f}")

    print("\nRetrieval NDCG@10 from PDF:")
    print("  L12=0.6523  L10=0.4731  delta=-0.1792")
    print("End-to-end EM:")
    print(
        f"  L12={s12['exact_match']:.4f}  L10={s10['exact_match']:.4f}  "
        f"delta={s10['exact_match'] - s12['exact_match']:+.4f}"
    )

    out = os.path.join(RECORD_DIR, f"{date_str}_nq_em_f1.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
