import argparse
import datetime
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import AsyncAzureOpenAI
from openai import AzureOpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD_DIR = os.path.join(os.path.dirname(__file__), "records")

load_dotenv(os.path.join(ROOT, ".env"))


def clean_env_secret(value: str) -> str:
    value = value.strip()
    if value.lower().startswith("key ="):
        return value.split("=", 1)[1].strip()
    return value


def build_evaluator_llm():
    """
    RAGAs v0.2+ requires an explicit evaluator LLM.
    RAGAs v0.4 deprecates LangchainLLMWrapper in favor of llm_factory().
    """
    client = AsyncAzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=clean_env_secret(os.getenv("AZURE_OPENAI_API_KEY", "")),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )
    return llm_factory(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        client=client,
    )


def build_evaluator_embeddings():
    """
    RAGAs 0.4.3 AnswerRelevancy requires an embedding model.
    Set AZURE_OPENAI_EMBEDDING_DEPLOYMENT when the Azure embedding deployment
    name differs from the default below.
    """
    client = AzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=clean_env_secret(os.getenv("AZURE_OPENAI_API_KEY", "")),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )
    return embedding_factory(
        provider="openai",
        model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        client=client,
    )


def build_eval_dataset(records: list[dict[str, Any]]) -> EvaluationDataset:
    """
    RAGAs v0.2+ uses EvaluationDataset + SingleTurnSample.
    RAGAs v0.3+ renamed ground_truth/ground_truths to reference and contexts
    to retrieved_contexts.
    """
    samples = []
    for record in records:
        samples.append(
            SingleTurnSample(
                user_input=record["question"],
                response=record["answer"],
                retrieved_contexts=record["contexts"],
                reference=record["ground_truth"],
            )
        )
    return EvaluationDataset(samples=samples)


def metric_value(result, key: str) -> float:
    value = result[key]
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def metric_value_any(result, keys: list[str]) -> float:
    for key in keys:
        try:
            return metric_value(result, key)
        except (KeyError, TypeError):
            continue
    raise KeyError(f"None of these metric keys were found: {keys}")


def run_ragas_eval(records: list[dict[str, Any]], exit_mode: str) -> dict[str, Any]:
    print(f"\nRAGAs v0.2+ evaluation | exit_mode={exit_mode} | n={len(records)}")
    if not records:
        raise ValueError("No records to evaluate.")

    evaluator_llm = build_evaluator_llm()
    evaluator_embeddings = build_evaluator_embeddings()
    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextRecall(llm=evaluator_llm),
        ContextPrecision(llm=evaluator_llm),
    ]

    dataset = build_eval_dataset(records)
    result = evaluate(dataset=dataset, metrics=metrics)

    scores = {
        "exit_mode": exit_mode,
        "n_samples": len(records),
        "faithfulness": metric_value(result, "faithfulness"),
        "response_relevancy": metric_value_any(result, ["response_relevancy", "answer_relevancy"]),
        "llm_context_recall": metric_value_any(result, ["llm_context_recall", "context_recall"]),
        "context_precision": metric_value(result, "context_precision"),
        "avg_retrieval_ms": sum(record["retrieval_ms"] for record in records) / len(records),
        "avg_n_relevant": sum(record["n_relevant"] for record in records) / len(records),
        "avg_rewrite_count": sum(record["rewrite_count"] for record in records) / len(records),
    }

    print(f"Faithfulness       : {scores['faithfulness']:.4f}")
    print(f"Response Relevancy : {scores['response_relevancy']:.4f}")
    print(f"LLM Context Recall : {scores['llm_context_recall']:.4f}")
    print(f"Context Precision  : {scores['context_precision']:.4f}")
    print(f"Avg retrieval ms   : {scores['avg_retrieval_ms']:.1f}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=datetime.date.today().isoformat())
    args = parser.parse_args()

    all_scores = []
    for exit_mode in ["L12", "L10"]:
        path = os.path.join(
            RECORD_DIR,
            f"{args.date}_ragas_input_{exit_mode.lower()}.json",
        )
        if not os.path.exists(path):
            print(f"[SKIP] {path} not found")
            continue
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        all_scores.append(run_ragas_eval(records, exit_mode))

    if len(all_scores) == 2:
        print(f"\n{'=' * 60}")
        print("GENERATION SUMMARY (L12 vs L10)")
        print(f"{'=' * 60}")
        s12 = next(score for score in all_scores if score["exit_mode"] == "L12")
        s10 = next(score for score in all_scores if score["exit_mode"] == "L10")
        for key in [
            "faithfulness",
            "response_relevancy",
            "llm_context_recall",
            "context_precision",
        ]:
            delta = s10[key] - s12[key]
            print(f"{key:<25} L12={s12[key]:.4f}  L10={s10[key]:.4f}  delta={delta:+.4f}")

    os.makedirs(RECORD_DIR, exist_ok=True)
    out = os.path.join(RECORD_DIR, f"{args.date}_generation.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_scores, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
