"""
End-to-end readiness run.

For each exit mode:
  1. Run N NQ-open queries through the instrumented agent.
  2. Aggregate the six readiness dimensions.
  3. Optionally compute groundedness using RAGAs Faithfulness.
  4. Score three scenarios and evaluate CI gates.
  5. Emit Pareto frontier and JSON artifacts.
"""
import argparse
import datetime
import json
import os
import sys
import time
import uuid
from dataclasses import asdict

from datasets import load_dataset
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from tqdm import tqdm


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from encoder import EXIT_L10, EXIT_L12, MultiExitEncoder  # noqa: E402
from retriever import build_retriever  # noqa: E402
from run_agent import clean_env_secret  # noqa: E402

from readiness.ci_gate import evaluate_gates, load_thresholds  # noqa: E402
from readiness.instrumented_agent import build_instrumented_agent  # noqa: E402
from readiness.metrics_collector import attach_groundedness, collect_from_run  # noqa: E402
from readiness.pareto import compute_pareto, print_pareto  # noqa: E402
from readiness.scoring import load_scenarios, score_run  # noqa: E402
from readiness.telemetry import (  # noqa: E402
    get_finished_spans,
    reset_spans,
    setup_tracer,
    spans_to_dict,
)


load_dotenv(os.path.join(ROOT, ".env"))

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs")
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def run_one_query(agent, question: str, ground_truths: list, exit_mode: str) -> dict:
    start = time.perf_counter()
    thread_id = str(uuid.uuid4())

    result = agent.invoke(
        {
            "original_question": question,
            "rewritten_question": "",
            "retrieved_docs": [],
            "relevant_docs": [],
            "generation": "",
            "rewrite_count": 0,
            "exit_mode": exit_mode,
            "retrieval_ms": 0.0,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    total_ms = (time.perf_counter() - start) * 1000

    spans = get_finished_spans()
    gen_span = next((span for span in spans if span.name == "rag.generate"), None)
    grade_span = next((span for span in spans if span.name == "rag.grade"), None)

    gen_attrs = dict(gen_span.attributes or {}) if gen_span else {}
    grade_attrs = dict(grade_span.attributes or {}) if grade_span else {}

    violations = [
        key.split("policy.", 1)[1]
        for key, value in gen_attrs.items()
        if key.startswith("policy.") and value
    ]

    docs = result.get("relevant_docs") or result.get("retrieved_docs", [])
    return {
        "question": question,
        "ground_truths": ground_truths,
        "ground_truth": ground_truths[0] if ground_truths else "",
        "answer": result.get("generation", ""),
        "contexts": [doc.page_content for doc in docs],
        "exit_mode": exit_mode,
        "total_ms": total_ms,
        "retrieval_ms": result.get("retrieval_ms", 0.0),
        "n_relevant": int(grade_attrs.get("n_relevant", len(result.get("relevant_docs", [])))),
        "n_retrieved": len(result.get("retrieved_docs", [])),
        "rewrite_count": result.get("rewrite_count", 0),
        "cost_usd": float(gen_attrs.get("cost_usd", 0.0)),
        "policy_passed": bool(gen_attrs.get("policy_passed", True)),
        "policy_n_violations": int(gen_attrs.get("policy_n_violations", 0)),
        "violations": violations,
    }


def maybe_compute_groundedness(records: list) -> float | None:
    try:
        from openai import AsyncAzureOpenAI
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness

        client = AsyncAzureOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=clean_env_secret(os.getenv("AZURE_OPENAI_API_KEY", "")),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
        evaluator_llm = llm_factory(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
            client=client,
        )
        samples = [
            SingleTurnSample(
                user_input=record["question"],
                response=record["answer"],
                retrieved_contexts=record["contexts"],
                reference=record.get("ground_truth", record.get("ground_truths", [""])[0]),
            )
            for record in records
        ]
        dataset = EvaluationDataset(samples=samples)
        result = evaluate(dataset=dataset, metrics=[Faithfulness(llm=evaluator_llm)])
        return float(result["faithfulness"])
    except Exception as exc:
        print(f"[WARN] Groundedness skipped: {exc}")
        return None


def build_runtime():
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
        max_tokens=int(os.getenv("READINESS_MAX_TOKENS", "256")),
    )
    retriever = build_retriever(
        encoder,
        top_k=int(os.getenv("TOP_K", "5")),
        milvus_uri=os.getenv("MILVUS_URI", "http://43.136.72.230:19530"),
        collection=os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    )
    agent = build_instrumented_agent(retriever, llm)
    encoder.warmup_trt_shapes()
    return agent


def load_nq_samples(n_samples: int) -> list[dict]:
    dataset = load_dataset("nq_open", split="validation")
    selected = dataset.select(range(min(n_samples, len(dataset))))
    return [
        {
            "question": item["question"],
            "ground_truths": [a for a in item["answer"] if a],
        }
        for item in selected
    ]


def run_for_exit(
    exit_mode: str,
    n_samples: int,
    scenarios_cfg: dict,
    thresholds_cfg: dict,
    eval_groundedness: bool,
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"Readiness run | exit_mode={exit_mode} | n={n_samples}")
    print(f"{'=' * 60}")

    setup_tracer(verbose=False)
    reset_spans()
    agent = build_runtime()
    samples = load_nq_samples(n_samples)

    per_query = []
    all_spans = []
    for sample in tqdm(samples, desc=f"Running [{exit_mode}]"):
        reset_spans()
        try:
            record = run_one_query(
                agent,
                sample["question"],
                sample["ground_truths"],
                exit_mode,
            )
            per_query.append(record)
            all_spans.extend(spans_to_dict(get_finished_spans()))
        except Exception as exc:
            print(f"[WARN] failed on '{sample['question'][:40]}': {exc}")

    metrics = collect_from_run(per_query)
    if eval_groundedness and per_query:
        print("Computing groundedness via RAGAs Faithfulness...")
        faithfulness = maybe_compute_groundedness(per_query)
        if faithfulness is not None:
            attach_groundedness(metrics, faithfulness)

    scores = {}
    gates = {}
    for scenario in ["cost_first", "risk_first", "sla_first"]:
        score = score_run(metrics, scenario, scenarios_cfg)
        gate = evaluate_gates(metrics, score, thresholds_cfg)
        scores[scenario] = score
        gates[scenario] = gate

    return {
        "exit_mode": exit_mode,
        "metrics": asdict(metrics),
        "scores": {key: asdict(value) for key, value in scores.items()},
        "gates": {key: asdict(value) for key, value in gates.items()},
        "per_query": per_query,
        "spans": all_spans,
    }


def print_summary(results: list) -> None:
    print(f"\n{'=' * 70}")
    print("READINESS SUMMARY")
    print(f"{'=' * 70}")

    print(
        f"\n{'metric':<22} | "
        + " | ".join(f"{result['exit_mode']:>10}" for result in results)
    )
    print("-" * 70)

    keys = [
        "workflow_success",
        "workflow_success_em",
        "policy_compliance",
        "groundedness",
        "retrieval_hit_k",
        "cost_per_task",
        "p95_latency_ms",
        "p95_latency_warm_ms",
    ]
    for key in keys:
        row = f"{key:<22} | "
        for result in results:
            value = result["metrics"].get(key)
            if value is None:
                row += f"{'N/A':>10} | "
            else:
                row += f"{value:>10.4f} | "
        print(row)

    print(
        f"\n{'scenario':<15} | "
        + " | ".join(
            f"{result['exit_mode'] + ' R':>10} | "
            f"{result['exit_mode'] + ' gate':>12}"
            for result in results
        )
    )
    print("-" * 70)
    for scenario in ["cost_first", "risk_first", "sla_first"]:
        row = f"{scenario:<15} | "
        for result in results:
            row += f"{result['scores'][scenario]['score']:>10.4f} | "
            row += f"{result['gates'][scenario]['decision']:>12} | "
        print(row)

    for scenario in ["cost_first", "risk_first", "sla_first"]:
        points = [
            {
                "label": result["exit_mode"],
                "p95_latency_ms": result["metrics"]["p95_latency_ms"],
                "readiness_score": result["scores"][scenario]["score"],
            }
            for result in results
        ]
        print_pareto(compute_pareto(points), scenario)


def write_artifacts(results: list) -> None:
    date_str = datetime.date.today().isoformat()
    out_path = os.path.join(ARTIFACT_DIR, f"{date_str}_readiness_run.json")
    spans_path = os.path.join(ARTIFACT_DIR, f"{date_str}_otel_spans.json")

    spans_dump = []
    for result in results:
        for span_record in result["spans"]:
            span_record["exit_mode_run"] = result["exit_mode"]
            spans_dump.append(span_record)

    with open(spans_path, "w", encoding="utf-8") as f:
        json.dump(spans_dump, f, ensure_ascii=False, indent=2)

    main_report = []
    for result in results:
        item = {key: value for key, value in result.items() if key != "spans"}
        item["spans_file"] = spans_path
        main_report.append(item)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(main_report, f, ensure_ascii=False, indent=2, default=str)

    print("\nArtifacts saved:")
    print(f"  Main report: {out_path}")
    print(f"  OTEL spans : {spans_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="samples per exit_mode")
    parser.add_argument(
        "--no-groundedness",
        action="store_true",
        help="skip RAGAs faithfulness to save Azure calls",
    )
    args = parser.parse_args()

    scenarios_cfg = load_scenarios(os.path.join(CONFIG_DIR, "scenarios.yaml"))
    thresholds_cfg = load_thresholds(os.path.join(CONFIG_DIR, "thresholds.yaml"))

    results = []
    for exit_mode in [EXIT_L12, EXIT_L10]:
        results.append(
            run_for_exit(
                exit_mode=exit_mode,
                n_samples=args.n,
                scenarios_cfg=scenarios_cfg,
                thresholds_cfg=thresholds_cfg,
                eval_groundedness=not args.no_groundedness,
            )
        )

    print_summary(results)
    write_artifacts(results)


if __name__ == "__main__":
    main()
