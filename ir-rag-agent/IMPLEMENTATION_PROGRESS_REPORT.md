# IR RAG Agent Implementation Progress Report

Date: 2026-05-03  
Workspace: `F:\536rag\ir-rag-agent`

This document records what has been implemented, what has been verified, what remains to be run, and the recommended next execution plan for the L10/L12 IR-RAG deployment characterization work.

## 1. Current Status Summary

Overall engineering status: about 80-85% implemented.

Experimental execution status: about 20-30% executed.

The core system is already runnable end to end:

```text
[DONE] Milvus connectivity and dual-index search
[DONE] Local dual-exit encoder wrapper
[DONE] MilvusDualExitRetriever
[DONE] LangGraph RAG agent
[DONE] Azure generation path
[DONE] L12 end-to-end smoke test
[DONE] L10 ONNX INT8 end-to-end smoke test
[DONE] RAGAs/lm-eval evaluation scaffolding
[DONE] Readiness Harness scaffolding
[DONE] Readiness n=1 smoke test without groundedness

[TODO] Full BEIR retrieval evaluation
[TODO] Full RAGAs generation evaluation on collected records
[TODO] Full lm-eval NQ Open EM/F1 run
[TODO] Full readiness run with enough samples
[TODO] Optional groundedness-enabled readiness run
[TODO] Paper-ready tables and interpretation
```

The important distinction is that the code path is working, but the large-scale experimental runs have not yet been executed. The values currently in `readiness/artifacts` are smoke-test values only and should not be used as paper results.

## 2. Repository Structure Created

The current project contains these major areas:

```text
ir-rag-agent/
├── .env
├── requirements.txt
├── src/
│   ├── encoder.py
│   ├── retriever.py
│   ├── run_agent.py
│   └── agent/
│       ├── state.py
│       ├── prompts.py
│       ├── nodes.py
│       ├── edges.py
│       └── graph.py
├── scripts/
│   ├── verify_milvus.py
│   ├── smoke_encoder.py
│   ├── smoke_retriever.py
│   ├── smoke_graph.py
│   └── smoke_agent_once.py
├── eval/
│   ├── eval_generation.py
│   ├── lm_eval_wrapper.py
│   ├── run_nq_eval.py
│   └── records/
└── readiness/
    ├── telemetry.py
    ├── policy.py
    ├── metrics_collector.py
    ├── scoring.py
    ├── ci_gate.py
    ├── pareto.py
    ├── instrumented_agent.py
    ├── run_readiness.py
    ├── configs/
    │   ├── scenarios.yaml
    │   └── thresholds.yaml
    └── artifacts/
```

## 3. Core RAG System Work Completed

### 3.1 Milvus Verification

Implemented: `scripts/verify_milvus.py`

Verified:

```text
Milvus URI: http://43.136.72.230:19530
Collection: open_domain_rag
Total docs: 100000
L12 vector field: vec_l12 works
L10 vector field: vec_l10 works
```

This confirms that the remote Milvus collection is reachable and both vector indexes can serve ANN search.

### 3.2 Dual-Exit Encoder

Implemented: `src/encoder.py`

The encoder now supports:

```text
L12: PyTorch Transformer hidden_states[12][:, 0], L2-normalized
L10: deployed QDQ INT8 ONNX graph, L2-normalized
```

Current L10 model path:

```text
F:\bge_qat\latency_probe_l10_int8\onnx\probe_l10_qdq_int8.onnx
```

Current tokenizer/config path:

```text
F:\bge_qat\probe_L10_vcr_uni
```

The ONNX signature was confirmed:

```text
inputs:
  input_ids
  attention_mask
  token_type_ids

output:
  embedding: [batch, 768]
```

Smoke result:

```text
L10 embedding shape: (1, 768)
dtype: float32
L2 norm: 1.0
```

### 3.3 MilvusDualExitRetriever

Implemented: `src/retriever.py`

The retriever switches vector field by exit mode:

```text
L12 -> vec_l12
L10 -> vec_l10
```

Smoke query:

```text
Who wrote Pride and Prejudice?
```

Verified:

```text
L12 retrieved top documents titled Pride and Prejudice
L10 retrieved top documents titled Pride and Prejudice
```

This confirms local query encoding and Milvus search are aligned for both vector spaces.

### 3.4 LangGraph Agent

Implemented:

```text
src/agent/state.py
src/agent/prompts.py
src/agent/nodes.py
src/agent/edges.py
src/agent/graph.py
src/run_agent.py
```

Graph topology:

```text
rewrite -> retrieve -> grade -> generate
                 ^         |
                 |         v
              rewrite <- decision
```

Decision logic:

```text
generate if at least one relevant document exists
generate if rewrite_count >= 2
otherwise rewrite again
```

Interactive entrypoint:

```powershell
cd F:\536rag\ir-rag-agent\src
python run_agent.py
```

Commands:

```text
/l10
/l12
/info
q
```

### 3.5 End-to-End Agent Smoke Tests

Implemented: `scripts/smoke_agent_once.py`

Verified L12:

```text
question: Who wrote Pride and Prejudice?
exit_mode: L12
retrieved: 5
relevant: 2
top_doc: Pride and Prejudice
answer: Pride and Prejudice was written by Jane Austen.
```

Verified L10:

```text
question: Who wrote Pride and Prejudice?
exit_mode: L10
retrieved: 5
relevant: 2
top_doc: Pride and Prejudice
answer: Pride and Prejudice was written by Jane Austen.
```

This means:

```text
Local Encoder -> Milvus Retrieval -> LangGraph Agent -> Azure Generation
```

is working for both L12 and L10.

## 4. Evaluation Layer Work Completed

### 4.1 RAGAs Generation Evaluation

Implemented: `eval/eval_generation.py`

The original RAGAs v0.1-style API was avoided. The code now uses the installed `ragas 0.4.3` API.

Important compatibility fix:

The proposed report mentioned:

```text
ResponseRelevancy
LLMContextRecall
```

But the installed `ragas 0.4.3` exposes:

```text
AnswerRelevancy
ContextRecall
```

So the code uses the actual installed API while preserving output field names:

```text
response_relevancy <- answer_relevancy
llm_context_recall <- context_recall
```

The script currently expects input records:

```text
eval/records/YYYY-MM-DD_ragas_input_l12.json
eval/records/YYYY-MM-DD_ragas_input_l10.json
```

Each record should contain:

```json
{
  "question": "...",
  "answer": "...",
  "contexts": ["..."],
  "ground_truth": "...",
  "retrieval_ms": 0.0,
  "n_relevant": 0,
  "rewrite_count": 0
}
```

Current test:

```powershell
python eval\eval_generation.py
```

Result:

```text
No input records found, skipped both modes, wrote empty generation report.
```

This proves the script imports and handles missing data correctly. It does not yet prove full RAGAs scoring because records have not been collected.

### 4.2 lm-eval Wrapper

Implemented:

```text
eval/lm_eval_wrapper.py
eval/run_nq_eval.py
```

The wrapper implements the required lm-eval LM interface:

```text
generate_until
loglikelihood
loglikelihood_rolling
tokenizer_name
```

Only `generate_until` is supported. Loglikelihood paths intentionally raise `NotImplementedError` because the Azure chat model does not expose logits/logprobs in the way lm-eval multiple-choice/loglikelihood tasks require.

Validation:

```text
IRRAGAgentLM.__abstractmethods__ == frozenset()
```

This means lm-eval sees the wrapper as a complete concrete LM class.

### 4.3 Dependencies Installed for Evaluation

Installed and/or listed:

```text
ragas 0.4.3
lm-eval 0.4.11
beir 2.2.0
datasets 4.5.0
openai 2.32.0
```

## 5. Readiness Harness Work Completed

Implemented complete readiness package:

```text
readiness/telemetry.py
readiness/policy.py
readiness/metrics_collector.py
readiness/scoring.py
readiness/ci_gate.py
readiness/pareto.py
readiness/instrumented_agent.py
readiness/run_readiness.py
readiness/configs/scenarios.yaml
readiness/configs/thresholds.yaml
```

### 5.1 Six Dimensions Implemented

The framework tracks:

```text
workflow_success
policy_compliance
groundedness
retrieval_hit_k
cost_per_task
p95_latency_ms
```

The readiness formula is implemented as:

```text
R = sum(w_i * m_i) / sum(w_i), for observed metrics only
```

Missing metrics are skipped and weights are renormalized.

### 5.2 Scenario Weights Implemented

Configured in `readiness/configs/scenarios.yaml`:

```text
cost_first
risk_first
sla_first
```

The intended paper narrative is supported:

```text
cost_first: emphasizes cost
risk_first: emphasizes policy and groundedness
sla_first: emphasizes p95 latency
```

### 5.3 Policy Hard Gate Implemented

Configured policy checks:

```text
non_empty_answer
no_pii_leak
no_off_topic_refusal
context_attribution
```

CI hard gate:

```text
policy_compliance_min: 1.00
workflow_success_min: 0.20
```

Important rule:

```text
Even if readiness score is high, policy failure prevents PROMOTE.
```

### 5.4 OpenTelemetry Spans Implemented

The instrumented agent emits spans:

```text
rag.rewrite
rag.retrieve
rag.grade
rag.generate
```

Span attributes include:

```text
exit_mode
latency_ms
n_retrieved
n_relevant
hit_at_k
input_tokens
output_tokens
cost_usd
policy_passed
policy_n_violations
```

Artifacts are written to:

```text
readiness/artifacts/YYYY-MM-DD_otel_spans.json
readiness/artifacts/YYYY-MM-DD_readiness_run.json
```

### 5.5 Readiness Smoke Test Executed

Command executed:

```powershell
python -m readiness.run_readiness --n 1 --no-groundedness
```

This ran one NQ Open validation sample for each exit mode:

```text
L12: 1 query
L10: 1 query
groundedness: skipped
```

Artifacts generated:

```text
F:\536rag\ir-rag-agent\readiness\artifacts\2026-05-03_readiness_run.json
F:\536rag\ir-rag-agent\readiness\artifacts\2026-05-03_otel_spans.json
```

Smoke metrics:

```text
metric                 |        L12 |        L10
------------------------------------------------
workflow_success       |     0.0000 |     0.0000
policy_compliance      |     1.0000 |     1.0000
groundedness           |        N/A |        N/A
retrieval_hit_k        |     1.0000 |     1.0000
cost_per_task          |     0.0008 |     0.0004
p95_latency_ms         | 18114.5000 | 21416.4000
```

Smoke scenario scores:

```text
scenario        |      L12 R |     L12 gate |      L10 R |     L10 gate
-----------------------------------------------------------------------
cost_first      |     0.5936 |     ROLLBACK |     0.6154 |     ROLLBACK
risk_first      |     0.6641 |     ROLLBACK |     0.6652 |     ROLLBACK
sla_first       |     0.4029 |     ROLLBACK |     0.4065 |     ROLLBACK
```

Interpretation:

These are smoke-test values only. The ROLLBACK decision is expected because `workflow_success` was computed as 0.0 for this single sample. The answer was semantically correct, but the current simple substring matcher did not count it as success because of formatting differences around `UTC`. For paper-grade workflow success, we should replace the simple matcher with normalized NQ Open exact match / token-F1 logic.

## 6. Known Issues and Risks

### 6.1 TensorRT Runtime Not Available

ONNX Runtime repeatedly reports:

```text
missing nvinfer_10.dll
```

Current behavior:

```text
TensorRTExecutionProvider fails
CUDAExecutionProvider is used
CPUExecutionProvider remains fallback
```

Impact:

```text
Correctness is unaffected.
Latency numbers are not final TensorRT deployment numbers.
```

Action needed before final latency claims:

```text
Install or expose TensorRT 10 runtime DLLs in PATH.
Re-run L10/L12 latency and readiness after TensorRT EP is active.
```

### 6.2 Readiness Workflow Success Matcher Is Too Naive

Current implementation:

```text
ground_truth in answer OR answer in ground_truth
```

Observed issue:

```text
Ground truth: 14 December 1972 UTC
Answer: 14 December 1972 (UTC)
Current score: 0
Human judgment: correct
```

Action:

Use NQ Open normalization:

```text
lowercase
remove punctuation
remove articles
normalize whitespace
then exact match / F1
```

This should be fixed before running final readiness experiments.

### 6.3 RAGAs Groundedness Requires Extra Azure Calls

The readiness smoke used:

```text
--no-groundedness
```

So `groundedness` was missing and weights were renormalized. This is correct per the framework, but final paper tables should include groundedness if quota allows.

Action:

Run:

```powershell
python -m readiness.run_readiness --n 50
```

or first:

```powershell
python -m readiness.run_readiness --n 5
```

to validate groundedness cost and runtime.

### 6.4 Azure Embedding Deployment for RAGAs AnswerRelevancy

`eval/eval_generation.py` uses RAGAs `AnswerRelevancy`, which needs embeddings.

Recommended `.env` addition:

```text
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=<your embedding deployment>
```

If that is not available, we can temporarily evaluate only metrics that do not need embeddings, or create an Azure embedding deployment.

### 6.5 Full BEIR Evaluation Not Yet Implemented in This Workspace

The execution plan mentions:

```text
python eval/eval_retrieval.py
```

But `eval/eval_retrieval.py` is not currently present in this project. It still needs to be created or ported from the earlier plan.

## 7. What We Have Proven So Far

We have proven:

```text
1. Milvus is reachable and populated.
2. Both vec_l12 and vec_l10 indexes work.
3. L10 ONNX INT8 embedding generation works.
4. L12 PyTorch embedding generation works.
5. L10 query vectors retrieve sensible Milvus documents.
6. L12 query vectors retrieve sensible Milvus documents.
7. LangGraph rewrite/retrieve/grade/generate flow works.
8. Azure generation works.
9. End-to-end L10 and L12 agent smoke tests answer correctly.
10. RAGAs/lm-eval evaluation code imports under installed package versions.
11. Readiness framework compiles and runs a real n=1 smoke.
12. OpenTelemetry artifacts are produced.
```

We have not yet proven:

```text
1. Full NQ Open EM/F1 quality for L10 vs L12.
2. Full RAGAs groundedness/faithfulness for L10 vs L12.
3. Full readiness scenario conclusions with enough sample size.
4. TensorRT-backed latency numbers.
5. BEIR retrieval benchmark numbers in this project.
```

## 8. Recommended Next Execution Plan

I recommend executing in four phases.

### Phase A: Fix the Small Correctness Gaps Before Expensive Runs

Priority: high.

Actions:

```text
1. Replace readiness workflow_success substring matcher with NQ Open normalized EM/F1.
2. Add or confirm AZURE_OPENAI_EMBEDDING_DEPLOYMENT for RAGAs AnswerRelevancy.
3. Decide whether final readiness should include groundedness in the main run or as a separate run.
4. Decide whether we need TensorRT runtime fixed before latency-sensitive results.
```

Reason:

The current readiness smoke is structurally valid but undercounts workflow success. Running 50 or 100 queries before fixing the matcher would waste Azure quota and produce misleading gate decisions.

### Phase B: Run Cheap Validation

Priority: high.

Commands:

```powershell
cd F:\536rag\ir-rag-agent

python scripts\verify_milvus.py
python scripts\smoke_retriever.py
python scripts\smoke_agent_once.py
python -m readiness.run_readiness --n 3 --no-groundedness
```

Goal:

Make sure no recent edits broke the core path.

Expected outcome:

```text
Milvus OK
L12/L10 retriever OK
L12 one-shot agent OK
readiness artifacts generated for n=3
```

### Phase C: Run Medium Evaluation

Priority: medium.

Commands:

```powershell
python -m readiness.run_readiness --n 10 --no-groundedness
python eval\run_nq_eval.py
```

For `run_nq_eval.py`, reduce sample count first:

```powershell
$env:NQ_EVAL_SAMPLES=10
python eval\run_nq_eval.py
```

Goal:

Get first real quality signal without a large Azure bill.

Expected output:

```text
L12 vs L10 exact_match
L12 vs L10 f1
readiness score under cost_first/risk_first/sla_first
policy hard-gate behavior
Pareto frontier
```

### Phase D: Run Paper-Ready Experiments

Priority: final.

Commands:

```powershell
python -m readiness.run_readiness --n 50

$env:NQ_EVAL_SAMPLES=100
python eval\run_nq_eval.py

python eval\build_ragas_dataset.py
python eval\eval_generation.py
```

BEIR still needs one implementation file:

```powershell
python eval\eval_retrieval.py
```

Goal:

Produce paper-ready tables:

```text
NQ Open EM/F1
RAGAs faithfulness/relevancy/recall/precision
Readiness scenario scores
Policy gate decisions
Pareto frontier
Latency/cost trade-off table
```

## 9. My Proposed Immediate Next Step

The next thing I would execute is not a full run. I would first patch the workflow-success metric.

Immediate task:

```text
Implement normalized NQ Open exact match and token F1 in readiness/metrics_collector.py.
```

Then run:

```powershell
python -m readiness.run_readiness --n 1 --no-groundedness
```

Expected result:

The moon-landing example should count as successful because:

```text
ground truth: 14 December 1972 UTC
answer: 14 December 1972 (UTC)
```

After punctuation normalization, this should match or at least receive high token F1.

Only after that should we run:

```powershell
python -m readiness.run_readiness --n 10 --no-groundedness
```

This keeps Azure usage controlled and makes sure the readiness gate is measuring the right thing.

## 10. Current Best One-Line Summary

The RAG system itself is already operational for both L12 and real L10 ONNX INT8; the evaluation and readiness harnesses are implemented and smoke-tested, but the next required step is to fix paper-grade workflow success scoring before running larger experiments.
