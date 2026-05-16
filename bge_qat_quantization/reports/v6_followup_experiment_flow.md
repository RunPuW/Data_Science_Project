# v6 Follow-up Experiments Flow

This runbook covers the two follow-up experiments requested after v6:

1. Re-run the fixed TensorRT encoding benchmark.
2. Add 768d vs 256d retrieval-quality comparisons.

The workflow is protected by a 1-hour time budget. If the pre-run estimate exceeds 60 minutes, the runner stops before launching the experiments.

## Pre-run Estimate

Use:

```powershell
& 'F:\bge_qat\run_v6_followup_experiments.ps1' -EstimateOnly -TimeBudgetMinutes 60
```

The estimate combines:

- TensorRT encoding benchmark estimate.
- Retrieval-quality estimate from `eval_v6_256d_retrieval_quality.py --estimate-only`.

Current assumptions:

- Existing v6 corpus/query G8 memmaps are reused.
- Existing `v6_hnsw_768d.index` and `v6_hnsw_256d.index` are reused.
- No HNSW index is rebuilt by default, because 5.2M-vector HNSW construction can exceed 1 hour.

## Run Both Experiments

Use:

```powershell
& 'F:\bge_qat\run_v6_followup_experiments.ps1' -TimeBudgetMinutes 60
```

Outputs:

```text
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md
F:\bge_qat\eval_cache\v6_256d_quality_report.json
F:\bge_qat\eval_cache\v6_256d_quality_report.md
F:\bge_qat\eval_cache\v6_followup_logs\
```

## Experiment 12.1: Fixed TensorRT Encoding Benchmark

Command run by the wrapper:

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' 'F:\bge_qat\benchmark_int8_encoding_v6.py' `
  --seq-len 128 `
  --output-json 'F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json' `
  --output-md 'F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md'
```

Acceptance rule:

- `onnx_trt_fp16_base` must report `TensorrtExecutionProvider`.
- `onnx_trt_int8_v6` must report `TensorrtExecutionProvider`.
- If either mode falls back to CUDA or CPU, the script fails instead of writing misleading TensorRT numbers.

## Experiment 12.2: 256d Retrieval Quality

Command run by the wrapper:

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' 'F:\bge_qat\eval_v6_256d_retrieval_quality.py' `
  --time-budget-minutes 60 `
  --output-json 'F:\bge_qat\eval_cache\v6_256d_quality_report.json' `
  --output-md 'F:\bge_qat\eval_cache\v6_256d_quality_report.md'
```

It reports:

- 768d exact quality from the existing G8 metrics by default.
- 256d exact GPU quality by truncating embeddings to the first 256 dims and renormalizing.
- 768d HNSW quality using the existing HNSW index.
- 256d HNSW quality using the existing HNSW index.

Important caveat:

- The 256d result is dimensional truncation quality, not true MRL quality.
- v6 did not train with Matryoshka loss.
- If 256d quality is good, it supports making MRL a v7 experiment.

## Stop Conditions

The workflow stops before running if:

- Estimated total runtime exceeds 60 minutes.
- Required memmaps/qrels are missing.
- TensorRT EP is unavailable for the encoding benchmark.

The workflow stops during running if:

- The global wall-clock budget is exhausted.
- A child process exceeds the remaining timeout.
- Any script exits non-zero.
