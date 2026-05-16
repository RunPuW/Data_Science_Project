# BGE QAT / INT8 Quantization Experiments

This directory contains the reproducible code, reports, plots, and lightweight
metrics for the BGE quantization experiments. It is intentionally isolated from
the existing RAG project in this repository so the RAG code is not overwritten.

## Scope

- `code/`: main training, export, evaluation, latency benchmark, and plotting
  scripts for the layer-selective mixed-precision INT8 BGE experiments and the
  L10 probe experiments.
- `legacy_experiments/`: earlier QAT baselines and reusable helpers kept for
  provenance and dependency tracing.
- `scripts/`: local data preparation, dual-exit encoding, Milvus collection
  creation, and incremental upload utilities.
- `src/`: retriever-side integration code for Milvus dual-exit retrieval.
- `reports/`: experiment summaries, deployment evidence, L10 probe reports, and
  the paper-section draft.
- `figures/`: publication-oriented plots generated from cached metrics.
- `results/`: lightweight JSON/MD metric files used by the reports and plots.

## What Is Not Included

Large generated artifacts are intentionally excluded from GitHub:

- model checkpoints: `*.safetensors`, `*.pt`, `*.pth`
- ONNX / TensorRT artifacts: `*.onnx`, `*.engine`, `*.plan`
- embedding caches and arrays: `*.memmap`, `*.npy`, `*.npz`, `*.jsonl`
- local datasets and generated Milvus upload batches

The local project path `F:\bge_qat` remains the source of truth for heavyweight
artifacts when rerunning deployment or full-corpus retrieval experiments.

## Main Experiment Names

- `Layer-Selective Mixed-Precision INT8 BGE`: the academic name for the main
  v6 model in filenames and reports.
- `probe_L10_vcr_uni`: the L10 early-exit/probe model, preserving the original
  experiment name.

## Key Results

- Original BGE reported HotpotQA NDCG@10: `0.704300`.
- Layer-selective mixed-precision INT8 BGE fake-quant HotpotQA NDCG@10:
  `0.708594`, an absolute gain of `+0.004294` over the reported baseline.
- Deployed ONNX/TensorRT INT8 HotpotQA NDCG@10: `0.707732`, an absolute gain of
  `+0.003432` over the reported baseline.
- All-layer INT8 control HotpotQA NDCG@10: `0.666410`, an absolute drop of
  `-0.037890` and a relative drop of about `-5.38%`.
- L10 INT8 latency benchmark shows the L10 INT8 path reaching about `3156`
  texts/s at batch 64 and sequence length 128 in the local benchmark.

## Suggested Starting Points

1. Read `reports/quantization_experiment_section_draft.md` for the paper-style
   experiment writeup.
2. Read `reports/v6_INT8_experiment_summary.md` for the Chinese summary.
3. Run `code/plot_v6_vs_original_bge.py` and
   `code/plot_layer_risk_assessment.py` to regenerate the core figures.
4. Use `scripts/encode_passages_dual_exit.py` and
   `upload_prepared_batches_to_milvus.py` for local encoding plus later Milvus
   ingestion.

