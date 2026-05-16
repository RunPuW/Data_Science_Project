# v6-core Paper Claims and Boundaries

Generated: 2026-04-29

This file freezes the paper-facing claim language for v6-core.

## Main Claim

English version:

We show that full-model INT8 QAT is insufficient for preserving BGE retrieval embeddings. Through layer sensitivity analysis, we identify layers 2, 8, and 9 as quantization-sensitive and preserve them in FP16/BF16 while quantizing the remaining layers with TRT-compatible QDQ INT8 QAT. The resulting v6-core model preserves full HotpotQA retrieval quality after ONNX/TensorRT INT8 deployment, with only 0.12% relative NDCG@10 degradation compared with the PyTorch fakequant model. Deployment benchmarks show small INT8-over-FP16 speedups in batched TensorRT settings, while actual INT8 tactic coverage remains a limitation due to missing trtexec layer dump and remaining QDQ scale precision warnings.

Chinese version:

v6 的核心贡献不是宣称全场景 INT8 加速，而是发现 BGE 检索模型存在层级量化敏感性，并通过保护第 2、8、9 层来保持检索质量；同时证明 ONNX/TensorRT INT8 部署后的完整 HotpotQA 质量几乎不掉。但由于当前环境缺少 trtexec layer dump，且 TensorRT 构建仍有 QDQ scale precision warning，实际 INT8 tactic 覆盖率还不能写成完全证明。

## One-Sentence Contribution

v6-core is a layer-selective mixed-precision QAT method for BGE-style retrieval encoders: it quantizes most transformer Linear/GEMM layers with TRT-compatible QDQ INT8 while protecting a small set of quantization-sensitive layers, preserving full-corpus retrieval quality after ONNX/TensorRT deployment.

## Contribution Bullets

1. Diagnose why full-model TRT-compatible INT8 QAT damages BGE retrieval embeddings.

2. Identify layers 2, 8, and 9 as quantization-sensitive through layer sensitivity analysis.

3. Propose layer-selective mixed-precision QAT: keep layers 2/8/9 in FP16/BF16 and quantize the remaining target Linear/GEMM layers with QDQ INT8.

4. Validate quality on full 5.2M HotpotQA retrieval after ONNX/TensorRT INT8 deployment at seq512.

5. Audit deployment behavior with TensorRT provider checks, Python inspector precision tags, fixed-cache latency benchmarks, and explicit limitation language around missing trtexec tactic evidence.

6. Analyze 256d direct truncation as a retrieval-system tradeoff, showing speed/space gains but too much quality loss without Matryoshka training.

## Safe Abstract Wording

Quantization-aware training for retrieval encoders is more fragile than standard classification-style deployment because small embedding-direction errors can reorder nearest-neighbor rankings. In our BGE-base case study, full-model INT8 QAT with TensorRT-compatible QDQ nodes fails to preserve embedding geometry even with teacher-anchored and hidden-state distillation. We introduce a layer-selective mixed-precision QAT strategy based on layer sensitivity analysis: layers 2, 8, and 9 are kept in FP16/BF16, while the remaining target Linear/GEMM layers are quantized with INT8 QDQ. On full HotpotQA retrieval with 5.2M passages, the deployed ONNX/TensorRT INT8 model achieves NDCG@10 0.7077 versus 0.7086 for the PyTorch fakequant model, a relative drop of only 0.12%. Fixed-cache TensorRT benchmarks show small INT8-over-FP16 speedups for batched workloads. We also report deployment limitations: TensorRT inspector precision labels do not prove actual runtime tactics, and QDQ scale precision warnings require trtexec layer dumps for final tactic-level confirmation.

## Experiment Narrative

### 1. Failure Path

Full-model per-tensor activation INT8 is the wrong default for BGE retrieval embeddings. v4 teacher-anchored output distillation stalls around Mini-G7 cosine 0.96950-0.97107, and v5 hidden-state distillation stalls at 0.97032. This shows the failure is not just a weak loss or missing intermediate supervision.

### 2. Layer Sensitivity

Layer sensitivity analysis indicates that a small subset of transformer layers dominates quantization risk. v6 therefore protects layers 2/8/9 and quantizes the rest. This is the methodological hinge of the paper.

### 3. v6-core Quality

v6 reaches Mini-G7 cosine 0.98346. Although it does not cross the original proxy threshold 0.985, full HotpotQA evaluation confirms that the proxy was stricter than necessary for retrieval quality: PyTorch fakequant achieves NDCG@10 0.708594.

### 4. Deployment Quality

The deployed ONNX QDQ TensorRT INT8 model achieves NDCG@10 0.707732 on the same full HotpotQA seq512 setup. This closes the key evidence gap: training-time fakequant quality survives deployment.

### 5. Deployment Audit

The fixed-cache TensorRT benchmark should be presented as a deployment audit, not as an unconditional speed claim. TRT INT8 is slightly faster than TRT FP16 for batched corpus/query workloads, but query batch 1 is slower. Python inspector shows high INT8 precision-tag coverage, but invalid precision warnings and missing trtexec mean actual tactic coverage remains a limitation.

### 6. Retrieval System Analysis

Direct 256d truncation yields about 1.96x exact-search speedup, 2.46x HNSW speedup, and 2.55x smaller HNSW index, but NDCG@10 drops about 10-12%. This motivates Matryoshka prefix training as future work; it is not a v6-core result.

## Result Tables to Use

### Training and Full HotpotQA Quality

| Model / branch | Mini-G7 cosine | HotpotQA NDCG@10 | Comment |
|---|---:|---:|---|
| v4 teacher-anchored full INT8 | 0.96950 | not formal | failed |
| v4 low-NCE continuation | 0.97107 | not formal | failed |
| v5 hidden distillation full INT8 | 0.97032 | not formal | failed |
| v6-core PyTorch fakequant | 0.98346 | 0.708594 | final training quality |
| v6-core ONNX/TRT INT8 | export/deploy | 0.707732 | final deployment quality |

### Deployment Quality Delta

| Comparison | NDCG@10 delta | Relative delta | Verdict |
|---|---:|---:|---|
| ONNX/TRT INT8 seq512 vs PyTorch fakequant seq512 | -0.000862 | -0.12% | quality preserved |

### TensorRT Encoding Speed

| Workload | Batch | INT8 vs FP16 | Verdict |
|---|---:|---:|---|
| query | 1 | 0.951x | slower |
| query | 8 | 1.056x | small speedup |
| corpus | 32 | 1.054x | small speedup |
| corpus | 64 | 1.123x | best observed INT8-over-FP16 speedup |

### 256d System Analysis

| Comparison | Speed gain | Space gain | NDCG@10 effect |
|---|---:|---:|---:|
| exact 256d vs exact 768d | 1.96x | not applicable | -10.0% |
| HNSW 256d vs HNSW 768d | 2.46x | 2.55x smaller | -11.7% |

## Claims We Can Write Strongly

- v6 ONNX QDQ TensorRT INT8 deployment runs on full HotpotQA.
- ONNX/TensorRT INT8 full-corpus retrieval quality is almost identical to PyTorch v6 fakequant at seq512.
- Layer-selective mixed precision protects retrieval quality much better than previous full INT8 attempts.
- Python TensorRT inspector reports high INT8 precision-tag coverage for target MatMul/Gemm layers.
- Fixed-cache batched TensorRT benchmark shows small INT8-over-FP16 encoding speedups.
- 256d direct truncation gives retrieval speed and space benefits but quality drops too much to count as final low-dimensional deployment.

## Claims We Must Keep Conservative

- Do not say actual INT8 tactic coverage is fully proven.
- Do not say TensorRT inspector precision labels equal runtime tactics.
- Do not say PyTorch BF16 -> TensorRT INT8 is isolated quantization speedup.
- Do not use candidate-corpus smoke as formal retrieval quality.
- Do not say v6-core solved high-quality 256d retrieval.
- Do not call 256d truncation MRL training.

## Recommended Paper Structure

1. Introduction

2. Background: BGE retrieval, QAT, QDQ TensorRT

3. Problem: full INT8 damages retrieval embedding geometry

4. Method: layer sensitivity analysis and layer-selective mixed-precision QAT

5. Experiments

5.1 v4/v5 failure path

5.2 Layer sensitivity and v6 design

5.3 PyTorch fakequant HotpotQA quality

5.4 ONNX/TensorRT deployment quality

5.5 TensorRT encoding benchmark and deployment limitation

5.6 256d retrieval system analysis

6. Discussion

7. Limitations and future work

## Placement Guidance

Put 12.1 in a section called Deployment Audit, not in a generic speed benchmark section.

Put 256d in System Analysis or Future Work Motivation, not in the main v6-core quantization method section.

Put candidate-corpus smoke only in appendix or internal logs, not the formal results table.
