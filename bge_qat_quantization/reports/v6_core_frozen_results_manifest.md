# v6-core Frozen Result Manifest

Generated: 2026-04-29

Purpose: freeze the final v6-core evidence set so later reports do not mix incompatible files or overclaim unsupported conclusions.

## 0. Reporting Rules

Use this manifest as the source of truth for v6-core.

Do not mix seq128 and seq512 results.

Do not report PyTorch BF16 -> TensorRT INT8 as isolated quantization speedup. Isolated quantization speedup must compare TensorRT INT8 against TensorRT FP16 under the same benchmark path.

Do not use candidate-corpus smoke as a formal retrieval-quality result.

Do not describe 256d direct truncation as trained Matryoshka Representation Learning. v6-core has no Matryoshka loss.

Do not treat TensorRT Python inspector precision labels as proof of runtime INT8 tactics.

## A. Training / Quality

| Item | Status | Key result | Formal role | Source |
|---|---|---:|---|---|
| v4 teacher-anchored full INT8 QAT | Failed | Mini-G7 cosine 0.96950 at 1000 steps | Failure baseline | `F:\bge_qat\walkthrough.md`, `F:\bge_qat\v6_final_report.md` |
| v4 low-NCE continuation | Failed | Mini-G7 cosine 0.97107 at 2000 steps | Failure baseline | `F:\bge_qat\walkthrough.md`, `F:\bge_qat\v6_final_report.md` |
| v5 layer-wise hidden distillation | Failed | Mini-G7 cosine 0.97032 at 1000 steps | Failure baseline | `F:\bge_qat\walkthrough.md`, `F:\bge_qat\v6_final_report.md` |
| v6 mixed precision, skip layers 2/8/9 | Final v6-core | Mini-G7 cosine 0.98346 at 5000 steps | Method result | `F:\bge_qat\v6_final_report.md` |
| PyTorch v6 fakequant full HotpotQA seq512 | Formal quality baseline | NDCG@10 0.708594 | Training/eval quality baseline | `F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json` |

Formal PyTorch v6 fakequant HotpotQA seq512 metrics:

| Metric | Value |
|---|---:|
| NDCG@10 | 0.7085935325 |
| NDCG@100 | 0.7395224307 |
| Recall@100 | 0.8608372721 |
| MRR | 0.8487094692 |
| Queries | 7405 |
| Corpus size | 5,233,329 |
| Max sequence length | 512 |

## B. Deployment Quality

Formal deployment-quality result:

| Encoder | NDCG@10 | NDCG@100 | Recall@100 | MRR | Source |
|---|---:|---:|---:|---:|---|
| PyTorch v6 fakequant, seq512 | 0.708594 | 0.739522 | 0.860837 | 0.848709 | `F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json` |
| ONNX QDQ TensorRT INT8, seq512 | 0.707732 | 0.738308 | 0.861918 | 0.847172 | `F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json` |
| Delta | -0.000862 | -0.001215 | +0.001080 | -0.001537 | computed |
| Relative delta | -0.12% | -0.16% | +0.13% | -0.18% | computed |

Formal deployment-quality conclusion:

v6 ONNX QDQ TensorRT INT8 preserves full-corpus HotpotQA retrieval quality at seq512 relative to the PyTorch v6 fakequant model.

Files to use:

- `F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json`
- `F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_corpus_meta.json`
- `F:\bge_qat\v6_phase_ab_deployment_evidence.md`

Files not to use as formal deployment quality:

- `F:\bge_qat\eval_cache\v6_trt_int8_full_g8_hotpotqa_test_metrics.json`: seq128 auxiliary result only.
- `F:\bge_qat\eval_cache\hotpotqa_trt_smoke_v6\trt_int8_200q_10k_metrics.md`: candidate-corpus smoke only.
- `F:\bge_qat\eval_cache\v6_trt_int8_smoke_1k_hotpotqa_test_metrics.json`: smoke only.

## C. Deployment Diagnostics

TensorRT Python inspector evidence:

| Item | Result | Source |
|---|---:|---|
| Target quantized MatMul/Gemm count, excluding layers 2/8/9 | 54 | `F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.json` |
| QDQ nodes | Q=90, DQ=90 | same |
| INT8 precision-tag coverage | 100% target-name mapping | same |
| Coverage label | high | same |
| INT8 QDQ engine size | about 159-160 MB | same |
| FP16 base engine size | about 220-223 MB | same |
| Invalid precision warnings | 90 on most newly built INT8 engines | same |

Correct diagnostic wording:

TensorRT build logs show `DequantizeLinear ... [SCALE] has invalid precision Int8, ignored`. This means some QDQ scale nodes do not satisfy INT8 tactic precision requirements, and those layers may execute with FP16 fallback. Python TensorRT inspector precision tags confirm TensorRT layer precision assignment intent, not actual runtime tactic selection.

Limitation:

`trtexec --dumpLayerInfo --exportLayerInfo` is unavailable in the current environment. Actual INT8 tactic coverage is therefore not fully proven.

## D. Encoding Speed

Formal encoding benchmark file:

`F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed_cache_reuse.md`

Use this table for isolated TensorRT INT8 vs TensorRT FP16 encoding speed.

| Workload | Batch | TRT FP16 texts/s | TRT INT8 texts/s | INT8 vs FP16 |
|---|---:|---:|---:|---:|
| queries | 1 | 243.4 | 231.6 | 0.951x |
| queries | 8 | 1085.3 | 1146.2 | 1.056x |
| corpus | 32 | 1650.3 | 1740.2 | 1.054x |
| corpus | 64 | 1865.1 | 2093.9 | 1.123x |

Safe conclusion:

Fixed-cache TensorRT benchmark shows small INT8-over-FP16 encoding speedups for batched workloads, especially corpus batch 64. Query batch 1 is slower. This should be framed as a deployment audit result, not as a blanket claim that v6 always accelerates inference.

Reference-only PyTorch BF16 comparison:

PyTorch BF16 -> TensorRT INT8 can be reported as deployment-path speedup, but not as isolated quantization speedup.

## E. Retrieval System Analysis

Formal 768d vs 256d analysis file:

`F:\bge_qat\eval_cache\v6_256d_quality_report.md`

| Method | Dim | Search seconds | QPS | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_gpu | 768 | 2.61 | 2834.6 | 0.70860 | 0.73953 | 0.86084 | 0.84873 |
| exact_gpu | 256 | 1.34 | 5546.2 | 0.63753 | 0.67092 | 0.80385 | 0.78469 |
| hnsw_existing_index | 768 | 7.22 | 1026.2 | 0.59021 | 0.61604 | 0.71263 | 0.72755 |
| hnsw_existing_index | 256 | 2.93 | 2528.7 | 0.52140 | 0.54764 | 0.64801 | 0.65742 |

Speed and space:

| Comparison | Result |
|---|---:|
| exact 256d vs exact 768d | 1.96x faster |
| HNSW 256d vs HNSW 768d | 2.46x faster |
| 768d HNSW index | 8.82 GB |
| 256d HNSW index | 3.46 GB |
| 256d index size ratio | 39.2% |
| 256d index shrink factor | 2.55x smaller |

Quality drop:

| Comparison | NDCG@10 drop | NDCG@100 drop | Recall@100 drop | MRR drop |
|---|---:|---:|---:|---:|
| exact 256d vs 768d | -0.07108 (-10.0%) | -0.06862 (-9.3%) | -0.05699 (-6.6%) | -0.06404 (-7.5%) |
| HNSW 256d vs 768d | -0.06881 (-11.7%) | -0.06840 (-11.1%) | -0.06462 (-9.1%) | -0.07013 (-9.6%) |

Safe conclusion:

Direct 256d truncation provides clear speed and index-size benefits, but quality drops by about 9-12%. This is evidence that Matryoshka-style prefix training would be useful later, not evidence that v6-core already solved high-quality 256d retrieval.

## Final v6-core Claim Boundary

Strong claims allowed:

- Full-model INT8 QAT fails to preserve BGE retrieval embedding geometry in the v4/v5 track.
- Layer sensitivity analysis identified layers 2, 8, and 9 as quantization-sensitive.
- v6-core protects layers 2/8/9 in FP16/BF16 and quantizes the remaining target layers with TRT-compatible QDQ INT8 QAT.
- v6-core preserves full HotpotQA retrieval quality after ONNX/TensorRT INT8 deployment at seq512.
- Deployment benchmarks show small INT8-over-FP16 speedups in batched TensorRT settings.
- 256d direct truncation gives speed and storage gains but loses too much quality to count as final low-dimensional deployment.

Claims not allowed:

- Actual TensorRT INT8 tactic coverage is fully proven.
- TensorRT inspector precision labels equal runtime tactics.
- PyTorch BF16 -> TensorRT INT8 is isolated quantization gain.
- Candidate-corpus smoke is formal retrieval quality.
- v6-core trained or solved MRL.
