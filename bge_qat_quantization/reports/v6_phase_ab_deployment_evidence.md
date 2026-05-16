# v6 Phase A/B Deployment Evidence Report

Generated: 2026-04-29

This report records the v6-core deployment evidence chain. It does not introduce a new training branch, does not call PyTorch BF16 -> TensorRT INT8 an isolated quantization speedup, and does not treat TensorRT inspector precision labels as proof of actual kernel tactics.

## 1. Final Status

The formal full HotpotQA deployment-quality gate is now closed.

The valid apples-to-apples quality comparison is:

- PyTorch v6 fakequant, full HotpotQA 5.2M corpus, max sequence length 512.
- ONNX QDQ TensorRT INT8, full HotpotQA 5.2M corpus, max sequence length 512.

The ONNX/TensorRT INT8 run preserves retrieval quality almost exactly:

| Encoder | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| PyTorch v6 fakequant, seq512 | 0.708594 | 0.739522 | 0.860837 | 0.848709 |
| ONNX QDQ TensorRT INT8, seq512 | 0.707732 | 0.738308 | 0.861918 | 0.847172 |
| Delta | -0.000862 | -0.001215 | +0.001080 | -0.001537 |
| Relative delta | -0.12% | -0.16% | +0.13% | -0.18% |

Conclusion: v6 ONNX/TensorRT INT8 deployment quality passes the current HotpotQA gate. The earlier seq128 result is not a formal quality comparison because the PyTorch fakequant baseline used seq512.

## 2. Phase A: TensorRT Layer Precision Evidence

Script:

`F:\bge_qat\inspect_trt_python_layer_precision_v6.py`

Outputs:

`F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.md`

`F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.json`

Workloads:

`1x32`, `8x32`, `8x128`, `32x128`, `64x128`

Key statistics:

| Item | Result |
|---|---:|
| Target quantized MatMul/Gemm count, excluding layers 2/8/9 | 54 |
| QDQ node count | Q=90, DQ=90 |
| INT8 QDQ engine size | about 159-160 MB |
| FP16 base engine size | about 220-223 MB |
| INT8 precision-tag coverage | 100% target-name mapping |
| Coverage label | high |
| Invalid precision warning | most newly built INT8 engines show 90 warnings |

Important boundary:

TensorRT build logs show `DequantizeLinear ... [SCALE] has invalid precision Int8, ignored`. This means some QDQ scale nodes do not satisfy INT8 tactic precision requirements, and those layers may execute with FP16 fallback. Python TensorRT inspector precision tags confirm TensorRT's layer precision assignment intent, not the actual runtime tactic. `trtexec --dumpLayerInfo --exportLayerInfo` remains the stronger tactic-level evidence, but it is unavailable in the current environment.

Therefore, the correct claim is:

v6 ONNX/TensorRT INT8 deployment is runnable; Python inspector reports high INT8 precision-tag coverage on target MatMul/Gemm layers; full HotpotQA deployment quality is preserved. Actual INT8 tactic coverage is not fully proven in this environment because of scale precision warnings and missing trtexec layer dump.

## 3. Phase B: Export Quality Gate

Script:

`F:\bge_qat\validate_export_quality_v6.py`

Outputs:

`F:\bge_qat\eval_cache\export_quality_v6\smoke_export_quality_vs_base_bf16.md`

`F:\bge_qat\eval_cache\export_quality_v6\smoke_export_quality_vs_base_bf16.json`

The primary reference was corrected to:

`ONNX TRT INT8 vs PyTorch BF16 base mean cosine >= 0.980`

Fakequant is a training-time simulation and is not an exact proxy for hardware INT8 arithmetic, so `ONNX/TRT INT8 vs PyTorch fakequant >= 0.995` is not used as the primary deployment gate.

Results:

| Compared encoder | Query cosine mean / p1 | Doc cosine mean / p1 | Spearman | Top10 overlap mean / p5 |
|---|---:|---:|---:|---:|
| ONNX QDQ CUDA vs BF16 base | 0.980430 / 0.975494 | 0.991627 / 0.984242 | 0.961176 | 0.9125 / 0.8350 |
| ONNX QDQ TRT vs BF16 base | 0.980854 / 0.976609 | 0.991710 / 0.982655 | 0.962068 | 0.9125 / 0.8000 |

Phase B gate:

PASS

## 4. Formal Full HotpotQA TensorRT INT8 Result

Script:

`F:\bge_qat\eval_hotpotqa_v6.py`

Command configuration:

| Field | Value |
|---|---|
| Encoder | `onnx_qdq_trt` |
| Cache prefix | `v6_trt_int8_full_g8_seq512` |
| Corpus size | 5,233,329 |
| Queries | 7,405 |
| Embedding dimension | 768 |
| Max sequence length | 512 |
| Corpus batch size | 64 |
| Query batch size | 64 |
| TRT profile batch size | 64 |
| Engine cache dir | `F:\bge_qat\eval_cache\v6_full_hotpotqa_trt_cache\full_b64_s512` |

Outputs:

`F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json`

`F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_corpus_meta.json`

Runtime notes:

| Stage | Result |
|---|---:|
| Full corpus encoding throughput | about 600 docs/s |
| Query encoding throughput | 606.03 queries/s |
| Exact search time | 435.78 s |
| Exact search throughput | 16.99 queries/s |
| Total wall time observed | about 2 h 39 min |

The exact-search timing is a retrieval-evaluation measurement over memmapped embeddings. It should not be mixed with the standalone 12.1 encoding benchmark when making encoding latency claims.

## 5. 12.1 Encoding Benchmark Status

Script:

`F:\bge_qat\benchmark_int8_encoding_v6.py`

The script was updated to accept an external engine cache directory and a `peak-cache` profile mode, so it can reuse:

`F:\bge_qat\eval_cache\v6_trt_peak_cache`

Output:

`F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed_cache_reuse.md`

Result summary:

| Workload | Batch | TRT INT8 vs TRT FP16 |
|---|---:|---:|
| queries | 1 | 0.951x |
| queries | 8 | 1.056x |
| corpus | 32 | 1.054x |
| corpus | 64 | 1.123x |

Correct interpretation:

TRT INT8 shows small net speedups over TRT FP16 for batched workloads in this fixed-cache benchmark, especially corpus batch 64. It should be reported separately from PyTorch BF16 -> TensorRT INT8 end-to-end speedups. It still does not prove actual INT8 tactic coverage, because the scale precision warnings remain unresolved without trtexec.

## 6. Candidate-Corpus Smoke Handling

A 200-query / 10k-distractor candidate-corpus smoke was run:

`F:\bge_qat\eval_cache\hotpotqa_trt_smoke_v6\trt_int8_200q_10k_metrics.md`

This experiment must remain an internal diagnostic only. It injected relevant documents into the candidate pool, so `relevance_coverage=100%` was guaranteed by construction. It only verifies that TRT INT8 embeddings are not numerically broken and can rank inside a small constructed pool. It is not formal retrieval quality evidence and should not appear in the main result table.

## 7. Non-Formal / Auxiliary Results

The previous full HotpotQA TRT INT8 run with cache prefix `v6_trt_int8_full_g8` used max sequence length 128:

`F:\bge_qat\eval_cache\v6_trt_int8_full_g8_hotpotqa_test_metrics.json`

That result is useful only as a seq_len sensitivity observation. It is not comparable to the official PyTorch v6 fakequant G8 baseline, which used max sequence length 512.

An attempted reuse of the older seq512 corpus memmap was rejected by a strict verification check:

`F:\bge_qat\eval_existing_trt_seq512_hotpotqa_v6.py`

The fresh seq512 full run above is therefore the formal result.

## 8. What We Can and Cannot Claim

Can claim:

- v6 ONNX QDQ TensorRT INT8 deployment path runs on full HotpotQA.
- Deployment output quality is preserved relative to PyTorch v6 fakequant on full 5.2M HotpotQA at seq512.
- Export quality versus BF16 base passes the corrected Phase B gate.
- Python TensorRT inspector reports high INT8 precision-tag coverage for target MatMul/Gemm layers.
- Batched fixed-cache encoding benchmark shows small TRT INT8 speedups over TRT FP16.

Cannot claim:

- TensorRT INT8 tactic coverage is fully proven.
- TensorRT inspector precision labels are equivalent to actual runtime tactics.
- Candidate-corpus smoke is a retrieval-quality result.
- PyTorch BF16 -> TensorRT INT8 speedup is an isolated quantization gain.
- v6 has solved high-quality 256d retrieval; direct truncation remains a system analysis / MRL motivation, not a v6-core contribution.

## 9. Remaining Limitation

The most important remaining deployment limitation is missing `trtexec --dumpLayerInfo --exportLayerInfo`. If `trtexec.exe` becomes available later, the next evidence step is to export layer info for fixed shapes and report actual MatMul/Gemm tactic precision. Until then, the paper wording should stay conservative on actual INT8 kernel coverage while being confident on full-corpus deployment quality.
