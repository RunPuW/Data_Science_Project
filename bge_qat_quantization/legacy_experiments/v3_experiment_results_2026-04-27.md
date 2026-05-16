# BGE QAT v3 Experiment Results - 2026-04-27

## Guardrails

- No dequantized / restored-precision deployment result is counted as an INT8 result.
- TensorRT FP16 acceleration is reported only as an engine baseline, not as quantization gain.
- INT8 speedup is measured against `trt_fp16_base`, not against PyTorch BF16.
- `v3-full` / MRL / full HotpotQA evaluation are gated behind `v3-core` passing G6 and G7. Since G7 failed, those branches were not run.

## Executed Runs

| Run | Purpose | Status |
|---|---:|---:|
| `v2-fix` export with constant folding + onnxsim | Verify P0/P2 TRT INT8 compatibility fix | G6 PASS |
| `v3-smoke` | Verify phase switching, QDQ export, TRT build | Smoke PASS, G4 FAIL |
| `v3-smoothquant-only` | Isolate SmoothQuant contribution | G6 PASS, G7 FAIL |
| `v3-core` | SmoothQuant + fine-to-coarse curriculum, no MRL | G6 PASS, G7 FAIL |

## G4 SmoothQuant Gate

SmoothQuant was applied only to the approved LayerNorm-preceded groups:

- `attention.self.query`
- `attention.self.key`
- `attention.self.value`
- `intermediate.dense`

No explicit scale nodes were inserted for non-LayerNorm-preceded layers.

Result: G4 failed.

- Eligible Linear modules: 48 / 72
- Migrated groups: 24
- Improved layers by P99/P50 criterion: 0 / 72
- Smoke calibration ratio before SQ: median about `1.64`
- Smoke calibration ratio after SQ: median about `1.77`

Interpretation: under the current BGE-base calibration/metric, the approved LN-preceded layers did not show the assumed `P99/P50 > 8` channel-outlier profile. SmoothQuant did not produce measurable smoothing here, so no report should claim SQ was effective.

## G6 TensorRT INT8 Gate

`trtexec.exe` was not available in this environment, so TensorRT Python engine inspector was used for layer-level verification. This is a verification backend change, not a model/experiment fallback.

| Model | TRT Engine | MatMul/GEMM-like INT8 | G6 |
|---|---:|---:|---:|
| `v2-fix` | `139.95 MB` | 60 / 60 | PASS |
| `v3-smoke` | `140.12 MB` | 60 / 60 | PASS |
| `v3-smoothquant-only` | `140.01 MB` | 60 / 60 | PASS |
| `v3-core` | `140.17 MB` | 60 / 60 | PASS |

TensorRT still prints `DequantizeLinear [SCALE] has invalid precision Int8, ignored` warnings, but inspector evidence shows GEMM tactics are INT8. Those warnings are not treated as GEMM fallback evidence.

## G7 Cosine Gate

Gate: mean cosine >= `0.985`, P5 >= `0.970`.

| Model | Mean Cosine vs Base | P5 | P50 | Min | G7 |
|---|---:|---:|---:|---:|---:|
| `v2-fix INT8` | 0.9601 | 0.9463 | 0.9612 | 0.9287 | FAIL |
| `v3-smoothquant-only INT8` | 0.3406 | 0.2597 | 0.3397 | 0.1994 | FAIL |
| `v3-core INT8` | 0.3530 | 0.2714 | 0.3512 | 0.2123 | FAIL |

Decision: stop after `v3-core` G7. Do not run full HotpotQA, `v3-full`, MRL, or retrieval compression, because the embedding direction is already invalid at the small G7 gate.

## Encoding Speed

Throughput is texts/sec. Quantization speedup is `INT8 / trt_fp16_base`.

| Workload | Batch | PyTorch BF16 | TRT FP16 Base | v2-fix INT8 | v2 INT8 / TRT FP16 | v3-core INT8 | v3-core INT8 / TRT FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Query | 1 | 52.55 | 309.14 | 293.24 | 0.95x | 282.75 | 0.91x |
| Query | 8 | 367.40 | 1293.29 | 1299.30 | 1.00x | 1328.79 | 1.03x |
| Corpus | 32 | 993.82 | 2100.30 | 2162.17 | 1.03x | 2004.61 | 0.95x |
| Corpus | 64 | 1374.67 | 2458.43 | 2681.12 | 1.09x | 2347.84 | 0.96x |
| Corpus | 128 | 1527.10 | 2542.53 | 2759.14 | 1.09x | 2579.53 | 1.01x |

Interpretation:

- The large speed gain is from TensorRT FP16 versus PyTorch BF16, not from quantization.
- `v2-fix INT8` gives a modest real INT8 throughput gain on corpus batches, up to about `1.09x` versus TRT FP16, but it fails G7 quality.
- `v3-core INT8` does not produce meaningful speedup versus TRT FP16 and also fails G7 quality.

## Space

Deployment-size comparison should use TensorRT engine artifacts, not QDQ ONNX export artifacts.

| Artifact | Size | Ratio vs Base ONNX |
|---|---:|---:|
| Base ONNX `model.onnx` | 435.81 MB | 1.00x |
| Base PyTorch `model.safetensors` | 437.96 MB | 1.00x |
| QDQ ONNX export | 436.27 MB | 1.00x |
| `v2-fix` TensorRT INT8 engine | 139.95 MB | 0.32x |
| `v3-core` TensorRT INT8 engine | 140.17 MB | 0.32x |

Interpretation:

- QDQ ONNX remains about the same size as base ONNX and should not be advertised as compressed.
- TensorRT INT8 engines are about `3.1x` smaller than the base ONNX artifact.
- Because G7 fails, the smaller INT8 engines are not acceptable final retrieval encoders yet.

## Output Files

- `F:\bge_qat\eval_cache\v2_fix_trt_int8_verify.json`
- `F:\bge_qat\eval_cache\v3_sq_only_g7_encoding_benchmark.json`
- `F:\bge_qat\eval_cache\v3_core_trt_int8_verify.json`
- `F:\bge_qat\eval_cache\v3_core_g7_encoding_benchmark.json`
- `F:\bge_qat\eval_cache\v3_core_g7_encoding_benchmark.md`

## Conclusion

The P0/P2 export fix successfully solved TRT INT8 GEMM coverage: G6 passes with 60 / 60 GEMM-like layers using INT8 tactics.

The quality side failed. SmoothQuant did not improve the measured activation channel ratios, `v3-smoothquant-only` failed G7 badly, and `v3-core` also failed G7 badly. Therefore the approved gate stops the experiment before HotpotQA, `v3-full`, MRL, and retrieval compression.
