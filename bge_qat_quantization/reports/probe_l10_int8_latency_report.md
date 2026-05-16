# Probe L10 True INT8 Latency Benchmark

## Setup

- Model: `probe_L10_vcr_uni`
- QAT checkpoint: `probe_l10_qat_v6_top3_1000`, skip layers `[2, 8, 9]`
- GPU: NVIDIA GeForce RTX 5080
- Runtime: PyTorch BF16 and ONNX Runtime TensorRT EP
- Shape: batch size `64`, sequence length `128`, `2048` texts
- L12 path: all 12 encoder layers, raw final CLS embedding
- L10 path: first 10 encoder layers plus frozen `probe_head_L10`

This benchmark separates three effects:

1. Early-exit gain: L10 vs L12 under the same precision/runtime.
2. Quantization gain: INT8 vs FP16 under the same exit/runtime.
3. Combined deployment gain: TensorRT INT8 L10 vs PyTorch BF16 L12 or TensorRT FP16 L12.

PyTorch fake-quant is **not** counted as real INT8 speedup. INT8 rows use exported ONNX QDQ graphs and ORT TensorRT EP with `trt_int8_enable=True`.

## ONNX Export Check

| Graph | Nodes | QuantizeLinear | DequantizeLinear |
|---|---:|---:|---:|
| FP16/L12 ONNX | 982 | 0 | 0 |
| FP16/L10 ONNX | 826 | 0 | 0 |
| QDQ INT8/L12 ONNX | 1375 | 108 | 108 |
| QDQ INT8/L10 ONNX | 1131 | 84 | 84 |

The L10 INT8 graph has fewer nodes and fewer QDQ pairs because it exits before layers 10 and 11.

## Cache-Warm Benchmark Results

These are the final numbers after TensorRT engine cache was already built. The first run is preserved separately as `latency_probe_l10_int8/probe_l10_int8_latency_results_first.json`.

| Mode | Batch | Texts/s | ms/text | P50 batch ms | P95 batch ms |
|---|---:|---:|---:|---:|---:|
| `torch_bf16_l12` | 64 | 1523.83 | 0.6562 | 41.24 | 48.79 |
| `torch_bf16_l10` | 64 | 1723.16 | 0.5803 | 36.88 | 40.77 |
| `trt_fp16_l12` | 64 | 2656.33 | 0.3765 | 23.92 | 27.13 |
| `trt_fp16_l10` | 64 | 2862.02 | 0.3494 | 22.36 | 24.69 |
| `trt_int8_l12` | 64 | 2992.31 | 0.3342 | 21.18 | 23.63 |
| `trt_int8_l10` | 64 | 3156.37 | 0.3168 | 20.18 | 21.57 |

## Speedup Breakdown

| Comparison | Speedup | Meaning |
|---|---:|---|
| PyTorch BF16 L10 vs PyTorch BF16 L12 | 1.131x | Early-exit gain in PyTorch |
| TensorRT FP16 L10 vs TensorRT FP16 L12 | 1.077x | Early-exit gain after TensorRT optimization |
| TensorRT INT8 L12 vs TensorRT FP16 L12 | 1.126x | INT8 net gain at final exit |
| TensorRT INT8 L10 vs TensorRT FP16 L10 | 1.103x | INT8 net gain at L10 exit |
| TensorRT INT8 L10 vs TensorRT FP16 L12 | 1.188x | Combined early-exit + INT8 gain in the same deployment runtime |
| TensorRT INT8 L10 vs PyTorch BF16 L12 | 2.071x | End-to-end deployment gain vs PyTorch baseline |

## Interpretation

The theoretical early-exit compute saving from 12 layers to 10 layers is `2/12 = 16.7%`, corresponding to an ideal `1.20x` speedup if all layers had equal cost and no fixed overhead. The measured early-exit gain is lower:

- PyTorch BF16: `1.131x`
- TensorRT FP16: `1.077x`

This is expected because embedding models include non-layer overhead such as input handling, embeddings, LayerNorm, pooling/normalization, kernel launch overhead, and TensorRT graph optimizations that reduce the marginal cost of the skipped layers.

The true INT8 deployment gain is modest but real in this benchmark:

- L12 INT8 over L12 FP16: `1.126x`
- L10 INT8 over L10 FP16: `1.103x`

The strongest fair deployment comparison is `TensorRT INT8 L10` vs `TensorRT FP16 L12`: `1.188x`. This isolates the practical gain of using both early exit and INT8 inside the same TensorRT/ONNX deployment family.

The largest number, `2.071x`, compares `TensorRT INT8 L10` against `PyTorch BF16 L12`. That is a useful deployment number, but it combines three effects: PyTorch-to-TensorRT acceleration, early exit, and INT8 quantization. It should not be described as pure quantization speedup.

## Evidence Boundary

- TensorRT EP was registered for all ONNX sessions, with CUDA and CPU EP available as fallbacks.
- The INT8 models are true exported ONNX QDQ graphs, not PyTorch fake-quant forward passes.
- This benchmark uses TensorRT engine cache warm-up; timing excludes ONNX export and engine build.
- Actual per-layer TensorRT tactic coverage is still not fully proven without `trtexec --dumpLayerInfo` or equivalent layer/tactic inspection. Therefore the safe wording is: the QDQ INT8 TensorRT deployment path runs faster than the FP16 TensorRT path in this benchmark, but final kernel-level INT8 coverage remains a deployment-audit limitation.

