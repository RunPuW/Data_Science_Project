# Probe L10 INT8 Latency Benchmark

## Results

| Mode | Batch | Texts/s | ms/text | P50 batch ms | P95 batch ms |
|---|---:|---:|---:|---:|---:|
| `torch_bf16_l12` | 64 | 1511.73 | 0.6615 | 41.61 | 48.83 |
| `torch_bf16_l10` | 64 | 1691.57 | 0.5912 | 37.43 | 44.04 |
| `trt_fp16_l12` | 64 | 2497.26 | 0.4004 | 25.42 | 29.05 |
| `trt_fp16_l10` | 64 | 2617.46 | 0.3820 | 24.25 | 27.36 |
| `trt_int8_l12` | 64 | 2722.11 | 0.3674 | 23.41 | 26.23 |
| `trt_int8_l10` | 64 | 2840.49 | 0.3521 | 22.42 | 25.75 |

## Speedups

- PyTorch BF16 L10 vs PyTorch BF16 L12: `1.119x`
- ORT TensorRT FP16 L10 vs FP16 L12: `1.048x`
- ORT TensorRT INT8 L12 vs FP16 L12: `1.090x`
- ORT TensorRT INT8 L10 vs FP16 L10: `1.085x`
- ORT TensorRT INT8 L10 vs PyTorch BF16 L12: `1.879x`
- ORT TensorRT INT8 L10 vs ORT TensorRT FP16 L12: `1.137x`

## Deployment Notes

- PyTorch QAT fake-quant is not counted as real INT8 speedup.
- INT8 rows use exported ONNX QDQ graphs and ORT TensorRT EP with `trt_int8_enable=True`.
- TensorRT provider registration is reported in JSON; actual tactic coverage still requires trtexec/layer inspection.
- L10 executes only the first 10 encoder layers plus `probe_head_L10`; L12 executes all 12 layers.
