# BGE INT8 QAT v6 Mixed-Precision Speed Benchmark

## Encoding Latency & Throughput (v6 INT8 vs TRT FP16)

| Workload | Mode | Batch | Texts/s | ms/text | P50 ms | P95 ms | **Speedup (vs TRT FP16)** |
|---|---|---:|---:|---:|---:|---:|---:|
| queries | onnx_trt_fp16_base | 1 | 10.8 | 92.502 | 92.80 | 96.46 | **1.000x** |
| queries | onnx_trt_fp16_base | 8 | 12.0 | 83.284 | 666.77 | 691.95 | **1.000x** |
| queries | onnx_trt_int8_v6 | 1 | 8.2 | 122.638 | 122.81 | 128.32 | **0.754x** |
| queries | onnx_trt_int8_v6 | 8 | 12.8 | 78.212 | 622.43 | 648.68 | **1.065x** |
| corpus | onnx_trt_fp16_base | 32 | 12.1 | 82.538 | 2642.13 | 2819.11 | **1.000x** |
| corpus | onnx_trt_fp16_base | 64 | 11.9 | 84.310 | 5391.01 | 5582.07 | **1.000x** |
| corpus | onnx_trt_int8_v6 | 32 | 13.6 | 73.269 | 2320.16 | 2457.76 | **1.127x** |
| corpus | onnx_trt_int8_v6 | 64 | 13.7 | 72.880 | 4636.83 | 4816.32 | **1.157x** |

## Comparison with PyTorch BF16 (Reference Only)

| Workload | Mode | Batch | Texts/s | Speedup (vs Torch) |
|---|---|---:|---:|---:|
| queries | torch_base_bf16 | 1 | 57.0 | 1.00x |
| queries | torch_base_bf16 | 8 | 384.2 | 1.00x |
| corpus | torch_base_bf16 | 32 | 1111.0 | 1.00x |
| corpus | torch_base_bf16 | 64 | 1404.9 | 1.00x |
| queries | onnx_trt_int8_v6 | 1 | 8.2 | 0.14x |
| queries | onnx_trt_int8_v6 | 8 | 12.8 | 0.03x |
| corpus | onnx_trt_int8_v6 | 32 | 13.6 | 0.01x |
| corpus | onnx_trt_int8_v6 | 64 | 13.7 | 0.01x |