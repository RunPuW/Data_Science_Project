# BGE INT8 QAT v6 Mixed-Precision Speed Benchmark

## Provider Checks

| Mode | Providers | TensorRT EP |
|---|---|---:|
| onnx_trt_fp16_base | `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider` | YES |
| onnx_trt_int8_v6 | `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider` | YES |

## Encoding Latency & Throughput (v6 INT8 vs TRT FP16)

| Workload | Mode | Batch | Texts/s | ms/text | P50 ms | P95 ms | **Speedup (vs TRT FP16)** |
|---|---|---:|---:|---:|---:|---:|---:|
| queries | onnx_trt_fp16_base | 1 | 243.4 | 4.108 | 4.01 | 4.89 | **1.000x** |
| queries | onnx_trt_fp16_base | 8 | 1085.3 | 0.921 | 7.37 | 8.82 | **1.000x** |
| queries | onnx_trt_int8_v6 | 1 | 231.6 | 4.318 | 4.25 | 5.04 | **0.951x** |
| queries | onnx_trt_int8_v6 | 8 | 1146.2 | 0.872 | 6.88 | 7.91 | **1.056x** |
| corpus | onnx_trt_fp16_base | 32 | 1650.3 | 0.606 | 18.99 | 23.58 | **1.000x** |
| corpus | onnx_trt_fp16_base | 64 | 1865.1 | 0.536 | 33.50 | 40.84 | **1.000x** |
| corpus | onnx_trt_int8_v6 | 32 | 1740.2 | 0.575 | 17.86 | 23.14 | **1.054x** |
| corpus | onnx_trt_int8_v6 | 64 | 2093.9 | 0.478 | 30.28 | 33.03 | **1.123x** |

## Comparison with PyTorch BF16 (Reference Only)

| Workload | Mode | Batch | Texts/s | Speedup (vs Torch) |
|---|---|---:|---:|---:|
| queries | torch_base_bf16 | 1 | 50.7 | 1.00x |
| queries | torch_base_bf16 | 8 | 358.9 | 1.00x |
| corpus | torch_base_bf16 | 32 | 1069.8 | 1.00x |
| corpus | torch_base_bf16 | 64 | 1306.4 | 1.00x |
| queries | onnx_trt_int8_v6 | 1 | 231.6 | 4.57x |
| queries | onnx_trt_int8_v6 | 8 | 1146.2 | 3.19x |
| corpus | onnx_trt_int8_v6 | 32 | 1740.2 | 1.63x |
| corpus | onnx_trt_int8_v6 | 64 | 2093.9 | 1.60x |