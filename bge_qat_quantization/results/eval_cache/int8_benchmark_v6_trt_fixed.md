# BGE INT8 QAT v6 Mixed-Precision Speed Benchmark

## Provider Checks

| Mode | Providers | TensorRT EP |
|---|---|---:|
| onnx_trt_fp16_base | `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider` | YES |
| onnx_trt_int8_v6 | `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider` | YES |

## Encoding Latency & Throughput (v6 INT8 vs TRT FP16)

| Workload | Mode | Batch | Texts/s | ms/text | P50 ms | P95 ms | **Speedup (vs TRT FP16)** |
|---|---|---:|---:|---:|---:|---:|---:|
| queries | onnx_trt_fp16_base | 1 | 259.0 | 3.861 | 3.80 | 4.57 | **1.000x** |
| queries | onnx_trt_fp16_base | 8 | 1181.0 | 0.847 | 6.81 | 8.13 | **1.000x** |
| queries | onnx_trt_int8_v6 | 1 | 226.2 | 4.421 | 4.17 | 5.39 | **0.873x** |
| queries | onnx_trt_int8_v6 | 8 | 1032.9 | 0.968 | 7.43 | 9.73 | **0.875x** |
| corpus | onnx_trt_fp16_base | 32 | 1954.9 | 0.512 | 15.63 | 19.92 | **1.000x** |
| corpus | onnx_trt_fp16_base | 64 | 2039.9 | 0.490 | 30.81 | 35.64 | **1.000x** |
| corpus | onnx_trt_int8_v6 | 32 | 1710.6 | 0.585 | 17.92 | 21.92 | **0.875x** |
| corpus | onnx_trt_int8_v6 | 64 | 1992.1 | 0.502 | 32.02 | 37.86 | **0.977x** |

## Comparison with PyTorch BF16 (Reference Only)

| Workload | Mode | Batch | Texts/s | Speedup (vs Torch) |
|---|---|---:|---:|---:|
| queries | torch_base_bf16 | 1 | 55.4 | 1.00x |
| queries | torch_base_bf16 | 8 | 388.4 | 1.00x |
| corpus | torch_base_bf16 | 32 | 976.0 | 1.00x |
| corpus | torch_base_bf16 | 64 | 1314.0 | 1.00x |
| queries | onnx_trt_int8_v6 | 1 | 226.2 | 4.08x |
| queries | onnx_trt_int8_v6 | 8 | 1032.9 | 2.66x |
| corpus | onnx_trt_int8_v6 | 32 | 1710.6 | 1.75x |
| corpus | onnx_trt_int8_v6 | 64 | 1992.1 | 1.52x |