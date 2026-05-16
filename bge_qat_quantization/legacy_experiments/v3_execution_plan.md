# BGE QAT v3 Execution Plan

This file is a runbook only. The commands below should be reviewed before execution.

## Code Added

| File | Purpose |
|---|---|
| `qat_bge_v3.py` | SmoothQuant + fine-to-coarse curriculum + MRL QAT |
| `export_bge_onnx_qdq_v3.py` | QDQ ONNX export for v2-fix and v3, default constant folding on |
| `verify_trt_int8_v3.py` | trtexec + ORT TensorRT INT8 verification with G6 layer report |
| `benchmark_int8_encoding_v3.py` | Encoding benchmark matrix for base/v2/v2-fix/v3 variants |
| `eval_hotpotqa_v3.py` | v3 ONNX TRT INT8 corpus/query encoding + HotpotQA G8 exact evaluation |
| `benchmark_mrl_retrieval_v3.py` | 256d INT8 usearch ANN + 768d rerank benchmark |

## Approved Design Constraints

| Constraint | Implemented |
|---|---|
| Do not bake INT8 weights back to BF16 as the deployment result | Yes |
| Do not report TensorRT FP16 speedup as quantization speedup | Yes |
| SmoothQuant only on Q/K/V and intermediate.dense | Yes |
| Skip attention.output.dense and layer.output.dense for SmoothQuant | Yes |
| No explicit scale nodes for non-LayerNorm-preceded layers | Yes |
| MRL loss starts in phase 2 | Yes |
| Add smoothquant-only ablation | Yes |
| Three phase learning rates | Phase 1: 1e-6, Phase 2: 7e-7, Phase 3: 5e-7 |
| Smoke test definition | 50 steps per phase |
| G4 SmoothQuant gate | P99/P50 before > 8 and after < 4; improved layers must be >= 60% of 72 Linear layers |

## Recommended Run Order

### 1. v2-fix preflight export

```powershell
$env:PYTHONIOENCODING='utf-8'
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\export_bge_onnx_qdq_v3.py `
  --qat-version v2 `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v2-int8 `
  --output F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_qdq_folded.onnx `
  --report-json F:\bge_qat\eval_cache\v2_fix_qdq_export_report.json `
  --simplify
```

### 2. v2-fix TensorRT G6 verification

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\verify_trt_int8_v3.py `
  --onnx-path F:\models\bge\bge-base-en-v1.5-qat-v2-int8\onnx\model_qdq_folded_sim.onnx `
  --report-json F:\bge_qat\eval_cache\v2_fix_trt_int8_verify.json `
  --engine-path F:\bge_qat\eval_cache\v2_fix_trt_int8.engine `
  --layer-info F:\bge_qat\eval_cache\v2_fix_trt_layer_info.json `
  --ort-cache-dir F:\bge_qat\eval_cache\v2_fix_trt_ort_cache
```

### 3. v3 smoke test

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\qat_bge_v3.py `
  --training-variant v3_full `
  --output-dir F:\models\bge\bge-base-en-v1.5-qat-v3-smoke-int8 `
  --smoke-test `
  --smoke-steps-per-phase 50 `
  --smoothquant-calib-texts 2048
```

### 4. v3 smoke QDQ export

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\export_bge_onnx_qdq_v3.py `
  --qat-version v3 `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v3-smoke-int8 `
  --output F:\models\bge\bge-base-en-v1.5-qat-v3-smoke-int8\onnx\model_qdq_folded.onnx `
  --report-json F:\bge_qat\eval_cache\v3_smoke_qdq_export_report.json `
  --simplify
```

### 5. v3 smoothquant-only ablation training

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\qat_bge_v3.py `
  --training-variant smoothquant_only `
  --output-dir F:\models\bge\bge-base-en-v1.5-qat-v3-sq-only-int8 `
  --max-steps 3000
```

### 6. Export and inspect v3 smoothquant-only

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\export_bge_onnx_qdq_v3.py `
  --qat-version v3 `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v3-sq-only-int8 `
  --output F:\models\bge\bge-base-en-v1.5-qat-v3-sq-only-int8\onnx\model_qdq_folded.onnx `
  --report-json F:\bge_qat\eval_cache\v3_sq_only_qdq_export_report.json `
  --simplify

& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\verify_trt_int8_v3.py `
  --onnx-path F:\models\bge\bge-base-en-v1.5-qat-v3-sq-only-int8\onnx\model_qdq_folded_sim.onnx `
  --report-json F:\bge_qat\eval_cache\v3_sq_only_trt_int8_verify.json `
  --engine-path F:\bge_qat\eval_cache\v3_sq_only_trt_int8.engine `
  --layer-info F:\bge_qat\eval_cache\v3_sq_only_trt_layer_info.json `
  --ort-cache-dir F:\bge_qat\eval_cache\v3_sq_only_trt_ort_cache
```

### 7. v3 core training

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\qat_bge_v3.py `
  --training-variant v3_core `
  --output-dir F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8 `
  --max-steps 5000
```

### 8. v3 core export + G6/G7 checkpoint

This is a hard decision gate. Do not continue to v3-full if core fails G6 or G7.

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\export_bge_onnx_qdq_v3.py `
  --qat-version v3 `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8 `
  --output F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8\onnx\model_qdq_folded.onnx `
  --report-json F:\bge_qat\eval_cache\v3_core_qdq_export_report.json `
  --simplify

& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\verify_trt_int8_v3.py `
  --onnx-path F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8\onnx\model_qdq_folded_sim.onnx `
  --report-json F:\bge_qat\eval_cache\v3_core_trt_int8_verify.json `
  --engine-path F:\bge_qat\eval_cache\v3_core_trt_int8.engine `
  --layer-info F:\bge_qat\eval_cache\v3_core_trt_layer_info.json `
  --ort-cache-dir F:\bge_qat\eval_cache\v3_core_trt_ort_cache

& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\benchmark_int8_encoding_v3.py `
  --modes torch_base_bf16,trt_fp16_base,v2_int8,v2_fix_int8,v3_core_int8 `
  --v3-core-onnx F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8\onnx\model_qdq_folded_sim.onnx `
  --output-json F:\bge_qat\eval_cache\v3_core_g7_encoding_benchmark.json `
  --output-md F:\bge_qat\eval_cache\v3_core_g7_encoding_benchmark.md
```

Decision gate after Step 8:

| Gate | Continue only if |
|---|---|
| G6 | `v3_core_trt_int8_verify.json` reports TensorRT build success and GEMM/MatMul INT8 usage is not PARTIAL |
| G7 | `v3_core_g7_encoding_benchmark.json` reports mean cosine >= 0.985 and P5 >= 0.970 |

### 9. v3 core HotpotQA G8 quality evaluation

Run this only after Step 8 passes. This generates the missing corpus/query memmaps and full-corpus quality metrics.

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\eval_hotpotqa_v3.py `
  --encoder onnx_trt_int8 `
  --onnx-path F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8\onnx\model_qdq_folded_sim.onnx `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v3-core-int8 `
  --tokenizer-dir F:\models\bge\bge-base-en-v1.5 `
  --cache-prefix v3_core_full `
  --max-seq-length 512 `
  --corpus-batch-size 128 `
  --query-batch-size 128 `
  --top-k 100
```

Decision gate after Step 9:

| Gate | Continue only if |
|---|---|
| G8 | NDCG@10 relative drop vs base <= 3% PASS, 3%-5% WARN, >5% STOP |

### 10. v3 full training

Run v3-full only if v3-core passes the G6/G7 checkpoint and the G8 quality gate.

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\qat_bge_v3.py `
  --training-variant v3_full `
  --output-dir F:\models\bge\bge-base-en-v1.5-qat-v3-int8 `
  --max-steps 5000
```

### 11. v3 full export + G6/G7 checkpoint

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\export_bge_onnx_qdq_v3.py `
  --qat-version v3 `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v3-int8 `
  --output F:\models\bge\bge-base-en-v1.5-qat-v3-int8\onnx\model_qdq_folded.onnx `
  --report-json F:\bge_qat\eval_cache\v3_full_qdq_export_report.json `
  --simplify

& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\verify_trt_int8_v3.py `
  --onnx-path F:\models\bge\bge-base-en-v1.5-qat-v3-int8\onnx\model_qdq_folded_sim.onnx `
  --report-json F:\bge_qat\eval_cache\v3_full_trt_int8_verify.json `
  --engine-path F:\bge_qat\eval_cache\v3_full_trt_int8.engine `
  --layer-info F:\bge_qat\eval_cache\v3_full_trt_layer_info.json `
  --ort-cache-dir F:\bge_qat\eval_cache\v3_full_trt_ort_cache

& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\benchmark_int8_encoding_v3.py `
  --modes torch_base_bf16,trt_fp16_base,v2_int8,v2_fix_int8,v3_full_int8,v3_full_fp16_ablation `
  --v3-full-onnx F:\models\bge\bge-base-en-v1.5-qat-v3-int8\onnx\model_qdq_folded_sim.onnx `
  --output-json F:\bge_qat\eval_cache\v3_full_g7_encoding_benchmark.json `
  --output-md F:\bge_qat\eval_cache\v3_full_g7_encoding_benchmark.md
```

### 12. v3 full HotpotQA G8 quality evaluation and embedding cache generation

This step creates the files consumed by the MRL retrieval benchmark:

```text
F:\bge_qat\eval_cache\v3_full_corpus_768_f16.memmap
F:\bge_qat\eval_cache\v3_full_corpus_ids.u64.memmap
F:\bge_qat\eval_cache\v3_full_corpus_meta.json
F:\bge_qat\eval_cache\v3_full_query_768_f16.memmap
F:\bge_qat\eval_cache\v3_full_query_meta.json
```

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\eval_hotpotqa_v3.py `
  --encoder onnx_trt_int8 `
  --onnx-path F:\models\bge\bge-base-en-v1.5-qat-v3-int8\onnx\model_qdq_folded_sim.onnx `
  --model-dir F:\models\bge\bge-base-en-v1.5-qat-v3-int8 `
  --tokenizer-dir F:\models\bge\bge-base-en-v1.5 `
  --cache-prefix v3_full `
  --max-seq-length 512 `
  --corpus-batch-size 128 `
  --query-batch-size 128 `
  --top-k 100
```

### 13. Final encoding benchmark matrix

Run the full speed matrix after all exports exist.

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\benchmark_int8_encoding_v3.py `
  --output-json F:\bge_qat\eval_cache\v3_int8_encoding_benchmark.json `
  --output-md F:\bge_qat\eval_cache\v3_int8_encoding_benchmark.md
```

### 14. MRL retrieval benchmark

Requires explicit usearch installation if missing. Do not replace with Chroma/fp32.

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' F:\bge_qat\benchmark_mrl_retrieval_v3.py `
  --corpus-embeddings F:\bge_qat\eval_cache\v3_full_corpus_768_f16.memmap `
  --corpus-ids F:\bge_qat\eval_cache\v3_full_corpus_ids.u64.memmap `
  --corpus-meta F:\bge_qat\eval_cache\v3_full_corpus_meta.json `
  --query-embeddings F:\bge_qat\eval_cache\v3_full_query_768_f16.memmap `
  --query-meta F:\bge_qat\eval_cache\v3_full_query_meta.json `
  --truncate-dim 256 `
  --candidate-k 1000 `
  --top-k 100
```

## Cleanup Rule

Old failed caches may be deleted only after listing exact candidates and confirming they are not referenced by the current v3 runbook. Do not delete base/v2/v3-full quality caches before the final report is written.

## Reporting Rule

Only these comparisons count as quantization speedup:

```text
v2/v3 TensorRT INT8 QDQ  vs  TensorRT FP16 base
v3 256d INT8 ANN + rerank vs 768d exact / 768d ANN baseline
```

TensorRT FP16 vs PyTorch BF16 is an engine baseline, not quantization gain.
