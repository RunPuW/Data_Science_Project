# BGE-base-en-v1.5 INT8 QAT v6 Final Report

## Executive Summary

v6 abandons SmoothQuant and full-model INT8. The successful idea is **layer-selective mixed precision**: keep the quantization-sensitive transformer layers `2, 8, 9` in FP16/BF16, and quantize the remaining 9 layers with TRT-compatible QDQ INT8.

This is the first branch in the project that produced a usable quality result on full HotpotQA:

| Metric | v6 Mixed-Precision QAT |
|---|---:|
| Mini-G7 cosine at step 5000 | 0.98346 |
| HotpotQA NDCG@10 | 0.70859 |
| HotpotQA NDCG@100 | 0.73952 |
| HotpotQA Recall@100 | 0.86084 |
| HotpotQA MRR | 0.84871 |

Important nuance: v6 still does not reach the original proxy target `G7 >= 0.985`, but full HotpotQA retrieval quality passes against the fine-tuned teacher baseline used in the v4-v6 track.

## Method

v6 uses `SKIP_QUANT_LAYERS = {2, 8, 9}`.

- Layers `2, 8, 9`: left as normal `nn.Linear`, executed in FP16/BF16 under mixed precision.
- Remaining 9 transformer layers: replaced with `TRTQATLinear`.
- Activation fake quantization: per-tensor symmetric INT8.
- Weight fake quantization: per-channel symmetric INT8, `ch_axis=0`.
- Export target: ONNX QDQ graph for TensorRT EP.

Training keeps the v4 teacher-anchored setup:

- `lambda_nce = 0.5`
- `lambda_emb = 2.5`
- `lambda_sim = 1.0`
- `base_lr = 5e-7`
- `min_lr = 1e-7`
- `observer_freeze_step = 500`
- embeddings are frozen

## Why This Worked

v4 and v5 showed that the main problem was not only learning-rate drift:

| Branch | Best Mini-G7 Cosine | Result |
---|---:|---|
| v4 teacher-anchored QAT | 0.96950 at 1000 steps | Failed |
| v4 low-NCE continuation | 0.97107 at 2000 steps | Failed |
| v5 layer-wise hidden distillation | 0.97032 at 1000 steps | Failed |
| v6 mixed precision | 0.98346 at 5000 steps | Usable after G8 |

The layer sensitivity scan indicated that layers `2, 8, 9` carry disproportionate quantization risk. v6 therefore avoids spending more training trying to force those fragile layers into INT8, and instead quantizes the layers that tolerate it.

## Quality Evidence

Full HotpotQA evaluation used the PyTorch v6 fake-quant encoder:

```json
{
  "NDCG@10": 0.7085935325421004,
  "NDCG@100": 0.7395224307195681,
  "Recall@100": 0.8608372721134369,
  "MRR": 0.8487094692256624,
  "queries": 7405
}
```

The cached evidence is here:

- `F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json`
- `F:\bge_qat\eval_cache\v6_mixed_5000_g8_corpus_768_f16.memmap`
- `F:\bge_qat\eval_cache\v6_mixed_5000_g8_query_768_f16.memmap`

## Speed Evidence

The old `int8_benchmark_v6.json/md` files should not be used for final TensorRT claims, because the benchmark script had an invalid ORT TensorRT option and silently fell back to CPU. The script has now been fixed to reject non-TensorRT fallback results.

The valid synthetic TensorRT peak benchmark is:

- `F:\bge_qat\eval_cache\v6_trt_peak_cache\peak_results.json`

Selected peak points:

| Batch | Seq | FP16 Texts/s | INT8 Texts/s | INT8 / FP16 |
|---:|---:|---:|---:|---:|
| 8 | 128 | 1048.62 | 1156.87 | 1.10x |
| 64 | 128 | 3456.69 | 5328.95 | 1.54x |
| 64 | 512 | 940.31 | 1010.92 | 1.08x |
| 128 | 512 | 947.19 | 1036.15 | 1.09x |

## Retrieval Evidence

Full-corpus embedding caches:

- `F:\bge_qat\eval_cache\v6_full_corpus_768_f16.memmap`
- `F:\bge_qat\eval_cache\v6_full_query_768_f16.memmap`

Existing retrieval benchmark observations:

| Method | Dim | Top-K | Build / Warmup | Search QPS | Notes |
|---|---:|---:|---:|---:|---|
| GPU exact search | 768 | 100 | - | 3830 | Best observed throughput on RTX 5080 |
| HNSW ANN | 768 | 10 | 7820s | 1289 | CPU-side bottleneck |
| HNSW ANN | 768 | 100 | 7820s | 1043 | Index size 8.82 GB |
| HNSW 256d truncation | 256 | 10 | 3406s | 3179 | Faster and smaller |
| HNSW 256d truncation | 256 | 100 | 3406s | 2485 | Index size 3.46 GB |

The 256d result is **dimension truncation / MRL-style compression**, not true MRL training. v6 training code does not include a Matryoshka loss, so reports should not claim that v6 trained MRL unless that loss is added later.

## Current Code Fixes

The following improvements were applied after reviewing v6:

- `benchmark_int8_encoding_v6.py`: removed invalid `trt_profiling_verbosity`, prefers simplified ONNX files, and refuses to report CPU/CUDA fallback as TensorRT.
- `export_bge_onnx_qdq_v6.py`: defaults QDQ export to constant folding and adds optional `--simplify`.
- `encode_full_corpus_v6.py`: adds the official BGE query prefix and metadata validation for query embeddings.
- `benchmark_ann_retrieval.py`: infers memmap row counts from file size and renames `HNSW (MRL)` to `HNSW 256d truncation`.

## Recommended Next Step

Rerun the fixed encoding benchmark before publishing final latency numbers:

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' 'F:\bge_qat\benchmark_int8_encoding_v6.py' `
  --seq-len 128 `
  --output-json 'F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json' `
  --output-md 'F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md'
```

If that benchmark confirms TensorRT EP for both FP16 and INT8, those numbers can replace the invalid old `int8_benchmark_v6.json/md` pair.
