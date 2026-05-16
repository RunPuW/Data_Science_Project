# BGE-base v6 Quantization Advantage Figures

## Data sources

- Speed: `eval_cache\int8_benchmark_v6_trt_fixed_cache_reuse.json`
- PyTorch fake-quant quality: `eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json`
- ONNX QDQ TensorRT INT8 quality: `eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json`
- 256d retrieval tradeoff: `eval_cache\v6_256d_quality_report.json`

## Main claims supported by the figures

- Best isolated TRT INT8 speed gain is `1.123x` (`+12.3%`) on `corpus b64`.
- The only negative isolated TRT case is `queries b1` at `0.951x` (`-4.9%`).
- HotpotQA deployment NDCG@10 changes from `0.708594` to `0.707732` (`-0.12%`).
- HotpotQA Recall@100 changes from `0.860837` to `0.861918` (`+0.13%`).
- Optional 256d exact search is `1.96x` faster than 768d exact search, while HNSW 256d is `2.46x` faster than HNSW 768d.

## Figures

- `v6_quantization_advantages_dashboard.png`
- `speed_texts_per_second.png`
- `speedup_int8_over_fp16.png`
- `quality_preservation_hotpotqa.png`
- `quality_delta_percent_hotpotqa.png`
- `training_proxy_cosine.png`
- `retrieval_dim_tradeoff.png`

## Reporting boundary

Use `TensorRT INT8 v6 / TensorRT FP16 base` for the isolated quantization speedup claim. Do not mix it with `PyTorch BF16 base / TensorRT INT8 v6` as a pure quantization claim.
