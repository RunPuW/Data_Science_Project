# Original BGE vs v6 Quantized Model

This folder compares the pre-quantization BGE baseline, the all-layer INT8 QAT failure baseline, and v6-core. L10 early-exit results are intentionally excluded.

## Quality

- Reported original BGE HotpotQA NDCG@10: `0.7043`.
- All-layer INT8 QAT NDCG@10: `0.666410` (`-5.38%` vs original BGE).
- v6 QAT fake-quant NDCG@10: `0.708594` (`+0.61%` vs original BGE).
- v6 ONNX/TensorRT INT8 NDCG@10: `0.707732` (`+0.49%` vs original BGE).

Only NDCG@10 is plotted for original BGE because the local cache does not contain a full original-BGE metrics JSON.

## Speed

- Best v6 INT8 over original BGE TensorRT FP16 throughput gain: `1.123x` (`+12.3%`) on `corpus b64`.
- Speed uses the same TensorRT path on both sides: original BGE FP16 vs v6 QDQ INT8.

## Figures

- `v6_vs_original_bge_dashboard.png`
- `quality_ndcg10_original_bge_vs_v6.png`
- `quality_gain_percent_vs_original_bge.png`
- `speed_original_bge_fp16_vs_v6_int8.png`
- `speed_gain_percent_vs_original_bge_fp16.png`
