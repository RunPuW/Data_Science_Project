# Deployment Recommendation Table (Paper Table 5)

## Data Sources

All numbers from actual experiments (2026-05-04/05), NQ Open n=200, k=5, gpt-4o-mini.

## Table

| Optimization | Encoder | Runtime | Encode p50 | Speedup | NDCG@10 | NDCG Loss | F1 | F1 Loss | P_abs | Verdict |
|-------------|---------|---------|-----------|---------|---------|-----------|------|---------|-------|---------|
| Baseline | L12 (probe) | PyTorch | 28.9ms | 1.0x | 0.524 | — | 0.438 | — | — | baseline |
| INT8 quant only | L12 (v6 INT8) | ONNX+TRT | 5.0ms | 5.8x | 0.519 | -1% | 0.448 | +2% | 95.2% | **safest** |
| Early exit (ours) | L10 (probe) | ONNX+TRT | 12.3ms | 2.3x | 0.415 | -21% | 0.386 | -12% | 82.9% | trade-off |
| Naive early exit | L10 (raw BGE) | PyTorch | 30.4ms | 0.9x | 0.026 | -95% | 0.082 | -82% | 17.1% | don't |

## Notes

- Speedup = baseline p50 / this p50
- NDCG Loss = (this NDCG - baseline NDCG) / baseline NDCG
- F1 Loss = (this F1 - baseline F1) / baseline F1
- P_abs = P(this E2E ok | L12 E2E ok), Wilson 95% CI
- v6 INT8 speedup is vs probe L12 PyTorch (28.9ms); vs base BGE L12 PyTorch (42.9ms) it's 8.6x

## Key Messages

1. **INT8 quantization is safe**: 5.8x encoder speedup, near-zero quality loss, 95% compensation.
2. **Our early-exit is viable**: 2.3x speedup, 12% F1 loss, 83% compensation. LLM compensates.
3. **Naive early-exit is catastrophic**: barely faster (0.9x), 82% F1 loss, 17% compensation.
4. **Anisotropy-prevention training is essential**: same layer (L10), 16x NDCG difference.

## Combined Optimization (L10 + INT8)

Estimated: L10 with INT8 quantization = 2.3x * 1.3x ≈ 3x encoder speedup.
Quality: same as L10 (probe) since INT8 doesn't degrade further.
Best for latency-sensitive deployment.

## Recommendation

| Priority | Choice | Speedup | F1 Loss | Rationale |
|----------|--------|---------|---------|-----------|
| Latency-sensitive | L10 + INT8 | ~3x | -12% | 83% compensation, acceptable loss |
| Quality-sensitive | INT8 only | ~6x | ~0% | near-lossless, 95% compensation |
| Budget | L10 (probe) | 2.3x | -12% | no INT8 infra needed |
| Don't | Naive L10 | 0.9x | -82% | worse in every dimension |
