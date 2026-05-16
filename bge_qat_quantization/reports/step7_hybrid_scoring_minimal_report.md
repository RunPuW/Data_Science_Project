# Step 7 Hybrid Scoring Minimal Report

This is an exploratory oracle-alpha experiment on HotpotQA test. Alpha is test-tuned, so these are upper-bound diagnostics, not final publication numbers.

## BF16

| Alpha | NDCG@10 |
|---:|---:|
| 0.0 | 0.651968 |
| 0.2 | 0.647263 |
| 0.3 | 0.639969 |
| 0.4 | 0.629457 |
| 0.5 | 0.615954 |
| 0.7 | 0.575242 |
| 1.0 | 0.472489 |

Best alpha: `0.0`
Best - L12-only delta: `+0.000000`

## INT8

| Alpha | NDCG@10 |
|---:|---:|
| 0.0 | 0.644768 |
| 0.2 | 0.639310 |
| 0.3 | 0.632577 |
| 0.4 | 0.622533 |
| 0.5 | 0.607689 |
| 0.7 | 0.565271 |
| 1.0 | 0.455892 |

Best alpha: `0.0`
Best - L12-only delta: `+0.000000`

## Interpretation

Scenario B: no useful complementarity; L10 behaves like a weaker/noisier ranking signal.

BF16 best delta vs L12-only: `+0.000000`
INT8 best delta vs L12-only: `+0.000000`

## Notes

- Score fusion uses per-query z-score over the union of L10 top1000 and L12 top1000 candidates.
- Alpha is tuned on test in this minimal pass; if a positive result appears later, rerun with strict dev/test and significance tests.
- Candidate generation was GPU accelerated and cached; union scoring also used CUDA, but random memmap reads remain a bottleneck.
