# Layer Risk Formula

## Formula

```text
risk(layer) =
  0.5 * final_relative_drop
+ 0.5 * l10_relative_drop
+ normalized_ranking_drop

normalized_ranking_drop =
  0.5 * (1 - final_spearman_to_bf16)
+ 0.5 * (1 - l10_spearman_to_bf16)
```

For a final-only model, use the same idea with the final branch only:

```text
risk_final_only(layer) = final_relative_drop + (1 - final_spearman_to_bf16)
```

## probe_L10_vcr_uni risk ranking

| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop |
|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.039876 | 0.001983 | 0.025296 | 0.026236 |
| 2 | 2 | 0.031998 | 0.000000 | 0.007465 | 0.028265 |
| 3 | 8 | 0.018456 | 0.003045 | 0.006477 | 0.013695 |
| 4 | 6 | 0.013792 | 0.000000 | 0.003139 | 0.012222 |
| 5 | 10 | 0.013235 | 0.010307 | 0.000000 | 0.008081 |
| 6 | 7 | 0.012468 | 0.000000 | 0.004439 | 0.010249 |
| 7 | 4 | 0.011914 | 0.002853 | 0.008715 | 0.006130 |
| 8 | 3 | 0.008153 | 0.007373 | 0.000302 | 0.004315 |
| 9 | 5 | 0.006690 | 0.000000 | 0.000000 | 0.006690 |
| 10 | 1 | 0.004153 | 0.000000 | 0.002377 | 0.002965 |
| 11 | 0 | 0.001594 | 0.000000 | 0.000000 | 0.001594 |
| 12 | 11 | 0.001167 | 0.000000 | 0.000000 | 0.001167 |

## mixed-precisision INT8 BGE note

The local cache contains the documented selected sensitive set `layers 2/8/9`, but not a complete numeric per-layer risk table for this model. The figure therefore plots the documented high-risk selection map rather than fabricated numeric scores.
