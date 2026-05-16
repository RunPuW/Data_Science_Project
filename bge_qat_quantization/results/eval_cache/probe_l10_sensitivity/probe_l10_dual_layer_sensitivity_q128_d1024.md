# probe_L10_vcr_uni Dual-Output Layer Sensitivity

This is a sampled sensitivity scan for skip-set selection, not formal HotpotQA quality.

## Configuration

- sample_queries: `128`
- sample_docs: `1024`
- max_seq_length: `256`
- final_head_mode: `none`
- l10_head_mode: `probe`

Risk formula:

```text
risk(layer) = 0.5*final_relative_drop + 0.5*l10_relative_drop + normalized_ranking_drop
normalized_ranking_drop = 0.5*(1-final_spearman) + 0.5*(1-l10_spearman)
```

## BF16 Candidate Baseline

| Exit | Candidate NDCG@10 | Candidate NDCG@100 | Spearman before |
|---|---:|---:|---:|
| final | 0.920736 | 0.924109 | 1.000000 |
| L10 | 0.767275 | 0.793652 | 1.000000 |

## Layer Risk Ranking

| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop | Final cos q/doc | L10 cos q/doc | Final Spearman | L10 Spearman |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.039876 | 0.001983 | 0.025296 | 0.026236 | 0.99607/0.99640 | 0.97949/0.97788 | 0.991788 | 0.955739 |
| 2 | 2 | 0.031998 | 0.000000 | 0.007465 | 0.028265 | 0.99167/0.99060 | 0.98423/0.98117 | 0.979228 | 0.964242 |
| 3 | 8 | 0.018456 | 0.003045 | 0.006477 | 0.013695 | 0.99722/0.99752 | 0.98862/0.98763 | 0.993033 | 0.979576 |
| 4 | 6 | 0.013792 | 0.000000 | 0.003139 | 0.012222 | 0.99698/0.99691 | 0.99145/0.99064 | 0.992440 | 0.983115 |
| 5 | 10 | 0.013235 | 0.010307 | 0.000000 | 0.008081 | 0.99630/0.99580 | 1.00000/1.00000 | 0.983837 | 1.000000 |
| 6 | 7 | 0.012468 | 0.000000 | 0.004439 | 0.010249 | 0.99734/0.99751 | 0.99187/0.99184 | 0.993761 | 0.985741 |
| 7 | 4 | 0.011914 | 0.002853 | 0.008715 | 0.006130 | 0.99807/0.99817 | 0.99618/0.99582 | 0.995856 | 0.991884 |
| 8 | 3 | 0.008153 | 0.007373 | 0.000302 | 0.004315 | 0.99856/0.99867 | 0.99744/0.99732 | 0.996905 | 0.994466 |
| 9 | 5 | 0.006690 | 0.000000 | 0.000000 | 0.006690 | 0.99812/0.99808 | 0.99570/0.99522 | 0.995560 | 0.991060 |
| 10 | 1 | 0.004153 | 0.000000 | 0.002377 | 0.002965 | 0.99886/0.99903 | 0.99818/0.99818 | 0.997786 | 0.996284 |
| 11 | 0 | 0.001594 | 0.000000 | 0.000000 | 0.001594 | 0.99937/0.99950 | 0.99907/0.99920 | 0.998734 | 0.998078 |
| 12 | 11 | 0.001167 | 0.000000 | 0.000000 | 0.001167 | 0.99880/0.99898 | 1.00000/1.00000 | 0.997665 | 1.000000 |

## Candidate Skip Sets

- probe_top3: `[9, 2, 8]`
- probe_top4: `[9, 2, 8, 6]`
- v6_reference: `[2, 8, 9]`
- near_l10_a: `[7, 8, 9]`
- near_l10_b: `[8, 9, 10]`
- random3 control should be fixed by seed in the QAT pilot, not chosen from this ranking.

Layer indices are zero-based transformer layer indices.
