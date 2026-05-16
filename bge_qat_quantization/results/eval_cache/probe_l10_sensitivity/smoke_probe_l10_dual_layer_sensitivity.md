# probe_L10_vcr_uni Dual-Output Layer Sensitivity

This is a sampled sensitivity scan for skip-set selection, not formal HotpotQA quality.

## Configuration

- sample_queries: `16`
- sample_docs: `128`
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
| final | 0.976933 | 0.976933 | 1.000000 |
| L10 | 0.776250 | 0.802445 | 1.000000 |

## Layer Risk Ranking

| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop | Final cos q/doc | L10 cos q/doc | Final Spearman | L10 Spearman |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.075416 | 0.000000 | 0.042926 | 0.053953 | 0.98792/0.98551 | 0.96244/0.95838 | 0.974640 | 0.917454 |
| 2 | 0 | 0.001737 | 0.000000 | 0.000000 | 0.001737 | 0.99939/0.99943 | 0.99905/0.99910 | 0.998827 | 0.997699 |

## Candidate Skip Sets

- probe_top3: `[9, 0]`
- probe_top4: `[9, 0]`
- v6_reference: `[2, 8, 9]`
- near_l10_a: `[7, 8, 9]`
- near_l10_b: `[8, 9, 10]`
- random3 control should be fixed by seed in the QAT pilot, not chosen from this ranking.

Layer indices are zero-based transformer layer indices.
