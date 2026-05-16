# Probe L10 Step 6: Top4 Full HotpotQA Evaluation

Date: 2026-05-01

## Purpose

This step evaluates the approved fallback branch after `skip [2,8,9]` failed the L10 full-corpus gate.

The key correction from the sensitivity review was:

```text
probe_top4 should be [2,4,8,9], not [2,6,8,9]
```

Layer 4 is the second most damaging layer by L10 relative drop, while layer 6 was only motivated by a freeze-boundary argument. Freeze boundary and quantization sensitivity are different mechanisms, so layer 4 is the correct fourth protected layer.

## Baseline

All deltas in this report are against `probe_L10_vcr_uni` BF16, not original BGE-base.

| Exit | BF16 NDCG@10 |
|---|---:|
| Final / L12 raw hidden | 0.652291 |
| L10 + frozen probe head | 0.473113 |

## Runs Compared

| Setting | Skip layers | Steps | L10 NCE | Notes |
|---|---:|---:|---:|---|
| `top3_1000` | `[2,8,9]` | 1000 | 0.00 | First transferred v6 skip set |
| `top3_3000_l10_nce025` | `[2,8,9]` | 3000 | 0.25 | Tested longer training plus low-weight L10 InfoNCE |
| `top4_2489_1000` | `[2,4,8,9]` | 1000 | 0.00 | Corrected L10-sensitive top4 skip set |

## Pilot Gate For Top4

`skip [2,4,8,9]` passed the 1000-step pilot gate cleanly:

| Metric | Value |
|---|---:|
| Final cosine | 0.988353 |
| L10 cosine | 0.975781 |
| Final Spearman | 0.972177 |
| L10 Spearman | 0.927885 |

This justified a full 5.2M HotpotQA evaluation.

## Full HotpotQA Results

| Setting | Exit | NDCG@10 | Abs Δ vs BF16 | Rel Δ vs BF16 |
|---|---|---:|---:|---:|
| `top3_1000` | Final / L12 | 0.645218 | -0.007073 | -1.08% |
| `top3_1000` | L10 | 0.456179 | -0.016934 | -3.58% |
| `top3_3000_l10_nce025` | Final / L12 | 0.644885 | -0.007406 | -1.14% |
| `top3_3000_l10_nce025` | L10 | 0.452979 | -0.020134 | -4.26% |
| `top4_2489_1000` | Final / L12 | 0.648619 | -0.003672 | -0.56% |
| `top4_2489_1000` | L10 | 0.456823 | -0.016290 | -3.44% |

## Gate Decision

Approved full-corpus gates:

```text
Final / L12 NDCG@10 >= 0.640
L10 NDCG@10        >= 0.460
```

| Setting | Final gate | L10 gate | Decision |
|---|---|---|---|
| `top3_1000` | PASS | FAIL | Not sufficient for dual-exit deployment |
| `top3_3000_l10_nce025` | PASS | FAIL | Longer training + L10 NCE hurt L10 ranking |
| `top4_2489_1000` | PASS | FAIL | Best final quality and slight L10 gain, but still below L10 gate |

## Interpretation

`skip [2,4,8,9]` validates the sensitivity correction: protecting layer 4 improves the full-corpus result relative to the 3000-step L10-NCE branch and slightly improves L10 over `top3_1000`.

However, the improvement is too small:

```text
top3_1000 L10 NDCG@10:      0.456179
top4_2489_1000 L10 NDCG@10: 0.456823
gain:                       +0.000643
remaining gap to 0.460:      0.003177
```

The result strengthens the main finding: the L10 early-exit geometry is much more fragile than the final exit under INT8 QAT. Cosine/Spearman pilot metrics can look healthy, but full-corpus L10 ranking remains below the deployment gate.

## Runtime Notes

The first full-eval process completed corpus/query encoding but was interrupted before writing final metrics. The second run reused the complete memmaps and only ran exact search.

Final search runtime from the resumed metrics run:

| Exit | Search seconds | Queries/s | ms/query |
|---|---:|---:|---:|
| Final / L12 | 377.26 | 19.63 | 50.95 |
| L10 | 377.04 | 19.64 | 50.92 |

The slower search speed compared with the earlier top3 run is a runtime artifact of the resumed process/cache state and should not be interpreted as a model-quality difference.

## Current Conclusion

The corrected top4 skip set improves final quality and slightly improves L10, but it does not pass the approved L10 full-corpus gate. The evidence now argues against solving this by simply extending training or adding low-weight L10 InfoNCE.

Recommended next decision should be made explicitly before running more experiments:

```text
Either lower the L10 gate / report L10 fragility as a limitation,
or design a genuinely L10-specific QAT objective rather than another skip-set tweak.
```

