# Probe L10 v6-style QAT Step 3: 100-step Smoke Report

Date: 2026-04-30

This report records the approved 100-step sanity smoke for `probe_L10_vcr_uni` using the v6 layer-selective QDQ INT8 QAT idea. This is a mechanism/sanity gate only. It is not a final retrieval-quality result and must not be reported as full HotpotQA quality.

## Fixed Baseline Convention

All later quantization comparisons for this track must use the `probe_L10_vcr_uni` BF16 baseline, not original BGE.

| Exit | Official BF16 baseline | Convention |
|---|---:|---|
| Final / L12 | 0.652291 NDCG@10 | raw final embedding, no final probe head |
| L10 | 0.473113 NDCG@10 | `hidden_states[10]` plus frozen `probe_head_L10.pt` |

The L12 regression from original BGE (~0.7043) to `probe_L10_vcr_uni` (~0.6523) is an existing early-exit fine-tuning trade-off, not a quantization loss. Tables in this track should repeat that baseline convention to avoid mixing causes.

## Smoke Setup

| Item | Value |
|---|---|
| Model | `F:\bge_qat\probe_L10_vcr_uni` |
| Script | `F:\bge_qat\probe_l10_qat_smoke.py` |
| Output root | `F:\bge_qat\train_res\probe_l10_qat_smoke` |
| Training steps | 100 |
| Batch size | 8 triplets |
| Data subset | MS MARCO 20k + NQ 2k |
| Observer freeze | step 50 |
| Precision | BF16 autocast |
| Eval examples | 64 held-out triplets |
| Skip semantics | skipped layers keep original `nn.Linear`, with no fake-quant wrapper/observer |
| L10 head | frozen |
| Teacher | frozen BF16 copy of the same checkpoint; outputs detached |

Loss used in all four settings:

```text
0.5 * loss_nce_final
+ 2.5 * loss_emb_final
+ 1.0 * loss_sim_final
+ 2.5 * loss_emb_l10
+ 0.5 * loss_sim_l10
```

`loss_nce_l10` was intentionally not used. Per the approved plan, it remains a backup option only if a later 1000-step pilot shows L10 cosine < 0.97.

## Smoke Gates

| Gate | Threshold |
|---|---:|
| Completed steps | 100 |
| NaN/Inf in loss or grad | none |
| Bad fake-quant scale | none |
| Loss explosion | last20 avg < first20 avg * 1.5 |
| Final cosine vs BF16 final | >= 0.95 |
| L10 cosine vs BF16 L10 | >= 0.92 |
| Final Spearman | >= 0.85 |
| L10 Spearman | >= 0.85 |

The thresholds are deliberately loose. They only screen out broken settings; they do not certify final quality.

## Results

| Setting | Skip layers | Wrapped Linear modules | First20 loss | Last20 loss | Final cosine | L10 cosine | Final Spearman | L10 Spearman | Scale min / p50 / max | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_int8` | `[]` | 72 | 0.9777 | 1.1426 | 0.9619 | 0.8892 | 0.9120 | 0.7615 | 3.08e-4 / 1.236e-3 / 0.8094 | FAIL |
| `v6_probe_top3` | `[2,8,9]` | 54 | 0.7543 | 0.8369 | 0.9844 | 0.9645 | 0.9637 | 0.9167 | 3.08e-4 / 1.228e-3 / 0.8097 | PASS |
| `near_l10` | `[7,8,9]` | 54 | 0.8448 | 0.9733 | 0.9747 | 0.9448 | 0.9428 | 0.8740 | 3.08e-4 / 1.229e-3 / 0.8095 | PASS |
| `random3_control` | `[0,5,11]` | 54 | 0.9069 | 1.0929 | 0.9679 | 0.9035 | 0.9270 | 0.7676 | 3.08e-4 / 1.245e-3 / 0.8096 | FAIL |

All four settings completed 100 steps with no NaN/Inf, no gradient failure, and no bad fake-quant scales.

## Interpretation

`full_int8` failed only on the L10 exit gates: L10 cosine was 0.8892 and L10 Spearman was 0.7615. This is a useful negative control, not an infrastructure failure. It shows that fully quantizing the multi-exit probe model is unsafe for the early-exit representation.

`v6_probe_top3 = skip {2,8,9}` is the cleanest setting. It preserves both exits best among the tested candidates, with final cosine 0.9844, L10 cosine 0.9645, final Spearman 0.9637, and L10 Spearman 0.9167. This is also the same sensitive-layer set found in v6 on base BGE, so the smoke supports the "layer sensitivity transfer" framing.

`near_l10 = skip {7,8,9}` passed the loose gate, but it is weaker than `{2,8,9}` on both exits. In particular, L10 Spearman is 0.8740 vs 0.9167 for `{2,8,9}`. This suggests protecting only the L10 neighborhood is not as strong as protecting the transferred v6-sensitive set.

`random3_control = skip {0,5,11}` failed on L10, with L10 cosine 0.9035 and L10 Spearman 0.7676. At smoke level, this supports the claim that `{2,8,9}` is not reproduced by simply leaving any three layers unquantized.

## Recommended Next Step

Do not start 3000-5000 step formal QAT yet.

Recommended 1000-step pilot candidates:

| Priority | Setting | Reason |
|---|---|---|
| P0 | `v6_probe_top3` / skip `[2,8,9]` | strongest balanced final + L10 preservation |
| P1 | `near_l10` / skip `[7,8,9]` | useful ablation for "L10-local protection" |

Suggested not to spend 1000-step resources yet:

| Setting | Reason |
|---|---|
| `full_int8` | already served as negative control and failed L10 smoke gates |
| `random3_control` | already served as arbitrary-3-layer control and failed L10 smoke gates |

If the goal is maximum paper value with minimal compute, the next approved experiment should be a 1000-step pilot for `v6_probe_top3`, optionally paired with `near_l10` as a targeted ablation. Full HotpotQA evaluation should only happen after the 1000-step pilot passes the stricter cosine/ranking gates.

## Artifact Paths

| Setting | Metrics JSON |
|---|---|
| `full_int8` | `F:\bge_qat\train_res\probe_l10_qat_smoke\full_int8\smoke_metrics.json` |
| `v6_probe_top3` | `F:\bge_qat\train_res\probe_l10_qat_smoke\v6_probe_top3\smoke_metrics.json` |
| `near_l10` | `F:\bge_qat\train_res\probe_l10_qat_smoke\near_l10\smoke_metrics.json` |
| `random3_control` | `F:\bge_qat\train_res\probe_l10_qat_smoke\random3_control\smoke_metrics.json` |

