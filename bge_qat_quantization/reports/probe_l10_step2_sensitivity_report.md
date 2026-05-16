# probe_L10_vcr_uni Step 2 Dual-Output Sensitivity Report

Generated: 2026-04-30

## Scope

This report summarizes the sampled dual-output layer sensitivity scan for `probe_L10_vcr_uni`.

It is used only to choose candidate skip sets for QAT pilot runs. It is not a formal HotpotQA quality result because the candidate corpus is sampled and includes relevant documents by construction.

## Official BF16 Baseline Reminder

Formal full HotpotQA BF16 baseline:

`F:\bge_qat\eval_cache\probe_l10_vcr_uni_bf16_finalraw_l10head_seq256_hotpotqa_test_metrics.json`

| Exit | Full HotpotQA NDCG@10 | Convention |
|---|---:|---|
| final / L12 | 0.652291 | `hidden_states[12][:,0]`, no final probe head |
| L10 | 0.473113 | `hidden_states[10][:,0] + probe_head_L10.pt` |

## Sensitivity Scan Output

Files:

- `F:\bge_qat\eval_cache\probe_l10_sensitivity\probe_l10_dual_layer_sensitivity_q128_d1024.json`
- `F:\bge_qat\eval_cache\probe_l10_sensitivity\probe_l10_dual_layer_sensitivity_q128_d1024.md`

Configuration:

| Field | Value |
|---|---:|
| Sample queries | 128 |
| Candidate docs | 1024 |
| Max sequence length | 256 |
| Precision | BF16 autocast |
| Fake-quant test | one transformer layer at a time |
| Final head mode | none |
| L10 head mode | `probe_head_L10.pt` |

## Risk Definition

The approved relative-drop formula is used:

```text
risk(layer) =
  0.5 * final_relative_drop
+ 0.5 * l10_relative_drop
+ normalized_ranking_drop

normalized_ranking_drop =
  (Spearman_before - Spearman_after) / Spearman_before
```

In this scan, Spearman is computed against the BF16 similarity matrix, so `Spearman_before = 1.0`. The implementation averages final and L10 Spearman drops:

```text
normalized_ranking_drop =
  0.5 * (1 - final_spearman_to_bf16)
+ 0.5 * (1 - l10_spearman_to_bf16)
```

## Risk Ranking

| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop | Interpretation |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 9 | 0.039876 | 0.001983 | 0.025296 | 0.026236 | strongest L10-exit risk; directly feeds L10 exit |
| 2 | 2 | 0.031998 | 0.000000 | 0.007465 | 0.028265 | v6-sensitive layer remains sensitive in probe model |
| 3 | 8 | 0.018456 | 0.003045 | 0.006477 | 0.013695 | v6-sensitive and near L10 |
| 4 | 6 | 0.013792 | 0.000000 | 0.003139 | 0.012222 | moderate L10/ranking risk |
| 5 | 10 | 0.013235 | 0.010307 | 0.000000 | 0.008081 | final-side risk after L10 exit |
| 6 | 7 | 0.012468 | 0.000000 | 0.004439 | 0.010249 | near-L10 moderate risk |
| 7 | 4 | 0.011914 | 0.002853 | 0.008715 | 0.006130 | L10 candidate-metric risk |
| 8 | 3 | 0.008153 | 0.007373 | 0.000302 | 0.004315 | final-side mild risk |
| 9 | 5 | 0.006690 | 0.000000 | 0.000000 | 0.006690 | ranking-only mild risk |
| 10 | 1 | 0.004153 | 0.000000 | 0.002377 | 0.002965 | low risk |
| 11 | 0 | 0.001594 | 0.000000 | 0.000000 | 0.001594 | low risk |
| 12 | 11 | 0.001167 | 0.000000 | 0.000000 | 0.001167 | lowest risk; final layer alone is not the main problem |

Layer indices are zero-based transformer layer indices.

## Main Observations

1. Layer `9` is the strongest risk layer, which is expected because `hidden_states[10]` is the L10 exit, i.e. the output after zero-based `encoder.layer.9`.

2. Layers `2` and `8` remain highly sensitive, consistent with the v6-core BGE-base result.

3. The probe-specific top-3 sensitive set is `[9, 2, 8]`, which is the same set as v6 `{2,8,9}` but with a different ranking. This is a strong sign that the v6 layer-selective idea transfers to the probe model rather than being a random artifact.

4. Layer `10` mainly affects final output, not L10, which is structurally sensible because it is after the L10 exit.

## Recommended QAT Pilot Matrix

I recommend a small pilot matrix before any full 3000-5000 step training:

| Setting | Skip layers | Purpose |
|---|---|---|
| full_int8 | `[]` | negative control |
| v6_probe_top3 | `[2, 8, 9]` | primary candidate; same set as v6, confirmed by probe sensitivity |
| probe_top4 | `[2, 6, 8, 9]` | protects one extra moderate L10/ranking-risk layer |
| near_l10 | `[7, 8, 9]` | tests whether protecting only the L10 neighborhood is enough |
| adjacent_after_l10 | `[8, 9, 10]` | tests protecting L10 plus immediate post-L10 final-side layer |
| random3_control | fixed random 3 layers, e.g. `[0, 5, 11]` | proves not any three skipped layers work |

Recommended order:

1. `full_int8`, `v6_probe_top3`, `near_l10`, `random3_control` for 100-step smoke.

2. If smoke is healthy, run 1000-step pilot for the same four.

3. Only run `probe_top4` or `adjacent_after_l10` if `v6_probe_top3` has clear L10/final imbalance after pilot.

## Pilot Loss

Use the approved default loss:

```text
loss =
  0.5 * loss_nce_final
+ 2.5 * loss_emb_final
+ 1.0 * loss_sim_final
+ 2.5 * loss_emb_l10
+ 0.5 * loss_sim_l10
```

Do not include `loss_nce_l10` by default.

Only add low-weight `loss_nce_l10` if the 1000-step pilot shows L10 cosine below `0.97`.

## Gate for Continuing Beyond Pilot

After 1000 steps:

| Gate | Preferred threshold |
|---|---:|
| final cosine vs BF16 final | >= 0.980 |
| L10 cosine vs BF16 L10 | >= 0.970 initially, ideally >= 0.980 |
| no NaN/Inf/zero fake-quant scale | required |
| candidate ranking collapse | not allowed |

Only settings passing pilot should be considered for formal QAT.
