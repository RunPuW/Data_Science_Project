# Probe L10 v6-style QAT Step 4: 1000-step Pilot Report

Date: 2026-04-30

This report records the approved 1000-step pilot after the 100-step smoke. It is still a pilot gate, not the final full HotpotQA result. The full 5.2M HotpotQA evaluation should be run only for settings that pass this pilot gate.

## Baseline Convention

All quantization comparisons in this track use `probe_L10_vcr_uni` BF16 as the baseline:

| Exit | BF16 baseline NDCG@10 | Convention |
|---|---:|---|
| Final / L12 | 0.652291 | raw final embedding, no final probe head |
| L10 | 0.473113 | `hidden_states[10]` plus frozen `probe_head_L10.pt` |

Do not compare quantization loss against original BGE 0.7043. The L12 drop from original BGE to this probe model is an existing early-exit fine-tuning trade-off, not a QAT effect.

## Shared Pilot Setup

| Item | Value |
|---|---|
| Script | `F:\bge_qat\probe_l10_qat_smoke.py` |
| Output root | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000` |
| Steps | 1000 |
| Batch | 8 triplets |
| Data subset | MS MARCO 100k + NQ 10k |
| LR | 5e-7 |
| Schedule | 10% warmup + cosine decay |
| Warmup | 100 steps |
| Observer freeze | step 250 |
| Eval cadence | every 200 steps |
| Eval set | 64 held-out triplets |
| Precision | BF16 autocast |
| L10 head | frozen |
| Teacher | frozen BF16 copy of the same checkpoint; detached outputs |
| Skip semantics | skipped layers keep original `nn.Linear`; all other BERT Linear modules use TRT-compatible fake quant |

Base loss:

```text
0.5 * loss_nce_final
+ 2.5 * loss_emb_final
+ 1.0 * loss_sim_final
+ 2.5 * loss_emb_l10
+ 0.5 * loss_sim_l10
```

The P0b ablation additionally adds:

```text
+ 0.25 * loss_nce_l10
```

## Pilot Gates

| Gate | Threshold |
|---|---:|
| Completed steps | 1000 |
| NaN/Inf loss or grad | none |
| Bad fake-quant scale | none |
| Loss explosion | last20 avg < first20 avg * 1.5 |
| Final cosine vs BF16 final | >= 0.980 |
| L10 cosine vs BF16 L10 | >= 0.970 |
| Final Spearman | >= 0.85 |
| L10 Spearman | >= 0.85 |

The full NDCG gate is not yet evaluated in this report. Per the approved protocol, full 5.2M HotpotQA should be run once only for a setting that passes the pilot gate.

## Final Pilot Results

| Setting | Skip | L10-NCE weight | Final cosine | L10 cosine | Final Spearman | L10 Spearman | First20 loss | Last20 loss | Scale min / p50 / max | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `v6_probe_top3_no_l10_nce_1000` | `[2,8,9]` | 0.00 | 0.9863 | 0.9710 | 0.9670 | 0.9275 | 0.7714 | 0.7627 | 3.08e-4 / 1.228e-3 / 0.8095 | PASS |
| `v6_probe_top3_l10_nce025_1000` | `[2,8,9]` | 0.25 | 0.9861 | 0.9695 | 0.9701 | 0.9214 | 0.9255 | 0.9552 | 3.08e-4 / 1.228e-3 / 0.8096 | FAIL |
| `near_l10_1000` | `[7,8,9]` | 0.00 | 0.9824 | 0.9639 | 0.9608 | 0.9023 | 0.8040 | 0.7847 | 3.08e-4 / 1.229e-3 / 0.8091 | FAIL |

All three runs completed 1000 steps with no NaN/Inf, no bad fake-quant scale, and stable scale ranges.

## Eval Trajectories

| Setting | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| `v6_probe_top3_no_l10_nce_1000` final/L10 cosine | 0.9846 / 0.9665 | 0.9860 / 0.9698 | 0.9863 / 0.9711 | 0.9862 / 0.9707 | 0.9863 / 0.9710 |
| `v6_probe_top3_no_l10_nce_1000` final/L10 Spearman | 0.9675 / 0.9209 | 0.9685 / 0.9212 | 0.9701 / 0.9302 | 0.9693 / 0.9200 | 0.9670 / 0.9275 |
| `v6_probe_top3_l10_nce025_1000` final/L10 cosine | 0.9843 / 0.9659 | 0.9855 / 0.9678 | 0.9859 / 0.9694 | 0.9860 / 0.9693 | 0.9861 / 0.9695 |
| `v6_probe_top3_l10_nce025_1000` final/L10 Spearman | 0.9604 / 0.9191 | 0.9659 / 0.9238 | 0.9687 / 0.9277 | 0.9676 / 0.9247 | 0.9701 / 0.9214 |
| `near_l10_1000` final/L10 cosine | 0.9779 / 0.9537 | 0.9808 / 0.9602 | 0.9824 / 0.9635 | 0.9826 / 0.9646 | 0.9824 / 0.9639 |
| `near_l10_1000` final/L10 Spearman | 0.9486 / 0.8888 | 0.9584 / 0.8935 | 0.9603 / 0.9004 | 0.9621 / 0.9092 | 0.9608 / 0.9023 |

## Interpretation

`skip {2,8,9}` without L10 InfoNCE is the only setting that passes the strict 1000-step pilot. It is also the strongest balanced setting: final cosine 0.9863 and L10 cosine 0.9710. The L10 margin is narrow but positive, so this setting is eligible for the next full HotpotQA NDCG gate.

Adding low-weight `loss_nce_l10=0.25` did not help. It slightly improved final Spearman but lowered L10 cosine below the 0.970 gate and produced much larger gradient norms during training. This supports the original design choice: L10 should be protected mainly by embedding and similarity distillation, not by a direct L10 InfoNCE term unless later evidence requires it.

`near_l10 = skip {7,8,9}` is a useful ablation but not a formal candidate. It passes final cosine but fails L10 cosine by a clear margin. This reinforces the smoke finding: protecting the L10-local neighborhood alone is insufficient; layer 2 is part of the transferred sensitivity set and is needed for stable dual-exit quantization.

The loss trajectory concern from smoke is resolved for the passing run. For `v6_probe_top3_no_l10_nce_1000`, last20 loss is slightly lower than first20 loss, and eval metrics improve from step 200 to step 1000. The observer freeze at step 250 did not cause sustained divergence.

## Decision

Only this setting should advance:

```text
v6_probe_top3_no_l10_nce_1000
skip_layers = [2, 8, 9]
lambda_nce_l10 = 0.0
```

Next required experiment:

```text
Run one full 5.2M HotpotQA seq256 dual-exit evaluation for the passing checkpoint only.
Required NDCG gates:
  Final NDCG@10 >= 0.640
  L10 NDCG@10 >= 0.460
```

Do not run full HotpotQA for `near_l10_1000` or `v6_probe_top3_l10_nce025_1000`; they failed the pilot gate.

## Artifact Paths

| Setting | Metrics JSON | Checkpoint |
|---|---|---|
| `v6_probe_top3_no_l10_nce_1000` | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_no_l10_nce_1000\smoke_metrics.json` | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_no_l10_nce_1000\checkpoint_1000` |
| `v6_probe_top3_l10_nce025_1000` | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_l10_nce025_1000\smoke_metrics.json` | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_l10_nce025_1000\checkpoint_1000` |
| `near_l10_1000` | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000\near_l10_1000\smoke_metrics.json` | `F:\bge_qat\train_res\probe_l10_qat_pilot_1000\near_l10_1000\checkpoint_1000` |

