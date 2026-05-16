# v6-core Minimal Ablation Plan

Generated: 2026-04-29

Status: plan only. Do not run until explicitly approved.

Purpose: strengthen the paper claim that layers 2/8/9 are not an arbitrary skip set.

## Principle

This ablation is not for searching a better model. It is only for validating the design rationale of v6-core.

Run Mini-G7 only unless a result is surprisingly strong and worth full HotpotQA. Full 5.2M HotpotQA is not required for every ablation.

## Minimal Matrix

| Setting | Purpose | Required eval | Full HotpotQA? |
|---|---|---|---|
| Full INT8 QAT | negative baseline | existing Mini-G7 from v4/v5 | no |
| v5 hidden distillation | stronger full-INT8 negative baseline | existing Mini-G7 0.97032 | no |
| skip random 3 layers | prove not any 3 FP16 layers work | Mini-G7 only | no |
| skip {7,8,9} | test simple contiguous late-middle protection | Mini-G7 only | no |
| skip {8,9,10} | test adjacent-to-v6 alternative | Mini-G7 only | no |
| skip {2,8,9} v6-core | final setting | existing Mini-G7 and full HotpotQA | already done |

## Paper Table Template

| Setting | Mini-G7 cosine | HotpotQA NDCG@10 if available | Comment |
|---|---:|---:|---|
| Full INT8 QAT / v4 | 0.96950-0.97107 | optional | quality damage remains |
| v5 hidden distillation | 0.97032 | optional | stronger distillation still fails |
| skip random 3 layers | TBD | not required | tests arbitrary preservation |
| skip {7,8,9} | TBD | not required | tests contiguous sensitive-region hypothesis |
| skip {8,9,10} | TBD | not required | tests neighboring-layer alternative |
| skip {2,8,9} v6-core | 0.98346 | 0.70859 PyTorch / 0.70773 TRT | final method |

## Suggested Stopping Rule

Stop after Mini-G7 if the ablation cosine is below 0.980.

Only consider full HotpotQA if an ablation reaches or exceeds the v6-core Mini-G7 band, roughly 0.983.

## Reporting Boundary

If no ablation beats v6-core, the conclusion is:

The selected skip set is supported by layer sensitivity and is not explained by simply preserving any three layers or any contiguous mid/late block.

If one ablation is close to v6-core, the conclusion is:

Layer-selective preservation is important, and multiple nearby skip sets may work; v6-core remains the selected setting because it is the fully validated one with deployment-quality evidence.
