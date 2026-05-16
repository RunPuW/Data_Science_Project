# Probe L10 QAT Step 5: Full HotpotQA Eval Report

Date: 2026-05-01

This report records the full 5.2M HotpotQA seq256 evaluation for the only setting that passed the 1000-step pilot:

```text
setting = v6_probe_top3_no_l10_nce_1000
skip_layers = [2, 8, 9]
lambda_nce_l10 = 0.0
checkpoint = F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_no_l10_nce_1000\checkpoint_1000
```

The failed 1000-step settings (`near_l10_1000`, `v6_probe_top3_l10_nce025_1000`) were intentionally not evaluated on the full corpus.

## Baseline Convention

All deltas are measured against `probe_L10_vcr_uni` BF16, not original BGE:

| Exit | BF16 NDCG@10 | Convention |
|---|---:|---|
| Final / L12 | 0.652291 | raw final embedding, no final probe head |
| L10 | 0.473113 | `hidden_states[10]` plus frozen `probe_head_L10.pt` |

The original BGE 0.7043 number is not used as a quantization baseline.

## Full HotpotQA Results

| Exit | QAT NDCG@10 | BF16 NDCG@10 | Absolute delta | Relative delta | Gate |
|---|---:|---:|---:|---:|---|
| Final / L12 | 0.645218 | 0.652291 | -0.007073 | -1.08% | PASS (`>=0.640`) |
| L10 | 0.456179 | 0.473113 | -0.016933 | -3.58% | FAIL (`>=0.460`) |

Full metrics:

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final / L12 | 0.645218 | 0.675868 | 0.785483 | 0.812710 |
| L10 | 0.456179 | 0.488128 | 0.595476 | 0.619473 |

## Interpretation

The final/L12 exit passes the formal full-corpus NDCG gate. The v6-style transferred skip set `[2,8,9]` preserves final retrieval quality within the approved tolerance.

The L10 exit does not pass the formal full-corpus gate. This is important: the 1000-step pilot cosine gate was barely passed (`L10 cosine = 0.97099`), but full retrieval drops to `0.45618`, below the required `0.460`. This means L10 is more ranking-sensitive than final, and cosine/Spearman smoke metrics are not sufficient to guarantee full-corpus L10 quality at the current threshold.

The most accurate conclusion is:

```text
skip {2,8,9} transfers and is clearly better than full INT8/random/near-L10 controls,
but 1000-step QAT is not yet enough to formally preserve the L10 exit under the NDCG gate.
```

## Runtime And Acceleration Note

The initial full eval used `corpus_batch_size=128` and underutilized the RTX 5080:

```text
GPU utilization around 31%
VRAM around 2.8GB / 16.3GB
```

The run was stopped at roughly `4,357,888 / 5,233,329` docs and resumed safely with:

```text
corpus_batch_size = 512
query_batch_size = 512
resume_rewind_docs = 4096
```

The resumed encoding speed improved to about `598 docs/s`, compared with the earlier observed several-hundred docs/s range. This confirms that larger corpus batches are the correct default for future full-corpus QAT fake-quant evaluation on this GPU.

Exact search timing:

| Exit | Search seconds | Queries/s | ms/query |
|---|---:|---:|---:|
| Final / L12 | 443.89 | 16.68 | 59.94 |
| L10 | 520.72 | 14.22 | 70.32 |

## Artifact Paths

```text
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_hotpotqa_test_metrics.json
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_corpus_meta.json
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_query_meta.json
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_final_corpus_768_f16.memmap
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_l10_corpus_768_f16.memmap
```

## Recommended Next Decision

Do not claim the current 1000-step checkpoint fully preserves both exits.

Recommended next options:

| Option | Purpose | Cost |
|---|---|---|
| Extend only `skip [2,8,9]` to 3000 steps | Test whether L10 NDCG recovers without changing method | medium |
| Add `probe_top4 [2,6,8,9]` 1000-step pilot | Test whether preserving one more sensitivity layer helps L10 | medium |
| Tighten pilot gate before full eval | Require L10 cosine >= 0.975 or mini NDCG gate before 5M eval | low |

Do not revive `full_int8`, `random3_control`, or `near_l10` for full evaluation unless the research question changes; they already failed the relevant pilot evidence.

