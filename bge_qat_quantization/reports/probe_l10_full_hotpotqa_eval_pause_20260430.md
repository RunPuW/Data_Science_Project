# Probe L10 Full HotpotQA Eval Pause Note

Date: 2026-04-30

The full 5.2M HotpotQA dual-exit evaluation for the passing QAT checkpoint was intentionally paused because the remaining runtime is clearly greater than 1 hour.

## Current Status

| Item | Value |
|---|---:|
| Cache prefix | `probe_l10_qat_v6_top3_1000_full_seq256` |
| Total corpus docs | 5,233,329 |
| Contiguous encoded docs saved | 580,736 |
| Progress | 11.097% |
| Remaining corpus docs | 4,652,593 |
| Observed average speed | ~319 docs/s |
| Estimated remaining corpus encoding time | ~4.05 hours |
| Extra query encoding + exact search | additional time after corpus encoding |

The full eval had been running for roughly 30 minutes. At the observed throughput, continuing tonight would exceed the 1-hour limit.

## Preserved Artifacts

Partial memmaps are preserved here:

```text
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_corpus_ids.u64.memmap
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_final_corpus_768_f16.memmap
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_l10_corpus_768_f16.memmap
```

Progress sidecar:

```text
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_partial_progress.json
```

## Resume Support

`F:\bge_qat\eval_probe_l10_qat_checkpoint.py` has been updated to resume partial corpus memmaps when:

- the same `--cache-prefix` is used;
- the partial memmap files exist;
- no `--rebuild` flag is passed;
- `corpus_meta.json` does not exist yet.

Important: do not pass `--rebuild` tomorrow unless you intentionally want to discard the partial progress and start from zero.

## Resume Command For Tomorrow

```powershell
$env:HF_DATASETS_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
& 'D:\Anaconda2025\envs\ESE\python.exe' 'F:\bge_qat\eval_probe_l10_qat_checkpoint.py' `
  --checkpoint-dir 'F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_no_l10_nce_1000\checkpoint_1000' `
  --cache-prefix 'probe_l10_qat_v6_top3_1000_full_seq256' `
  --qrels-split test `
  --max-seq-length 256 `
  --corpus-batch-size 128 `
  --query-batch-size 128 `
  --search-query-chunk-size 128 `
  --search-corpus-chunk-size 65536 `
  --top-k 100 `
  --log-every-docs 100000
```

Expected behavior tomorrow:

```text
Resuming partial corpus cache at doc 580736/5233329
```

## Gate To Check After Completion

Use the probe BF16 baseline, not original BGE:

| Exit | Required NDCG@10 gate |
|---|---:|
| Final / L12 | >= 0.640 |
| L10 | >= 0.460 |

Only the passing 1000-step setting should receive this full evaluation:

```text
v6_probe_top3_no_l10_nce_1000
skip_layers = [2, 8, 9]
lambda_nce_l10 = 0.0
```

