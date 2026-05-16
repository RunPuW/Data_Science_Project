# Probe L10 Mini-NDCG Calibration

Date: 2026-05-01

Mini corpus construction:

```text
all HotpotQA test qrels-positive docs
+ fixed hash-selected distractors
= 100000 total docs
```

This is a pilot gate calibration corpus, not a formal full-corpus result.

| Item | Value |
|---|---:|
| Target docs | 100000 |
| Selected docs | 100000 |
| Relevant docs included | 13783 |
| Distractors included | 86217 |
| Query at-least-one-relevant coverage | 1.0000 |
| Query all-relevant coverage | 1.0000 |

## Calibration Results

| Exit | Mini NDCG@10 | Full NDCG@10 | Mini - Full |
|---|---:|---:|---:|
| Final / L12 | 0.818813 | 0.645218 | +0.173596 |
| L10 | 0.651742 | 0.456179 | +0.195563 |

Full mini metrics:

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final / L12 | 0.818813 | 0.842426 | 0.923093 | 0.941645 |
| L10 | 0.651742 | 0.684545 | 0.790412 | 0.819445 |

Recommended use:

```text
Use this only as a cheap ranking-aware pilot signal.
Do not present it as official HotpotQA retrieval quality.
Full 5.2M evaluation remains the formal gate.
```
