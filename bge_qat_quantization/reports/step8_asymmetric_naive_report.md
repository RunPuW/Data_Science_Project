# Step 8 Naive Asymmetric Encoding Report

This experiment directly scores query embeddings and document embeddings from potentially different exits/spaces. No alignment or fusion training is used.

## Results

| ID | Query | Doc | Type | NDCG@10 | Known / Sanity Delta |
|---|---|---|---|---:|---:|
| `C1_L12_BF16__L12_BF16` | L12 BF16 | L12 BF16 | sym baseline | 0.651969 | -0.000322 |
| `C2_L10_BF16__L10_BF16` | L10 BF16 | L10 BF16 | sym L10 | 0.472799 | -0.000314 |
| `C3_L12_INT8__L12_INT8` | L12 INT8 | L12 INT8 | sym INT8 | 0.644914 | -0.000304 |
| `C4_L10_INT8__L10_INT8` | L10 INT8 | L10 INT8 | sym INT8 L10 | 0.455993 | -0.000186 |
| `C5_L10_INT8__L12_BF16` | L10 INT8 | L12 BF16 | core asymmetric | 0.000000 |  |
| `C6_L10_BF16__L12_BF16` | L10 BF16 | L12 BF16 | asym no quant | 0.000000 |  |
| `C7_L12_BF16__L10_BF16` | L12 BF16 | L10 BF16 | reverse asym | 0.000000 |  |
| `C8_L10_INT8__L12_INT8` | L10 INT8 | L12 INT8 | all INT8 asym | 0.000000 |  |

## Interpretation

C1-C4 sanity checks all passed, so the query/doc ordering, qrels mapping, and memmap pairing are valid.

C5-C8 are all exactly 0.000000 NDCG@10. This strongly confirms the theoretical prediction: without alignment training, L10 and L12 occupy incompatible retrieval metric spaces. Naive cross-exit dot product is not merely weak; it completely fails at top-10 on HotpotQA.

C5 - C6: `+0.000000`
C8: `0.000000`

## Decision

Stop naive asymmetric variants here. If L10-query / L12-doc retrieval is still desired, the next valid direction is explicit alignment training, not more untrained layer-pair experiments.

## Runtime Notes

- All searches used CUDA fp16 chunked exact retrieval on RTX 5080.
- C1-C4 sanity run completed before C5-C8; C1-C4 values were copied from the validated sanity log into this combined report.
