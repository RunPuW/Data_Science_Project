# probe_L10_vcr_uni Step 0/1 Baseline Report

Generated: 2026-04-30

## Scope

This report freezes the Step 0/1 baseline for `probe_L10_vcr_uni` before any v6-style QAT work starts.

No quantization, fake quant, ONNX, or TensorRT is used here.

## Model Path

`F:\bge_qat\probe_L10_vcr_uni`

Important files:

| File | Role |
|---|---|
| `model.safetensors` | 12-layer BERT encoder weights |
| `probe_head.pt` | saved final probe head, auxiliary only for now |
| `probe_head_L10.pt` | saved L10 probe head used for L10 baseline |
| `parser_para.json` | training/eval metadata |
| `angle.config` | AnglE/BGE-style pooling metadata |

## Layer / Output Convention

The model is a 12-layer BERT encoder. With `output_hidden_states=True`, Hugging Face returns 13 hidden states:

| Hidden state index | Meaning |
|---:|---|
| `hidden_states[0]` | embedding output before transformer blocks |
| `hidden_states[10]` | output after transformer block 10, i.e. zero-based `encoder.layer.9`; this is the L10 exit |
| `hidden_states[12]` | final/L12 output |

Pooling is CLS pooling.

## Official Baseline Convention

The official baseline convention for the quantization track is:

| Exit | Tensor source | Head |
|---|---|---|
| final / L12 | `hidden_states[12][:, 0]` | no final probe head |
| L10 | `hidden_states[10][:, 0]` | `probe_head_L10.pt` |

This convention matches the user-provided reference better than applying `probe_head.pt` to final output.

## Official BF16 Full HotpotQA Baseline

Command output:

`F:\bge_qat\eval_cache\probe_l10_vcr_uni_bf16_finalraw_l10head_seq256_hotpotqa_test_metrics.json`

Configuration:

| Field | Value |
|---|---|
| Precision | BF16 |
| Max sequence length | 256 |
| Corpus size | 5,233,329 |
| Queries | 7,405 |
| Final head mode | none |
| L10 head mode | `probe_head_L10.pt` |

Metrics:

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| final / L12 | 0.652291 | 0.682763 | 0.790479 | 0.818004 |
| L10 | 0.473113 | 0.503632 | 0.603781 | 0.642100 |

The L10 score aligns with the provided reference `L10=0.4724`; final aligns with the provided `probe_L10_vcr_uni=0.6520`.

## Auxiliary Head Diagnostic

Applying `probe_head.pt` to final output gives a lower final NDCG@10:

`F:\bge_qat\eval_cache\probe_l10_vcr_uni_bf16_dual_seq256_hotpotqa_test_metrics.json`

| Exit | Head convention | NDCG@10 |
|---|---|---:|
| final / L12 | `probe_head.pt` | 0.639073 |
| L10 | `probe_head_L10.pt` | 0.473113 |

This is retained only as a diagnostic. It should not be used as the official final/L12 baseline for the quantization track unless explicitly requested.

## Reporting Note: L12 Regression vs Original BGE

Original BGE-base was reported at about `0.7043`, while this `probe_L10_vcr_uni` final/L12 baseline is about `0.6523`.

The quantization experiments should compare against the probe model's own BF16 baseline, not against original BGE-base. The final/L12 regression should be explained as an early-exit training trade-off: VICReg/uniformity-style pressure and L10 supervision improve or shape intermediate-layer representations, but can regularize the final output away from the original BGE retrieval optimum.

This regression is a property of the fine-tuned probe model, not a quantization effect.

## Next Step

Run dual-output layer sensitivity:

Risk formula is fixed as:

```text
risk(layer) =
  0.5 * final_relative_drop
+ 0.5 * l10_relative_drop
+ normalized_ranking_drop

normalized_ranking_drop =
  (Spearman_before - Spearman_after) / Spearman_before
```

For Spearman comparison against the BF16 baseline similarity matrix, `Spearman_before = 1.0`.
