# Experimental Evaluation of Layer-Selective INT8 Quantization

This document is an English draft of the experiment chapter for the quantization study. The internal v6 branch is renamed in this draft as **Layer-Selective Mixed-Precision INT8 BGE (LSMP-INT8-BGE)**. The dual-exit model keeps its original name, **probe_L10_vcr_uni**.

The chapter covers both quantization tracks:

1. **LSMP-INT8-BGE**: the final-exit BGE quantization model without the L10 early-exit branch.
2. **probe_L10_vcr_uni**: the dual-exit L12/L10 probe model with an L10 early-exit head.

All numerical results below are taken from local experiment artifacts under `F:\bge_qat`.

---

## 1. Experimental Goals

The goal of this study is to quantize BGE-style retrieval encoders to an INT8-deployable form while preserving dense-retrieval quality. Unlike classification models, retrieval encoders are highly sensitive to small embedding-direction errors: a small perturbation in the embedding space can reorder nearest neighbors and degrade NDCG or recall. Therefore, the experiments evaluate not only tensor-level similarity but also full-corpus retrieval metrics.

The experiments address four questions:

1. Does full-layer INT8 quantization preserve BGE retrieval quality?
2. Can layer-selective mixed-precision QAT preserve the final BGE retrieval embedding?
3. Does ONNX QDQ TensorRT INT8 deployment preserve the quality observed during PyTorch fake-quant evaluation?
4. Can the same layer-selective idea transfer to a dual-exit L10 probe model?

---

## 2. Models and Naming

### 2.1 LSMP-INT8-BGE

**Layer-Selective Mixed-Precision INT8 BGE (LSMP-INT8-BGE)** is the academic name used in this chapter for the final v6 quantization branch.

It uses BGE-base-en-v1.5 as the base encoder and preserves quantization-sensitive layers in high precision:

```text
Protected layers: encoder layers 2, 8, and 9
Quantized layers: the remaining 9 transformer layers
```

The protected layers remain standard high-precision `nn.Linear` modules executed under BF16/FP16 mixed precision. The other transformer Linear/GEMM modules are replaced with TensorRT-compatible QAT Linear layers and exported as ONNX QDQ INT8.

The selected skip set is:

```python
SKIP_QUANT_LAYERS = {2, 8, 9}
```

BGE-base contains 12 transformer layers, with approximately 6 major Linear modules per layer:

- `attention.self.query`
- `attention.self.key`
- `attention.self.value`
- `attention.output.dense`
- `intermediate.dense`
- `output.dense`

Thus, protecting 3 layers keeps roughly 18 Linear modules in high precision and quantizes roughly 54 Linear modules.

### 2.2 probe_L10_vcr_uni

The second model is `probe_L10_vcr_uni`, a dual-exit model with:

```text
Final/L12 output: hidden_states[12][:, 0], no final probe head
L10 output:       hidden_states[10][:, 0] + frozen probe_head_L10.pt
```

The L10 exit corresponds to the output after zero-based `encoder.layer.9`. The frozen L10 probe head is:

```text
F:\bge_qat\probe_L10_vcr_uni\probe_head_L10.pt
```

The main L10 QAT checkpoint evaluated in this chapter is:

```text
F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_no_l10_nce_1000\checkpoint_1000
```

Although this checkpoint name contains the internal branch label, the model in the chapter is reported as `probe_L10_vcr_uni`.

---

## 3. Quantization Design

### 3.1 QAT and QDQ Format

Both tracks use Quantization-Aware Training (QAT). During training, fake-quantization modules simulate INT8 rounding and clipping while gradients are still updated in floating point.

The TensorRT-compatible quantization format is ONNX QDQ:

```text
QuantizeLinear + DequantizeLinear
```

For LSMP-INT8-BGE, the QAT configuration is:

| Tensor | Quantization scheme |
|---|---|
| Activation | per-tensor symmetric INT8 |
| Weight | per-channel symmetric INT8, `ch_axis=0` |
| Export | ONNX QDQ graph |
| Deployment backend | ONNX Runtime TensorRT Execution Provider |

### 3.2 Layer-Selective Mixed Precision

Full-model INT8 QAT failed to preserve BGE retrieval embeddings. Earlier full-INT8 branches produced substantially lower Mini-G7 cosine similarity:

| Branch | Quantization strategy | Mini-G7 cosine | Status |
|---|---|---:|---|
| v4 teacher-anchored full INT8 QAT | all target layers quantized | 0.96950 at 1000 steps | failed |
| v4 low-NCE continuation | all target layers quantized | 0.97107 at 2000 steps | failed |
| v5 hidden-state distillation | all target layers quantized | 0.97032 at 1000 steps | failed |
| LSMP-INT8-BGE | protect layers 2/8/9 | 0.98346 at 5000 steps | selected |

The layer-sensitivity analysis identified layers 2, 8, and 9 as the key quantization-sensitive layers. The final method protects these layers and quantizes the remaining layers.

For the L10 probe model, an independent dual-output layer-sensitivity scan produced the following risk ranking:

| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop |
|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.039876 | 0.001983 | 0.025296 | 0.026236 |
| 2 | 2 | 0.031998 | 0.000000 | 0.007465 | 0.028265 |
| 3 | 8 | 0.018456 | 0.003045 | 0.006477 | 0.013695 |
| 4 | 6 | 0.013792 | 0.000000 | 0.003139 | 0.012222 |
| 5 | 10 | 0.013235 | 0.010307 | 0.000000 | 0.008081 |
| 6 | 7 | 0.012468 | 0.000000 | 0.004439 | 0.010249 |
| 7 | 4 | 0.011914 | 0.002853 | 0.008715 | 0.006130 |
| 8 | 3 | 0.008153 | 0.007373 | 0.000302 | 0.004315 |
| 9 | 5 | 0.006690 | 0.000000 | 0.000000 | 0.006690 |
| 10 | 1 | 0.004153 | 0.000000 | 0.002377 | 0.002965 |
| 11 | 0 | 0.001594 | 0.000000 | 0.000000 | 0.001594 |
| 12 | 11 | 0.001167 | 0.000000 | 0.000000 | 0.001167 |

The top three sensitive layers are again `{2, 8, 9}`, with layer 9 ranked highest because it directly feeds the L10 exit. This supports the transferability of the layer-selective idea from the final-exit BGE model to the dual-exit probe model.

The layer-risk formula for the L10 probe scan is:

```text
risk(layer) =
  0.5 * final_relative_drop
+ 0.5 * l10_relative_drop
+ normalized_ranking_drop

normalized_ranking_drop =
  0.5 * (1 - final_spearman_to_bf16)
+ 0.5 * (1 - l10_spearman_to_bf16)
```

The corresponding figures are:

```text
F:\bge_qat\figures\layer_risk_assessment\layer_risk_assessment_comparison.png
F:\bge_qat\figures\layer_risk_assessment\probe_L10_vcr_uni_layer_risk_components.png
F:\bge_qat\figures\layer_risk_assessment\probe_L10_vcr_uni_ranked_layer_risk.png
```

---

## 4. Quantization Training Data

### 4.1 LSMP-INT8-BGE QAT Data

LSMP-INT8-BGE is trained on MS MARCO cross-encoder mined hard-negative triplets:

```text
Training file:
F:\bge_qat\data\msmarco_ce_train_v4.jsonl

Holdout file:
F:\bge_qat\data\v4_mini_g7_holdout.jsonl
```

The training file is derived from:

```text
F:\bge_qat\data\msmarco_ce_query_bucket_cache_allsrc.jsonl
```

The split script is:

```text
F:\bge_qat\legacy_experiments\extract_holdout.py
```

It uses random seed 42 and selects 1000 random examples for the Mini-G7 holdout set:

```text
source:  msmarco_ce_query_bucket_cache_allsrc.jsonl
holdout: v4_mini_g7_holdout.jsonl
train:   msmarco_ce_train_v4.jsonl
seed:    42
```

Each MS MARCO training row contains a query, a positive passage, and negative passages grouped into CE-mined difficulty buckets:

```text
hard_negs
medium_negs
easy_negs
```

The QAT dataloader samples negatives with:

```text
hard_prob   = 0.8
medium_prob = 0.2
easy_prob   = 0.0
```

The cross-encoder scores (`score`, `pos_score`, and `margin`) are used only during offline negative mining and bucket construction. They are not used as loss weights or soft labels during QAT. During QAT, the dataloader reads only text fields and randomly samples a negative passage from the selected bucket.

### 4.2 probe_L10_vcr_uni QAT Data

The L10 probe QAT track uses a mixed MS MARCO + NQ hard-negative dataset:

```text
MS MARCO source:
F:\bge_qat\data\msmarco_ce_query_bucket_cache_allsrc.jsonl

NQ source:
F:\bge_qat\data\nq_hard_negatives\train

Holdout:
F:\bge_qat\data\v4_mini_g7_holdout.jsonl
```

The 100-step smoke test uses:

```text
MS MARCO 20k + NQ 2k
```

The 1000-step pilot uses:

```text
MS MARCO 100k + NQ 10k
```

The L10 QAT dataloader also uses:

```text
hard_prob   = 0.8
medium_prob = 0.2
easy_prob   = 0.0
batch size  = 8 triplets
precision   = BF16 autocast
```

HotpotQA is not used for QAT training. It is reserved for full retrieval evaluation.

---

## 5. Quantization Loss Functions

### 5.1 LSMP-INT8-BGE Loss

LSMP-INT8-BGE uses a teacher-anchored retrieval distillation objective:

```text
L =
  0.5 * L_nce
+ 2.5 * L_emb
+ 1.0 * L_sim
```

The InfoNCE term is:

```text
L_nce = CE((Q_s D_s^T) / tau, labels)
```

where:

```text
Q_s = student query embeddings
D_s = student document embeddings
tau = 0.02
```

The embedding distillation term is:

```text
L_emb =
0.5 * [
  1 - mean(cos(Q_s, Q_t))
+ 1 - mean(cos(D_s, D_t))
]
```

The similarity-matrix distillation term is:

```text
S_s = Q_s D_s^T
S_t = Q_t D_t^T

L_sim =
KL(
  softmax(S_t / tau)
  ||
  softmax(S_s / tau)
) * tau^2
```

The teacher is a frozen high-precision copy of the same base model. Its outputs are detached. The student contains fake-quantized Linear layers except for protected layers 2, 8, and 9.

### 5.2 probe_L10_vcr_uni Loss

The L10 probe model has two exits and therefore uses a dual-output loss:

```text
L =
  0.5 * L_nce_final
+ 2.5 * L_emb_final
+ 1.0 * L_sim_final
+ 2.5 * L_emb_l10
+ 0.5 * L_sim_l10
+ 0.0 * L_nce_l10
```

For the main checkpoint `v6_probe_top3_no_l10_nce_1000`, the L10 InfoNCE weight is intentionally set to zero:

```text
lambda_nce_l10 = 0.0
```

Thus, the final exit receives InfoNCE, embedding distillation, and similarity distillation, while the L10 exit is preserved through embedding and similarity distillation only. The L10 probe head is frozen throughout QAT.

One ablation uses an additional low-weight L10 InfoNCE term:

```text
+ 0.25 * L_nce_l10
```

This ablation did not improve the final L10 full-corpus result.

---

## 6. Training Configuration

### 6.1 LSMP-INT8-BGE

| Parameter | Value |
|---|---:|
| batch size | 8 triplets |
| max sequence length | 512 |
| precision | BF16 autocast |
| base learning rate | 5e-7 |
| minimum learning rate | 1e-7 |
| warmup steps | 200 |
| weight decay | 0.01 |
| max grad norm | 1.0 |
| observer freeze step | 500 |
| temperature | 0.02 |
| pooling | CLS |
| query prefix | `Represent this sentence for searching relevant passages:` |

The training proceeds in two stages:

| Stage | Steps | Mini-G7 cosine |
|---|---:|---:|
| mixed-precision pilot | 1000 | 0.98295 |
| continued training | 5000 | 0.98346 |

The 1000-step pilot did not reach the original 0.985 proxy threshold but entered the 0.980-0.984 band, triggering continued training to 5000 steps. The final 5000-step model reached Mini-G7 cosine 0.98346 and was then evaluated on full HotpotQA retrieval.

### 6.2 probe_L10_vcr_uni

The L10 probe QAT setup is:

| Parameter | 100-step smoke | 1000-step pilot |
|---|---:|---:|
| MS MARCO samples | 20k | 100k |
| NQ samples | 2k | 10k |
| batch size | 8 triplets | 8 triplets |
| max sequence length | 256 | 256 |
| precision | BF16 autocast | BF16 autocast |
| base learning rate | 5e-7 | 5e-7 |
| observer freeze | step 50 | step 250 |
| eval set | 64 held-out triplets | 64 held-out triplets |
| L10 head | frozen | frozen |
| teacher | frozen BF16 copy | frozen BF16 copy |

The primary 1000-step L10 setting is:

```text
skip_layers = [2, 8, 9]
lambda_nce_l10 = 0.0
checkpoint = F:\bge_qat\train_res\probe_l10_qat_pilot_1000\v6_probe_top3_no_l10_nce_1000\checkpoint_1000
```

---

## 7. Full-Corpus Evaluation Protocol

Full retrieval evaluation uses HotpotQA:

```text
Corpus size: 5,233,329 passages
Queries:     7,405
Embedding dimension: 768
```

LSMP-INT8-BGE is evaluated at max sequence length 512. The L10 probe track is evaluated at max sequence length 256.

The main metrics are:

```text
NDCG@10
NDCG@100
Recall@100
MRR
```

Exact search is performed over cached memmap embeddings. Encoding and exact-search timing are reported separately from standalone TensorRT encoding benchmarks.

---

## 8. LSMP-INT8-BGE Quality Results

### 8.1 Original BGE, Full INT8, and Layer-Selective INT8

The reported original BGE HotpotQA NDCG@10 baseline is:

```text
Original BGE reported NDCG@10 = 0.704300
```

The all-layer INT8 QAT result is:

```text
NDCG@10 = 0.666410
absolute drop = -0.037890
relative drop = -5.38%
```

LSMP-INT8-BGE improves over this all-layer INT8 baseline and is also above the reported original BGE NDCG@10:

| Model | NDCG@10 | Delta vs original BGE | Relative delta |
|---|---:|---:|---:|
| Original BGE reported | 0.704300 | 0.000000 | 0.00% |
| All-layer INT8 QAT | 0.666410 | -0.037890 | -5.38% |
| LSMP-INT8-BGE PyTorch fake-quant | 0.708594 | +0.004294 | +0.61% |
| LSMP-INT8-BGE ONNX/TensorRT INT8 | 0.707732 | +0.003432 | +0.49% |

Figure artifact:

```text
F:\bge_qat\figures\v6_vs_original_bge\quality_ndcg10_original_bge_vs_v6.png
```

### 8.2 PyTorch Fake-Quant Full HotpotQA

Formal PyTorch fake-quant result:

```text
F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json
```

| Metric | Value |
|---|---:|
| NDCG@10 | 0.7085935325 |
| NDCG@100 | 0.7395224307 |
| Recall@100 | 0.8608372721 |
| MRR | 0.8487094692 |
| Queries | 7405 |

### 8.3 ONNX QDQ TensorRT INT8 Deployment Quality

Formal TensorRT INT8 deployment result:

```text
F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json
```

| Encoder | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| PyTorch fake-quant, seq512 | 0.708594 | 0.739522 | 0.860837 | 0.848709 |
| ONNX QDQ TensorRT INT8, seq512 | 0.707732 | 0.738308 | 0.861918 | 0.847172 |
| Absolute delta | -0.000862 | -0.001215 | +0.001080 | -0.001537 |
| Relative delta | -0.12% | -0.16% | +0.13% | -0.18% |

This confirms that the training-time fake-quant retrieval quality survives ONNX QDQ TensorRT deployment with only a small ranking perturbation.

---

## 9. LSMP-INT8-BGE Deployment Diagnostics

### 9.1 ONNX/TensorRT Layer Precision Evidence

The TensorRT deployment diagnostic reports:

| Item | Result |
|---|---:|
| Target quantized MatMul/Gemm count, excluding layers 2/8/9 | 54 |
| QDQ node count | Q=90, DQ=90 |
| INT8 QDQ engine size | about 159-160 MB |
| FP16 base engine size | about 220-223 MB |
| INT8 precision-tag coverage | 100% target-name mapping |
| Coverage label | high |
| Invalid precision warnings | 90 on most newly built INT8 engines |

The diagnostic artifact is:

```text
F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.json
```

TensorRT build logs show warnings of the form:

```text
DequantizeLinear ... [SCALE] has invalid precision Int8, ignored
```

Therefore, TensorRT inspector precision labels should not be interpreted as final proof of actual runtime INT8 tactics. The current evidence supports a runnable ONNX QDQ TensorRT INT8 deployment with high precision-tag coverage, but full tactic-level coverage remains unproven without `trtexec --dumpLayerInfo` or equivalent layer/tactic inspection.

### 9.2 Export Quality Gate

The export quality gate compares ONNX outputs against the BF16 reference:

| Compared encoder | Query cosine mean / p1 | Doc cosine mean / p1 | Spearman | Top10 overlap mean / p5 |
|---|---:|---:|---:|---:|
| ONNX QDQ CUDA vs BF16 base | 0.980430 / 0.975494 | 0.991627 / 0.984242 | 0.961176 | 0.9125 / 0.8350 |
| ONNX QDQ TRT vs BF16 base | 0.980854 / 0.976609 | 0.991710 / 0.982655 | 0.962068 | 0.9125 / 0.8000 |

The corrected deployment gate is:

```text
ONNX/TRT INT8 vs PyTorch BF16 base mean cosine >= 0.980
```

This gate passes.

---

## 10. LSMP-INT8-BGE Encoding Speed

The formal fixed-cache TensorRT benchmark compares TensorRT INT8 against TensorRT FP16 under the same benchmark path:

```text
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed_cache_reuse.json
```

| Workload | Batch | TRT FP16 texts/s | TRT INT8 texts/s | INT8 / FP16 |
|---|---:|---:|---:|---:|
| queries | 1 | 243.4 | 231.6 | 0.951x |
| queries | 8 | 1085.3 | 1146.2 | 1.056x |
| corpus | 32 | 1650.3 | 1740.2 | 1.054x |
| corpus | 64 | 1865.1 | 2093.9 | 1.123x |

The best isolated INT8-over-FP16 speedup is observed for corpus batch 64:

```text
1.123x, or +12.3%
```

Query batch 1 is slower:

```text
0.951x, or -4.9%
```

This shows that INT8 acceleration is workload-dependent. It is most useful for batched corpus encoding and should not be stated as a universal single-query latency gain.

Important reporting boundary:

```text
TensorRT INT8 / TensorRT FP16 = isolated quantization deployment speedup
PyTorch BF16 -> TensorRT INT8 = full deployment-path speedup, not pure quantization speedup
```

---

## 11. probe_L10_vcr_uni Quality Results

### 11.1 BF16 Baseline

Formal BF16 baseline:

```text
F:\bge_qat\eval_cache\probe_l10_vcr_uni_bf16_finalraw_l10head_seq256_hotpotqa_test_metrics.json
```

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final/L12 | 0.652291 | 0.682763 | 0.790479 | 0.818004 |
| L10 | 0.473113 | 0.503632 | 0.603781 | 0.642100 |

The L12 drop from the reported original BGE baseline 0.7043 to 0.6523 is an existing early-exit/probe-model trade-off, not a quantization effect.

### 11.2 1000-Step Top-3 QAT Checkpoint

Primary checkpoint:

```text
skip_layers = [2, 8, 9]
steps = 1000
lambda_nce_l10 = 0.0
```

Metrics:

```text
F:\bge_qat\eval_cache\probe_l10_qat_v6_top3_1000_full_seq256_hotpotqa_test_metrics.json
```

| Exit | QAT NDCG@10 | BF16 NDCG@10 | Absolute delta | Relative delta |
|---|---:|---:|---:|---:|
| Final/L12 | 0.645218 | 0.652291 | -0.007073 | -1.08% |
| L10 | 0.456179 | 0.473113 | -0.016934 | -3.58% |

Full metrics:

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final/L12 | 0.645218 | 0.675868 | 0.785483 | 0.812710 |
| L10 | 0.456179 | 0.488128 | 0.595476 | 0.619473 |

The final/L12 exit passes the approved full-corpus gate, but the L10 exit remains below the target L10 gate of 0.460 NDCG@10.

### 11.3 3000-Step Top-3 + L10-NCE Ablation

A longer training run with a low-weight L10 InfoNCE term was evaluated:

```text
skip_layers = [2, 8, 9]
steps = 3000
lambda_nce_l10 = 0.25
```

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final/L12 | 0.644885 | 0.675243 | 0.784875 | 0.810530 |
| L10 | 0.452979 | 0.484805 | 0.592032 | 0.616616 |

This run did not improve the L10 result; it reduced L10 NDCG@10 from 0.456179 to 0.452979.

### 11.4 Top-4 Protected-Layer Ablation

The sensitivity review also tested a corrected top-4 skip set:

```text
skip_layers = [2, 4, 8, 9]
steps = 1000
```

This protects 4 transformer layers and quantizes 48 Linear modules instead of 54.

| Exit | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| Final/L12 | 0.648619 | 0.678998 | 0.786901 | 0.815144 |
| L10 | 0.456823 | 0.488174 | 0.595949 | 0.618349 |

The top-4 setting improves the final/L12 result relative to top-3 and slightly improves L10, but L10 still remains below the 0.460 gate:

```text
top3 L10 NDCG@10 = 0.456179
top4 L10 NDCG@10 = 0.456823
gain = +0.000644
remaining gap to 0.460 = 0.003177
```

### 11.5 L10 Interpretation

The L10 experiments show that the layer-selective quantization idea transfers to the probe model for the final/L12 exit, but L10 remains more fragile. The same skip set `{2, 8, 9}` protects the main risk layers, yet the L10 ranking quality does not fully pass the approved gate. The most accurate conclusion is:

```text
Layer-selective QAT clearly improves over naive full INT8 and transfers to the dual-exit probe setting, but the current L10 exit is still not fully preserved under the formal full-corpus NDCG gate.
```

---

## 12. probe_L10_vcr_uni True INT8 Latency

The true INT8 L10 deployment benchmark uses exported ONNX QDQ graphs and ONNX Runtime TensorRT EP. It is not a PyTorch fake-quant timing.

Setup:

```text
GPU: NVIDIA GeForce RTX 5080
Batch size: 64
Sequence length: 128
Number of texts: 2048
```

ONNX graph statistics:

| Graph | Nodes | QuantizeLinear | DequantizeLinear |
|---|---:|---:|---:|
| FP16/L12 ONNX | 982 | 0 | 0 |
| FP16/L10 ONNX | 826 | 0 | 0 |
| QDQ INT8/L12 ONNX | 1375 | 108 | 108 |
| QDQ INT8/L10 ONNX | 1131 | 84 | 84 |

Cache-warm latency results:

| Mode | Batch | Texts/s | ms/text | P50 batch ms | P95 batch ms |
|---|---:|---:|---:|---:|---:|
| PyTorch BF16 L12 | 64 | 1523.83 | 0.6562 | 41.24 | 48.79 |
| PyTorch BF16 L10 | 64 | 1723.16 | 0.5803 | 36.88 | 40.77 |
| TensorRT FP16 L12 | 64 | 2656.33 | 0.3765 | 23.92 | 27.13 |
| TensorRT FP16 L10 | 64 | 2862.02 | 0.3494 | 22.36 | 24.69 |
| TensorRT INT8 L12 | 64 | 2992.31 | 0.3342 | 21.18 | 23.63 |
| TensorRT INT8 L10 | 64 | 3156.37 | 0.3168 | 20.18 | 21.57 |

Speedup breakdown:

| Comparison | Speedup | Meaning |
|---|---:|---|
| PyTorch BF16 L10 vs PyTorch BF16 L12 | 1.131x | early-exit gain in PyTorch |
| TensorRT FP16 L10 vs TensorRT FP16 L12 | 1.077x | early-exit gain after TensorRT optimization |
| TensorRT INT8 L12 vs TensorRT FP16 L12 | 1.126x | INT8 net gain at final exit |
| TensorRT INT8 L10 vs TensorRT FP16 L10 | 1.103x | INT8 net gain at L10 exit |
| TensorRT INT8 L10 vs TensorRT FP16 L12 | 1.188x | combined early-exit + INT8 gain in the same deployment runtime |
| TensorRT INT8 L10 vs PyTorch BF16 L12 | 2.071x | full deployment-path gain |

The fair same-runtime deployment comparison is:

```text
TensorRT INT8 L10 vs TensorRT FP16 L12 = 1.188x
```

The largest number, 2.071x, combines TensorRT deployment, early exit, and INT8 quantization. It should not be reported as pure quantization gain.

---

## 13. 256-Dimensional Retrieval Analysis

A direct 256-dimensional truncation analysis was also performed. This is not part of the QAT method and should not be described as Matryoshka Representation Learning.

| Method | Dim | Search seconds | QPS | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_gpu | 768 | 2.61 | 2834.6 | 0.70860 | 0.73953 | 0.86084 | 0.84873 |
| exact_gpu | 256 | 1.34 | 5546.2 | 0.63753 | 0.67092 | 0.80385 | 0.78469 |
| hnsw_existing_index | 768 | 7.22 | 1026.2 | 0.59021 | 0.61604 | 0.71263 | 0.72755 |
| hnsw_existing_index | 256 | 2.93 | 2528.7 | 0.52140 | 0.54764 | 0.64801 | 0.65742 |

Speed and storage:

| Comparison | Result |
|---|---:|
| exact 256d vs exact 768d | 1.96x faster |
| HNSW 256d vs HNSW 768d | 2.46x faster |
| 768d HNSW index | 8.82 GB |
| 256d HNSW index | 3.46 GB |
| 256d index shrink factor | 2.55x smaller |

Direct truncation yields clear system-level benefits but loses too much quality, with approximately 9-12% relative quality degradation. It motivates future prefix-trained or Matryoshka-style retrieval training but is not counted as a solved result in this work.

---

## 14. Summary of Main Findings

The experiments support the following conclusions.

First, all-layer INT8 QAT substantially harms BGE retrieval quality. The all-layer INT8 baseline obtains NDCG@10 0.666410, a 5.38% relative drop from the reported original BGE baseline of 0.704300.

Second, protecting a small set of sensitive layers is sufficient to recover final-exit retrieval quality. LSMP-INT8-BGE reaches NDCG@10 0.708594 under PyTorch fake-quant evaluation and 0.707732 after ONNX QDQ TensorRT INT8 deployment.

Third, deployment quality is preserved. The TensorRT INT8 model is only 0.12% lower than the PyTorch fake-quant model on NDCG@10 and remains 0.49% higher than the reported original BGE baseline.

Fourth, TensorRT INT8 speedup is real but workload-dependent. The strongest isolated INT8-over-FP16 gain is 1.123x for corpus batch 64, while query batch 1 is slower at 0.951x.

Fifth, the L10 probe experiments show partial transfer of the layer-selective idea. The final/L12 exit is preserved within the approved gate, but the L10 exit remains below the formal NDCG@10 threshold. The L10 results reveal that early-exit embeddings are more ranking-sensitive than the final embedding under INT8 QAT.

Finally, the deployment evidence should be stated conservatively. ONNX QDQ TensorRT INT8 runs successfully and improves batched throughput, but actual TensorRT INT8 tactic coverage is not fully proven without `trtexec --dumpLayerInfo` or equivalent layer-level runtime inspection.

---

## 15. Suggested Paper Wording

We propose **Layer-Selective Mixed-Precision INT8 BGE (LSMP-INT8-BGE)**, a QAT method for dense retrieval encoders that protects a small set of quantization-sensitive transformer layers while quantizing the remaining Linear/GEMM modules with TensorRT-compatible QDQ INT8. Full-model INT8 QAT reduces HotpotQA NDCG@10 to 0.666410, a 5.38% relative drop from the reported original BGE baseline. In contrast, LSMP-INT8-BGE protects layers 2, 8, and 9 and recovers retrieval quality: it achieves NDCG@10 0.708594 in PyTorch fake-quant evaluation and 0.707732 after ONNX/TensorRT INT8 deployment. The deployed INT8 model is only 0.12% lower than the fake-quant model and remains 0.49% above the reported original BGE baseline. Fixed-cache TensorRT benchmarks show small but measurable INT8-over-FP16 throughput gains in batched encoding workloads, peaking at 1.123x for corpus batch 64. We further evaluate the same quantization principle on the dual-exit `probe_L10_vcr_uni` model. The layer-sensitivity ranking again identifies layers 2, 8, and 9 as high-risk, but the L10 exit remains more fragile: the best evaluated L10 QAT setting reaches NDCG@10 0.456823, still below the BF16 L10 baseline 0.473113 and the formal 0.460 gate. These results indicate that layer-selective mixed precision is effective for preserving final BGE retrieval embeddings, while early-exit retrieval requires additional L10-specific objectives or calibration.

