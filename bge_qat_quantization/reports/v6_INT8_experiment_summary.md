# BGE-base v6 INT8 实验整理

生成日期：2026-05-10  
项目目录：`F:\bge_qat`

本文整理的是 **v6-core INT8 量化主线**：不包含后续 L10 early-exit 分支作为主结果。L10 相关实验可以作为后续扩展，但本文主结论只讨论 **原始/基线 BGE final exit 与 v6-core 无 L10 的 INT8 QAT / TensorRT 部署**。

---

## 1. 一句话结论

v6 的核心贡献不是继续硬做全模型 INT8，而是通过 layer sensitivity analysis 找到 BGE 检索模型里对量化最敏感的层：

```python
SKIP_QUANT_LAYERS = {2, 8, 9}
```

然后采用 **mixed-precision INT8 QAT**：

- layer `2, 8, 9` 保留 FP16/BF16。
- 其余 9 个 Transformer layer 的主要 Linear/GEMM 走 TRT-compatible QDQ INT8 QAT。
- 训练后导出 ONNX QDQ，再用 TensorRT 部署。

最终结果：

| 对比 | 结论 |
|---|---|
| 原始 BGE reported NDCG@10 `0.7043` vs v6 QAT fake-quant `0.708594` | v6 训练态高 `+0.61%` |
| 原始 BGE reported NDCG@10 `0.7043` vs v6 TensorRT INT8 `0.707732` | v6 部署态高 `+0.49%` |
| v6 QAT fake-quant vs v6 TensorRT INT8 | 部署后 NDCG@10 只低 `-0.12%` |
| TensorRT INT8 vs TensorRT FP16 | batched workloads 下最高 `1.123x`，即 `+12.3%` |

最稳的汇报表述：

> v6-core 在不牺牲 HotpotQA 检索质量的前提下，实现了可部署的 ONNX QDQ TensorRT INT8。相对原始 BGE reported baseline，部署态 NDCG@10 仍有约 `+0.49%` 提升；相对 TensorRT FP16，INT8 在 batch 文档编码场景最高带来 `+12.3%` 吞吐提升。

---

## 2. 关键概念

### 2.1 QAT

QAT 是 Quantization-Aware Training，量化感知训练。

它发生在训练阶段，作用是让模型提前适应 INT8 量化误差。训练时并不真正用 INT8 kernel 加速，而是在 forward 里模拟 INT8 的 round / clamp / dequantize：

```text
FP/BF16 tensor -> fake quant to INT8 range -> dequantize back -> continue training
```

QAT 负责解决的问题是：

```text
量化后检索质量不要崩。
```

### 2.2 TRT / TensorRT

TRT 是 TensorRT，NVIDIA 的 GPU 推理优化引擎。

它发生在部署/推理阶段。TensorRT 会读取 ONNX 图，做图优化、算子融合、kernel/tactic 选择、显存规划，并尽可能用 FP16 或 INT8 kernel 执行。

TensorRT 负责解决的问题是：

```text
已经训练好的模型怎么在 NVIDIA GPU 上跑得更快。
```

### 2.3 QDQ

QDQ 是 ONNX 图里的显式量化格式：

```text
QuantizeLinear + DequantizeLinear
```

TensorRT 看到 QDQ 节点后，可以据此选择 INT8 tactic。v6 导出的部署图是：

```text
PyTorch QAT checkpoint -> ONNX QDQ -> TensorRT INT8 engine
```

---

## 3. 为什么 v6 不做全模型 INT8

v4/v5 已经证明，全模型 per-tensor activation INT8 对 BGE retrieval embedding 太激进。

| 分支 | 方法 | Mini-G7 cosine | 结论 |
|---|---|---:|---|
| v4 teacher-anchored full INT8 QAT | output distillation | 0.96950 at 1000 steps | 失败 |
| v4 low-NCE continuation | 降低 NCE 后继续训练 | 0.97107 at 2000 steps | 失败 |
| v5 layer-wise hidden distillation | 加 hidden-state distillation | 0.97032 at 1000 steps | 失败 |
| v6 mixed precision | 跳过敏感层 2/8/9 | 0.98346 at 5000 steps | 进入正式 HotpotQA |

这个结果说明问题不是简单的学习率、NCE 权重或蒸馏损失不够，而是某些层对 INT8 量化误差非常敏感。继续强行全层 INT8 会破坏 embedding geometry，导致最近邻排序变化。

---

## 4. Layer Sensitivity 结论

v6 前置实验通过 layer sensitivity analysis 识别出主要风险层：

```text
layers 2, 8, 9
```

这些层对 embedding 方向和检索排序影响最大。v6 因此采用保护敏感层的 mixed-precision 方案：

| 层类型 | 精度策略 |
|---|---|
| encoder layer 2 / 8 / 9 | 保留 FP16/BF16，不做 fake quant |
| 其他 9 个 encoder layer | 主要 Linear/GEMM 做 QDQ INT8 QAT |

BGE-base 有 12 个 Transformer encoder layer，每层通常有 6 个主要 Linear：

- `attention.self.query`
- `attention.self.key`
- `attention.self.value`
- `attention.output.dense`
- `intermediate.dense`
- `output.dense`

总计约 72 个 Linear。跳过 3 层相当于保护约 18 个 Linear，剩余约 54 个 Linear 进入 QAT fake quant。

---

## 5. v6 QAT 训练配置

v6 沿用 teacher-anchored 思路：student 是量化模型，teacher 是高精度基线模型。目标不是让 student 任意 fine-tune，而是在 INT8 噪声下尽量保持 teacher 的 embedding 空间和相似度结构。

核心配置：

```text
base_lr = 5e-7
min_lr = 1e-7
warmup_steps = 200
observer_freeze_step = 500
lambda_nce = 0.5
lambda_emb = 2.5
lambda_sim = 1.0
precision = bf16
```

损失函数：

```text
loss = 0.5 * InfoNCE
     + 2.5 * embedding distillation
     + 1.0 * similarity distillation
```

量化配置：

| 项目 | 设置 |
|---|---|
| Activation quantization | per-tensor symmetric INT8 |
| Weight quantization | per-channel symmetric INT8, `ch_axis=0` |
| Export format | ONNX QDQ |
| Deployment backend | ONNX Runtime + TensorRT EP / TensorRT engine |

Observer 策略：

```text
0 - 500 steps: observer 更新 scale
500+ steps: observer freeze，scale 固定
```

这样做是为了避免训练后期 scale 持续漂移，让模型围绕稳定的量化规则收敛。

---

## 6. 训练路径与质量结果

### 6.1 v6-mixed-1000

1000-step pilot 的 Mini-G7 cosine：

| Step | Mini-G7 cosine |
|---:|---:|
| 250 | 0.98290 |
| 500 | 0.98266 |
| 750 | 0.98284 |
| 1000 | 0.98295 |

结果明显优于 v4/v5 的 `0.97` 平台，但还没有达到原始 `0.985` proxy target，因此继续训练到 5000 steps。

### 6.2 v6-mixed-5000

5000-step 结果：

```text
Mini-G7 cosine = 0.98346
```

虽然仍未达到原始 G7 proxy target `0.985`，但完整 HotpotQA G8 评估证明这个 proxy 对最终检索质量过于保守。

### 6.3 PyTorch v6 fake-quant 正式 HotpotQA 结果

正式质量文件：

```text
F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json
```

配置：

| 项目 | 值 |
|---|---|
| Encoder | `pytorch_v6_fakequant` |
| Corpus size | 5,233,329 |
| Queries | 7,405 |
| Embedding dim | 768 |
| Max sequence length | 512 |

结果：

| Metric | Value |
|---|---:|
| NDCG@10 | 0.7085935325 |
| NDCG@100 | 0.7395224307 |
| Recall@100 | 0.8608372721 |
| MRR | 0.8487094692 |

---

## 7. 原始 BGE vs v6-core 质量对比

本地没有原始 BGE 的完整四项 metrics JSON，因此这里只使用报告中已有的原始 BGE HotpotQA NDCG@10 reported baseline：

```text
Original BGE reported NDCG@10 ~= 0.7043
```

对比结果：

| Model | NDCG@10 | Delta vs original BGE | Relative delta |
|---|---:|---:|---:|
| Original BGE reported | 0.704300 | 0 | 0 |
| v6 QAT fake-quant | 0.708594 | +0.004294 | +0.61% |
| v6 ONNX/TensorRT INT8 | 0.707732 | +0.003432 | +0.49% |

对应图表：

```text
F:\bge_qat\figures\v6_vs_original_bge\v6_vs_original_bge_dashboard.png
F:\bge_qat\figures\v6_vs_original_bge\quality_ndcg10_original_bge_vs_v6.png
F:\bge_qat\figures\v6_vs_original_bge\quality_gain_percent_vs_original_bge.png
```

解释：

- v6 QAT fake-quant 是训练态的质量结果。
- v6 TensorRT INT8 是真实部署态结果。
- TensorRT INT8 比 QAT fake-quant 略低，是 ONNX export、QDQ scale、TensorRT kernel/tactic、图优化带来的部署数值差异。
- 但部署态仍高于原始 BGE reported baseline。

---

## 8. 部署质量：QAT fake-quant vs TensorRT INT8

正式部署质量文件：

```text
F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json
```

正式 apples-to-apples 对比：

| Encoder | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|
| PyTorch v6 fake-quant, seq512 | 0.708594 | 0.739522 | 0.860837 | 0.848709 |
| ONNX QDQ TensorRT INT8, seq512 | 0.707732 | 0.738308 | 0.861918 | 0.847172 |
| Delta | -0.000862 | -0.001215 | +0.001080 | -0.001537 |
| Relative delta | -0.12% | -0.16% | +0.13% | -0.18% |

结论：

```text
v6 ONNX QDQ TensorRT INT8 部署后，完整 HotpotQA 检索质量基本保持。
```

这个结果说明 QAT 训练态的质量可以迁移到真实 TensorRT 部署态。

---

## 9. Export Quality Gate

脚本：

```text
F:\bge_qat\validate_export_quality_v6.py
```

输出：

```text
F:\bge_qat\eval_cache\export_quality_v6\smoke_export_quality_vs_base_bf16.md
F:\bge_qat\eval_cache\export_quality_v6\smoke_export_quality_vs_base_bf16.json
```

修正后的主 gate：

```text
ONNX/TRT INT8 vs PyTorch BF16 base mean cosine >= 0.980
```

结果：

| Compared encoder | Query cosine mean / p1 | Doc cosine mean / p1 | Spearman | Top10 overlap mean / p5 |
|---|---:|---:|---:|---:|
| ONNX QDQ CUDA vs BF16 base | 0.980430 / 0.975494 | 0.991627 / 0.984242 | 0.961176 | 0.9125 / 0.8350 |
| ONNX QDQ TRT vs BF16 base | 0.980854 / 0.976609 | 0.991710 / 0.982655 | 0.962068 | 0.9125 / 0.8000 |

Phase B gate：

```text
PASS
```

---

## 10. TensorRT Layer Precision / Deployment Diagnostics

脚本：

```text
F:\bge_qat\inspect_trt_python_layer_precision_v6.py
```

输出：

```text
F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.md
F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.json
```

关键统计：

| Item | Result |
|---|---:|
| Target quantized MatMul/Gemm count, excluding layers 2/8/9 | 54 |
| QDQ node count | Q=90, DQ=90 |
| INT8 QDQ engine size | about 159-160 MB |
| FP16 base engine size | about 220-223 MB |
| INT8 precision-tag coverage | 100% target-name mapping |
| Coverage label | high |
| Invalid precision warning | most newly built INT8 engines show 90 warnings |

重要限制：

TensorRT build logs 中出现：

```text
DequantizeLinear ... [SCALE] has invalid precision Int8, ignored
```

这说明某些 QDQ scale 节点不满足 TensorRT INT8 tactic 的精度要求，部分层可能 fallback 到 FP16。Python TensorRT inspector 的 precision tag 只能说明 TensorRT 的 layer precision assignment intent，不能完全证明实际 runtime tactic。

当前环境缺少：

```text
trtexec --dumpLayerInfo --exportLayerInfo
```

因此不能声称实际 INT8 tactic coverage 已经被完全证明。

---

## 11. 编码速度实验

正式速度文件：

```text
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed_cache_reuse.json
```

绘图脚本：

```text
F:\bge_qat\plot_v6_quantization_advantages.py
F:\bge_qat\plot_v6_vs_original_bge.py
```

正式 isolated quantization speedup 口径：

```text
TensorRT INT8 v6 / TensorRT FP16 base
```

不能把：

```text
PyTorch BF16 -> TensorRT INT8
```

写成纯量化加速，因为这同时包含了框架切换、TensorRT 图优化、kernel 选择等因素。

固定 cache TensorRT benchmark：

| Workload | Batch | TRT FP16 texts/s | TRT INT8 texts/s | INT8 vs FP16 |
|---|---:|---:|---:|---:|
| queries | 1 | 243.4 | 231.6 | 0.951x |
| queries | 8 | 1085.3 | 1146.2 | 1.056x |
| corpus | 32 | 1650.3 | 1740.2 | 1.054x |
| corpus | 64 | 1865.1 | 2093.9 | 1.123x |

解释：

- `b1` / `b8` / `b32` / `b64` 中的 `b` 是 batch size。
- `Query b1` 是一次编码 1 条 query。
- `Corpus b64` 是一次编码 64 条文档 passage。
- INT8 在小 batch 下不一定更快，因为 GPU 没吃满，QDQ 和 kernel 启动开销会抵消收益。
- INT8 在批量文档编码场景更稳定，`corpus b64` 最高 `+12.3%`。

对应图表：

```text
F:\bge_qat\figures\v6_quantization_advantages\v6_quantization_advantages_dashboard.png
F:\bge_qat\figures\v6_vs_original_bge\v6_vs_original_bge_dashboard.png
F:\bge_qat\figures\v6_vs_original_bge\speed_original_bge_fp16_vs_v6_int8.png
F:\bge_qat\figures\v6_vs_original_bge\speed_gain_percent_vs_original_bge_fp16.png
```

---

## 12. 完整 HotpotQA TensorRT INT8 部署运行

脚本：

```text
F:\bge_qat\eval_hotpotqa_v6.py
```

正式配置：

| Field | Value |
|---|---|
| Encoder | `onnx_qdq_trt` |
| Cache prefix | `v6_trt_int8_full_g8_seq512` |
| Corpus size | 5,233,329 |
| Queries | 7,405 |
| Embedding dimension | 768 |
| Max sequence length | 512 |
| Corpus batch size | 64 |
| Query batch size | 64 |
| TRT profile batch size | 64 |
| Engine cache dir | `F:\bge_qat\eval_cache\v6_full_hotpotqa_trt_cache\full_b64_s512` |

运行结果：

| Stage | Result |
|---|---:|
| Full corpus encoding throughput | about 600 docs/s |
| Query encoding throughput | 606.03 queries/s |
| Exact search time | 435.78 s |
| Exact search throughput | 16.99 queries/s |
| Total wall time observed | about 2 h 39 min |

注意：

这里的 exact-search timing 是完整检索评估过程的耗时，不能和 standalone encoding benchmark 混为同一种速度指标。

---

## 13. 256d Retrieval System Analysis

这个实验不是 v6 训练主贡献，而是检索系统层面的 tradeoff 分析。

正式文件：

```text
F:\bge_qat\eval_cache\v6_256d_quality_report.json
```

结果：

| Method | Dim | Search seconds | QPS | NDCG@10 | NDCG@100 | Recall@100 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_gpu | 768 | 2.61 | 2834.6 | 0.70860 | 0.73953 | 0.86084 | 0.84873 |
| exact_gpu | 256 | 1.34 | 5546.2 | 0.63753 | 0.67092 | 0.80385 | 0.78469 |
| hnsw_existing_index | 768 | 7.22 | 1026.2 | 0.59021 | 0.61604 | 0.71263 | 0.72755 |
| hnsw_existing_index | 256 | 2.93 | 2528.7 | 0.52140 | 0.54764 | 0.64801 | 0.65742 |

速度和空间：

| Comparison | Result |
|---|---:|
| exact 256d vs exact 768d | 1.96x faster |
| HNSW 256d vs HNSW 768d | 2.46x faster |
| 768d HNSW index | 8.82 GB |
| 256d HNSW index | 3.46 GB |
| 256d index shrink factor | 2.55x smaller |

质量下降：

| Comparison | NDCG@10 drop | NDCG@100 drop | Recall@100 drop | MRR drop |
|---|---:|---:|---:|---:|
| exact 256d vs 768d | -0.07108 (-10.0%) | -0.06862 (-9.3%) | -0.05699 (-6.6%) | -0.06404 (-7.5%) |
| HNSW 256d vs 768d | -0.06881 (-11.7%) | -0.06840 (-11.1%) | -0.06462 (-9.1%) | -0.07013 (-9.6%) |

结论：

```text
直接截断到 256d 可以显著提升速度并降低索引大小，但质量损失约 9-12%，不能作为 v6-core 的最终高质量低维部署结论。
```

它更适合作为后续 Matryoshka Representation Learning / prefix training 的动机。

---

## 14. 哪些结果不能作为正式结论

以下结果只能作内部诊断，不能进入正式主结果表：

| 文件/实验 | 原因 |
|---|---|
| `eval_cache\int8_benchmark_v6.json` | 旧 benchmark 有无效 ORT TensorRT 参数，曾出现 fallback 风险 |
| `v6_trt_int8_full_g8_hotpotqa_test_metrics.json` | seq128 辅助结果，不能和 seq512 baseline 混用 |
| `hotpotqa_trt_smoke_v6\trt_int8_200q_10k_metrics.md` | candidate-corpus smoke，relevance coverage 是构造出来的 |
| `v6_trt_int8_smoke_1k_hotpotqa_test_metrics.json` | smoke only，不是 full-corpus formal quality |
| TensorRT Python inspector precision labels | 不能等同于 runtime INT8 tactics |
| PyTorch BF16 -> TensorRT INT8 speedup | 可以叫部署路径加速，不能叫 isolated quantization speedup |
| 256d direct truncation | 不是 MRL 训练结果 |

---

## 15. 主要产物清单

### 15.1 训练与评估

```text
F:\bge_qat\qat_bge_v6.py
F:\bge_qat\eval_hotpotqa_v6.py
F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json
F:\bge_qat\eval_cache\v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json
```

### 15.2 ONNX / TensorRT / 诊断

```text
F:\bge_qat\export_bge_onnx_qdq_v6.py
F:\bge_qat\validate_export_quality_v6.py
F:\bge_qat\inspect_trt_python_layer_precision_v6.py
F:\bge_qat\eval_cache\export_quality_v6\smoke_export_quality_vs_base_bf16.json
F:\bge_qat\eval_cache\trt_python_layerinfo_v6\layer_precision_report.json
```

### 15.3 速度与系统分析

```text
F:\bge_qat\benchmark_int8_encoding_v6.py
F:\bge_qat\benchmark_ann_retrieval.py
F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed_cache_reuse.json
F:\bge_qat\eval_cache\v6_256d_quality_report.json
```

### 15.4 图表

```text
F:\bge_qat\plot_v6_quantization_advantages.py
F:\bge_qat\plot_v6_vs_original_bge.py
F:\bge_qat\figures\v6_quantization_advantages\
F:\bge_qat\figures\v6_vs_original_bge\
```

---

## 16. 允许写进论文/汇报的结论

可以写：

1. 全模型 INT8 QAT 在 BGE retrieval embedding 上不稳定，v4/v5 失败说明问题不是简单训练技巧。
2. Layer sensitivity analysis 识别出 layers `2, 8, 9` 是主要量化敏感层。
3. v6-core 采用 mixed-precision QDQ INT8 QAT，保护 `2/8/9`，量化其余主要 Linear/GEMM。
4. v6 QAT fake-quant 在 full HotpotQA 上达到 NDCG@10 `0.708594`。
5. v6 ONNX/TensorRT INT8 部署后达到 NDCG@10 `0.707732`，相对 QAT fake-quant 仅 `-0.12%`。
6. 相对原始 BGE reported NDCG@10 `0.7043`，v6 部署态仍高 `+0.49%`。
7. TensorRT fixed-cache benchmark 显示 batched workloads 下 INT8 相对 FP16 有小幅加速，corpus b64 达到 `1.123x`。
8. 256d direct truncation 有速度/空间收益，但质量下降明显，因此只能作为后续 MRL 动机。

不能写：

1. v6 在所有场景都加速。
2. PyTorch BF16 到 TensorRT INT8 的提升就是纯量化提升。
3. TensorRT inspector precision label 证明实际 runtime tactic 一定是 INT8。
4. smoke candidate-corpus 结果是正式 HotpotQA retrieval quality。
5. 256d truncation 是训练出来的 Matryoshka result。
6. L10 early-exit 已经被 v6-core 正式解决。

---

## 17. 推荐最终表述

中文：

> 我们发现 BGE retrieval encoder 对全模型 INT8 量化非常敏感，v4/v5 的全 INT8 QAT 即使加入 teacher anchoring 和 hidden-state distillation 也无法恢复 embedding geometry。通过 layer sensitivity analysis，我们识别出 layers 2/8/9 是主要量化敏感层，并提出 v6-core mixed-precision QAT：保护 2/8/9 为 FP16/BF16，量化其余主要 Linear/GEMM 为 TRT-compatible QDQ INT8。完整 HotpotQA 评估显示，v6 QAT fake-quant 达到 NDCG@10 0.708594，ONNX/TensorRT INT8 部署后达到 0.707732，相对训练态仅下降 0.12%，且仍高于原始 BGE reported baseline 0.7043。固定 cache TensorRT benchmark 显示，在 batched corpus encoding 中 INT8 相对 FP16 最高获得 1.123x 吞吐提升。

English:

> We show that full-model INT8 QAT is insufficient for preserving BGE retrieval embeddings. Through layer sensitivity analysis, we identify layers 2, 8, and 9 as quantization-sensitive and preserve them in FP16/BF16 while quantizing the remaining target Linear/GEMM layers with TensorRT-compatible QDQ INT8 QAT. On full HotpotQA retrieval, v6 QAT fake-quant reaches NDCG@10 0.708594, and the deployed ONNX/TensorRT INT8 model reaches 0.707732, only 0.12% lower than fake-quant and still above the reported original BGE baseline of 0.7043. Fixed-cache TensorRT benchmarks show small INT8-over-FP16 throughput gains for batched workloads, peaking at 1.123x for corpus batch 64.

