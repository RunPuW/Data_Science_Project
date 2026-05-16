# v6 量化方法与实验内容说明

本文说明 `BGE-base-en-v1.5` 在 v6 版本中的量化方法、为什么这么设计、已经完成了哪些实验，以及这些实验结果应该如何解释。写法尽量同时兼顾技术复盘和通俗理解。

## 1. 一句话结论

v6 的核心不是继续追求“全模型 INT8”，而是改成 **混合精度 INT8 QAT**：

- 对量化不敏感的层使用 INT8，获得 TensorRT INT8 GEMM 加速。
- 对量化非常敏感的层保留 FP16/BF16，避免 embedding 方向和检索质量崩掉。

最终策略是：

```python
SKIP_QUANT_LAYERS = {2, 8, 9}
```

也就是说，BGE-base 的 12 个 Transformer encoder layer 中，`2、8、9` 三层不做 fake quant，其余 9 层做 TRT-compatible INT8 QAT。

通俗解释：不要把所有零件都换成轻量材料。车架上有些地方承重很关键，强行减重会断；v6 的做法是只给安全区域减重，关键承重位置保留高强度材料。

## 2. 为什么 v6 不再坚持全 INT8

之前的 v4、v5 已经证明，全模型 per-tensor activation INT8 有一个很硬的质量天花板：

| 版本 | 方法 | Mini-G7 cosine | 结论 |
|---|---|---:|---|
| v4 | teacher-anchored output distillation | 0.96950 | 失败 |
| v4-low-nce | 降低 NCE 权重继续训练 | 0.97107 | 失败 |
| v5 | 加 layer-wise hidden-state distillation | 0.97032 | 失败 |
| v6 | 跳过敏感层的 mixed precision | 0.98346 | 可用，后续 G8 通过 |

这说明问题不是单纯的学习率、NCE 权重或者蒸馏梯度不够。真正的问题是：某些层对 INT8 量化误差极度敏感。把它们强行压到 INT8，会让模型表示空间产生结构性偏移。

通俗解释：如果一个人唱歌跑调，不一定是练得不够，也可能是麦克风在某几个频段严重失真。v4/v5 是继续训练歌手，v6 是先找出失真的频段，然后别在那些频段上做压缩。

## 3. v6 的量化结构

### 3.1 被量化的模块

`qat_bge_v6.py` 会递归遍历 HuggingFace BGE 模型，把非敏感层里的 `nn.Linear` 替换成 `TRTQATLinear`。

每个 BERT layer 通常有 6 个 Linear：

- `attention.self.query`
- `attention.self.key`
- `attention.self.value`
- `attention.output.dense`
- `intermediate.dense`
- `output.dense`

BGE-base 有 12 层，所以总共约 72 个 Linear。v6 跳过第 `2、8、9` 层，也就是跳过 18 个 Linear，剩下约 54 个 Linear 进入 QAT fake quant。TensorRT engine 里实际可见的 INT8 GEMM 数量会受到图融合影响，报告中以 engine inspector 或 TensorRT 实际 layer/tactic 为准。

### 3.2 量化粒度

v6 使用的是 TensorRT 友好的 QDQ 格式：

```python
activation: per-tensor symmetric INT8
weight:     per-channel symmetric INT8, ch_axis=0
```

含义如下：

- Activation per-tensor：一整块激活共用一个 scale，TensorRT 更容易识别和融合。
- Weight per-channel：每个输出通道有自己的 scale，比整层共用一个 scale 更稳。
- QDQ：ONNX 图中显式出现 `QuantizeLinear` 和 `DequantizeLinear`，TensorRT 可以据此选择 INT8 kernel。

通俗解释：activation 是每次输入动态产生的中间结果，为了推理引擎好优化，scale 设计得更规整；weight 是固定参数，可以更细一点，每个输出通道配一把尺子。

### 3.3 什么是 fake quant

训练时并不是把 PyTorch 里的矩阵乘法真的换成 INT8 kernel，而是在前向传播里模拟 INT8 的舍入和截断误差：

```text
FP/BF16 tensor -> 模拟量化到 INT8 -> 反量化回浮点参与训练
```

这叫 fake quant。它的目的不是部署加速，而是让模型在训练时提前“见过”量化噪声，学会适应。

部署时再导出 ONNX QDQ，让 TensorRT 真正把可量化的 GEMM 变成 INT8 kernel。

## 4. 训练目标

v6 沿用 v4 的 teacher-anchored 训练思想：student 是量化模型，teacher 是原始 BGE-base。训练目标不是让 student 随便 fine-tune，而是让它在 INT8 噪声下尽量贴住 teacher 的 embedding 空间。

默认训练配置：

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

损失函数由三部分组成：

```text
loss = 0.5 * InfoNCE
     + 2.5 * embedding distillation
     + 1.0 * similarity distillation
```

三项分别代表：

- `InfoNCE`：保持检索训练目标，让 query 更靠近 positive，远离 negative。
- `embedding distillation`：让 student 的向量方向贴近 teacher。
- `similarity distillation`：让 student 对一批 query/doc 的相似度矩阵接近 teacher。

通俗解释：InfoNCE 像是在教模型“谁和谁相关”；embedding distillation 像是在要求模型“你的地图方向别歪”；similarity distillation 则是在要求“整批样本之间的相对远近关系也别乱”。

## 5. Observer 冻结

QAT 里 observer 用来统计 activation/weight 的数值范围，再生成 INT8 scale。

v6 在训练前 500 steps 允许 observer 更新，之后冻结：

```text
0 - 500 steps: observer ON
500+ steps:   observer OFF, scale fixed
```

这样做是为了避免训练后期 scale 一直漂移。scale 如果不断变化，模型一边适应旧量化噪声，一边又被新 scale 改变噪声分布，收敛会变差。

通俗解释：先用 500 步把“尺子”校准好，之后固定尺子，让模型围绕固定规则学习，而不是一边考试一边换评分标准。

## 6. 实验流程

### 6.1 v4 / v5 失败实验

这两组实验的价值是排除错误方向：

- v4 证明仅靠低 LR、强 teacher anchor，不能突破全 INT8 的 cosine 天花板。
- v4-low-nce 证明继续降低 NCE 权重也不够。
- v5 证明加入 hidden-state layer-wise distillation 仍然不够。

所以 v6 不再把失败归因于“训练不够努力”，而是转向 layer sensitivity。

### 6.2 敏感层分析

`analyze_layer_sensitivity.py` 的用途是把量化误差按 layer 拆开：

- 只量化某一层，看 cosine 掉多少。
- 全部量化但留某一层 FP16，看 cosine 能恢复多少。

结论是 `Layer 2, 8, 9` 对量化特别敏感，于是 v6 把这三层加入 `SKIP_QUANT_LAYERS`。

通俗解释：这像排查电路故障。不是整台机器都坏，而是几个关键节点一压缩就出问题。找到这些节点后，只保护它们，其他地方继续优化。

### 6.3 v6-mixed-1000

第一阶段先跑 1000 steps，作为是否继续长训的门控：

```text
step=250,  cosine=0.98290
step=500,  cosine=0.98266
step=750,  cosine=0.98284
step=1000, cosine=0.98295
```

结果进入 `0.980 - 0.984` 区间，说明方法明显优于 v4/v5，但还没完全过原始 G7 目标，因此继续跑 5000 steps。

### 6.4 v6-mixed-5000

5000 steps 结果：

```text
step=5000, cosine=0.98346
```

它没有达到原始 `0.985` G7 代理目标，但比 v4/v5 的 `0.97` 平台高很多。于是进入真正的 HotpotQA G8 评估，判断实际检索质量。

## 7. HotpotQA 质量结果

完整 HotpotQA 评估使用：

- 语料：5,233,329 docs
- 查询：7,405 queries
- encoder：`pytorch_v6_fakequant`
- 输出维度：768
- 缓存前缀：`v6_mixed_5000_g8`

结果文件：

```text
F:\bge_qat\eval_cache\v6_mixed_5000_g8_hotpotqa_test_metrics.json
```

核心指标：

| 指标 | v6 mixed QAT |
|---|---:|
| NDCG@10 | 0.70859 |
| NDCG@100 | 0.73952 |
| Recall@100 | 0.86084 |
| MRR | 0.84871 |

解释：

- 原始 G7 cosine 是一个代理指标，用来快速筛掉明显坏模型。
- v6 的 G7 没过 `0.985`，但实际 HotpotQA G8 通过。
- 这说明 v6 的 embedding 与 teacher 并非完全同向，但对 HotpotQA 检索排序没有造成不可接受损失。

通俗解释：G7 像体检里的单项指标，G8 是实际上场比赛。v6 的单项指标差一点满分，但比赛结果是能打的。

## 8. 推理速度实验

### 8.1 旧 encoding benchmark 的问题

旧文件：

```text
F:\bge_qat\eval_cache\int8_benchmark_v6.json
F:\bge_qat\eval_cache\int8_benchmark_v6.md
```

不能作为正式 TensorRT 速度证据。原因是 `benchmark_int8_encoding_v6.py` 里使用了当前 ORT 不支持的 TensorRT EP 参数：

```text
trt_profiling_verbosity
```

这导致 ORT 静默退回 CPUExecutionProvider。脚本已经修复：现在如果没有实际启用 TensorRT EP，会直接报错，不再生成误导性结果。

### 8.2 可用的 peak benchmark

可用的 TensorRT peak benchmark 文件：

```text
F:\bge_qat\eval_cache\v6_trt_peak_cache\peak_results.json
```

代表性结果：

| Batch | Seq | FP16 texts/s | INT8 texts/s | 加速比 |
|---:|---:|---:|---:|---:|
| 8 | 128 | 1048.62 | 1156.87 | 1.10x |
| 64 | 128 | 3456.69 | 5328.95 | 1.54x |
| 64 | 512 | 940.31 | 1010.92 | 1.08x |
| 128 | 512 | 947.19 | 1036.15 | 1.09x |

解释：

- 在 batch=64、seq=128 附近，INT8 加速最明显。
- 在 seq=512 的长文本场景下，加速比下降到约 1.08x - 1.09x。
- 混合精度模型只量化 9/12 层，因此速度提升不会像全 INT8 那么高，但质量更稳。

通俗解释：v6 不是把整辆车都换成赛车模式，而是只把安全的 75% 主干换成高速模式，所以加速真实但不是无限大。

## 9. 大规模检索实验

v6 还做了 520 万语料规模的检索效率测试。

相关缓存：

```text
F:\bge_qat\eval_cache\v6_full_corpus_768_f16.memmap
F:\bge_qat\eval_cache\v6_full_query_768_f16.memmap
F:\bge_qat\eval_cache\v6_hnsw_768d.index
F:\bge_qat\eval_cache\v6_hnsw_256d.index
```

已有结果：

| 方法 | 维度 | Top-K | 构建/预热 | QPS | 说明 |
|---|---:|---:|---:|---:|---|
| GPU exact search | 768 | 100 | - | 3830 | RTX 5080 上最快 |
| HNSW ANN | 768 | 10 | 7820s | 1289 | CPU 检索瓶颈明显 |
| HNSW ANN | 768 | 100 | 7820s | 1043 | 索引 8.82 GB |
| HNSW 256d truncation | 256 | 10 | 3406s | 3179 | 构建更快，索引更小 |
| HNSW 256d truncation | 256 | 100 | 3406s | 2485 | 索引 3.46 GB |

注意：这里的 256d 是 **截断前 256 维**，不是严格意义上的 MRL 训练结果。当前 v6 训练代码没有 Matryoshka loss，因此文档里不能把它说成“v6 训练了 MRL”。更准确的说法是：

```text
MRL-style 256d truncation / 256 维截断压缩实验
```

通俗解释：768 维像一本 768 页的说明书，256d 截断就是只用前 256 页来做第一轮粗筛。这样查得快、占空间少，但是否完全不损质量，需要单独做 256d 的质量评估。

## 10. 空间占用

已有文件大小：

| 文件 | 大小 |
|---|---:|
| 768d HNSW index | 8.82 GB |
| 256d HNSW index | 3.46 GB |
| full corpus embedding memmap, 768d fp16 | 8.04 GB |

256d HNSW 索引约为 768d 的 `39.2%`，约 `2.55x` 更小。

## 11. 当前已经修补的代码问题

本轮 review 后已修补：

- `benchmark_int8_encoding_v6.py`
  - 删除无效 ORT TensorRT 参数 `trt_profiling_verbosity`。
  - 默认优先使用 `model_qdq_sim.onnx` 和 `model_base_sim.onnx`。
  - 如果实际 provider 没有 TensorRT，直接报错，不再把 CPU/CUDA fallback 当 TRT 结果。

- `export_bge_onnx_qdq_v6.py`
  - QDQ 导出默认启用 `do_constant_folding=True`。
  - 新增 `--simplify`，可直接生成 `*_sim.onnx`。

- `encode_full_corpus_v6.py`
  - 查询侧加入 BGE 官方 query prompt。
  - 新增 query cache metadata，避免旧 query cache 静默复用。

- `benchmark_ann_retrieval.py`
  - 不再硬编码 query memmap 行数。
  - 从文件大小自动推断 memmap shape。
  - 把 `HNSW (MRL)` 改成 `HNSW 256d truncation`，避免误导。

## 12. 建议接下来补跑的内容

### 12.1 重新跑修复后的 TensorRT encoding benchmark

```powershell
& 'D:\Anaconda2025\envs\ESE\python.exe' 'F:\bge_qat\benchmark_int8_encoding_v6.py' `
  --seq-len 128 `
  --output-json 'F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.json' `
  --output-md 'F:\bge_qat\eval_cache\int8_benchmark_v6_trt_fixed.md'
```

只有这个新结果里 `onnx_trt_fp16_base` 和 `onnx_trt_int8_v6` 都确认使用 TensorRT EP，才适合作为正式 encoding latency 报告。

### 12.2 补 256d 检索质量

当前 256d 结果主要证明了速度和索引空间收益，还没有证明质量。建议补：

```text
768d exact quality vs 256d exact quality
768d HNSW quality vs 256d HNSW quality
```

如果 256d 质量掉得很小，后续可以正式加入 Matryoshka loss 做 v7。

## 13. 最终评价

v6 的价值在于：它停止追逐不现实的“全层 INT8”，转而用敏感层分析找到真正不能量化的层。这个方向比 SmoothQuant、单纯调 LR、继续加蒸馏 loss 都更接近真实根因。

最稳妥的表述是：

```text
v6 是一个通过 layer sensitivity analysis 得到的 mixed-precision INT8 QAT 方案。
它量化了 BGE-base 中大部分可量化 Linear/GEMM，把 layer 2/8/9 保留为 FP16/BF16。
虽然 Mini-G7 cosine 未达到原始 0.985 代理门槛，但完整 HotpotQA G8 检索质量通过；
TensorRT peak benchmark 显示在合适 batch/seq 下有真实 INT8 加速，检索侧 256d 截断也显示明显的空间和 CPU ANN 速度收益。
```
