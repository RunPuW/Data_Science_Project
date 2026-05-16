# BGE-base-en-v1.5 QAT 量化思路说明

## 1. 目标

本实验的目标是对 `bge-base-en-v1.5` 做量化感知训练（QAT, Quantization-Aware Training），在尽量保持检索精度的同时，为后续低精度推理、模型压缩和向量检索加速打基础。

本项目不是简单做 PTQ（Post-Training Quantization），而是在训练阶段显式模拟低精度误差，让模型参数逐步适应量化噪声。这样比直接训练后量化更稳，尤其适合 dense retrieval 这种对 embedding 排序非常敏感的任务。

## 2. 核心思想

我们的 QAT 思路借鉴了 DeepSeek-V3 的细粒度量化思想：不要用一个全局 scale 粗暴压缩整层权重或激活，而是把张量切成更小的局部 group/block，每个局部单元独立估计 scale。

具体迁移到 BGE encoder 模型时：

| 对象 | DeepSeek-V3 思路 | 本项目 QAT 对应做法 |
|---|---|---|
| Activation | per-token / per-128-channel tile scaling | INT8 dynamic activation fake quant，group size = 128 |
| Weight | 128x128 block scaling | Linear 权重 INT8 block-wise fake quant，block size = 128 |
| 累加误差 | 低精度乘法，高精度累加 | 训练中使用 fake quant 模拟低精度输入，主计算仍保留 BF16/FP32 稳定性 |

数学本质是把量化误差从全局误差变成局部误差。对于 BGE 这种 BERT/RoBERTa 类 encoder，主要计算瓶颈集中在线性层 GEMM，因此我们重点量化 Transformer 中的 Linear 层。

## 3. 为什么选 group/block size = 128

`128` 是本实验的核心粒度选择，原因有三点：

1. 它足够细，可以显著缓解 hidden state 和权重中的 outlier 对量化 scale 的污染。
2. 它又足够大，不会引入过多 scale 参数和管理开销。
3. 它和 GPU Tensor Core / GEMM tile 习惯粒度更接近，后续接 TensorRT、FP8/INT8 kernel 时更友好。

因此，本实验采用：

| 配置 | 数值 |
|---|---:|
| activation bits | 8 |
| weight bits | 8 |
| activation group size | 128 |
| weight block size | 128 |
| target modules | Transformer Linear 层 |
| pooling | CLS pooling |
| query prompt | `Represent this sentence for searching relevant passages: {query}` |

## 4. 训练数据

训练数据由 MS MARCO Passage Ranking 和 Natural Questions 组成：

| 数据集 | 用途 | 规模 |
|---|---|---:|
| MS MARCO hard negatives allsrc | 主训练集 | 428,669 queries |
| Natural Questions hard negatives | 辅助训练集 | 20,000 samples |

训练样本形式为三元组：

```text
(query, positive passage, negative passage)
```

MS MARCO 负例采样策略：

| 难度 | 采样概率 |
|---|---:|
| hard negative | 0.8 |
| medium negative | 0.2 |
| easy negative | 0.0 |

两个数据集通过 `ConcatDataset` 合并，同时使用 `HomogeneousBatchSampler` 保证一个 batch 内样本来自同一个数据源，避免 in-batch negative 的分布混杂。

## 5. 训练方式

训练阶段在 Linear 层插入 fake quant 模块：

1. 前向时对 activation 做 INT8 分组模拟量化。
2. 对 Linear weight 做 INT8 block-wise 模拟量化。
3. 反向传播使用 STE（Straight-Through Estimator）近似处理量化不可导问题。
4. 模型仍以 BF16/FP32 方式更新权重，保证训练稳定。
5. 训练完成后保存 QAT-adapted 模型和量化状态。

本次已经完成的训练配置：

| 项目 | 配置 |
|---|---|
| base model | `F:\models\bge\bge-base-en-v1.5` |
| output model | `F:\models\bge\bge-base-en-v1.5-qat-int8` |
| optimizer steps | 1000 |
| training env | `D:\Anaconda2025\envs\ESE` |
| precision | BF16 + fake INT8 |
| pooling | CLS |
| max sequence length | 512 |

## 6. 评估方式

评估数据集使用 HotpotQA：

| 项目 | 数值 |
|---|---:|
| queries | 7,405 |
| corpus docs | 5,233,329 |
| metrics | NDCG@10, NDCG@100, Recall@100, MRR |

全量 HotpotQA QAT 模型结果：

| Metric | Value |
|---|---:|
| NDCG@10 | 0.7015 |
| NDCG@100 | 0.7325 |
| Recall@100 | 0.8496 |
| MRR | 0.8473 |

结果文件：

```text
F:\bge_qat\eval_cache\qat_int8_1000steps_hotpotqa_test_metrics.json
```

## 7. 模型空间压缩

QAT 后保存了可用于真实 INT8 权重表示的量化状态。空间占比如下：

| 项目 | 大小 / 占比 |
|---|---:|
| 原始 base model safetensors | 417.67 MB |
| QAT quant state | 81.40 MB |
| quant state vs base safetensors | 19.49% |
| estimated full mixed INT8 state | 174.67 MB |
| estimated full mixed INT8 vs base tensor state | 41.82% |

这说明如果后续接入真正 INT8/FP8 推理 kernel，模型权重存储可以明显缩小。

## 8. 推理速度结论

需要区分“QAT 模型本身”和“真实低精度推理后端”：

| 场景 | 速度结论 |
|---|---:|
| PyTorch 直接跑 QAT baked BF16 | 基本持平，约 0.99x-1.04x |
| fake quant 训练模拟推理 | 明显变慢，不适合部署 |
| bitsandbytes int8 on RTX 5080 | 比 BF16 慢 |
| ONNX Runtime + TensorRT FP16 | 有真实加速 |

ONNX Runtime + TensorRT EP 最好结果：

| Workload | Batch | Speedup vs original PyTorch BGE |
|---|---:|---:|
| query encoding | 1 | 3.118x |
| query encoding | 8 | 1.247x |
| query encoding | 128 | 1.069x |
| corpus encoding | 1 | 3.268x |
| corpus encoding | 8 | 1.221x |
| corpus encoding | 128 | 1.037x |

因此，QAT 的直接价值是提供低精度友好的模型；真正的推理速度提升来自 TensorRT/ONNX 等高性能后端。

## 9. 检索速度实验

检索速度和模型推理速度是两件不同的事：

1. 推理速度：把文本编码成 embedding 的速度。
2. 检索速度：query embedding 在向量库中搜索 top-k 文档的速度。

本项目先使用本地轻量级 ChromaDB HNSW 作为向量数据库实验方案。为了控制空间，实验使用 100k 和 300k corpus 子集。

300k corpus 检索结果：

| Model | Engine | QPS | ms/query | Speedup vs exact | DB size |
|---|---|---:|---:|---:|---:|
| Original BGE-base | GPU exact fp16 | 356.64 | 2.804 | 1.000x | n/a |
| Original BGE-base | Chroma HNSW | 582.02 | 1.718 | 1.632x | 0.966 GB |
| QAT BGE | GPU exact fp16 | 360.48 | 2.774 | 1.000x | n/a |
| QAT BGE | Chroma HNSW | 566.67 | 1.765 | 1.572x | 0.966 GB |

100k corpus 时，GPU exact 反而更快，因为数据规模太小，GPU 暴力矩阵乘法非常高效；到 300k 后，本地 HNSW 才开始体现优势。

## 10. 什么是 exact retrieval

`exact retrieval` 指精确检索，也就是对每个 query embedding，和 corpus 中每一个 document embedding 都计算相似度，然后取真正的 top-k。

优点：

1. 结果完全精确。
2. 不损失 Recall/NDCG。
3. 适合作为评估基线。

缺点：

1. 数据量越大越慢。
2. 需要大量矩阵乘法。
3. 对全量 520 万文档检索时吞吐明显下降。

与 exact 相对的是 ANN（Approximate Nearest Neighbor，近似最近邻），例如 HNSW、IVF、IVF_PQ。ANN 会牺牲少量精度，换取更高检索速度和更可控的索引规模。

## 11. 当前结论

本项目当前形成的量化和加速路线是：

```text
BGE-base-en-v1.5
  -> QAT fake INT8 training
  -> QAT-adapted BGE
  -> ONNX export
  -> TensorRT EP inference acceleration
  -> local Chroma HNSW retrieval acceleration
```

主要结论：

1. 细粒度 QAT 可以让 BGE 适应 INT8 权重/激活误差。
2. group size / block size = 128 是本实验的核心量化粒度。
3. QAT 本身不会自动让 PyTorch 推理变快，必须接真实高性能后端。
4. TensorRT 对小 batch 在线编码加速明显，最高约 3.1x-3.3x。
5. 检索侧要靠向量索引加速，300k corpus 下 Chroma HNSW 已达到约 1.6x 检索加速。
6. 模型量化状态可将 Linear 权重量化表示压到原始 safetensors 的约 19.49%。
7. 如果后续要进一步提速，优先路线是 TensorRT INT8/FP8 engine、USEARCH/FAISS GPU、Milvus IVF_PQ 或 HNSW 大规模索引。

## 12. 相关脚本

| 脚本 | 用途 |
|---|---|
| `qat_bge_base_en_v15.py` | QAT 训练 |
| `eval_hotpotqa.py` | HotpotQA 检索评估 |
| `export_bge_onnx.py` | 导出 ONNX |
| `benchmark_ort_encoding.py` | ONNX Runtime / TensorRT 推理速度测试 |
| `benchmark_bge_efficiency.py` | 模型空间和 PyTorch 推理效率测试 |
| `benchmark_chroma_retrieval.py` | 本地 Chroma HNSW 检索速度测试 |
| `benchmark_retrieval_acceleration.py` | Milvus / exact 检索实验脚本 |
