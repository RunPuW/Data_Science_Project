# BGE QAT 量化实验完整分析

## 一、实验做了什么？

### 目标
对 **BAAI/bge-base-en-v1.5** 嵌入模型进行 **INT8 量化感知训练 (QAT)**，期望：
1. **更快的推理速度** — 编码 query 和 corpus 更快
2. **更高效的检索** — 端到端检索吞吐量提升
3. **模型体积更小** — 减少存储和显存占用
4. **精度尽量不损失** — NDCG、Recall、MRR 保持接近原始水平

### 实验流水线

```mermaid
graph LR
    A["原始 BGE<br>bge-base-en-v1.5<br>(FP32/BF16)"] --> B["QAT 训练<br>1000 steps<br>INT8 fake quant"]
    B --> C["Baked BF16 模型<br>(权重已量化→反量化写回)"]
    C --> D["导出 ONNX"]
    D --> E["ONNX Runtime<br>+ CUDA EP"]
    D --> F["ONNX Runtime<br>+ TensorRT EP<br>(FP16)"]
    B --> G["bitsandbytes INT8"]
    A --> H["基准对比"]
    
    style F fill:#2d7a4f,color:#fff
    style H fill:#555,color:#fff
```

### 实验硬件
- **GPU**: NVIDIA GeForce RTX 5080
- **数据集**: HotpotQA test set (7,405 queries, 最高 ~5.2M corpus docs)
- **训练数据**: MS MARCO + Natural Questions 混合数据

---

## 二、你描述的每个场景是什么意思？

### 场景 1：只用 PyTorch 跑 QAT baked BF16 → 约 0.99x-1.04x（持平）

| 对比 | 解释 |
|---|---|
| **做法** | 把 QAT 训练好的 INT8 权重 "bake"（反量化）回 BF16 格式，仍然用 PyTorch 的标准 `nn.Linear` 运行 |
| **为什么没提升** | bake 后模型权重仍是 BF16 浮点，矩阵乘法依然是 BF16 运算，**没有真正用 INT8 kernel**，所以速度和原模型一样 |
| **意义** | QAT 本身只训练模型"适应"低精度数值范围，但它并不自动切换到 INT8 推理路径 |

> [!IMPORTANT]
> 这不是"失败"，而是符合预期。QAT 的价值是让权重对量化误差有鲁棒性，真正要快必须用 INT8/FP16 推理引擎。

### 场景 2：QAT + ONNX Runtime + TensorRT FP16, 小 batch → 最高 3.12x-3.27x

| 对比 | 解释 |
|---|---|
| **做法** | 模型导出为 ONNX → ONNX Runtime 加载 → 使用 TensorRT Execution Provider 以 FP16 执行 |
| **小 batch** | batch_size=1（单条在线查询） |
| **为什么快** | TensorRT 会将整个计算图编译为优化的 CUDA kernel，FP16 在 Tensor Core 上吞吐翻倍，小 batch 时 kernel launch 开销占比大，TensorRT 的图优化效果最明显 |

实际数据：
| 场景 | PyTorch 基准 | TensorRT FP16 QAT | 加速比 |
|---|---:|---:|---:|
| Query 编码 batch=1 | 53.19 texts/s | 165.87 texts/s | **3.12x** |
| Corpus 编码 batch=1 | 49.71 texts/s | 162.46 texts/s | **3.27x** |

### 场景 3：QAT + TensorRT, 大 batch 128 → 约 1.04x-1.07x

| 对比 | 解释 |
|---|---|
| **做法** | 同样是 TensorRT FP16，但 batch_size=128 |
| **为什么提升小** | 大 batch 下 PyTorch 本身已经能很好地利用 GPU 并行度，矩阵乘法效率接近峰值，TensorRT 的图优化优势被稀释了 |

实际数据：
| 场景 | PyTorch 基准 | TensorRT FP16 QAT | 加速比 |
|---|---:|---:|---:|
| Query 编码 batch=128 | 423.34 texts/s | 452.59 texts/s | **1.07x** |
| Corpus 编码 batch=128 | 415.39 texts/s | 430.61 texts/s | **1.04x** |

---

## 三、关键概念解释

### Exact 精确检索 vs ANN 近似检索

```mermaid
graph TB
    subgraph "Exact 精确检索（暴力搜索）"
        Q1["Query 向量"] --> M1["与每一个文档向量<br>逐一计算相似度"]
        M1 --> R1["返回真正的 Top-K<br>✅ 结果100%准确<br>❌ O(N) 复杂度，大规模慢"]
    end
    
    subgraph "ANN 近似检索（HNSW/IVF_PQ）"
        Q2["Query 向量"] --> M2["通过索引结构<br>只搜索少量候选区域"]
        M2 --> R2["返回近似 Top-K<br>⚠️ 可能漏掉少量结果<br>✅ 大规模时快很多"]
    end
```

| 方法 | 代表 | 优点 | 缺点 |
|---|---|---|---|
| **Exact** | GPU 矩阵乘 + argsort | 结果最准确，0 误差 | 数据量大时 O(N) 慢 |
| **HNSW** | Chroma, Milvus | 大规模时快，内存友好 | 牺牲少量 Recall/NDCG |
| **IVF_PQ** | Milvus, Faiss | 最节省存储 | 精度损失更多 |

### 300k 本地检索数据

| 模型 | Exact QPS | Chroma HNSW QPS | HNSW 加速比 | NDCG@10 损失 |
|---|---:|---:|---:|---:|
| 原始 BGE | 356.64 | 582.02 | **1.63x** | 0.2415→0.2331 (-3.5%) |
| QAT BGE | 360.48 | 566.67 | **1.57x** | 0.2303→0.2223 (-3.5%) |

> [!NOTE]
> 两个模型用 HNSW 后精度损失幅度一致（约 3.5%），说明量化对向量的"可检索性"没有额外破坏。

---

## 四、实验是否失败？

> [!WARNING]
> **实验没有"失败"，但也没有达到理想的全面加速效果。** 下面是分维度评估：

### ✅ 成功的方面

| 维度 | 结果 | 评价 |
|---|---|---|
| **小 batch 在线编码** | 3.1x-3.3x 提速 | 🟢 **显著成功** — 适合实时 query 编码场景 |
| **模型存储压缩** | INT8 量化态仅为原始的 19.5%，混合 INT8 为 41.8% | 🟢 **成功** — 减少 60-80% 存储 |
| **检索精度保持** | NDCG@10 仅下降约 4.6%（0.2415→0.2303） | 🟡 **可接受** — 小量损失 |
| **HNSW 近似检索兼容** | QAT 向量在 HNSW 中表现与原始一致 | 🟢 **成功** — 不影响 ANN 可用性 |

### ❌ 不理想的方面

| 维度 | 结果 | 评价 |
|---|---|---|
| **大 batch 离线编码** | 仅 1.04x-1.07x | 🔴 **效果微弱** — 大规模 corpus 编码几乎没提升 |
| **纯 PyTorch 推理** | 0.83x-1.07x（个别甚至更慢） | 🔴 **无效** — 不换推理引擎等于白做 |
| **ONNX + CUDA EP** | batch>1 时反而比 PyTorch 慢（0.45x-0.68x） | 🔴 **负优化** — ONNX CUDA 在此场景不适用 |
| **bitsandbytes INT8** | 0.13x-0.38x（极度慢） | 🔴 **完全不可用** — 开销远大于收益 |
| **Fakequant 模式** | 0.25x-0.41x | 🔴 **仅训练用** — 推理时不应启用 |

### 综合判定

```
结论：半成功
├── QAT 训练本身 ✅ 成功（模型能适应量化）
├── 存储压缩 ✅ 成功（减少 60-80%）
├── 小 batch 在线查询加速 ✅ 显著成功（3x+）
├── 大 batch 离线加速 ❌ 失败（仅 ~1.05x）
└── 纯 PyTorch 路径加速 ❌ 不适用
```

---

## 五、核心洞察

> [!TIP]
> **QAT 本身不等于加速，TensorRT/ONNX 推理引擎才是加速的来源。**

这是很多人对 QAT 的误解：
1. **QAT 的作用** = 让模型"学会"在低精度下保持准确性（训练阶段）
2. **推理加速的来源** = 将模型部署到支持 INT8/FP16 的推理引擎（部署阶段）
3. 在你的实验中，TensorRT FP16 EP 同时对 base 模型和 QAT 模型都带来了 3x 加速，说明**加速主要来自推理引擎优化，而非 QAT 本身**

### 为什么 QAT 模型没有比 base 模型在 TensorRT 下更快？

因为你导出的 ONNX 模型最终都跑在 FP16 TensorRT 上，QAT bake 后的权重和原始权重在 FP16 精度下是等价的。要让 QAT 真正发挥加速优势，需要：
- 导出为 **真正的 INT8 ONNX 模型**（带 QDQ 节点）
- 让 TensorRT 使用 **INT8 kernel** 而非 FP16

---

## 六、如果要进一步优化的建议

| 方向 | 做法 | 预期收益 |
|---|---|---|
| **INT8 TensorRT** | 用 `torch.ao.quantization` 或 TensorRT 的 PTQ/QAT INT8 流程，导出带 QDQ 节点的 ONNX | 可能在大 batch 也有 1.5-2x 提升 |
| **ONNX 动态轴优化** | 为 TensorRT 设置 `min/opt/max` shape profile | 减少 TensorRT 计划开销 |
| **向量维度压缩** | 用 Matryoshka 降维到 256d 或 128d | 减少检索时的带宽和计算 |
| **二阶段检索** | HNSW 粗检 + Exact rerank | 兼顾速度和精度 |
| **换用更高效模型** | 如 GTE-base, E5-small 等更轻量模型 | 直接减少计算量 |
