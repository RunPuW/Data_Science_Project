# BGE INT8 量化方法完整总结

## 一、项目概览

本项目对 **BAAI/bge-base-en-v1.5** embedding 模型实施 INT8 量化感知训练（QAT），目标是在保持检索精度的前提下实现推理加速和模型压缩。项目经历了两个版本的迭代。

### 技术栈

| 组件 | 版本 |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 |
| PyTorch | 2.8.0+cu128 |
| ONNX Runtime | 1.23.2 (TensorRT EP) |
| TensorRT | 10.16.1 |
| 基础模型 | bge-base-en-v1.5 (BERT-base, 12层, 768维, 110M参数) |

### 整体流水线

```
BGE-base-en-v1.5 (BF16)
  → [v1] FineGrainedQATLinear 替换 / [v2] TRTQATLinear 替换
  → QAT 训练 (fake quant + teacher distillation)
  → [v1] Bake 权重 → ONNX → TensorRT FP16
  → [v2] 保留 FakeQuant → ONNX QDQ 导出 → TensorRT INT8
```

---

## 二、量化方法 v1：细粒度分组量化（FineGrained QAT）

> 脚本：[qat_bge_base_en_v15.py](file:///f:/bge_qat/qat_bge_base_en_v15.py)

### 2.1 核心思想

借鉴 DeepSeek-V3 的细粒度量化：不用全局 scale 粗暴压缩，而是将张量切成小的 group/block，每个局部单元独立估计 scale。

### 2.2 激活量化：Per-Token Per-Group Symmetric

```python
def fake_quant_activation_per_token_group(x, bits=8, group_size=128):
    # 1. 将激活值 reshape 为 (-1, group_size) 的分组
    # 2. 每个 group 独立计算 scale = amax / 127
    # 3. round + clamp 到 [-128, 127]
    # 4. 反量化回浮点，通过 STE 传梯度
    return x + (dequantized - x).detach()  # Straight-Through Estimator
```

**关键参数**：

| 参数 | 值 | 说明 |
|---|---|---|
| bits | 8 | INT8 精度 |
| group_size | 128 | 每 128 个 channel 共享一个 scale |
| 对称性 | symmetric | qmin=-128, qmax=127, zero_point=0 |
| 粒度 | per-token per-group | 每个 token 的每组 128 通道独立量化 |

### 2.3 权重量化：2D Block-Wise Symmetric

```python
def quantize_weight_block(weight, bits=8, block_size=128):
    # 1. 将 (out_features, in_features) reshape 为 (out_blocks, in_blocks, block_size, block_size)
    # 2. 每个 128×128 block 独立计算 scale = amax / 127
    # 3. round + clamp 到 [-128, 127]
    # 4. 反量化回浮点
```

**关键参数**：

| 参数 | 值 | 说明 |
|---|---|---|
| bits | 8 | INT8 精度 |
| block_size | 128 | 128×128 的 2D block |
| 对称性 | symmetric | 无 zero point |

### 2.4 量化模块：FineGrainedQATLinear

```python
class FineGrainedQATLinear(nn.Module):
    def forward(self, x):
        x_q = fake_quant_activation_per_token_group(x, bits=8, group_size=128)
        w_q = fake_quant_weight_block(self.weight, bits=8, block_size=128)
        return F.linear(x_q, w_q, self.bias)
```

- 替换范围：Transformer encoder 中所有 `nn.Linear`（跳过 pooler/classifier）
- 替换数量：72 个 Linear 层
- STE 梯度传递：`x + (dequantized - x).detach()` 使得 round 操作在反向传播中被跳过

### 2.5 训练方式

| 项目 | 配置 |
|---|---|
| 损失函数 | InfoNCE 对比学习（无 teacher distillation） |
| 优化器 | AdamW, lr=2e-5 |
| 步数 | 1000 steps |
| 精度 | BF16 混合精度训练 |
| 温度 | τ = 0.02 |
| Pooling | CLS |

### 2.6 部署方式

```
训练完成 → bake_qat_weights()（将 fake quant 结果写回 BF16 权重）
         → 导出 ONNX（纯 BF16 计算图，无 QDQ 节点）
         → TensorRT FP16 推理
```

### 2.7 v1 的问题

**核心问题：bake 操作将 INT8 反量化回 BF16 存储，推理时仍然是 BF16 GEMM，GPU 不知道权重"曾经是 INT8"。**

| 问题 | 说明 |
|---|---|
| 无真正 INT8 推理 | bake 后权重是 BF16，TensorRT 只能用 FP16 kernel |
| 加速与 QAT 无关 | 3.1x 加速完全来自 TensorRT 图优化，原始模型也有同样加速 |
| 量化信息丢失 | ONNX 中没有 QDQ 节点，TensorRT 无法识别量化意图 |
| 自定义 fake quant | 手写的 group/block 量化不兼容 PyTorch 标准 QAT 框架 |

---

## 三、量化方法 v2：TensorRT 原生 QDQ 量化（TRT QAT）

> 脚本：[qat_bge_v2.py](file:///f:/bge_qat/qat_bge_v2.py)

v2 是针对 v1 问题的完整重写，目标是让 TensorRT 能真正使用 INT8 kernel。

### 3.1 核心改进

| 维度 | v1 | v2 |
|---|---|---|
| 量化框架 | 手写 fake quant 函数 | PyTorch `torch.ao.quantization.FakeQuantize` |
| 激活量化 | per-token per-group (128) | **per-tensor** symmetric |
| 权重量化 | 2D block (128×128) | **per-channel** symmetric (axis=0) |
| Observer | 无 | `MovingAverageMinMaxObserver` / `MovingAveragePerChannelMinMaxObserver` |
| 导出 | bake 回 BF16 → 纯 ONNX | 保留 FakeQuant → **ONNX QDQ 节点** |
| 蒸馏 | 无 teacher | **teacher distillation** (cosine + KL) |
| TRT 兼容 | ❌ 不兼容 INT8 kernel | ✅ 144 QDQ 节点对，TRT 可识别 |

### 3.2 QConfig 定义

```python
def make_trt_qconfig() -> QConfig:
    return QConfig(
        activation=FakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver,      # 滑动平均统计 min/max
            quant_min=-128, quant_max=127,             # INT8 范围
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,        # 全层一个 scale
            reduce_range=False,
        ),
        weight=FakeQuantize.with_args(
            observer=MovingAveragePerChannelMinMaxObserver,  # 每个输出通道独立统计
            quant_min=-128, quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,       # 每通道一个 scale
            ch_axis=0,                                 # 沿 out_features 维度
        ),
    )
```

#### 激活量化策略：Per-Tensor Symmetric

| 参数 | 值 | 说明 |
|---|---|---|
| Observer | MovingAverageMinMaxObserver | 用 EMA 跟踪全局 min/max |
| 精度 | INT8 [-128, 127] | 对称，zero_point=0 |
| 粒度 | per-tensor | 整个激活张量共享一个 scale |
| 更新策略 | 前 500 步更新 observer，之后冻结 | 防止后期 scale 漂移 |

#### 权重量化策略：Per-Channel Symmetric

| 参数 | 值 | 说明 |
|---|---|---|
| Observer | MovingAveragePerChannelMinMaxObserver | 每个输出通道独立跟踪 |
| 精度 | INT8 [-128, 127] | 对称 |
| 粒度 | per-channel (axis=0) | 每个输出神经元一个 scale |
| 优势 | TensorRT 原生支持 | 直接映射到 INT8 GEMM |

### 3.3 量化模块：TRTQATLinear

```python
class TRTQATLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, qconfig=None):
        super().__init__(in_features, out_features, bias=bias)
        self.input_fake_quant = qconfig.activation()   # 激活 fake quant
        self.weight_fake_quant = qconfig.weight()       # 权重 fake quant

    def forward(self, x):
        x_q = self.input_fake_quant(x)                 # 激活 → Q → DQ
        w_q = self.weight_fake_quant(self.weight)       # 权重 → Q → DQ
        return F.linear(x_q, w_q, self.bias)
```

- 替换 72 个 `nn.Linear` → `TRTQATLinear`
- 每个 Linear 产生 2 个 QDQ 对（input + weight）= 144 个 QDQ 节点对
- 跳过 pooler、classifier、qa_outputs
- embedding 层参数冻结，不参与 QAT

### 3.4 Observer 调度

```
Step 0~500:   Observer ON  + FakeQuant ON  → 收集激活统计，更新 scale
Step 500:     Observer OFF + FakeQuant ON  → 冻结 scale，只做 fake quant
Step 500~3000: 固定 scale 训练，让模型适应固定的量化参数
```

冻结后执行健康检查：验证所有 FakeQuantize 的 scale 无 NaN/Inf/零值。

### 3.5 损失函数设计

v2 使用三重损失的加权组合：

```python
loss = loss_nce + λ_emb × loss_emb + λ_sim × loss_sim
```

#### ① InfoNCE 对比损失

```python
def infonce_loss(query_emb, doc_emb, temperature=0.02):
    logits = query_emb @ doc_emb.T / temperature
    labels = torch.arange(len(query_emb))
    return F.cross_entropy(logits, labels)
```

- 作用：保持模型的检索能力
- in-batch negatives：同 batch 内其他文档作为负例

#### ② Embedding 蒸馏损失

```python
def embedding_distill_loss(student_emb, teacher_emb):
    return 1.0 - F.cosine_similarity(student_emb, teacher_emb.detach()).mean()
```

- 作用：约束量化学生模型的 embedding 方向不偏离 teacher
- 同时对 query 和 doc 做蒸馏，取平均

#### ③ 相似度矩阵 KL 蒸馏

```python
def similarity_distill_loss(sim_student, sim_teacher, tau=0.05):
    log_p_student = F.log_softmax(sim_student / tau, dim=-1)
    p_teacher = F.softmax(sim_teacher.detach() / tau, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (tau ** 2)
```

- 作用：保持查询-文档相似度矩阵的排序结构
- KL(teacher || student) 确保学生的排序分布接近 teacher

### 3.6 训练配置

| 项目 | v1 | v2 |
|---|---|---|
| 步数 | 1,000 | 3,000 |
| 学习率 | 2e-5 | 2e-6 |
| Teacher | 无 | 冻结的原始 BF16 模型 |
| λ_emb | — | 1.0 |
| λ_sim | — | 1.0 |
| Observer 冻结 | — | Step 500 |
| 精度 | BF16 | BF16 |
| Warmup | — | 5% 线性 warmup |
| 梯度裁剪 | max_norm=1.0 | max_norm=1.0 |
| Embedding 冻结 | 可选 | 默认冻结 |

### 3.7 训练数据

| 数据集 | 规模 | 用途 |
|---|---|---|
| MS MARCO hard negatives | ~428K queries | 主训练集 |
| Natural Questions | 20K samples | 辅助训练集 |

负例采样：hard 80%, medium 20%, easy 0%。两个数据集通过 `HomogeneousBatchSampler` 保证 batch 内数据源同质。

---

## 四、ONNX QDQ 导出

> 脚本：[export_bge_onnx_qdq.py](file:///f:/bge_qat/export_bge_onnx_qdq.py)

### 4.1 导出流程

```python
# 1. 加载 QAT 模型（含 FakeQuantize 状态）
model = AutoModel.from_pretrained(qat_model_dir)

# 2. 如果 HF 加载丢失了 TRTQATLinear，重新替换并加载 checkpoint
if not has_trt_qat:
    replace_linear_with_trt_qat(model, qconfig)
    model.load_state_dict(checkpoint, strict=False)

# 3. 包装为只输出 normalized CLS embedding 的 wrapper
wrapper = BGEEmbeddingWrapper(model)

# 4. 冻结 observer，保持 fake quant 开启
disable_observer(wrapper)
enable_fake_quant(wrapper)

# 5. 导出 ONNX
torch.onnx.export(
    wrapper, inputs, output_path,
    opset_version=17,
    dynamo=False,              # 避免 FakeQuantize 导出问题
    do_constant_folding=False, # 保留 QDQ 模式不被折叠
    dynamic_axes={...},        # 支持动态 batch/seq
)
```

### 4.2 关键设计决策

| 决策 | 原因 |
|---|---|
| `dynamo=False` | TorchDynamo 会破坏 FakeQuantize 的 ONNX 导出 |
| `do_constant_folding=False` | 防止 ONNX 优化器将 QDQ 节点与常量合并 |
| `opset=17` | 支持 QuantizeLinear/DequantizeLinear 算子 |
| BGEEmbeddingWrapper | 只输出 normalized CLS embedding，简化 ONNX 图 |

### 4.3 导出验证

```python
def validate_qdq_nodes(onnx_path):
    model = onnx.load(onnx_path)
    q_count = count("QuantizeLinear")   # 期望 144
    dq_count = count("DequantizeLinear") # 期望 144
```

实际结果：144 QuantizeLinear + 144 DequantizeLinear（72 Linear × 2 = 144 对）。

---

## 五、TensorRT INT8 验证

> 脚本：[verify_trt_int8.py](file:///f:/bge_qat/verify_trt_int8.py)

### 5.1 两层验证

#### A. trtexec 验证

```bash
trtexec --onnx=model_qdq.onnx --int8 --fp16 --verbose \
  --minShapes=input_ids:1x128,... \
  --optShapes=input_ids:32x128,... \
  --maxShapes=input_ids:128x128,...
```

- 验证 TensorRT 能成功 parse QDQ 节点
- 分析各层实际使用的精度 tactic（INT8/FP16/FP32）
- 统计 GEMM/MatMul 层的 INT8 使用率

#### B. ORT TensorRT EP 验证

```python
trt_options = {
    "trt_fp16_enable": True,
    "trt_int8_enable": True,      # 关键：开启 INT8
    "trt_engine_cache_enable": True,
}
session = ort.InferenceSession(onnx_path, providers=[
    ("TensorrtExecutionProvider", trt_options),
    ("CUDAExecutionProvider", {}),
])
```

- 确认 TensorRT EP 被激活
- 检查 CUDA/CPU fallback 情况
- 验证输出 L2 norm ≈ 1.0

---

## 六、质量验收门（Quality Gates）

| Gate | 内容 | 阈值 | v2 结果 |
|---|---|---|---|
| G1 | 激活 fake quant 在 Linear 输入 | 存在 | ✅ PASS (144 input QDQ) |
| G2 | 权重 per-channel axis=0 | 正确 | ✅ PASS |
| G3 | ONNX 有 QDQ 节点 | 存在 | ✅ PASS (144+144) |
| G5 | TRT parser 成功 | 无错误 | ✅ PASS |
| G6 | INT8 tactic 用于 GEMM | 全部 INT8 | ⚠️ PARTIAL |
| G7 | Embedding cosine ≥ 0.985 | mean≥0.985, P5≥0.97 | ❌ FAIL (0.9601) |
| G8 | NDCG@10 相对下降 ≤ 5% | ≤5% | ⚠️ MARGINAL (-5.19%) |

---

## 七、实验结果对比

### 7.1 推理速度

#### v2 INT8 vs FP16 vs PyTorch BF16

| 场景 | PyTorch BF16 | TRT FP16 Base | TRT INT8 QAT | INT8 vs BF16 |
|---|---:|---:|---:|---:|
| Query bs=1 | 60.7 t/s | 324.2 t/s | 359.9 t/s | **5.93x** |
| Query bs=8 | 410.2 t/s | 1374.5 t/s | 1597.9 t/s | **3.90x** |
| Corpus bs=128 | 1648.0 t/s | 2539.2 t/s | 2775.5 t/s | **1.68x** |

#### INT8 QAT vs FP16 Base（真正的 INT8 加速）

| 场景 | INT8 QAT | FP16 Base | INT8/FP16 |
|---|---:|---:|---:|
| Query bs=1 | 359.9 t/s | 324.2 t/s | **1.11x** |
| Query bs=8 | 1597.9 t/s | 1374.5 t/s | **1.16x** |
| Corpus bs=128 | 2775.5 t/s | 2539.2 t/s | **1.09x** |

### 7.2 检索质量

| 指标 | Base BF16 | QAT v2 INT8 | 下降 |
|---|---:|---:|---:|
| NDCG@10 | 0.7260 | 0.6883 | -5.19% |
| NDCG@100 | 0.7555 | 0.7211 | -4.55% |
| Recall@100 | 0.8725 | 0.8536 | -2.17% |
| MRR | 0.8627 | 0.8181 | -5.17% |

评估基于 HotpotQA 全量 5,233,329 文档、7,405 查询。

### 7.3 模型压缩（v1 数据）

| 项目 | 大小 |
|---|---:|
| 原始 safetensors | 417.67 MB |
| INT8 量化状态 | 81.40 MB (19.49%) |
| 估算混合 INT8 | 174.67 MB (41.82%) |

---

## 八、两版方法对比总结

| 维度 | v1 FineGrained | v2 TRT QDQ |
|---|---|---|
| 量化框架 | 手写 fake quant | PyTorch FakeQuantize |
| 激活粒度 | per-token per-group (128) | per-tensor |
| 权重粒度 | 2D block (128×128) | per-channel (axis=0) |
| TRT INT8 支持 | ❌ 无 QDQ 节点 | ✅ 144 QDQ 节点对 |
| Teacher 蒸馏 | ❌ 无 | ✅ cosine + KL |
| 实际 INT8 推理 | ❌ 仍为 BF16 GEMM | ✅ TRT 可用 INT8 kernel |
| 额外加速 vs FP16 | 0x（无额外收益） | 1.07x~1.16x |
| NDCG@10 | 0.7015 | 0.6883 |

---

## 九、已知问题与改进方向

### 当前问题

1. **G7 cosine gate 失败**：mean cosine = 0.9601 < 0.985，embedding 偏移约 4%
2. **INT8 vs FP16 加速有限**：1.07x~1.16x，部分 GEMM 可能 fallback 到 FP16
3. **TRT "invalid precision Int8, ignored" 警告**：QDQ 模式可能不被 TRT 完全接受

### 根本原因分析

- 学习率 2e-6 偏高，模型过度偏离 teacher
- `emb_d` 损失在 0.086 处 plateau，未充分收敛
- per-tensor activation quantization 对含 outlier 的层过于粗糙

### 建议改进

| 方向 | 具体做法 | 预期效果 |
|---|---|---|
| 降低学习率 | 5e-7 或 1e-7 | 减少 teacher 偏离 |
| 增大 λ_emb | 2.0~3.0 | 优先保证 embedding 保真度 |
| 常量折叠 | `do_constant_folding=True` | TRT 可能更好识别 QDQ |
| 层级分析 | `trtexec --dumpLayerInfo` | 定位 FP16 fallback 的层 |
| 延长训练 | 5000~10000 steps | 让模型充分适应量化 |

---

## 十、相关文件索引

| 文件 | 用途 |
|---|---|
| [qat_bge_base_en_v15.py](file:///f:/bge_qat/qat_bge_base_en_v15.py) | v1 QAT 训练（FineGrained 分组量化） |
| [qat_bge_v2.py](file:///f:/bge_qat/qat_bge_v2.py) | v2 QAT 训练（TRT QDQ + teacher distillation） |
| [export_bge_onnx_qdq.py](file:///f:/bge_qat/export_bge_onnx_qdq.py) | v2 ONNX QDQ 导出 |
| [export_bge_onnx.py](file:///f:/bge_qat/export_bge_onnx.py) | v1 ONNX 导出（无 QDQ） |
| [verify_trt_int8.py](file:///f:/bge_qat/verify_trt_int8.py) | TensorRT INT8 层级验证 |
| [benchmark_int8_encoding.py](file:///f:/bge_qat/benchmark_int8_encoding.py) | v2 编码速度 + cosine 基准测试 |
| [benchmark_ort_encoding.py](file:///f:/bge_qat/benchmark_ort_encoding.py) | v1 ONNX Runtime 推理速度测试 |
| [benchmark_bge_efficiency.py](file:///f:/bge_qat/benchmark_bge_efficiency.py) | 模型空间与 PyTorch 推理效率 |
| [benchmark_chroma_retrieval.py](file:///f:/bge_qat/benchmark_chroma_retrieval.py) | 本地 Chroma HNSW 检索速度 |
| [eval_hotpotqa.py](file:///f:/bge_qat/eval_hotpotqa.py) | HotpotQA 全量检索评估 |
