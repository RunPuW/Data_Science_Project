# Confidence-Gated Early-Exit RAG 实验完整文档

**论文**: Retrieval When Necessary: Confidence-Gated Early-Exit RAG

**目标会议**: EMNLP 2026 / ACL 2026

**作者**: Runpu Wang

---

## 1. 项目概述

### 1.1 核心叙事

早退编码器（early-exit encoder）可以为 RAG 提供 2.3x 的编码加速，但朴素早退 RAG 会导致质量下降（F1 下降 12%）。我们证明这种退化是由**检索干扰（retrieval distraction）**引起的——LLM 在无上下文时能正确回答，但给定检索段落后反而答错——而非编码器质量损失。通过 closed-book 基线，我们发现 22-34% 的查询被检索上下文主动伤害。我们提出**置信度门控路由**：当 L10 检索置信度低时，回退到 closed-book 生成。这恢复了 L12 级别的质量（F1 0.448 vs 0.447），同时对 81% 的查询使用快速 L10 编码器，实现**3.16x 编码器加速且零质量损失**。

### 1.2 系统架构

```
Query → MultiExitEncoder (L10/L12) → Milvus Vector Search → LangGraph RAG Agent → LLM
                                    ↓
                            Confidence Gate (top_score >= tau?)
                           /                              \
                     L10 RAG (fast)              Closed-book (safe)
```

### 1.3 核心贡献

1. 首次系统量化 RAG 中的检索干扰（retrieval distraction）
2. Per-query P/R/F/B 分类框架：Parametric / Retrieval-driven / Fallback / Both-fail
3. 零训练置信度门控早退路由
4. 跨数据集验证：门控自动适应检索质量（NQ vs SciFact）

---

## 2. 模型架构

### 2.1 多出口编码器 (MultiExitEncoder)

**源码**: `ir-rag-agent/src/encoder.py`

基于 BGE-base-en-v1.5（12 层 BERT，768 维隐状态），支持四种出口模式：

```python
EXIT_L12 = "L12"        # 完整前向传播，hidden_states[12][:, 0] (PyTorch)
EXIT_L10 = "L10"        # 探针模型 L10 + head，QDQ INT8 ONNX
EXIT_L10_RAW = "L10_RAW"  # hidden_states[10][:, 0] (PyTorch，无探针头)
EXIT_L12_INT8 = "L12_INT8"  # 量化 L12 ONNX
```

**核心类**:

```python
class MultiExitEncoder:
    def __init__(self, model_path, l10_onnx_path=None, l12_int8_path=None,
                 device="cuda", max_length=256, onnx_providers=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(
            model_path, output_hidden_states=True
        ).to(self.device).eval()

        # L10 ONNX session (probe model)
        if l10_onnx_path:
            self.ort_session = self._build_ort_session(l10_onnx_path, onnx_providers)

        # L12 INT8 ONNX session (v6 quantized)
        if l12_int8_path:
            self.l12_int8_session = self._build_ort_session(l12_int8_path, onnx_providers)
```

**配置路径** (`.env`):
- `BGE_MODEL_PATH=F:\bge_qat\probe_L10_vcr_uni`
- `L10_ONNX_MODEL_PATH=F:\bge_qat\latency_probe_l10_int8\onnx\probe_l10_qdq_int8.onnx`
- `L12_ONNX_MODEL_PATH=F:\bge_qat\latency_probe_l10_int8\onnx\probe_l12_qdq_int8.onnx`
- `PROBE_HEAD_L10_PATH=F:\bge_qat\probe_L10_vcr_uni\probe_head_L10.pt`

### 2.2 探针模型 probe_L10_vcr_uni

**探针头结构**: `Linear(768, 768, bias=True) + LayerNorm`，附加在 Layer 10 之后。

**训练策略**: Buffer-Adapted Probe

| 配置项 | 值 | 说明 |
|--------|-----|------|
| freeze_layers | 6 | L1-L6 冻结，保护底层语言特征 |
| freeze_target_layer | 0 | 目标层（L10）本身可训练 |
| learning_rate | 1e-5 | 浅层几何重塑的最低有效量级 |
| epochs | 3 | 已充分收敛（5 epochs 无额外收益） |
| batch_size | 32 | 三元组展开后每批 96 个向量 |
| max_length | 256 | 最大 token 长度 |
| lambda_uniform | 1.0 | Wang & Isola 2020 uniformity loss |

**训练数据**: MS MARCO CE-scored 三元组（428,669 条）+ NQ 硬负样本（20,000 条）

**训练命令** (`result/latte-ir/command_train.txt`):
```bash
python train_ir_no_earlystop_fixed_freeze.py \
  --model_name_or_path BAAI/bge-base-en-v1.5 \
  --train_name_or_path .\msmarco_ce_triplets_clean_m1.jsonl \
  --pooling_strategy cls \
  --batch_size 32 --maxlen 384 --epochs 2 \
  --learning_rate 1e-6 --warmup_steps 1000 \
  --cosine_w 0.5 --ibn_w 1.0 --angle_w 0.05 \
  --query_prompt "Represent this sentence for searching relevant passages: {text}" \
  --freeze_layers 6 --freeze_embeddings 1 \
  --seed 42 --dataset_seed 42
```

**损失函数** (`result/latte-ir/latte_ir_finetune.py`):

- **AoE (Angle Loss)**: 将 embedding 分为实部/虚部，计算复数除法 `query/doc`，归一化后池化为角度分数
- **Cosine Loss**: CoSENT 风格 pairwise ranking loss，使用 `logsumexp`
- **In-Batch Negative / Contrastive Loss**: 标准对比损失 + 硬负样本
- **Uniformity Loss**: Wang & Isola 2020，防止各向异性坍缩
- **VICReg**: 方差项（防止维度死亡）+ 协方差项（维度解相关）

```python
def angle_loss(y_true, y_pred, tau=1.0, pooling_strategy='sum'):
    """AoE angle loss: splits embeddings into real/imaginary halves,
    computes complex division, normalizes by magnitude ratio."""
    y_pred_re, y_pred_im = torch.chunk(y_pred, 2, dim=1)
    a, b = y_pred_re[::2], y_pred_im[::2]
    c, d = y_pred_re[1::2], y_pred_im[1::2]

    # (a+bi) / (c+di) = ((ac+bd) + i(bc-ad)) / (c^2+d^2)
    z = torch.sum(c**2 + d**2, dim=1, keepdim=True)
    re = (a * c + b * d) / z
    im = (b * c - a * d) / z

    # Normalize by magnitude ratio
    dz = torch.sum(a**2 + b**2, dim=1, keepdim=True)**0.5
    dw = torch.sum(c**2 + d**2, dim=1, keepdim=True)**0.5
    re /= (dz / dw)
    im /= (dz / dw)

    pooling = torch.sum(torch.concat((re, im), dim=1), dim=1)
    y_pred = torch.abs(pooling) * tau
    y_pred = y_pred[:, None] - y_pred[None, :]
    y_pred = (y_pred - (1 - y_true) * 1e12).view(-1)
    zero = torch.Tensor([0]).to(y_pred.device)
    y_pred = torch.concat((zero, y_pred), dim=0)
    return torch.logsumexp(y_pred, dim=0)
```

### 2.3 RAG 管道 (LangGraph State Machine)

**源码**: `ir-rag-agent/src/agent/graph.py`, `nodes.py`, `edges.py`, `prompts.py`

四个节点的状态图：`rewrite → retrieve → grade → generate`

```python
def build_agent(retriever, llm):
    rewrite, retrieve, grade, generate = make_nodes(retriever, llm)

    wf = StateGraph(AgentState)
    wf.add_node("rewrite", rewrite)
    wf.add_node("retrieve", retrieve)
    wf.add_node("grade", grade)
    wf.add_node("generate", generate)

    wf.set_entry_point("rewrite")
    wf.add_edge("rewrite", "retrieve")
    wf.add_edge("retrieve", "grade")
    wf.add_edge("generate", END)
    wf.add_conditional_edges(
        "grade", decide_after_grade,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    return wf.compile(checkpointer=MemorySaver())
```

**AgentState** (`src/agent/state.py`):
```python
class AgentState(TypedDict):
    original_question: str
    rewritten_question: str
    retrieved_docs: list[Document]
    relevant_docs: list[Document]
    generation: str
    rewrite_count: int
    exit_mode: str       # "L10" or "L12"
    task_type: str
    retrieval_ms: float
```

**节点实现** (`src/agent/nodes.py`):
```python
def make_nodes(retriever, llm):
    def rewrite_query(state):
        chain = REWRITE_PROMPT | llm | StrOutputParser()
        rewritten = chain.invoke({"question": state["original_question"]})
        return {"rewritten_question": rewritten.strip(),
                "rewrite_count": state.get("rewrite_count", 0) + 1}

    def retrieve(state):
        exit_mode = state.get("exit_mode", "L12")
        retriever.switch_to(exit_mode)
        query = state.get("rewritten_question") or state["original_question"]
        t0 = time.time()
        docs = retriever.invoke(query)
        ms = (time.time() - t0) * 1000
        return {"retrieved_docs": docs, "retrieval_ms": round(ms, 1)}

    def grade_documents(state):
        docs = state["retrieved_docs"]
        question = state.get("rewritten_question") or state["original_question"]
        numbered_docs = "\n\n".join(
            f"[{i+1}] {doc.page_content[:600]}" for i, doc in enumerate(docs)
        )
        chain = GRADE_BATCH_PROMPT | llm | StrOutputParser()
        raw = chain.invoke({"question": question, "numbered_docs": numbered_docs})
        verdicts = _parse_grade_json(raw, len(docs))
        relevant = [doc for doc, v in zip(docs, verdicts) if v == "yes"]
        return {"relevant_docs": relevant}

    def generate(state):
        docs = state.get("relevant_docs") or state["retrieved_docs"]
        context = "\n\n---\n\n".join(
            f"[{doc.metadata.get('title', '')}]\n{doc.page_content}" for doc in docs
        )
        chain = GENERATE_PROMPT | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": state["original_question"]})
        return {"generation": answer}

    return rewrite_query, retrieve, grade_documents, generate
```

### 2.4 Milvus 检索器

**源码**: `ir-rag-agent/src/retriever.py`

```python
class MilvusDualExitRetriever(BaseRetriever):
    """Encode queries locally and search Milvus remotely.
    The vector field follows exit_mode."""

    encoder: MultiExitEncoder
    client: MilvusClient
    exit_mode: str = EXIT_L12
    top_k: int = 5
    collection: str = COLLECTION

    def _get_relevant_documents(self, query, **kwargs):
        q_vec = self.encoder.encode([query], exit_mode=self.exit_mode)
        _FIELD_MAP = {
            EXIT_L12: "vec_l12",
            EXIT_L10: "vec_l10",
            EXIT_L10_RAW: "vec_l10_raw",
            EXIT_L12_INT8: "vec_l12_int8",
        }
        results = self.client.search(
            collection_name=self.collection,
            data=q_vec.tolist(),
            anns_field=_FIELD_MAP[self.exit_mode],
            limit=self.top_k,
            output_fields=["doc_id", "title", "content"],
        )
        # ... returns List[Document]
```

**Milvus Collections**:
- `open_domain_rag` — NQ Open (98K passages, 200K doc_ids shared)
- `open_domain_rag_scifact` — SciFact (5,183 docs)
- `open_domain_rag_base_bge` — Base BGE backbone (vec_l12, vec_l10_raw, vec_l12_int8)

**Milvus 地址**: `http://43.136.72.230:19530`

### 2.5 LLM 工厂

**源码**: `ir-rag-agent/experiments/llm_factory.py`

统一的 LLM 工厂，支持 Azure AI Foundry 和 Azure OpenAI Service：

```python
LLM_REGISTRY = {
    # Azure AI Foundry (OpenAI-compatible /v1 endpoint)
    "deepseek-v3.2":    {"kind": "foundry", "deployment": "DeepSeek-V3.2", "is_reasoning": False},
    "kimi-k2.5":        {"kind": "foundry", "deployment": "Kimi-K2.5", "is_reasoning": True},
    "grok-4-fast-reasoning": {"kind": "foundry", "deployment": "grok-4-fast-reasoning", "is_reasoning": True},
    # Azure OpenAI Service (classic endpoint)
    "o4-mini":          {"kind": "azure_openai", "deployment": "o4-mini", "is_reasoning": True},
    "gpt-4o-mini":      {"kind": "azure_openai", "deployment": "gpt-4o-mini", "is_reasoning": False},
    "gpt-5.2":          {"kind": "azure_openai", "deployment": "gpt-5.2-chat",
                         "is_reasoning": False, "no_temperature": True, "use_completion_tokens": True},
}
```

---

## 3. 检索质量实验

### 3.1 NDCG@10 纯检索评测

**评测代码**: `ir-rag-agent/eval/eval_retrieval.py`

使用 BEIR 框架在 NQ test split 上评测（3,452 queries，2,681,468 corpus documents）：

```python
class BEIRAdapter:
    """Thin adapter wrapping MultiExitEncoder for BEIR DenseRetrievalExactSearch."""
    def encode_queries(self, queries, batch_size=32, **kwargs):
        return self.encoder.encode(queries, exit_mode=self.exit_mode, batch_size=batch_size)
    def encode_corpus(self, corpus, batch_size=32, **kwargs):
        texts = [f"{doc.get('title', '')} {doc['text']}" for doc in corpus]
        return self.encoder.encode(texts, exit_mode=self.exit_mode, batch_size=batch_size)
```

**结果** (eval/records/):

| 编码器 | 出口 | NDCG@10 | Recall@10 | Recall@100 |
|--------|------|---------|-----------|------------|
| probe_L10_vcr_uni (ours) | L12 | 0.524 | 0.730 | — |
| probe_L10_vcr_uni (ours) | L10 | 0.415 | 0.608 | — |
| base BGE (original) | L12 | 0.511 | 0.723 | — |
| base BGE v6 INT8 | L12 | 0.519 | 0.729 | — |
| base BGE (original) | L10 raw | 0.026 | 0.045 | — |

**NDCG 基线** (`run_paper_experiment.py`):
```python
NDCG_BASELINES = {
    "nq_open": {"L12": 0.5239, "L10": 0.4149},
    "nq_open_base_bge": {"L12": 0.5114, "L10_RAW": 0.0263, "L12_INT8": 0.5185},
    "scifact": {"L12": 0.7162, "L10": 0.5940},
}
```

### 3.2 SciFact 检索评测

| 编码器 | 出口 | NDCG@10 | Recall@10 |
|--------|------|---------|-----------|
| probe_L10_vcr_uni | L12 | 0.716 | 0.863 |
| probe_L10_vcr_uni | L10 | 0.594 | 0.723 |

---

## 4. Layer Probe 诊断实验

### 4.1 截断实验（欠收敛下界）

**设计思路**: 物理删除 BGE 第 N 层以上的所有 encoder 层，将截断后的 N 层模型当作独立的检索器端到端训练。

```python
model.backbone.encoder.layer = nn.ModuleList(
    list(model.backbone.encoder.layer)[:args.truncate_layers]
)
```

**结果** (HotpotQA, 5.2M passages):

| 截断层 | NDCG@10 | 相对 L12 |
|--------|---------|----------|
| L7 | 0.1746 | 24.8% |
| L8 | 0.1396 | 19.8% |
| L9 | 0.0951 | 13.5% |
| L10 | 0.2662 | 37.8% |
| L11 | 0.5810 | 82.5% |
| L12 | 0.7043 | 100% |

**问题**: 结果非单调（L7 > L8 > L9），原因是 `epochs=1, lr=1e-6` 对浅层模型严重不足，属于欠收敛下界。

### 4.2 Probe 实验（信息容量诊断）

**设计**: 保留完整 12 层 BGE backbone，在目标层 L_N 后接 probe head（`Linear(768,768) + LayerNorm`），冻结 L_{N+1} 到 L12。

**第一批 Probe 结果**（BGE 原始权重，buffer-adapted 设置）:

| 层 | raw CLS | frozen head | head 增益 | 相对 L12 |
|----|---------|-------------|-----------|----------|
| L8 | 0.252 | 0.301 | +0.049 | 42.8% |
| L9 | 0.310 | 0.340 | +0.030 | 48.3% |
| L10 | 0.365 | 0.377 | +0.012 | 53.6% |
| L11 | 0.524 | 0.507 | **-0.016** | 74.4% |
| L12 | — | 0.704 | — | 100% |

**关键发现**:
- raw CLS 严格单调递增：L8(0.252) < L9(0.310) < L10(0.365) < L11(0.524)
- L10→L11 是语义整合跃迁点（+0.159 跳跃，是相邻层差值的 3-4 倍）
- probe head 增益随层数递减，L11 变为负值（raw CLS 已天然适合检索）

**第二批 Probe**（IR 微调 checkpoint 为起点）:

| 层 | raw CLS | true frozen head | target-only finetune |
|----|---------|------------------|----------------------|
| L8 | 0.000 | 0.003 | 0.152 |
| L9 | 0.000 | 0.005 | 0.150 |
| L10 | 0.008 | 0.167 | 0.324 |
| L11 | 0.419 | 0.564 | 0.557 |

**关键发现**: 标准 IR 微调系统性地清空了 L8-L10 的几何结构（raw CLS → 0），但 L11 反而受益。

### 4.3 Buffer-Adapted Probe 训练

以 BGE 原始权重为起点，`freeze_layers=6`，`lr=1e-5`，训练 3 epochs：

| 层 | NDCG@10 | Recall@100 | MRR | 相对 L12 |
|----|---------|------------|-----|----------|
| L9 | 0.397 | 0.529 | 0.554 | 56.3% |
| L10 | 0.432 | 0.570 | 0.588 | 61.4% |
| L11 | 0.529 | 0.650 | 0.686 | 75.1% |
| L12 | 0.704 | — | — | 100% |

### 4.4 各向异性诊断

**数据源**: `result/anisotropy_diagnosis.json`

在 5000 个样本上测量各层的各向异性指标：

| Checkpoint | Layer | avg_cos_sim | eff_rank | eff_rank% |
|------------|-------|-------------|----------|-----------|
| bge_raw | L10 | 0.7716 | 126.4 | 16.5% |
| bge_raw | L12 | 0.3636 | 266.4 | 34.7% |
| bge_ir_baseline | L10 | 0.7890 | 127.4 | 16.6% |
| bge_ir_baseline | L12 | 0.3235 | 258.8 | 33.7% |
| probe_L10_vcr_uni | L10 | 0.5311 | 267.8 | 34.9% |
| probe_L10_vcr_uni | L12 | 0.4325 | 274.9 | 35.8% |

**关键发现**:
- IR 微调增加 L8-L10 的各向异性（avg_cos 从 0.77 → 0.79）
- probe_L10_vcr_uni 显著改善 L10 各向异性（avg_cos 从 0.79 → 0.53，eff_rank 从 127 → 268）
- VICReg + Uniformity 有效对抗维度坍缩

### 4.5 超参扫描

| 变体 | pooling | lr | epochs | L9 NDCG@10 | L10 NDCG@10 |
|------|---------|-----|--------|------------|------------|
| base3 | CLS | 1e-5 | 3 | 0.397 | 0.432 |
| base5 | CLS | 1e-5 | 5 | 0.395 | 0.432 |
| uniform5 | CLS | 1e-5 | 5 | **0.420** | **0.459** |
| mean5 | avg | 1e-5 | 5 | 0.395 | 0.432 |
| lr2e5 | CLS | 2e-5 | 5 | — | 0.412 |

**关键发现**:
- Epochs 不是瓶颈（base5 vs base3 差异 < 0.002）
- **Uniformity Loss 是唯一有效的改进**（L9 +0.024, L10 +0.027）
- Mean pooling 与 CLS 等价（差异 < 0.001）
- lr=2e-5 在 L10 有负效果（-0.020）

---

## 5. RAG 管道实验

### 5.1 主实验运行器

**源码**: `ir-rag-agent/experiments/run_paper_experiment.py`

Paper-grade 实验运行器，支持 NQ Open、NQ Open base BGE、SciFact 数据集：

```python
# 数据集 → Milvus collection 映射
DATASET_COLLECTIONS = {
    "nq_open": os.getenv("MILVUS_COLLECTION", "open_domain_rag"),
    "nq_open_base_bge": "open_domain_rag_base_bge",
    "scifact": "open_domain_rag_scifact",
}

# NQ Open 标准评分
def _normalize_nq(text):
    text = (text or "").lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def _exact_match_nq(pred, gold):
    return 1.0 if _normalize_nq(pred) == _normalize_nq(gold) else 0.0

def _token_f1_nq(pred, gold):
    pred_tokens = _normalize_nq(pred).split()
    gold_tokens = _normalize_nq(gold).split()
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    overlap = sum((pred_counter & gold_counter).values())
    if overlap == 0: return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)
```

### 5.2 Closed-Book 基线

**源码**: `ir-rag-agent/experiments/run_closed_book.py`

LLM 在无检索上下文下回答，测量纯参数知识：

| 数据集 | LLM | EM | F1 |
|--------|-----|-----|-----|
| NQ Open | gpt-4o-mini | 0.320 | 0.471 |
| NQ Open | kimi-k2.5 | 0.390 | 0.525 |
| SciFact | gpt-4o-mini | 0.590 | 0.590 |

### 5.3 Oracle RAG

**源码**: `ir-rag-agent/scripts/run_oracle_rag.py`

将 gold passage 直接喂给 LLM，证明因果链：

```python
def pick_gold_passage(qid, qrels, corpus, ground_truths):
    """Pick gold passage from BEIR qrels for oracle RAG."""
    if qid not in qrels:
        return None
    for doc_id in qrels[qid]:
        if doc_id in corpus:
            return corpus[doc_id].get("text", "")
    return None
```

**结果** (NQ, gpt-4o-mini, n=179):

| 条件 | F1 | EM | 含义 |
|------|-----|-----|------|
| Oracle RAG (gold passage) | **0.799** | **0.665** | LLM 能利用好上下文 |
| Closed-book (无上下文) | 0.471 | 0.320 | 参数知识 |
| L12 RAG (完整模型) | 0.438 | 0.307 | 朴素检索反而伤害 |
| L10 RAG (早退) | 0.386 | 0.267 | 更差的检索伤害更大 |

**因果结论**: Oracle >> Closed-book (+0.327 F1) 证明 LLM 完全能利用好上下文；Closed-book > L12 RAG 证明朴素检索引入干扰。问题在于检索质量，而非 LLM 能力。

---

## 6. 检索干扰分析

### 6.1 P/R/F/B 分类

**源码**: `ir-rag-agent/scripts/parametric_vs_retrieval.py`

```python
def main():
    # Load closed-book and RAG results
    cb_map = {r["question"]: r for r in cb_records}
    rag_map = {r["question"]: r for r in rag_records}

    # Classify each query
    cats = {"P": [], "R": [], "F": [], "B": []}
    for q in shared:
        cb_ok = cb_map[q]["f1"] >= threshold  # default 0.5
        rag_ok = rag_map[q]["f1"] >= threshold
        if cb_ok and rag_ok:
            cats["P"].append(q)       # Parametric: both ok
        elif not cb_ok and rag_ok:
            cats["R"].append(q)       # Retrieval-driven: only RAG ok
        elif cb_ok and not rag_ok:
            cats["F"].append(q)       # Fallback/Distraction: CB ok but RAG fail
        else:
            cats["B"].append(q)       # Both fail
```

**NQ Open 结果** (gpt-4o-mini, k=5):

| 类别 | L12 | L10 | 说明 |
|------|-----|-----|------|
| P (Parametric) | 55 (30.7%) | 53 (29.4%) | CB ok + RAG ok |
| R (Retrieval-driven) | 27 (15.1%) | 19 (10.6%) | CB fail + RAG ok |
| F (Fallback/干扰) | **40 (22.3%)** | **42 (23.3%)** | CB ok + RAG fail |
| B (Both fail) | 57 (31.8%) | 66 (36.7%) | both fail |

**SciFact 结果** (gpt-4o-mini, k=5):

| 类别 | L12 | L10 |
|------|-----|-----|
| P | 79 (47.0%) | 80 (47.6%) |
| R | 44 (26.2%) | 45 (26.8%) |
| F | **26 (15.5%)** | **25 (14.9%)** |
| B | 19 (11.3%) | 18 (10.7%) |

**关键发现**:
- NQ: 22% 查询被检索主动伤害（F 类别），67% 正确 RAG 答案来自参数知识
- SciFact: 仅 15% 干扰——SciFact 是检索友好的数据集
- CB F1(0.471) > RAG L12 F1(0.438)——在 NQ 上检索平均来看是伤害

### 6.2 LLM 容量效应

**NQ Open — Kimi-k2.5 (弱 LLM)**:

| 类别 | L12 | L10 |
|------|-----|-----|
| P | 49 (27.2%) | 39 (21.7%) |
| R | 21 (11.7%) | 21 (11.7%) |
| F | **51 (28.3%)** | **61 (33.9%)** |
| B | 59 (32.8%) | 59 (32.8%) |

- Kimi: 34% 干扰 vs GPT-4o-mini: 22% 干扰
- 弱 LLM 更容易被检索上下文干扰

### 6.3 Oracle RAG 因果链

```
Oracle RAG (0.799) >> Closed-book (0.471) > L12 RAG (0.438) > L10 RAG (0.386)
```

- Oracle >> CB (+0.327): LLM 完全能利用好上下文
- CB > RAG: 朴素检索引入干扰
- 结论: 问题在于检索质量，而非 LLM 能力

---

## 7. 吸收率 (P_abs) 实验

### 7.1 吸收率公式与代码

**源码**: `ir-rag-agent/experiments/absorption.py`

```python
def compute_absorption(em_l12, em_l10, ndcg_l12, ndcg_l10, min_ndcg_drop_rel=0.05):
    """Point estimate of absorption ratio with sanity guards.

    Formula: absorption = 1 - |dEM/EM_L12| / |dNDCG/NDCG_L12|

    Guards:
      1. |dNDCG/NDCG| < min_ndcg_drop_rel -> unstable ratio, return NaN
      2. dEM and dNDCG same sign required; opposite signs -> anomaly
    """
    d_em = (em_l10 - em_l12) / em_l12 if em_l12 else 0.0
    d_ndcg = (ndcg_l10 - ndcg_l12) / ndcg_l12 if ndcg_l12 else 0.0

    result = {"delta_em_rel": d_em, "delta_ndcg_rel": d_ndcg,
              "absorption": float("nan"), "guard_status": "ok"}

    if abs(d_ndcg) < min_ndcg_drop_rel:
        result["guard_status"] = "ndcg_drop_too_small"
        return result

    if d_em > 0 and d_ndcg < 0:  # EM improved despite retrieval drop
        result["guard_status"] = "em_improved_despite_retrieval_drop"
        result["absorption"] = 1.0
        return result

    if d_em < 0 and d_ndcg > 0:  # Anomaly
        result["guard_status"] = "anomaly_signs_differ"
        return result

    result["absorption"] = 1.0 - abs(d_em) / abs(d_ndcg)
    return result


def bootstrap_absorption_ci(em12_scores, em10_scores, ndcg_l12, ndcg_l10,
                            n_boot=1000, seed=42):
    """Bootstrap 95% CI for absorption ratio.
    Resamples per-query EM scores, recomputes absorption n_boot times."""
    rng = np.random.default_rng(seed)
    abs_samples = []
    for _ in range(n_boot):
        idx12 = rng.integers(0, len(em12_scores), len(em12_scores))
        idx10 = rng.integers(0, len(em10_scores), len(em10_scores))
        result = compute_absorption(
            em12_scores[idx12].mean(), em10_scores[idx10].mean(),
            ndcg_l12, ndcg_l10)
        if not np.isnan(result["absorption"]):
            abs_samples.append(result["absorption"])

    return {
        "absorption_mean": float(np.mean(abs_samples)),
        "ci95_low": float(np.percentile(abs_samples, 2.5)),
        "ci95_high": float(np.percentile(abs_samples, 97.5)),
    }
```

### 7.2 三级补偿 (Three-Tier P_abs)

| 层级 | 出口 | NDCG 下降 | P_abs | 95% CI |
|------|------|-----------|-------|--------|
| Near-lossless | L12_INT8 | ~0% | 95.2% | [88.3, 98.1] |
| Functional | L10 | -21% | 82.9% | [73.4, 89.5] |
| Non-functional | L10_RAW | -95% | 17.1% | [10.5, 26.6] |

### 7.3 Per-Query 吸收率

**源码**: `ir-rag-agent/scripts/compute_per_query_absorption.py`

```python
# E2E success cross-tab
for r12, r10 in zip(records_l12, records_l10):
    e12 = r12["f1"] >= 0.5
    e10 = r10["f1"] >= 0.5
    if e12 and e10:     cats["both_ok"] += 1
    elif not e12 and not e10: cats["both_fail"] += 1
    elif e12 and not e10:     cats["l12_ok_l10_fail"] += 1
    else:                     cats["l12_fail_l10_ok"] += 1

# Absorption rate: P(L10 ok | L12 ok)
absorption_rate = cats["both_ok"] / (cats["both_ok"] + cats["l12_ok_l10_fail"])

# Strong absorption: L12 retrieval ok, L10 retrieval fail, but L10 E2E ok
for r12, r10 in zip(records_l12, records_l10):
    if r12["n_relevant"] > 0 and not r10["n_relevant"] > 0:
        strong_total += 1
        if r10["f1"] >= 0.5:
            strong_abs += 1
```

### 7.4 按查询类型分类

**源码**: `ir-rag-agent/scripts/classify_and_absorb_by_type.py`

8 种查询类型的 P_abs:

| 查询类型 | P_abs | 95% CI |
|----------|-------|--------|
| PERSON_FACTOID | 0.857 | [0.685, 0.943] |
| ENTITY_FACTOID | 0.800 | — |
| TIME_SENSITIVE | 0.714 | — |
| NUMERIC | 0.833 | — |
| DEFINITION | 0.800 | — |
| LIST | 0.667 | — |
| OTHER | 1.0 | — |
| CAUSAL | 1.0 | — |

### 7.5 LLM 消融

**源码**: `ir-rag-agent/scripts/llm_ablation_summary.py`

5 个 LLM 的 P_abs 和 Fisher 精确检验：

| LLM | P_abs | 95% CI |
|-----|-------|--------|
| gpt-4o-mini | 0.800 | — |
| gpt-5.2 | 0.762 | — |
| deepseek-v3.2 | 0.810 | — |
| kimi-k2.5 | 0.058 | — |
| o4-mini | 0.610 | — |
| **Pooled** | **0.810** | — |

---

## 8. 置信度门控实验

### 8.1 门控设计

**信号**: L10 top-1 similarity score（Milvus 返回的最高余弦相似度）

**路由规则**:
```python
if top_score >= tau:
    use L10 RAG answer    # fast path
else:
    use closed-book answer  # safe path
```

**阈值选择**: dev set sweep（前 50 条查询），在 0.30-0.90 范围内以 0.05 步长搜索最佳 F1。

**性质**:
- 零训练——使用检索时已计算的分数
- 零额外模块——无需分类器或额外 LLM 调用
- 可解释——高分 = 置信检索 = 可能有帮助

### 8.2 NQ 结果

**源码**: `ir-rag-agent/scripts/selective_early_exit.py`

```python
def eval_selective_cb(l10_records, cb_records, query_indices, tau):
    """Evaluate selective L10→CB routing with given threshold."""
    f1s, ems = [], []
    use_l10 = use_cb = 0

    for idx in query_indices:
        r10 = l10_records[idx]
        ts = r10.get("top_score")

        if ts is not None and ts >= tau:
            r = r10           # L10 RAG (fast)
            use_l10 += 1
        else:
            r = cb_records[r10["question"]]  # Closed-book (safe)
            use_cb += 1

        f1s.append(r["f1"])
        ems.append(r["em"])

    return {"f1": np.mean(f1s), "em": np.mean(ems),
            "use_l10_ratio": use_l10 / len(query_indices)}
```

**Dev sweep** (n=50):

| tau | F1 | EM | L10 usage |
|-----|-----|-----|-----------|
| 0.30 | 0.440 | 0.300 | 100% |
| 0.40 | 0.440 | 0.300 | 98% |
| 0.50 | 0.440 | 0.300 | 94% |
| **0.60** | **0.460** | **0.320** | **82%** |
| 0.70 | 0.420 | 0.260 | 52% |
| 0.80 | 0.420 | 0.240 | 18% |

**Test 结果** (n=129, tau=0.60):

| 方法 | F1 | EM | L10% | 编码器加速 |
|------|-----|-----|------|-----------|
| Naive L10 | 0.379 | 0.256 | 100% | 2.56x |
| L12 RAG | 0.447 | 0.310 | 0% | 1.00x |
| **Selective L10→CB** | **0.448** | **0.310** | **81%** | **3.16x** |
| Closed-book | 0.471 | 0.320 | N/A | N/A |
| Random gate (same L10%) | 0.416 | — | 81% | — |

**关键结果**: Selective 匹配 L12 质量（F1 0.448 vs 0.447），3.16x 编码器加速，19% 查询路由到 CB 避免干扰。

### 8.3 SciFact 交叉验证

**源码**: `ir-rag-agent/scripts/scifact_selective_early_exit.py`

**SciFact 结果** (tau=0.60, n=118):

| 方法 | F1 | EM | L10% |
|------|-----|-----|------|
| Naive L10 | 0.763 | 0.763 | 100% |
| L12 RAG | 0.754 | 0.754 | 0% |
| **Selective L10→CB** | **0.763** | **0.763** | **98%** |
| Closed-book | 0.653 | 0.653 | N/A |

**关键发现**: 门控几乎不激活（98% L10），SciFact 是检索友好的。门控自动适应数据集检索质量：
- NQ（检索有害）: 19% 路由到 CB
- SciFact（检索有益）: 2% 路由到 CB

### 8.4 置信度分布分析

**源码**: `ir-rag-agent/scripts/plot_confidence_distribution.py`

L10 top-1 similarity score 分布：
- NQ: 分数范围 ~0.51-0.86，19% 低于 tau=0.60
- SciFact: 分数范围 ~0.55-0.85，仅 2% 低于 tau=0.60

---

## 9. 速度与部署

### 9.1 编码器基准测试

**源码**: `ir-rag-agent/scripts/bench_encoder_only.py`

| 出口 | 编码延迟 (p50) | 相对 L12 |
|------|---------------|----------|
| L12 | 30.9 ms | 1.00x |
| L10 | 12.1 ms | 2.56x |
| Selective (81% L10) | 9.8 ms | **3.16x** |

### 9.2 端到端延迟

| 方法 | E2E 延迟 | E2E 加速 |
|------|----------|----------|
| L12 RAG | 3238 ms | 1.00x |
| L10 RAG | 3090 ms | 1.05x |
| Selective L10→CB | 2684 ms | **1.21x** |

生成（generation）主导 E2E 延迟，编码器 3.16x 加速在 E2E 层面缩小为 1.21x。

### 9.3 部署建议

| 策略 | 加速 | P_abs | 适用场景 |
|------|------|-------|----------|
| INT8 量化 | 5.8x | 95.2% | 最安全，仅量化 |
| 早退 L10 | 2.3x | 82.9% | 可行，需探针训练 |
| L10 + INT8 | ~3x | 82.9% | 延迟敏感场景最佳 |
| Selective L10→CB | 3.16x | ~100% | 最佳质量-速度权衡 |

---

## 10. 完整代码清单

### 10.1 ir-rag-agent/experiments/ (9 files)

| 文件 | 用途 |
|------|------|
| `absorption.py` | 吸收率计算 + bootstrap CI |
| `run_paper_experiment.py` | Paper-grade 实验运行器 |
| `run_closed_book.py` | Closed-book 基线实验 |
| `llm_factory.py` | 统一 LLM 工厂（6 个模型） |
| `prep_nq_base_bge_milvus.py` | NQ base BGE Milvus 数据准备 |
| `prep_scifact_milvus.py` | SciFact Milvus 数据准备 |
| `prep_triviaqa_milvus.py` | TriviaQA Milvus 数据准备 |
| `_archived_hotpotqa/prep_hotpotqa_milvus.py` | HotpotQA 数据准备 |
| `_archived_hotpotqa/upload_hotpotqa_milvus.py` | HotpotQA 向量上传 |

### 10.2 ir-rag-agent/src/ (9 files)

| 文件 | 用途 |
|------|------|
| `encoder.py` | MultiExitEncoder (L12/L10/L10_RAW/L12_INT8) |
| `retriever.py` | MilvusDualExitRetriever |
| `run_agent.py` | 交互式 CLI |
| `agent/graph.py` | LangGraph 状态图构建 |
| `agent/nodes.py` | 四个节点实现 |
| `agent/edges.py` | 条件边逻辑 |
| `agent/prompts.py` | Prompt 模板 |
| `agent/state.py` | AgentState TypedDict |
| `agent/__init__.py` | 包初始化 |

### 10.3 ir-rag-agent/eval/ (4 files)

| 文件 | 用途 |
|------|------|
| `eval_retrieval.py` | BEIR 检索评测 (NDCG@10) |
| `eval_generation.py` | RAGAs 生成质量评测 |
| `run_nq_eval.py` | NQ Open 端到端评测 |
| `lm_eval_wrapper.py` | lm-eval v0.4 LM 包装器 |

### 10.4 ir-rag-agent/readiness/ (9 files)

| 文件 | 用途 |
|------|------|
| `instrumented_agent.py` | 带 OTEL span 的 LangGraph agent |
| `telemetry.py` | OpenTelemetry 设置 |
| `metrics_collector.py` | 六维度指标聚合 |
| `scoring.py` | 加权就绪评分 |
| `ci_gate.py` | CI 门控决策 (PROMOTE/HOLD/ROLLBACK) |
| `pareto.py` | Pareto 前沿工具 |
| `policy.py` | 策略合规检查 |
| `run_readiness.py` | 端到端就绪运行 |
| `__init__.py` | 包初始化 |

### 10.5 ir-rag-agent/scripts/ (24 files)

| 文件 | 用途 |
|------|------|
| `selective_early_exit.py` | NQ 置信度门控早退 |
| `scifact_selective_early_exit.py` | SciFact 置信度门控 |
| `parametric_vs_retrieval.py` | P/R/F/B 分类 |
| `compute_per_query_absorption.py` | Per-query 吸收率 |
| `llm_ablation_summary.py` | LLM 消融汇总 |
| `classify_and_absorb_by_type.py` | 按查询类型分类吸收率 |
| `nq_llm_judge.py` | LLM judge 评测 |
| `run_oracle_rag.py` | Oracle RAG 实验 |
| `plot_confidence_distribution.py` | 置信度分布分析 |
| `check_f1_ci.py` | F1 vs EM CI 宽度比较 |
| `check_f1_distribution.py` | F1 分布分析 |
| `diagnose_signal_strength.py` | 信号强度诊断 |
| `diagnose_em.py` | EM=0 问题诊断 |
| `test_absolute_absorption.py` | 绝对吸收率 CI 测试 |
| `bench_encoder_only.py` | 编码器延迟基准 |
| `probe_milvus_jitter.py` | Milvus 抖动隔离 |
| `analyze_subspans.py` | 子 span 时序分析 |
| `analyze_trt_spikes.py` | TRT 缓存重建尖峰诊断 |
| `verify_milvus.py` | Milvus 连通性验证 |
| `smoke_retriever.py` | 检索器冒烟测试 |
| `smoke_graph.py` | LangGraph 冒烟测试 |
| `smoke_agent_once.py` | Agent 端到端冒烟测试 |
| `smoke_encoder.py` | 编码器冒烟测试 |
| `smoke_all_llms.py` | LLM 连通性测试 |

### 10.6 ir-rag-agent/tests/ (1 file)

| 文件 | 用途 |
|------|------|
| `test_nq_normalizer.py` | NQ 标准化函数单元测试 |

### 10.7 result/ 目录 (22 files)

| 目录 | 文件 | 用途 |
|------|------|------|
| `result/latte-ir/` | `latte_ir_finetune.py` | LATTE IR 微调代码（损失函数定义） |
| | `latte_ir_finetune_freeze.py` | 带层冻结的 LATTE IR 微调 |
| | `train_ir_no_earlystop_fixed.py` | 无早停 IR 训练 |
| | `train_ir_no_earlystop_fixed_freeze.py` | 无早停 + 层冻结 IR 训练 |
| | `eval_beir_direct.py` | BEIR 直接评测 |
| | `ce-dataloader/` | CE 三元组数据处理 (3 files) |
| `result/CDS536/` | `latte_ir.py` | LATTE IR 微调代码 |
| | `eval_ir.py` | MTEB 评测脚本 |
| `result/代码/` | `train_ir_baseline.py` | 基线 IR 训练（纯 AoE L12） |
| | `eval_layers.py` | 层级评测 |
| | 其他 8 files | 各种训练策略变体 |

### 10.8 项目根目录 (2 files)

| 文件 | 用途 |
|------|------|
| `backend.py` | FastAPI RAG Demo 后端（支持置信度门控） |
| `build_defense_pptx.py` | 答辩 PPT 生成脚本 |

---

## 11. 实验结果汇总

### 11.1 论文 7 张表

**Table 1: P/R/F/B 分类**

| 类别 | NQ L12 | NQ L10 | SciFact L12 | SciFact L10 | Kimi L10 |
|------|--------|--------|-------------|-------------|----------|
| P (Parametric) | 30.7% | 29.4% | 47.0% | 47.6% | 21.7% |
| R (Retrieval-driven) | 15.1% | 10.6% | 26.2% | 26.8% | 11.7% |
| F (Distraction) | **22.3%** | **23.3%** | **15.5%** | **14.9%** | **33.9%** |
| B (Both fail) | 31.8% | 36.7% | 11.3% | 10.7% | 32.8% |

**Table 2: LLM 容量效应**

| LLM | NQ 干扰率 |
|-----|----------|
| GPT-4o-mini (强) | 22% |
| Kimi-k2.5 (弱) | 34% |

**Table 3: Oracle RAG 因果链**

| 条件 | F1 | EM |
|------|-----|-----|
| Oracle RAG | 0.799 | 0.665 |
| Closed-book | 0.471 | 0.320 |
| L12 RAG | 0.438 | 0.307 |
| L10 RAG | 0.386 | 0.267 |

**Table 4: 三级补偿 P_abs**

| 层级 | 出口 | P_abs | 95% CI |
|------|------|-------|--------|
| Near-lossless | L12_INT8 | 95.2% | [88.3, 98.1] |
| Functional | L10 | 82.9% | [73.4, 89.5] |
| Non-functional | L10_RAW | 17.1% | [10.5, 26.6] |

**Table 5: Selective L10→CB NQ 结果**

| 方法 | F1 | EM | L10% | 加速 |
|------|-----|-----|------|------|
| Naive L10 | 0.379 | 0.256 | 100% | 2.56x |
| L12 RAG | 0.447 | 0.310 | 0% | 1.00x |
| **Selective L10→CB** | **0.448** | **0.310** | **81%** | **3.16x** |
| Closed-book | 0.471 | 0.320 | N/A | N/A |

**Table 6: SciFact 交叉验证**

| 方法 | F1 | EM | L10% |
|------|-----|-----|------|
| Naive L10 | 0.763 | 0.763 | 100% |
| L12 RAG | 0.754 | 0.754 | 0% |
| **Selective** | **0.763** | **0.763** | **98%** |
| Closed-book | 0.653 | 0.653 | N/A |

**Table 7: 速度-质量权衡**

| 指标 | L12 | L10 | Selective |
|------|-----|-----|-----------|
| 编码延迟 | 30.9 ms | 12.1 ms | 9.8 ms |
| 编码加速 | 1.00x | 2.56x | 3.16x |
| E2E 延迟 | 3238 ms | 3090 ms | 2684 ms |
| E2E 加速 | 1.00x | 1.05x | 1.21x |

### 11.2 实验状态

| 实验 | 状态 | 关键数据 |
|------|------|----------|
| Closed-book (NQ, GPT-4o-mini) | DONE | EM=0.320, F1=0.471 |
| Closed-book (NQ, Kimi-k2.5) | DONE | EM=0.390, F1=0.525 |
| Closed-book (SciFact, GPT-4o-mini) | DONE | EM=0.590, F1=0.590 |
| P/R/F/B (NQ, GPT-4o-mini) | DONE | F=22.3%, R=15.1% |
| P/R/F/B (NQ, Kimi-k2.5) | DONE | F=33.9%, R=11.7% |
| P/R/F/B (SciFact, GPT-4o-mini) | DONE | F=15.5%, R=26.2% |
| Oracle RAG (NQ) | DONE | F1=0.799, EM=0.665 |
| Selective L10→CB (NQ) | DONE | F1=0.448, 81% L10 |
| Selective L10→CB (SciFact) | DONE | F1=0.763, 98% L10 |
| Speedup | DONE | Encoder 3.16x, E2E 1.21x |
| NQ k-sweep (k=3,5,10,20) | DONE | P_abs 80-88%, flat |
| LLM ablation (5 models) | DONE | P_abs pooled 81% |
| Base BGE backbone (3 tiers) | DONE | 17% / 83% / 95% |

### 11.3 实验产物 JSON 文件 (37 files)

所有实验结果保存在 `ir-rag-agent/experiments/paper_artifacts/`：

**NQ Open RAG 实验** (10 files):
- `2026-05-04_nq_open_n200_k3_gpt-4o-mini.json` — k=3
- `2026-05-04_nq_open_n200_k5_gpt-4o-mini.json` — k=5 (主实验)
- `2026-05-04_nq_open_n200_k10_gpt-4o-mini.json` — k=10
- `2026-05-04_nq_open_n200_k20_gpt-4o-mini.json` — k=20
- `2026-05-04_nq_open_n200_k5_deepseek-v3.2.json` — DeepSeek
- `2026-05-04_nq_open_n200_k5_kimi-k2.5.json` — Kimi
- `2026-05-04_nq_open_n200_k5_o4-mini.json` — o4-mini
- `2026-05-04_nq_open_n200_k5_gpt-5.2.json` — GPT-5.2
- `2026-05-05_nq_open_n200_k5_gpt-5.2.json` — GPT-5.2 (repeat)
- `2026-05-04_nq_open_n200_k5_grok-4-fast-reasoning.json` — Grok (empty)

**Base BGE 实验** (4 files):
- `2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini.json` — L12_INT8
- `2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini_L10RAW_BACKUP.json` — L10_RAW
- `2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini_L12L10RAW_backup.json` — L12 baseline
- `2026-05-05_nq_open_base_bge_n200_k5_gpt-4o-mini_spans.json` — Spans

**SciFact 实验** (4 files):
- `2026-05-06_scifact_n250_k5_gpt-4o-mini.json`
- `2026-05-06_scifact_n250_k5_gpt-5.2.json`
- `2026-05-06_scifact_n250_k5_gpt-4o-mini_spans.json`
- `2026-05-06_scifact_n250_k5_gpt-5.2_spans.json`

**Closed-Book 基线** (3 files):
- `2026-05-07_nq_open_n200_closedbook_gpt-4o-mini.json`
- `2026-05-07_scifact_n200_closedbook_gpt-4o-mini.json`
- `2026-05-08_nq_open_n200_closedbook_kimi-k2.5.json`

**Oracle RAG** (1 file):
- `2026-05-08_nq_oracle_rag_gpt-4o-mini.json`

**Selective Gate** (2 files):
- `selective_early_exit.json`
- `scifact_selective_early_exit.json`

**分析文件** (4 files):
- `nq_query_types.json` — 查询类型映射
- `nq_query_types_absorption.json` — 按类型吸收率
- `nq_judge_results.json` — LLM judge 评测
- `confidence_distribution.json` — 置信度分布

**Spans 文件** (10 files): 每个主实验对应的 OTEL span 时序数据（~1.6MB each）

### 11.4 评测记录 (eval/records/)

| 文件 | 类型 | 出口模式 | 关键指标 |
|------|------|----------|----------|
| `2026-05-03_retrieval.json` | NQ 检索 | L12, L10_RAW, L12_INT8 | L12: NDCG@10=0.511 |
| `2026-05-05_retrieval.json` | NQ 检索 | L12, L10 | L12: 0.524, L10: 0.415 |
| `2026-05-06_scifact_retrieval.json` | SciFact 检索 | L12, L10 | L12: 0.716, L10: 0.594 |
| `2026-05-03_hotpotqa_retrieval.json` | HotpotQA 检索 | L12, L10 | L12: 0.672, L10: 0.459 |

---

## 附录: 关键配置

### .env 配置

```env
# Azure OpenAI
AZURE_OPENAI_ENDPOINT=https://jiaxi-mcsi3q1s-eastus2.cognitiveservices.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-5.2-chat
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_API_KEY=***

# Encoder
BGE_MODEL_PATH=F:\bge_qat\probe_L10_vcr_uni
L10_ONNX_MODEL_PATH=F:\bge_qat\latency_probe_l10_int8\onnx\probe_l10_qdq_int8.onnx
L12_ONNX_MODEL_PATH=F:\bge_qat\latency_probe_l10_int8\onnx\probe_l12_qdq_int8.onnx
PROBE_HEAD_L10_PATH=F:\bge_qat\probe_L10_vcr_uni\probe_head_L10.pt

# Milvus
MILVUS_URI=http://43.136.72.230:19530
MILVUS_COLLECTION=open_domain_rag
```

### Readiness 配置

**scenarios.yaml**:
- cost_first: budget=$0.005, latency=5000ms
- risk_first: budget=$0.020, latency=8000ms
- sla_first: budget=$0.010, latency=2000ms

**thresholds.yaml**:
- promote=0.75, hold=0.55
- Hard gates: policy_compliance_min=1.00, workflow_success_min=0.20
- Soft gates: groundedness_min=0.65, retrieval_hit_k_min=0.40
