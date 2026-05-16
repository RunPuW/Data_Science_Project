# Retrieval When Necessary: Confidence-Gated Early-Exit RAG

**Target**: EMNLP 2026 main / ACL 2026 main

**Paper type**: System-focused empirical study (encoder is tool, not innovation)

**Encoder innovation**: Completed in prior phase. Multi-exit BGE with anisotropy-prevention
training achieves 16x NDCG improvement at L10 (0.026 -> 0.42). This paper uses that
encoder as a controlled instrument to study retrieval distraction and confidence-gated routing.

---

## Core Narrative

"Early-exit encoders offer 2.3x speedup for RAG, but naive early-exit RAG degrades quality
(F1 drops 12%). We show this degradation is caused by **retrieval distraction** — the LLM
answering correctly without context but failing when given retrieved passages — not by
encoder quality loss. Using a closed-book baseline, we reveal that 22-34% of queries are
actively harmed by retrieval. We propose **confidence-gated routing**: when the L10 retrieval
confidence is low, fall back to closed-book generation. This recovers L12-level quality
(F1 0.448 vs 0.447) while using the fast L10 encoder for 81% of queries, achieving
**3.16x encoder speedup with zero quality loss**."

---

## 1. Introduction (1 page)

- RAG deployment reality: encoder latency is a bottleneck
  - Multi-exit encoders offer 2.3x speedup (L10 vs L12)
  - But naive early-exit RAG loses 12% F1 (0.386 vs 0.448)
- **Why does naive early-exit fail?** Not because of retrieval quality loss (NDCG drops only 21%)
  - Closed-book baseline reveals: retrieval itself is the problem
  - 22% of queries are **actively harmed** by retrieval context (retrieval distraction)
  - 65-70% of correct RAG answers come from parametric knowledge, not retrieval
- **Fix**: Confidence-gated routing
  - When L10 retrieval confidence is high → use L10 RAG (fast)
  - When confidence is low → fall back to closed-book (avoid distraction)
  - Result: F1=0.448 ≈ L12 F1=0.447, with 81% L10 usage → 3.16x encoder speedup
- **Key insight**: The gate detects "retrieval harmful" rather than "L10 quality low"
  - On SciFact (retrieval-friendly), gate barely activates (98% L10) — retrieval helps, no need to gate
  - On NQ (retrieval-unfriendly), gate activates for 19% of queries — avoids distraction
- Contributions:
  1. First systematic quantification of retrieval distraction in RAG with closed-book baselines
  2. Per-query P/R/F/B classification: Parametric, Retrieval-driven, Fallback (distraction), Both-fail
  3. Confidence-gated early-exit routing: zero-training, zero-extra-module approach
  4. Cross-dataset validation: gate adapts to retrieval quality (NQ vs SciFact)

---

## 2. Related Work (0.7 page)

- Multi-exit transformers (DeeBERT, FastBERT, PABEE) — early exit for efficiency
- Anisotropy in embeddings (Ethayarajh 2019, Su et al. 2021) — embedding quality issues
- Parametric knowledge reliance (Mallen et al. 2023, Longpre et al. 2021) — LLMs memorize
- Context interference / retrieval distraction (Shi et al. 2023) — retrieved context can harm LLMs
- Adaptive retrieval (Self-RAG Asai et al. 2023, CRAG) — models that learn when to retrieve
- Gap: no prior work jointly quantifies retrieval distraction and proposes a lightweight
  confidence gate for early-exit RAG deployment

---

## 3. Setup (1.5 pages)

### 3.1 Multi-Exit Encoder
- BGE-base-v1.5, early-exit at layer 10, INT8 quantization
- Controlled retrieval quality gradient: L12 (0.52 NDCG) → L10 (0.42) → L10_RAW (0.03)
- One paragraph, reference prior work for training details

### 3.2 RAG Pipeline
- rewrite → retrieve → grade → generate
- Instrumented with OTEL sub-spans (encode_ms, search_ms, top_score, etc.)

### 3.3 Closed-Book Baseline
- LLM answers without any retrieved context (pure parametric knowledge)
- Same prompt template, same scoring as RAG pipeline
- Enables per-query P/R/F/B classification

### 3.4 Per-Query P/R/F/B Classification
```
P (Parametric):       CB ok AND RAG ok  → LLM used parametric knowledge
R (Retrieval-driven): CB fail AND RAG ok → retrieval helped
F (Fallback):         CB ok AND RAG fail → retrieval hurt (distraction)
B (Both fail):        both fail
```
- F1 >= 0.5 threshold for "ok"
- Wilson 95% CI for all proportions

### 3.5 Selective Early-Exit Gate Design
- Gate signal: L10 top-1 similarity score from Milvus
- Threshold selection: dev set sweep (first 50 queries), test evaluation (rest)
- Routing: score >= tau → L10 RAG; score < tau → closed-book
- No training, no extra module — uses retrieval score already computed

### 3.6 Experimental Setup
- Dataset: NQ Open (BEIR test split, n=179), SciFact (n=168)
- Milvus: 98K passages (NQ), 5.2K passages (SciFact)
- Scoring: NQ-style EM / token-F1
- LLM: GPT-4o-mini (primary), Kimi-k2.5 (capacity ablation)

---

## 4. Analysis: Why Naive Early-Exit RAG Fails (2.5 pages)

### 4.1 Retrieval Distraction (Table 1: P/R/F/B Classification)

**NQ Open (gpt-4o-mini, k=5):**
| Category | L12 | L10 | Description |
|----------|-----|-----|-------------|
| P (Parametric) | 55 (30.7%) | 53 (29.4%) | CB ok + RAG ok |
| R (Retrieval-driven) | 27 (15.1%) | 19 (10.6%) | CB fail + RAG ok |
| F (Fallback/distraction) | **40 (22.3%)** | **42 (23.3%)** | CB ok + RAG fail |
| B (Both fail) | 57 (31.8%) | 66 (36.7%) | both fail |

- 22% of queries actively harmed by retrieval (F category)
- 67% of correct RAG answers are parametric-driven (P/(P+R))
- CB F1=0.471 > RAG L12 F1=0.438 — retrieval hurts on average

**SciFact (gpt-4o-mini, k=5):**
| Category | L12 | L10 |
|----------|-----|-----|
| P | 79 (47.0%) | 80 (47.6%) |
| R | 44 (26.2%) | 45 (26.8%) |
| F | **26 (15.5%)** | **25 (14.9%)** |
| B | 19 (11.3%) | 18 (10.7%) |

- Only 15% distraction — SciFact is retrieval-friendly
- RAG L10 F1=0.744 > CB F1=0.625 — retrieval helps on SciFact

### 4.2 LLM Capacity Effect (Table 2)

**NQ Open — Kimi-k2.5 (weak LLM):**
| Category | L12 | L10 |
|----------|-----|-----|
| P | 49 (27.2%) | 39 (21.7%) |
| R | 21 (11.7%) | 21 (11.7%) |
| F | **51 (28.3%)** | **61 (33.9%)** |
| B | 59 (32.8%) | 59 (32.8%) |

- 34% distraction for Kimi vs 22% for GPT-4o-mini
- Weaker LLMs more vulnerable to context interference

### 4.3 Oracle RAG: Causal Chain (Table 3)

**Four-condition comparison (NQ, GPT-4o-mini, n=179):**
| Condition | F1 | EM | Meaning |
|-----------|-----|-----|---------|
| Oracle RAG (gold passage) | **0.799** | **0.665** | LLM can use context |
| Closed-book (no context) | 0.471 | 0.320 | parametric knowledge |
| L12 RAG (full model) | 0.438 | 0.307 | naive retrieval hurts |
| L10 RAG (early exit) | 0.386 | 0.267 | worse retrieval hurts more |

- Oracle >> Closed-book (+0.327 F1): LLM fully utilizes good context
- Closed-book > L12 RAG: naive retrieval introduces distraction
- Causal conclusion: problem is context quality, not LLM ability

### 4.4 Three-Tier Compensation (Table 4)

| Tier | Exit | NDCG drop | P_abs |
|------|------|-----------|-------|
| Near-lossless | L12_INT8 | ~0% | 95.2% [88.3, 98.1] |
| Functional | L10 | -21% | 82.9% [73.4, 89.5] |
| Non-functional | L10_RAW | -95% | 17.1% [10.5, 26.6] |

- P_abs = P(L10 E2E ok | L12 E2E ok) — conditional success rate
- Compensation degrades with retrieval quality, but is robust at functional tier

---

## 5. Selective Early-Exit RAG (2 pages)

### 5.1 Gate Design

- Signal: L10 top-1 similarity score from Milvus vector search
- Threshold: selected on dev set (first 50 queries), evaluated on test set (rest)
- Routing rule: `if top_score >= tau: use L10 RAG else: use closed-book`
- Properties:
  - Zero training — uses score already computed during retrieval
  - Zero extra module — no classifier, no LLM call for gating
  - Interpretable — high score = confident retrieval = likely helpful

### 5.2 NQ Open Results (Table 5)

**Dev sweep (n=50):**
| tau | F1 | EM | L10 usage |
|-----|-----|-----|-----------|
| 0.30 | 0.440 | 0.300 | 100% |
| 0.40 | 0.440 | 0.300 | 98% |
| 0.50 | 0.440 | 0.300 | 94% |
| **0.60** | **0.460** | **0.320** | **82%** |
| 0.70 | 0.420 | 0.260 | 52% |
| 0.80 | 0.420 | 0.240 | 18% |

**Test results (n=129, tau=0.60):**
| Method | F1 | EM | L10% | Encoder Speedup |
|--------|-----|-----|------|-----------------|
| Naive L10 | 0.379 | 0.256 | 100% | 2.56x |
| L12 RAG | 0.447 | 0.310 | 0% | 1.00x |
| **Selective L10→CB** | **0.448** | **0.310** | **81%** | **3.16x** |
| Closed-book | 0.471 | 0.320 | N/A | N/A |

- Selective matches L12 quality (F1 0.448 vs 0.447) with 3.16x encoder speedup
- Gate routes 19% of queries to CB — these are the distraction-prone queries

### 5.3 SciFact Cross-Validation (Table 6)

**SciFact (tau=0.60, n=118):**
| Method | F1 | EM | L10% |
|--------|-----|-----|------|
| Naive L10 | 0.763 | 0.763 | 100% |
| L12 RAG | 0.754 | 0.754 | 0% |
| **Selective L10→CB** | **0.763** | **0.763** | **98%** |
| Closed-book | 0.653 | 0.653 | N/A |

- Gate barely activates (98% L10) — SciFact is retrieval-friendly
- L10 already beats L12 on SciFact — no gating needed
- **Key finding**: gate adapts to dataset retrieval quality automatically
  - NQ (retrieval harmful): 19% routed to CB
  - SciFact (retrieval helpful): 2% routed to CB

### 5.4 Oracle Upper Bound

**Oracle Selective (n_relevant gate, NQ test):**
| Gate | F1 | L10% | Deployable? |
|------|-----|------|-------------|
| n_relevant >= 1 | 0.447 | 2% | no (oracle) |
| n_relevant >= 5 | 0.447 | 2% | no (oracle) |

- Oracle shows L10 is inherently unstable — only 2% of queries have reliable L10 retrieval
- But confidence gate achieves same quality without oracle access

### 5.5 Speed-Quality Trade-off

**Encoder-level speedup:**
- L10 encode: 12.1 ms | L12 encode: 30.9 ms | ratio: 2.56x
- Selective (81% L10): 9.8 ms → **3.16x encoder speedup**

**E2E speedup:**
- L10 total: 3090 ms | L12 total: 3238 ms | CB total: 952 ms
- Selective (81% L10 + 19% CB): 2684 ms → **1.21x E2E speedup**
- Generation dominates E2E latency; encoder speedup is 3.16x but E2E gain is smaller

---

## 6. Discussion (0.7 page)

- **Why confidence gate works**: It detects "retrieval harmful" queries, not "L10 quality low"
  - High-score L10 retrievals are likely helpful (even if L12 would be better)
  - Low-score retrievals are likely distracting — CB is safer
  - This is why SciFact (high scores throughout) needs almost no gating
- **Comparison with Self-RAG/CRAG**:
  - Self-RAG trains a critic module to evaluate retrieval usefulness
  - CRAG trains a correctness evaluator
  - Our approach: zero training, zero extra module — uses retrieval score already available
  - Trade-off: less precise but much cheaper to deploy
- **Retrieval distraction is systematic, not anomalous**:
  - 22% on NQ, 15% on SciFact, 34% on Kimi
  - Consistent with Shi et al. (2023) context interference findings
  - Implication: RAG research should focus on avoiding distraction, not just improving retrieval
- **Parametric dominance**: 65-70% of correct RAG answers are parametric
  - Retrieval is supplementary, not primary
  - This explains why CB can match RAG on NQ

---

## 7. Limitations and Conclusion (0.5 page)

### Limitations
- Single backbone (BGE-base-v1.5) — need validation on other encoders
- Two datasets (NQ Open, SciFact) — both English, both short-context
- Single retrieval modality (dense) — sparse/hybrid may behave differently
- Gate threshold requires dev set — need to study transfer across domains
- Closed-book baseline cannot distinguish memorization from reasoning

### Conclusion
- Early-exit RAG is viable with confidence-gated routing
- Naive early-exit fails due to retrieval distraction, not encoder quality
- Confidence gate recovers L12 quality at 3.16x encoder speed, zero training cost
- Gate adapts automatically: active on NQ (distraction-prone), dormant on SciFact (retrieval-friendly)

---

## Paper Tables

| Table | Content | Status |
|-------|---------|--------|
| Table 1 | P/R/F/B classification (NQ + SciFact) | DONE |
| Table 2 | LLM capacity effect (GPT-4o-mini vs Kimi) | DONE |
| Table 3 | Oracle RAG 4-condition causal chain | DONE |
| Table 4 | Three-tier P_abs | DONE |
| Table 5 | Selective L10→CB NQ results (dev sweep + test) | DONE |
| Table 6 | SciFact cross-validation | DONE |
| Table 7 | Speed-quality trade-off | DONE |

---

## Experiments Status

| Experiment | Status | Key Numbers |
|-----------|--------|-------------|
| Closed-book baseline (NQ, GPT-4o-mini) | DONE | EM=0.320, F1=0.471 |
| Closed-book baseline (NQ, Kimi-k2.5) | DONE | EM=0.390, F1=0.525 |
| Closed-book baseline (SciFact, GPT-4o-mini) | DONE | EM=0.590, F1=0.625 |
| P/R/F/B analysis (NQ, GPT-4o-mini) | DONE | F=22.3%, R=32.9% |
| P/R/F/B analysis (NQ, Kimi-k2.5) | DONE | F=33.9%, R=30.0% |
| P/R/F/B analysis (SciFact, GPT-4o-mini) | DONE | F=15.5%, R=35.8% |
| Oracle RAG (NQ, GPT-4o-mini) | DONE | F1=0.799, EM=0.665 |
| Selective L10→CB (NQ, tau=0.60) | DONE | F1=0.448, 81% L10 |
| Selective L10→CB (SciFact, tau=0.60) | DONE | F1=0.763, 98% L10 |
| Speedup numbers | DONE | Encoder 3.16x, E2E 1.21x |
| NQ k-sweep (k=3,5,10,20) | DONE | P_abs 80-88%, flat |
| LLM ablation (4 models) | DONE | P_abs 69-88%, pooled 81% |
| Base BGE backbone (3 tiers) | DONE | 17% / 83% / 95% |
