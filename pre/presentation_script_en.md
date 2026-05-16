# Presentation Script - Confidence-Gated Early-Exit RAG

**6 speakers | English script | Target time: 16.5 to 17.5 minutes**

This script is written for a slow speaking pace. Please do not add extra details during the presentation. Each page has one main point only.

---

## Speaker Assignment

| Speaker | Member | PDF pages | Main role | Target time |
|---|---|---:|---|---:|
| S1 | Group Leader | 1-7, 35-36 | Opening, motivation, research questions, system overview, final summary | 4.5 min |
| S2 | Member 2 | 8-10 | Related work and research gap | 1.8 min |
| S3 | Member 3 | 11-16 | Quantized encoder and INT8 results | 2.5 min |
| S4 | Member 4 | 17-25 | Early-exit L10 training and geometry repair | 3.5 min |
| S5 | Member 5 | 26-29 | RAG implementation and confidence-gated routing | 2.2 min |
| S6 | Member 6 | 30-34 | SciFact results, speed-quality trade-off, latency and stability | 3.0 min |

Total target: about 17.5 minutes.

---

# S1 - Group Leader

## Page 1 - Title

Good afternoon everyone. We are Group [number], and our topic is **High-Efficiency Early-Exit Dense Retrieval**.

We study how to make RAG faster with an early-exit encoder, while keeping answer quality close to a full encoder.

## Page 2 - Content

Our presentation has five parts.

First, I will introduce the background. Then we will cover related work, quantization, early-exit training, the RAG system, and results.

## Page 3 - Section: Background and Motivation

I will start with the motivation.

The key idea is simple: dense retrieval is useful, but it adds computation. We want to reduce this cost without breaking RAG.

## Page 4 - Motivation

Dense retrieval is central to modern RAG. It helps the language model answer with external evidence.

But every query must go through an encoder and a vector database before generation. At scale, encoder latency matters.

So our question is not only: can we retrieve well? It is also: can we retrieve efficiently?

## Page 5 - Problem Statement

A natural solution is early exit.

Instead of always using the final layer, L12, we try to stop at L10. This saves computation.

But raw shallow representations are not trained for retrieval. If we simply replace L12 with raw L10, retrieval quality can collapse.

## Page 6 - Research Question

Our project studies three questions.

First, can L10 become a functional retrieval space? Second, can quantization keep quality while improving throughput? Third, can a confidence gate recover L12-level RAG quality?

Our answer is yes, but only with geometry repair and confidence gating.

## Page 7 - System Overview

This page shows the full idea.

We use the L10 top-1 similarity score as confidence. If the score is high, we use fast L10 RAG. If it is low, we use closed-book generation.

This avoids retrieval distraction, where bad retrieved passages mislead the language model.

Now I will hand over to Speaker 2 for related work.

---

# S2 - Related Work

## Page 8 - Section: Related Work

Thank you. I will discuss the related work and the research gap.

Our work connects dense retrieval, representation geometry, early exit, and adaptive RAG.

## Page 9 - Related Work Categories

Dense retrieval methods, such as DPR, ColBERT, and BGE, give us strong final-layer retrievers.

Geometry methods, such as InfoNCE, uniformity, AnglE, and VICReg, explain anisotropy and collapse.

Early-exit and adaptive RAG methods reduce computation or decide when to retrieve.

But they rarely make intermediate layers into ANN-searchable retrieval vectors.

## Page 10 - Research Gap

The gap is that these directions are usually studied separately.

Dense retrieval focuses on final layers. Geometry repair is rarely used for shallow retrieval. Adaptive RAG usually gates on the question or the LLM.

We combine these ideas: repair L10, then use its confidence to control RAG routing.

I will now hand over to Speaker 3 for the quantized encoder.

---

# S3 - Quantized Encoder

## Page 11 - Section: Quantized Encoder

Thank you. I will explain the quantized encoder part of our system.

This part reduces encoder cost while keeping L12 retrieval quality.

## Page 12 - Backbone: BGE-base-en-v1.5

Our base model is BGE-base-en-v1.5.

It is a BERT-based encoder-only model with 109 million parameters and 768-dimensional vectors.

It is suitable for RAG because each query and passage becomes one dense vector for vector search.

## Page 13 - Mixed-Precision INT8

We use mixed-precision INT8 quantization.

The goal is to reduce inference cost without damaging retrieval quality. This matters because retrieval ranking is sensitive to representation changes.

## Page 14 - Quantization Strategy

This page shows the layer-wise risk score.

The idea is to measure how risky each layer is to quantize. High-risk layers are treated carefully. Low-risk layers can use INT8 more aggressively.

So instead of naive full INT8, we use a mixed-precision strategy.

## Page 15 - Quantization Results

Naive full INT8 drops HotpotQA NDCG@10 from 0.7043 to 0.6664.

Our deployed TensorRT INT8 model reaches 0.7077, almost the same as the original BGE.

The key point is: INT8 deployment does not meaningfully degrade retrieval quality.

## Page 16 - Speed Results

The speed result is more nuanced.

INT8 does not accelerate every workload equally. For single-query batch 1, it is slightly slower. For corpus batch 64, it gives the best gain, about 1.123x.

So the takeaway is: INT8 is most useful for batched document encoding, while early exit is more important for single-query latency.

I will now hand over to Speaker 4 for early-exit model training.

---

# S4 - Early-Exit Model Training

## Page 17 - Section: Early-Exit Model Training

Thank you. I will explain how we make L10 usable for retrieval.

Raw L10 is fast, but not retrieval-ready.

## Page 18 - Why Raw L10 Fails

On NQ retrieval, full BGE L12 gets NDCG@10 of 0.511.

But raw BGE L10 gets only 0.026. This is almost random for retrieval.

So L10 has useful information, but its geometry is not aligned with nearest-neighbor search.

## Page 19 - Vector Embedding Anisotropy

The main problem is anisotropy.

The embeddings concentrate in similar directions instead of spreading evenly. Then cosine similarity becomes less discriminative.

This crowded vector space hurts nearest-neighbor retrieval.

## Page 20 - Before and After

After our geometry-aware training, the L10 representation becomes much better.

Average cosine drops from 0.7716 to 0.5311, so the vectors are less collapsed.

Effective rank also increases from 126.4 to 267.8. So more dimensions become useful.

## Page 21 - Mathematical Principles, Part 1

This page introduces the mathematical principles behind probe_L10_vcr_uni.

The key idea is that L10 must learn both semantic relevance and healthy geometry. It is not enough to only pull positive pairs together.

## Page 22 - Mathematical Principles, Part 2

The second part continues the loss design.

Our training combines ranking discrimination, angular separation, uniformity, variance, and covariance control. This makes L10 suitable for cosine search.

## Page 23 - Early-Exit Retrieval Probe

The probe design is simple.

The input is the 768-dimensional L10 hidden state. The probe maps it to a 768-dimensional vector, then applies LayerNorm and L2 normalization.

The output is compatible with the same retrieval system, so L10 can be used as a fast retrieval exit.

## Page 24 - Training Objectives

This page lists the training signals.

In-batch negative loss improves ranking. Angle loss separates positives and negatives. Uniformity reduces crowding. VICReg prevents collapse and redundancy.

The core idea is: L10 must learn retrieval-friendly geometry, not just relevance.

## Page 25 - Retrieval Quality

The final result is strong.

Raw L10 starts at 0.026 NDCG@10. After training, probe_L10 reaches 0.415.

That is about a 16x improvement. L10 is no longer random. It becomes a functional dense retrieval exit.

I will now hand over to Speaker 5 for the RAG system.

---

# S5 - RAG Pipeline and Confidence Gate

## Page 26 - Section: RAG System

Thank you. I will explain how the trained encoder is used in the RAG pipeline.

This part connects the encoder to Milvus retrieval, grading, generation, and gating.

## Page 27 - RAG Pipeline Implementation

Our system is implemented as a LangGraph state machine.

There are four nodes. The rewriter normalizes the query. The retriever searches Milvus. The LLM grader filters passages. The generator produces the final answer.

This lets us compare L12 RAG, L10 RAG, closed-book, and gated routing fairly.

## Page 28 - Confidence-Gated Routing

The gate uses the L10 top-1 similarity score from Milvus.

If similarity is above the threshold, the system uses L10 RAG. If it is below, it avoids weak retrieval and uses closed-book generation.

This is cheap because the score is already returned by vector search.

## Page 29 - Naive L10 RAG Limitation

Naive L10 RAG can introduce retrieval distraction.

We analyze this with four cases. P means both paths are correct. R means only RAG is correct. F means closed-book is correct but RAG is wrong. B means both fail.

The gate is designed to reduce the F case.

I will now hand over to Speaker 6 for the experimental results.

---

# S6 - Experimental Results

## Page 30 - Section: SciFact Generalization

Thank you. I will present the main results.

After NQ, we test whether the gate generalizes to SciFact, a scientific fact-checking dataset.

## Page 31 - SciFact Results

On SciFact, retrieval is very helpful.

Closed-book gets F1 of 0.590. L12 RAG gets 0.732. L10 RAG gets 0.744. Gated L10 reaches 0.763, with 98 percent L10 usage.

So the gate does not block retrieval when retrieval is reliable.

## Page 32 - Speed-Quality Trade-off

The goal is not maximum speed alone.

A useful early-exit system needs lower encoder latency and no meaningful quality loss.

Our gated L10 RAG achieves about 3.16x encoder speedup while keeping F1 and EM comparable to full L12 retrieval.

## Page 33 - Latency Breakdown

Here we show the encoder latency.

BGE FP32 L12 takes 30.9 milliseconds. Probe L10 TRT INT8 takes 12.1 milliseconds. With gating, average encoder latency becomes 9.8 milliseconds.

System-level speedup is smaller, 1.21x, because LLM generation and grading also take time.

## Page 34 - Stability and Cross-Dataset Behavior

The stability result shows that the gate adapts to retrieval reliability.

It does not force L10 everywhere. On retrieval-friendly data, it keeps fast RAG. On distracting data, it falls back more often.

So the method is scenario-aware rather than using a fixed penalty.

I will now hand back to our group leader for the conclusion.

---

# S1 - Group Leader Closing

## Page 35 - Key Contributions and Limitations

Let me summarize our key contributions.

First, we convert BGE L10 into a functional dense retrieval exit. Second, we show that geometry repair is necessary. Third, we identify retrieval distraction. Fourth, we propose confidence-gated early-exit RAG. Finally, we achieve L12-level quality with 3.16x encoder speedup.

There are also limitations. Evaluation mainly uses NQ Open and SciFact. The threshold is empirical. End-to-end speedup is limited by LLM generation and grading.

## Page 36 - Ending

To conclude, our main message is:

Early exit alone is not enough. Quantization alone is not enough. But geometry-aware L10 training plus confidence gating can make dense retrieval faster while keeping RAG quality stable.

Thank you for listening. We are happy to answer your questions.

---

## Short Transition Lines

- S1 to S2: "Now I will hand over to Speaker 2 for related work."
- S2 to S3: "I will now hand over to Speaker 3 for the quantized encoder."
- S3 to S4: "I will now hand over to Speaker 4 for early-exit model training."
- S4 to S5: "I will now hand over to Speaker 5 for the RAG system."
- S5 to S6: "I will now hand over to Speaker 6 for the experimental results."
- S6 to S1: "I will now hand back to our group leader for the conclusion."

---

## Timing Control

| Speaker | Pages | Suggested pace |
|---|---:|---|
| S1 opening | 1-7 | About 3.2 min |
| S2 | 8-10 | About 1.8 min |
| S3 | 11-16 | About 2.5 min |
| S4 | 17-25 | About 3.5 min |
| S5 | 26-29 | About 2.2 min |
| S6 | 30-34 | About 3.0 min |
| S1 closing | 35-36 | About 1.3 min |
| **Total** | **1-36** | **About 17.5 min** |

If the team is running over time, skip one sentence per speaker, but keep all numerical results on pages 15, 25, 31, 32, and 33.
