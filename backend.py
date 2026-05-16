"""
RAG Demo Backend — FastAPI
Real Milvus retrieval + Azure LLM generation.

Run:
    cd F:\\536rag
    python backend.py

Endpoints:
    GET  /api/health
    POST /api/query
    GET  /api/metrics
"""

from __future__ import annotations
import asyncio, os, sys, threading, time
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Path setup + env
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
IR_ROOT = os.path.join(ROOT, "ir-rag-agent")
sys.path.insert(0, IR_ROOT)
sys.path.insert(0, os.path.join(IR_ROOT, "src"))
sys.path.insert(0, os.path.join(IR_ROOT, "experiments"))

load_dotenv(os.path.join(IR_ROOT, ".env"))

# ---------------------------------------------------------------------------
# Imports from ir-rag-agent
# ---------------------------------------------------------------------------
from encoder import MultiExitEncoder, EXIT_L12, EXIT_L10, EXIT_L12_INT8
from retriever import build_retriever
from llm_factory import make_llm

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="RAG Demo", version="2.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str
    model: str = "multi_exit"         # "base_bge" | "base_bge_int8" | "multi_exit"
    llm: str = "gpt-4o-mini"          # "gpt-4o-mini" | "gpt-5.2" | "o4-mini" | "kimi-k2.5"
    retriever: str = "milvus_bge"     # "milvus_bge" | "bm25"
    top_k: int = 3
    max_tokens: int = 256

class EncodeBenchmarkRequest(BaseModel):
    question: str
    rounds: int = 5

class RetrievedDoc(BaseModel):
    content: str
    score: float
    relevant: bool

class QueryResponse(BaseModel):
    answer: str
    gate_decision: str
    exit_used: str
    top1_score: float
    retrieved_docs: list[RetrievedDoc]
    timing: dict[str, float]
    encoder_label: str
    ndcg_beir: float
    llm: str
    retriever: str

# ---------------------------------------------------------------------------
# Static data
# ---------------------------------------------------------------------------
BEIR_NDCG = {
    "base_bge":      {"L12": 0.511, "L10_raw": 0.026},
    "base_bge_int8": {"L12": 0.519},
    "multi_exit":    {"L12": 0.524, "L10": 0.415},
}

ENCODER_LABELS = {
    "base_bge":      "BGE-base (FP32, no finetune)",
    "base_bge_int8": "BGE-base v6 INT8 (quantized encoder, FP32 index)",
    "multi_exit":    "probe_L10_vcr_uni (confidence-gated)",
}

MODEL_EXIT_MODE = {
    "base_bge":      EXIT_L12,
    "base_bge_int8": EXIT_L12_INT8,
    "multi_exit":    EXIT_L10,
}

LLM_OPTIONS = {
    "gpt-4o-mini":  {"label": "GPT-4o-mini"},
    "gpt-5.2":      {"label": "GPT-5.2"},
    "o4-mini":      {"label": "o4-mini (reasoning)"},
    "kimi-k2.5":    {"label": "Kimi-K2.5"},
}

RETRIEVER_OPTIONS = {
    "milvus_bge": {"label": "Milvus + BGE (dense)"},
}

GATE_THRESHOLD = 0.60

# ---------------------------------------------------------------------------
# Global state (initialized on startup)
# ---------------------------------------------------------------------------
_encoder = None
_retriever = None
_retriever_lock = threading.Lock()

def _init_pipeline():
    """Initialize encoder + retriever once at startup."""
    global _encoder, _retriever
    if _encoder is not None:
        return

    bge_path = os.getenv("BGE_MODEL_PATH")
    l10_path = os.getenv("L10_ONNX_MODEL_PATH")
    l12_path = os.getenv("L12_ONNX_MODEL_PATH")
    milvus_uri = os.getenv("MILVUS_URI", "http://43.136.72.230:19530")

    if not bge_path:
        raise RuntimeError("BGE_MODEL_PATH not set in .env")

    print(f"[startup] Loading encoder: {bge_path}")
    print(f"[startup]   L10 ONNX: {l10_path}")
    print(f"[startup]   L12 INT8: {l12_path}")

    use_trt = os.getenv("USE_TRT", "0") == "1"
    onnx_providers = (
        ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_trt
        else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    _encoder = MultiExitEncoder(
        model_path=bge_path,
        l10_onnx_path=l10_path,
        l12_int8_path=l12_path,
        device="cuda",
        onnx_providers=onnx_providers,
    )

    if hasattr(_encoder, "ort_session") and _encoder.ort_session:
        print(f"[startup] L10 ONNX providers: {_encoder.ort_session.get_providers()}")
    if hasattr(_encoder, "l12_int8_session") and _encoder.l12_int8_session:
        print(f"[startup] L12 INT8 providers: {_encoder.l12_int8_session.get_providers()}")
    if hasattr(_encoder, "warmup_trt_shapes"):
        _encoder.warmup_trt_shapes()

    print(f"[startup] Connecting to Milvus: {milvus_uri}")
    _retriever = build_retriever(_encoder, top_k=3, milvus_uri=milvus_uri)
    print(f"[startup] Pipeline ready.")

# ---------------------------------------------------------------------------
# Core query logic
# ---------------------------------------------------------------------------
def _run_query(question: str, model: str, llm_key: str, retriever_key: str,
               top_k: int, max_tokens: int) -> QueryResponse:
    _init_pipeline()

    exit_mode = MODEL_EXIT_MODE.get(model, EXIT_L12)
    is_multi_exit = (model == "multi_exit")

    # --- Phase 1: Retrieval ---
    t0 = time.perf_counter()

    if is_multi_exit:
        # For multi_exit, first do L10 retrieval to get gate score
        lock_start = time.perf_counter()
        with _retriever_lock:
            lock_ms = (time.perf_counter() - lock_start) * 1000
            _retriever.switch_to(EXIT_L10)
            docs_l10 = _retriever.invoke(question)

        if not docs_l10:
            top_score = 0.0
        else:
            top_score = docs_l10[0].metadata.get("retrieval_score", 0.0)

        if top_score >= GATE_THRESHOLD:
            gate, exit_used = "L10_RAG", "L10"
            docs = docs_l10
        else:
            gate, exit_used = "L10_CB", "closed-book"
            docs = []  # no retrieval for closed-book
    else:
        # Milvus collection has vec_l12 and vec_l10; INT8 mode falls back to L12
        search_mode = EXIT_L12 if exit_mode == EXIT_L12_INT8 else exit_mode
        lock_start = time.perf_counter()
        with _retriever_lock:
            lock_ms = (time.perf_counter() - lock_start) * 1000
            _retriever.switch_to(search_mode)
            docs = _retriever.invoke(question)
        top_score = docs[0].metadata.get("retrieval_score", 0.0) if docs else 0.0
        gate, exit_used = "L12_RAG", "L12"

    t_retrieval = time.perf_counter() - t0
    retrieval_ms = t_retrieval * 1000

    print(f"[TIMING] model={model} lock_wait={lock_ms:.1f}ms "
          f"retrieval_wall={retrieval_ms:.1f}ms", flush=True)

    # Build retrieved docs for response
    retrieved = []
    for d in docs[:top_k]:
        score = d.metadata.get("retrieval_score", 0.0)
        content = d.page_content
        title = d.metadata.get("title", "")
        if title:
            content = f"[{title}] {content}"
        retrieved.append(RetrievedDoc(
            content=content[:500],
            score=round(score, 4),
            relevant=score >= 0.65,
        ))

    # --- Phase 2: LLM Generation ---
    t1 = time.perf_counter()

    if exit_used == "closed-book" or not docs:
        prompt = f"Answer the question in one short phrase.\n\nQuestion: {question}\nAnswer:"
    else:
        context_parts = []
        for i, d in enumerate(docs[:top_k]):
            title = d.metadata.get("title", f"Doc {i+1}")
            context_parts.append(f"[{title}]\n{d.page_content[:300]}")
        context_str = "\n\n---\n\n".join(context_parts)
        prompt = (
            f"Answer the question in one short phrase based on the context.\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )

    try:
        llm = make_llm(llm_key, max_tokens=max_tokens)
        llm_result = llm.invoke(prompt)
        answer = llm_result.content if hasattr(llm_result, "content") else str(llm_result)
    except Exception as e:
        answer = f"[LLM error: {e}]"

    t_gen = time.perf_counter() - t1

    # NDCG
    ndcg_map = BEIR_NDCG.get(model, {})
    ndcg = ndcg_map.get(exit_used, ndcg_map.get("L12", 0.0))

    total_ms = (t_retrieval + t_gen) * 1000

    return QueryResponse(
        answer=answer,
        gate_decision=gate,
        exit_used=exit_used,
        top1_score=round(top_score, 4),
        retrieved_docs=retrieved,
        timing={
            "retrieval_ms": round(retrieval_ms, 1),
            "lock_wait_ms": round(lock_ms, 1),
            "generate_ms": round(t_gen * 1000, 1),
            "total_ms": round(total_ms, 1),
        },
        encoder_label=ENCODER_LABELS.get(model, model),
        ndcg_beir=round(ndcg, 3),
        llm=llm_key,
        retriever=retriever_key,
    )

# ---------------------------------------------------------------------------
# Startup warmup
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def _warmup():
    """Pre-warm all encoder paths + LLM + Milvus."""
    import asyncio as _aio
    loop = _aio.get_running_loop()
    queries = [
        ("Who wrote Romeo and Juliet?", "base_bge"),
        ("Who wrote Romeo and Juliet?", "base_bge_int8"),
        ("What is the capital of France?", "multi_exit"),
    ]
    for q, model in queries:
        print(f"[WARMUP] {model}...")
        try:
            await loop.run_in_executor(None, _run_query,
                q, model, "gpt-4o-mini", "milvus_bge", 3, 32)
        except Exception as e:
            print(f"[WARMUP] {model} failed (non-fatal): {e}")
    print("[WARMUP] All paths warmed.")

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return FileResponse("rag_web/Neuralyn Hero v2.html")

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "models": list(ENCODER_LABELS.keys()),
        "llms": {k: v["label"] for k, v in LLM_OPTIONS.items()},
        "retrievers": {k: v["label"] for k, v in RETRIEVER_OPTIONS.items()},
    }

@app.post("/api/query")
async def query(req: QueryRequest) -> QueryResponse:
    if req.model not in ENCODER_LABELS:
        raise HTTPException(400, f"Unknown model: {req.model}")
    if req.llm not in LLM_OPTIONS:
        raise HTTPException(400, f"Unknown LLM: {req.llm}")
    if req.retriever not in RETRIEVER_OPTIONS:
        raise HTTPException(400, f"Unknown retriever: {req.retriever}")
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, _run_query, req.question, req.model, req.llm,
        req.retriever, req.top_k, req.max_tokens,
    )

@app.post("/api/encode_benchmark")
async def encode_benchmark(req: EncodeBenchmarkRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    rounds = max(1, min(req.rounds, 10))
    loop = asyncio.get_running_loop()

    def run():
        _init_pipeline()
        results = {}
        for key, exit_mode in [("base_bge", EXIT_L12), ("base_bge_int8", EXIT_L12_INT8), ("multi_exit", EXIT_L10)]:
            # warmup
            _encoder.encode([req.question], exit_mode=exit_mode)
            times = []
            for _ in range(rounds):
                t0 = time.perf_counter()
                _encoder.encode([req.question], exit_mode=exit_mode)
                times.append((time.perf_counter() - t0) * 1000)
            s = sorted(times)
            results[key] = {
                "p50_ms": round(s[len(s) // 2], 2),
                "min_ms": round(min(times), 2),
                "max_ms": round(max(times), 2),
            }
        l12, l10 = results["base_bge"]["p50_ms"], results["multi_exit"]["p50_ms"]
        results["multi_exit"]["speedup"] = round(l12 / l10, 2) if l10 > 0 else None
        return results

    return await loop.run_in_executor(None, run)


@app.get("/api/metrics")
async def metrics():
    return {
        "beir_ndcg": BEIR_NDCG,
        "paper_results": {
            "oracle_rag":    0.799,
            "closed_book":   0.471,
            "l12_rag":       0.447,
            "gated_l10_cb":  0.448,
            "naive_l10":     0.379,
        },
        "speedup": {
            "encoder_3x":  3.16,
            "e2e_1_2x":    1.21,
            "l10_pct":     81,
        },
    }

# Mount static assets AFTER all API routes
app.mount("/assets", StaticFiles(directory="rag_web/assets"), name="assets")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
