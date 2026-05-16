import numpy as np
import time
import usearch.index
from pathlib import Path
import torch
import os

# Configuration
DIM_768 = 768
DIM_256 = 256
TOP_K = [10, 100]
N_QUERIES = 7405
OUTPUT_DIR = Path(r"F:\bge_qat\eval_cache")

# Check if files exist
CORPUS_PATH = OUTPUT_DIR / "v6_full_corpus_768_f16.memmap"
QUERY_PATH = OUTPUT_DIR / "v6_full_query_768_f16.memmap"

if not CORPUS_PATH.exists() or not QUERY_PATH.exists():
    print(f"Error: Embeddings not found. Run encode_full_corpus_v6.py first.")
    exit(1)

def infer_rows(path: Path, dim: int, dtype=np.float16) -> int:
    itemsize = np.dtype(dtype).itemsize
    size = path.stat().st_size
    row_bytes = dim * itemsize
    if size % row_bytes != 0:
        raise ValueError(f"{path} size {size} is not divisible by row size {row_bytes}")
    return size // row_bytes


# Load memmaps. Infer row counts from file size so the script works for both
# full-query caches and split-specific HotpotQA test caches.
corpus_size = infer_rows(CORPUS_PATH, DIM_768)
query_size = infer_rows(QUERY_PATH, DIM_768)
corpus_emb = np.memmap(CORPUS_PATH, dtype=np.float16, mode="r", shape=(corpus_size, DIM_768))
query_emb = np.memmap(QUERY_PATH, dtype=np.float16, mode="r", shape=(query_size, DIM_768))[:N_QUERIES]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

def benchmark_exact_gpu(corpus, queries, top_k_list):
    print(f"--- Exact search on GPU ---", flush=True)
    c_gpu = torch.from_numpy(corpus).to(device).half()
    q_gpu = torch.from_numpy(queries).to(device).half()
    
    results = {}
    for k in top_k_list:
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        
        batch = 100
        for i in range(0, len(q_gpu), batch):
            q_batch = q_gpu[i:i+batch]
            scores = torch.matmul(q_batch, c_gpu.T)
            torch.topk(scores, k, dim=1)
        
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        results[k] = elapsed
        print(f"Exact (GPU) K={k}: {elapsed:.2f}s, QPS: {len(queries)/elapsed:.1f}", flush=True)
    
    # Cleanup VRAM
    del c_gpu, q_gpu
    torch.cuda.empty_cache()
    return results

def benchmark_hnsw_reuse(corpus, queries, top_k_list, dim):
    print(f"--- HNSW ANN (dim={dim}) ---", flush=True)
    c = corpus[:, :dim]
    q = queries[:, :dim]
    
    idx_path = OUTPUT_DIR / f"v6_hnsw_{dim}d.index"
    index = usearch.index.Index(ndim=dim, metric="cos", dtype="f16")
    
    if idx_path.exists():
        print(f"Loading existing index from {idx_path} ({idx_path.stat().st_size / 1e9:.2f} GB)...", flush=True)
        index.load(str(idx_path))
        t_build = 0
    else:
        print(f"Building index for {len(c)} vectors...", flush=True)
        t_start = time.perf_counter()
        index.add(np.arange(len(c)), c)
        t_build = time.perf_counter() - t_start
        print(f"Build time: {t_build:.1f}s. Saving to disk...", flush=True)
        index.save(str(idx_path))
        print(f"Index size: {idx_path.stat().st_size / 1e9:.2f} GB", flush=True)
    
    results = {}
    for k in top_k_list:
        t_start = time.perf_counter()
        index.search(q, k)
        elapsed = time.perf_counter() - t_start
        results[k] = (t_build, elapsed)
        print(f"HNSW {dim}d K={k}: {elapsed:.2f}s, QPS: {len(queries)/elapsed:.1f}", flush=True)
    
    return results

print(f"{'Method':<20} {'Dim':<5} {'K':<5} {'Build (s)':<10} {'Search (s)':<10} {'QPS':<10}", flush=True)
print("-" * 65, flush=True)

# 1. Exact GPU (768d)
exact_results = benchmark_exact_gpu(corpus_emb, query_emb, TOP_K)
for k, t in exact_results.items():
    print(f"{'Exact (GPU)':<20} {768:<5} {k:<5} {'-':<10} {t:<10.2f} {N_QUERIES/t:<10.1f}", flush=True)

# 2. HNSW 768d
hnsw_768 = benchmark_hnsw_reuse(corpus_emb, query_emb, TOP_K, 768)
for k, (tb, ts) in hnsw_768.items():
    print(f"{'HNSW':<20} {768:<5} {k:<5} {tb:<10.1f} {ts:<10.2f} {N_QUERIES/ts:<10.1f}", flush=True)

# 3. HNSW 256d truncation. This is MRL-style dimensional truncation, but v6
# training itself did not add a dedicated Matryoshka loss.
hnsw_256 = benchmark_hnsw_reuse(corpus_emb, query_emb, TOP_K, 256)
for k, (tb, ts) in hnsw_256.items():
    print(f"{'HNSW 256d trunc':<20} {256:<5} {k:<5} {tb:<10.1f} {ts:<10.2f} {N_QUERIES/ts:<10.1f}", flush=True)
