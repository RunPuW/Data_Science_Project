import onnxruntime as ort
import numpy as np
import json
import time
import os
import site
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer

# Ensure DLLs loadable.
def setup_dll_paths():
    paths = [
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\tensorrt_libs",
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\onnxruntime\capi",
        r"D:\Anaconda2025\envs\ESE\lib\site-packages\torch\lib",
        r"D:\Anaconda2025\envs\ESE\Library\bin",
    ]
    for p in paths:
        if os.path.exists(p):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(p)
                except: pass
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")

setup_dll_paths()

# Configuration
CORPUS_JSONL = Path(r"F:\bge_qat\hotpotqa\corpus.jsonl")
QUERY_JSONL = Path(r"F:\bge_qat\hotpotqa\queries.jsonl")
MODEL_PATH = Path(r"F:\models\bge\bge-base-en-v1.5")
ONNX_PATH = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq_sim.onnx")
OUTPUT_DIR = Path(r"F:\bge_qat\eval_cache")
BATCH_SIZE = 64
SEQ_LEN = 512
DIM = 768
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def make_session(onnx_path):
    cache_dir = OUTPUT_DIR / "v6_full_encode_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    trt_opts = {
        "device_id": 0,
        "trt_fp16_enable": True,
        "trt_int8_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_profile_min_shapes": f"input_ids:1x{SEQ_LEN},attention_mask:1x{SEQ_LEN},token_type_ids:1x{SEQ_LEN}",
        "trt_profile_opt_shapes": f"input_ids:{BATCH_SIZE}x{SEQ_LEN},attention_mask:{BATCH_SIZE}x{SEQ_LEN},token_type_ids:{BATCH_SIZE}x{SEQ_LEN}",
        "trt_profile_max_shapes": f"input_ids:{BATCH_SIZE}x{SEQ_LEN},attention_mask:{BATCH_SIZE}x{SEQ_LEN},token_type_ids:{BATCH_SIZE}x{SEQ_LEN}",
    }
    return ort.InferenceSession(str(onnx_path), opts, providers=[("TensorrtExecutionProvider", trt_opts), "CUDAExecutionProvider"])

def encode_full():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    session = make_session(ONNX_PATH)
    
    # Encode Queries
    q_path = OUTPUT_DIR / "v6_full_query_768_f16.memmap"
    q_meta_path = OUTPUT_DIR / "v6_full_query_meta.json"
    queries = []
    with open(QUERY_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            queries.append(QUERY_PREFIX + json.loads(line)["text"])
    
    # If query memmap exists and is full, skip
    query_cache_valid = False
    if q_path.exists() and q_path.stat().st_size == len(queries) * DIM * 2 and q_meta_path.exists():
        meta = json.loads(q_meta_path.read_text(encoding="utf-8"))
        query_cache_valid = (
            meta.get("count") == len(queries)
            and meta.get("dim") == DIM
            and meta.get("query_prefix") == QUERY_PREFIX
            and meta.get("seq_len") == SEQ_LEN
        )

    if query_cache_valid:
        print("Query embeddings already exist, skipping...")
    else:
        q_memmap = np.memmap(q_path, dtype=np.float16, mode="w+", shape=(len(queries), DIM))
        print(f"Encoding {len(queries)} queries...")
        for i in tqdm(range(0, len(queries), BATCH_SIZE)):
            batch_texts = queries[i:i+BATCH_SIZE]
            enc = tokenizer(batch_texts, padding="max_length", truncation=True, max_length=SEQ_LEN, return_tensors="np")
            inputs = {k: v.astype(np.int64) for k, v in enc.items() if k in [inp.name for inp in session.get_inputs()]}
            outputs = session.run(None, inputs)[0]
            q_memmap[i:i+len(batch_texts)] = outputs.astype(np.float16)
        q_memmap.flush()
        q_meta_path.write_text(
            json.dumps(
                {
                    "count": len(queries),
                    "dim": DIM,
                    "seq_len": SEQ_LEN,
                    "query_prefix": QUERY_PREFIX,
                    "onnx_path": str(ONNX_PATH),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Encode Corpus
    corpus_size = 5233329
    c_path = OUTPUT_DIR / "v6_full_corpus_768_f16.memmap"
    
    mode = "r+" if c_path.exists() else "w+"
    c_memmap = np.memmap(c_path, dtype=np.float16, mode=mode, shape=(corpus_size, DIM))
    
    # Detect progress: check every BATCH_SIZE until we find a zero vector
    # (Actually, check a few dimensions to be sure it's zero)
    print("Detecting corpus encoding progress...")
    start_idx = 0
    # Search in steps of BATCH_SIZE
    for i in range(0, corpus_size, BATCH_SIZE):
        # Check if the first embedding of the batch is all zeros
        # Note: In rare cases an actual embedding could be all zeros, 
        # but with 768 dims and float16 it's practically impossible for a valid BGE embedding.
        if np.all(c_memmap[i] == 0):
            start_idx = i
            break
    else:
        # If we didn't find any zero, maybe it's full?
        # Check the last one
        if not np.all(c_memmap[-1] == 0):
            print("Corpus encoding seems complete.")
            return
        start_idx = 0

    print(f"Resuming corpus encoding from index {start_idx} / {corpus_size}...")
    
    batch_texts = []
    curr_line = 0
    with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
        # Progress bar starting from start_idx
        pbar = tqdm(total=corpus_size)
        pbar.update(start_idx)
        
        for line in f:
            if curr_line < start_idx:
                curr_line += 1
                continue
            
            item = json.loads(line)
            text = f"{item.get('title', '')} {item.get('text', '')}".strip()
            batch_texts.append(text)
            
            if len(batch_texts) == BATCH_SIZE:
                enc = tokenizer(batch_texts, padding="max_length", truncation=True, max_length=SEQ_LEN, return_tensors="np")
                inputs = {k: v.astype(np.int64) for k, v in enc.items() if k in [inp.name for inp in session.get_inputs()]}
                outputs = session.run(None, inputs)[0]
                c_memmap[curr_line:curr_line+BATCH_SIZE] = outputs.astype(np.float16)
                curr_line += BATCH_SIZE
                pbar.update(BATCH_SIZE)
                batch_texts = []
                # Periodic flush
                if (curr_line // BATCH_SIZE) % 100 == 0:
                    c_memmap.flush()
                
        if batch_texts:
            enc = tokenizer(batch_texts, padding="max_length", truncation=True, max_length=SEQ_LEN, return_tensors="np")
            inputs = {k: v.astype(np.int64) for k, v in enc.items() if k in [inp.name for inp in session.get_inputs()]}
            outputs = session.run(None, inputs)[0]
            c_memmap[curr_line:curr_line+len(batch_texts)] = outputs.astype(np.float16)
            pbar.update(len(batch_texts))
        
        pbar.close()
            
    c_memmap.flush()
    print("Done.")

if __name__ == "__main__":
    encode_full()
