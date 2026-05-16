import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


MODEL_PATH = r"F:\bge_qat\probe_L10_vcr_uni"
HEAD_PATH = r"F:\bge_qat\probe_L10_vcr_uni\probe_head_L10.pt"
DEFAULT_BATCH_NAME = "nq_extra_30k_seq_v1"
ENCODE_BATCH_SIZE = 128
MAX_LENGTH = 256
DEVICE = "cuda"
DIM = 768


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_probe_head() -> nn.Module:
    head_ckpt = torch.load(HEAD_PATH, map_location=DEVICE)

    if isinstance(head_ckpt, dict) and "weight" in head_ckpt:
        in_dim = head_ckpt["weight"].shape[1]
        out_dim = head_ckpt["weight"].shape[0]
        probe_head = nn.Linear(in_dim, out_dim, bias="bias" in head_ckpt).to(DEVICE)
        probe_head.load_state_dict(head_ckpt)
    elif isinstance(head_ckpt, dict) and {"0.weight", "0.bias", "1.weight", "1.bias"} <= set(head_ckpt):
        in_dim = head_ckpt["0.weight"].shape[1]
        out_dim = head_ckpt["0.weight"].shape[0]
        probe_head = nn.Sequential(
            nn.Linear(in_dim, out_dim, bias=True),
            nn.LayerNorm(out_dim),
        ).to(DEVICE)
        probe_head.load_state_dict(head_ckpt)
    elif isinstance(head_ckpt, nn.Module):
        probe_head = head_ckpt.to(DEVICE)
    else:
        raise RuntimeError("Unknown probe_head format")

    probe_head.eval()
    for param in probe_head.parameters():
        param.requires_grad = False
    return probe_head


@torch.no_grad()
def encode_batch(texts: list[str], tokenizer, model, probe_head) -> tuple[np.ndarray, np.ndarray]:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(DEVICE)

    output = model(**encoded)
    hidden_states = output.hidden_states

    vec_l12 = F.normalize(hidden_states[12][:, 0], p=2, dim=-1)
    vec_l10 = F.normalize(probe_head(hidden_states[10][:, 0]), p=2, dim=-1)
    return vec_l12.cpu().float().numpy(), vec_l10.cpu().float().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode a prepared passages.jsonl into L12 and L10 vectors.")
    parser.add_argument("--batch-name", default=DEFAULT_BATCH_NAME)
    parser.add_argument("--batch-size", type=int, default=ENCODE_BATCH_SIZE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    batch_dir = Path("data/encoded_batches") / args.batch_name
    passages_path = batch_dir / "passages.jsonl"
    vec_l12_path = batch_dir / "vecs_l12.npy"
    vec_l10_path = batch_dir / "vecs_l10.npy"

    if not passages_path.exists():
        raise FileNotFoundError(passages_path)
    if vec_l12_path.exists() and vec_l10_path.exists() and not args.overwrite:
        print(f"[SKIP] vectors already exist in {batch_dir}. Use --overwrite to regenerate.", flush=True)
        return

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    records = read_jsonl(passages_path)
    texts = [record["content"] for record in records]
    print(f"Loaded {len(records)} passages from {passages_path}", flush=True)
    print(f"CUDA device: {torch.cuda.get_device_name(0)}", flush=True)

    print("Loading tokenizer/model/probe head...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModel.from_pretrained(MODEL_PATH, output_hidden_states=True).to(DEVICE).eval()
    probe_head = load_probe_head()

    all_l12 = []
    all_l10 = []
    print("Encoding on GPU...", flush=True)
    for start in tqdm(range(0, len(texts), args.batch_size), desc="Encoding"):
        batch = texts[start : start + args.batch_size]
        vec_l12, vec_l10 = encode_batch(batch, tokenizer, model, probe_head)
        all_l12.append(vec_l12)
        all_l10.append(vec_l10)

    vecs_l12 = np.concatenate(all_l12, axis=0).astype(np.float32)
    vecs_l10 = np.concatenate(all_l10, axis=0).astype(np.float32)
    if vecs_l12.shape != (len(records), DIM) or vecs_l10.shape != (len(records), DIM):
        raise RuntimeError(f"Unexpected vector shapes: L12={vecs_l12.shape}, L10={vecs_l10.shape}")

    np.save(vec_l12_path, vecs_l12)
    np.save(vec_l10_path, vecs_l10)

    print(f"L12 vectors shape: {vecs_l12.shape}", flush=True)
    print(f"L10 vectors shape: {vecs_l10.shape}", flush=True)
    print(f"Saved vectors to {batch_dir}", flush=True)


if __name__ == "__main__":
    main()
