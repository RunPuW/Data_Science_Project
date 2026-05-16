import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


CORPUS_PATH = "data/nq_passages_20k.jsonl"
OUTPUT_DIR = "data/encoded"
MODEL_PATH = r"F:\bge_qat\probe_L10_vcr_uni"
HEAD_PATH = r"F:\bge_qat\probe_L10_vcr_uni\probe_head_L10.pt"
BATCH_SIZE = 128
MAX_LENGTH = 256
DEVICE = "cuda"
DIM = 768


def load_probe_head() -> nn.Module:
    head_ckpt = torch.load(HEAD_PATH, map_location=DEVICE)
    print(f"probe_head type: {type(head_ckpt)}")

    if isinstance(head_ckpt, dict):
        print(f"probe_head keys: {list(head_ckpt.keys())}")
        for key, value in head_ckpt.items():
            if hasattr(value, "shape"):
                print(f"  {key}: {tuple(value.shape)}")

    if isinstance(head_ckpt, dict) and "weight" in head_ckpt:
        in_dim = head_ckpt["weight"].shape[1]
        out_dim = head_ckpt["weight"].shape[0]
        has_bias = "bias" in head_ckpt
        probe_head = nn.Linear(in_dim, out_dim, bias=has_bias).to(DEVICE)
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
        raise RuntimeError("Unknown probe_head format, check the print output above")

    probe_head.eval()
    for param in probe_head.parameters():
        param.requires_grad = False
    return probe_head


def load_records() -> list[dict]:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script is intended for local RTX GPU encoding.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModel.from_pretrained(MODEL_PATH, output_hidden_states=True).to(DEVICE).eval()
    probe_head = load_probe_head()

    print("Models loaded.")

    @torch.no_grad()
    def encode_batch(texts: list[str]) -> dict[str, np.ndarray]:
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(DEVICE)

        output = model(**encoded)
        hidden_states = output.hidden_states

        vec_l12 = hidden_states[12][:, 0]
        vec_l12 = F.normalize(vec_l12, p=2, dim=-1)

        vec_l10 = hidden_states[10][:, 0]
        vec_l10 = probe_head(vec_l10)
        vec_l10 = F.normalize(vec_l10, p=2, dim=-1)

        return {
            "l12": vec_l12.cpu().float().numpy(),
            "l10": vec_l10.cpu().float().numpy(),
        }

    records = load_records()
    print(f"Corpus size: {len(records)}")

    texts = [record["content"] for record in records]
    all_l12 = []
    all_l10 = []

    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding"):
        batch = texts[start : start + BATCH_SIZE]
        vecs = encode_batch(batch)
        all_l12.append(vecs["l12"])
        all_l10.append(vecs["l10"])

    vecs_l12 = np.concatenate(all_l12, axis=0).astype(np.float32)
    vecs_l10 = np.concatenate(all_l10, axis=0).astype(np.float32)

    print(f"L12 vectors shape: {vecs_l12.shape}")
    print(f"L10 vectors shape: {vecs_l10.shape}")
    if vecs_l12.shape != (len(records), DIM) or vecs_l10.shape != (len(records), DIM):
        raise RuntimeError(f"Unexpected vector shapes: L12={vecs_l12.shape}, L10={vecs_l10.shape}")

    np.save(os.path.join(OUTPUT_DIR, "vecs_l12.npy"), vecs_l12)
    np.save(os.path.join(OUTPUT_DIR, "vecs_l10.npy"), vecs_l10)

    with open(os.path.join(OUTPUT_DIR, "meta.jsonl"), "w", encoding="utf-8") as f:
        for record in records:
            meta = {
                "id": record["id"],
                "doc_id": record["doc_id"],
                "title": record["title"],
                "content": record["content"],
            }
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    print("Encoding done. Files saved to", OUTPUT_DIR)
    print(f"L12 npy size: {vecs_l12.nbytes / 1e6:.1f} MB")
    print(f"L10 npy size: {vecs_l10.nbytes / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
