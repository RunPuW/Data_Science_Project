import argparse
import datetime
import json
import os
import random
import socket
import socketserver
import threading
import time
from pathlib import Path

import numpy as np
import paramiko
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from pymilvus import MilvusClient
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


MILVUS_URI = os.environ.get("MILVUS_URI", "http://localhost:19530")
COLLECTION = "open_domain_rag"
MODEL_PATH = r"F:\bge_qat\probe_L10_vcr_uni"
HEAD_PATH = r"F:\bge_qat\probe_L10_vcr_uni\probe_head_L10.pt"
DATA_REGISTRY = Path("data/data_registry.jsonl")
ENCODED_BATCH_DIR = Path("data/encoded_batches")
BATCH_SIZE_MILVUS = 200
SLEEP_BETWEEN = 1.5
ENCODE_BATCH_SIZE = 128
MAX_LENGTH = 256
DEVICE = "cuda"
DIM = 768


def _copy_stream(src, dst) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.close()
        except OSError:
            pass


class _ForwardServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ForwardHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        transport = self.server.ssh_transport
        remote = self.server.remote_address
        peer = self.request.getpeername()
        channel = transport.open_channel("direct-tcpip", remote, peer)
        left = threading.Thread(target=_copy_stream, args=(self.request, channel), daemon=True)
        right = threading.Thread(target=_copy_stream, args=(channel, self.request), daemon=True)
        left.start()
        right.start()
        left.join()
        right.join()


class SSHTunnel:
    def __init__(
        self,
        ssh_host: str,
        ssh_user: str,
        ssh_password: str,
        local_port: int,
        remote_host: str = "127.0.0.1",
        remote_port: int = 19530,
    ) -> None:
        self.ssh_host = ssh_host
        self.ssh_user = ssh_user
        self.ssh_password = ssh_password
        self.local_port = local_port
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.client = None
        self.server = None
        self.thread = None

    def __enter__(self):
        print(
            f"Opening SSH tunnel 127.0.0.1:{self.local_port} -> "
            f"{self.ssh_host}:{self.remote_host}:{self.remote_port}",
            flush=True,
        )
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(
            hostname=self.ssh_host,
            username=self.ssh_user,
            password=self.ssh_password,
            look_for_keys=False,
            allow_agent=False,
            timeout=30,
            banner_timeout=30,
            auth_timeout=30,
        )
        transport = self.client.get_transport()
        transport.set_keepalive(30)

        self.server = _ForwardServer(("127.0.0.1", self.local_port), _ForwardHandler)
        self.server.ssh_transport = transport
        self.server.remote_address = (self.remote_host, self.remote_port)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print("SSH tunnel is ready.", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.client is not None:
            self.client.close()


def load_registry() -> list[dict]:
    if not DATA_REGISTRY.exists():
        return []
    with DATA_REGISTRY.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_registry(record: dict) -> None:
    DATA_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with DATA_REGISTRY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_next_id_start(registry: list[dict]) -> int:
    if not registry:
        return 0
    return max(record["id_end"] for record in registry) + 1


def ensure_initial_registry() -> None:
    registry = load_registry()
    if registry:
        return

    meta_path = Path("data/encoded/meta.jsonl")
    if not meta_path.exists():
        return

    n_docs = sum(1 for _ in meta_path.open(encoding="utf-8"))
    if n_docs == 0:
        return

    append_registry(
        {
            "batch_name": "nq_20k_v1",
            "id_start": 0,
            "id_end": n_docs - 1,
            "n_docs": n_docs,
            "source": "BeIR/nq",
            "added_at": datetime.date.today().isoformat(),
            "artifacts": {
                "meta": "data/encoded/meta.jsonl",
                "vec_l12": "data/encoded/vecs_l12.npy",
                "vec_l10": "data/encoded/vecs_l10.npy",
            },
        }
    )
    print(f"Seeded registry with existing nq_20k_v1 ({n_docs} docs).", flush=True)


def truncate_varchar(value: str, max_bytes: int) -> str:
    encoded = str(value).encode("utf-8")
    if len(encoded) <= max_bytes:
        return str(value)
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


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


def load_models():
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script is intended for local GPU encoding.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModel.from_pretrained(MODEL_PATH, output_hidden_states=True).to(DEVICE).eval()
    probe_head = load_probe_head()
    return tokenizer, model, probe_head


@torch.no_grad()
def encode_texts(texts: list[str], tokenizer, model, probe_head) -> tuple[np.ndarray, np.ndarray]:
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


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_used_source_indices(dataset_len: int) -> set[int]:
    used = set()

    random.seed(42)
    used.update(random.sample(range(dataset_len), 20000))

    for path in ENCODED_BATCH_DIR.glob("*/passages.jsonl"):
        for record in read_jsonl(path):
            source_index = record.get("source_index")
            if source_index is not None:
                used.add(int(source_index))
    return used


def sample_nq_passages(sample_size: int, seed: int, selection_mode: str = "sequential") -> list[dict]:
    print("Loading NQ corpus from BEIR via HuggingFace...", flush=True)
    dataset = load_dataset("BeIR/nq", "corpus", split="corpus")
    used_indices = get_used_source_indices(len(dataset))

    if len(dataset) - len(used_indices) < sample_size:
        raise RuntimeError("Not enough unused NQ passages left for requested sample size.")

    print(f"Total corpus size: {len(dataset)}", flush=True)
    print(f"Already reserved/used indices: {len(used_indices)}", flush=True)
    if selection_mode == "sequential":
        new_indices = []
        for idx in range(len(dataset)):
            if idx not in used_indices:
                new_indices.append(idx)
                if len(new_indices) == sample_size:
                    break
    elif selection_mode == "random":
        remaining_indices = [idx for idx in range(len(dataset)) if idx not in used_indices]
        random.seed(seed)
        new_indices = sorted(random.sample(remaining_indices, sample_size))
    else:
        raise ValueError(f"Unknown selection mode: {selection_mode}")

    print(f"Selected {len(new_indices)} new NQ passages.", flush=True)
    selected = dataset.select(new_indices)

    passages = []
    for source_index, item in zip(new_indices, selected):
        passages.append(
            {
                "source_index": source_index,
                "doc_id": item["_id"],
                "title": item.get("title", ""),
                "content": (item.get("title", "") + " " + item["text"]).strip(),
            }
        )
    return passages


def load_or_encode(batch_name: str, passages: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    batch_dir = ENCODED_BATCH_DIR / batch_name
    passages_path = batch_dir / "passages.jsonl"
    vec_l12_path = batch_dir / "vecs_l12.npy"
    vec_l10_path = batch_dir / "vecs_l10.npy"

    if passages_path.exists() and vec_l12_path.exists() and vec_l10_path.exists():
        print(f"Reusing encoded artifacts from {batch_dir}", flush=True)
        saved_passages = read_jsonl(passages_path)
        if len(saved_passages) != len(passages):
            raise RuntimeError("Saved passages count does not match requested passages count.")
        return np.load(vec_l12_path), np.load(vec_l10_path)

    write_jsonl(passages_path, passages)

    print("Loading encoder...", flush=True)
    tokenizer, model, probe_head = load_models()

    print("Encoding...", flush=True)
    texts = [passage["content"] for passage in passages]
    all_l12 = []
    all_l10 = []
    for start in tqdm(range(0, len(texts), ENCODE_BATCH_SIZE), desc="Encoding"):
        batch = texts[start : start + ENCODE_BATCH_SIZE]
        l12, l10 = encode_texts(batch, tokenizer, model, probe_head)
        all_l12.append(l12)
        all_l10.append(l10)

    vecs_l12 = np.concatenate(all_l12, axis=0).astype(np.float32)
    vecs_l10 = np.concatenate(all_l10, axis=0).astype(np.float32)
    if vecs_l12.shape != (len(passages), DIM) or vecs_l10.shape != (len(passages), DIM):
        raise RuntimeError(f"Unexpected vector shapes: L12={vecs_l12.shape}, L10={vecs_l10.shape}")

    np.save(vec_l12_path, vecs_l12)
    np.save(vec_l10_path, vecs_l10)
    print(f"Saved encoded artifacts to {batch_dir}", flush=True)
    return vecs_l12, vecs_l10


def add_data(new_passages: list[dict], batch_name: str, source: str) -> None:
    ensure_initial_registry()
    registry = load_registry()

    existing_names = {record["batch_name"] for record in registry}
    if batch_name in existing_names:
        print(f"[SKIP] batch_name '{batch_name}' already in registry. Aborting.", flush=True)
        return

    id_start = get_next_id_start(registry)
    n_docs = len(new_passages)
    id_end = id_start + n_docs - 1

    print(f"batch_name : {batch_name}", flush=True)
    print(f"n_docs     : {n_docs}", flush=True)
    print(f"id range   : {id_start} -> {id_end}", flush=True)

    vecs_l12, vecs_l10 = load_or_encode(batch_name, new_passages)

    client = MilvusClient(uri=MILVUS_URI, timeout=60)
    client.load_collection(COLLECTION)

    checkpoint_file = Path(f"data/checkpoint_{batch_name}.txt")
    start_batch = 0
    if checkpoint_file.exists():
        value = checkpoint_file.read_text(encoding="utf-8").strip()
        start_batch = int(value) if value else 0
        print(f"[RESUME] Resuming from upload batch {start_batch}", flush=True)

    n_upload_batches = (n_docs + BATCH_SIZE_MILVUS - 1) // BATCH_SIZE_MILVUS
    failed = False

    for batch_idx in range(start_batch, n_upload_batches):
        start = batch_idx * BATCH_SIZE_MILVUS
        end = min(start + BATCH_SIZE_MILVUS, n_docs)

        rows = []
        for i in range(start, end):
            passage = new_passages[i]
            rows.append(
                {
                    "id": id_start + i,
                    "doc_id": truncate_varchar(str(passage["doc_id"]), 64),
                    "title": truncate_varchar(str(passage.get("title", "")), 512),
                    "content": truncate_varchar(str(passage["content"]), 2000),
                    "vec_l12": vecs_l12[i].tolist(),
                    "vec_l10": vecs_l10[i].tolist(),
                }
            )

        try:
            result = client.insert(collection_name=COLLECTION, data=rows)
            print(
                f"Upload batch {batch_idx + 1}/{n_upload_batches} | "
                f"docs {start}-{end - 1} | inserted: {result['insert_count']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR] Upload batch {batch_idx} failed: {exc}", flush=True)
            print("Re-run this script to resume.", flush=True)
            failed = True
            break

        checkpoint_file.write_text(str(batch_idx + 1), encoding="utf-8")
        time.sleep(SLEEP_BETWEEN)

    client.flush(COLLECTION)
    stats = client.get_collection_stats(COLLECTION)
    print(f"\nCollection total docs: {stats}", flush=True)

    if failed:
        raise RuntimeError("Upload stopped before all batches completed.")

    append_registry(
        {
            "batch_name": batch_name,
            "id_start": id_start,
            "id_end": id_end,
            "n_docs": n_docs,
            "source": source,
            "added_at": datetime.date.today().isoformat(),
            "artifacts": {
                "passages": str((ENCODED_BATCH_DIR / batch_name / "passages.jsonl").as_posix()),
                "vec_l12": str((ENCODED_BATCH_DIR / batch_name / "vecs_l12.npy").as_posix()),
                "vec_l10": str((ENCODED_BATCH_DIR / batch_name / "vecs_l10.npy").as_posix()),
            },
        }
    )
    print(f"Registry updated: {DATA_REGISTRY}", flush=True)

    if checkpoint_file.exists():
        checkpoint_file.unlink()

    print("Done.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Append more encoded passages into the existing Milvus collection.")
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--batch-name", default="nq_extra_30k_v1")
    parser.add_argument("--selection-mode", choices=["sequential", "random"], default="sequential")
    parser.add_argument("--ssh-tunnel", action="store_true", help="Open an in-process Paramiko SSH tunnel to Milvus.")
    parser.add_argument("--ssh-host", default="43.136.72.230")
    parser.add_argument("--ssh-user", default="ubuntu")
    parser.add_argument("--ssh-password-env", default="MILVUS_SSH_PASSWORD")
    parser.add_argument("--ssh-local-port", type=int, default=19531)
    parser.add_argument("--encode-only", action="store_true", help="Only sample and encode artifacts; do not upload.")
    args = parser.parse_args()

    def run() -> None:
        ensure_initial_registry()
        new_passages = sample_nq_passages(
            sample_size=args.sample_size,
            seed=args.seed,
            selection_mode=args.selection_mode,
        )
        if args.encode_only:
            if args.batch_name in {record["batch_name"] for record in load_registry()}:
                print(f"[SKIP] batch_name '{args.batch_name}' already in registry. Aborting.", flush=True)
                return
            vecs_l12, vecs_l10 = load_or_encode(args.batch_name, new_passages)
            print(f"Encode-only complete for {args.batch_name}.", flush=True)
            print(f"L12 shape: {vecs_l12.shape}", flush=True)
            print(f"L10 shape: {vecs_l10.shape}", flush=True)
            return
        add_data(new_passages, batch_name=args.batch_name, source="BeIR/nq")

    if args.ssh_tunnel:
        password = os.environ.get(args.ssh_password_env)
        if not password:
            raise RuntimeError(f"Missing SSH password environment variable: {args.ssh_password_env}")
        global MILVUS_URI
        MILVUS_URI = f"http://127.0.0.1:{args.ssh_local_port}"
        with SSHTunnel(
            ssh_host=args.ssh_host,
            ssh_user=args.ssh_user,
            ssh_password=password,
            local_port=args.ssh_local_port,
        ):
            run()
    else:
        run()


if __name__ == "__main__":
    main()
