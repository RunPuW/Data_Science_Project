import argparse
import datetime
import getpass
import json
import os
import socketserver
import threading
import time
from pathlib import Path

import numpy as np
from pymilvus import MilvusClient


DEFAULT_URI = "http://localhost:19530"
DEFAULT_COLLECTION = "open_domain_rag"
DEFAULT_DATA_ROOT = Path("data/encoded_batches")
DEFAULT_REGISTRY = Path("data/data_registry.jsonl")
DIM = 768


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_registry(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return read_jsonl(path)


def append_registry(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def next_id_start(registry: list[dict]) -> int:
    if not registry:
        return 0
    return max(int(record["id_end"]) for record in registry) + 1


def truncate_varchar(value: str, max_bytes: int) -> str:
    value = str(value)
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def discover_ready_batches(data_root: Path, registry: list[dict]) -> list[str]:
    registered = {record["batch_name"] for record in registry}
    batches = []
    if not data_root.exists():
        return batches

    for batch_dir in sorted(data_root.iterdir(), key=lambda p: p.name):
        if not batch_dir.is_dir() or batch_dir.name in registered:
            continue
        required = ["passages.jsonl", "vecs_l12.npy", "vecs_l10.npy"]
        if all((batch_dir / name).exists() for name in required):
            batches.append(batch_dir.name)
    return batches


def validate_batch(batch_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    passages_path = batch_dir / "passages.jsonl"
    vec_l12_path = batch_dir / "vecs_l12.npy"
    vec_l10_path = batch_dir / "vecs_l10.npy"

    if not passages_path.exists():
        raise FileNotFoundError(passages_path)
    if not vec_l12_path.exists():
        raise FileNotFoundError(vec_l12_path)
    if not vec_l10_path.exists():
        raise FileNotFoundError(vec_l10_path)

    passages = read_jsonl(passages_path)
    vecs_l12 = np.load(vec_l12_path, mmap_mode="r")
    vecs_l10 = np.load(vec_l10_path, mmap_mode="r")

    expected = (len(passages), DIM)
    if vecs_l12.shape != expected or vecs_l10.shape != expected:
        raise RuntimeError(
            f"Shape mismatch for {batch_dir.name}: "
            f"passages={len(passages)}, L12={vecs_l12.shape}, L10={vecs_l10.shape}"
        )
    if vecs_l12.dtype != np.float32 or vecs_l10.dtype != np.float32:
        raise RuntimeError(
            f"Vector dtype must be float32: L12={vecs_l12.dtype}, L10={vecs_l10.dtype}"
        )

    return passages, vecs_l12, vecs_l10


def upload_batch(
    client: MilvusClient,
    collection: str,
    data_root: Path,
    registry_path: Path,
    registry: list[dict],
    batch_name: str,
    source: str,
    upload_batch_size: int,
    sleep_between: float,
) -> None:
    if batch_name in {record["batch_name"] for record in registry}:
        print(f"[SKIP] {batch_name} already exists in registry.", flush=True)
        return

    batch_dir = data_root / batch_name
    passages, vecs_l12, vecs_l10 = validate_batch(batch_dir)
    n_docs = len(passages)
    id_start = next_id_start(registry)
    id_end = id_start + n_docs - 1
    checkpoint_file = Path("data") / f"upload_checkpoint_{batch_name}.txt"

    start_upload_batch = 0
    if checkpoint_file.exists():
        value = checkpoint_file.read_text(encoding="utf-8").strip()
        start_upload_batch = int(value) if value else 0
        print(f"[RESUME] {batch_name}: starting at upload batch {start_upload_batch}", flush=True)

    n_upload_batches = (n_docs + upload_batch_size - 1) // upload_batch_size
    print(f"Batch      : {batch_name}", flush=True)
    print(f"Docs       : {n_docs}", flush=True)
    print(f"ID range   : {id_start} -> {id_end}", flush=True)
    print(f"Upload     : {n_upload_batches} batches x {upload_batch_size}", flush=True)

    for batch_idx in range(start_upload_batch, n_upload_batches):
        start = batch_idx * upload_batch_size
        end = min(start + upload_batch_size, n_docs)
        rows = []

        for i in range(start, end):
            passage = passages[i]
            rows.append(
                {
                    "id": id_start + i,
                    "doc_id": truncate_varchar(passage["doc_id"], 64),
                    "title": truncate_varchar(passage.get("title", ""), 512),
                    "content": truncate_varchar(passage["content"], 2000),
                    "vec_l12": vecs_l12[i].tolist(),
                    "vec_l10": vecs_l10[i].tolist(),
                }
            )

        result = client.insert(collection_name=collection, data=rows)
        inserted = result.get("insert_count", len(rows))
        print(
            f"{batch_name} | upload {batch_idx + 1}/{n_upload_batches} | "
            f"docs {start}-{end - 1} | inserted={inserted}",
            flush=True,
        )
        checkpoint_file.write_text(str(batch_idx + 1), encoding="utf-8")
        time.sleep(sleep_between)

    print(f"Flushing after {batch_name}...", flush=True)
    client.flush(collection)

    record = {
        "batch_name": batch_name,
        "id_start": id_start,
        "id_end": id_end,
        "n_docs": n_docs,
        "source": source,
        "added_at": datetime.date.today().isoformat(),
        "artifacts": {
            "passages": str((batch_dir / "passages.jsonl").as_posix()),
            "vec_l12": str((batch_dir / "vecs_l12.npy").as_posix()),
            "vec_l10": str((batch_dir / "vecs_l10.npy").as_posix()),
        },
    }
    append_registry(registry_path, record)
    registry.append(record)

    if checkpoint_file.exists():
        checkpoint_file.unlink()

    stats = client.get_collection_stats(collection)
    print(f"[DONE] {batch_name}; collection stats: {stats}", flush=True)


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
        local_port: int,
        remote_host: str,
        remote_port: int,
        password_env: str,
    ) -> None:
        self.ssh_host = ssh_host
        self.ssh_user = ssh_user
        self.local_port = local_port
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.password_env = password_env
        self.client = None
        self.server = None

    def __enter__(self):
        import paramiko

        password = os.environ.get(self.password_env)
        if not password:
            password = getpass.getpass(f"Password for {self.ssh_user}@{self.ssh_host}: ")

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
            password=password,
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
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        print("SSH tunnel is ready.", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.client is not None:
            self.client.close()


def run_upload(args, uri: str) -> None:
    data_root = Path(args.data_root)
    registry_path = Path(args.registry)
    registry = load_registry(registry_path)

    batch_names = args.batches
    if not batch_names:
        batch_names = discover_ready_batches(data_root, registry)

    if not batch_names:
        print("No ready, unregistered batches found.", flush=True)
        return

    print(f"Milvus URI : {uri}", flush=True)
    print(f"Collection : {args.collection}", flush=True)
    print(f"Batches    : {batch_names}", flush=True)

    client = MilvusClient(uri=uri, timeout=args.timeout)
    if not client.has_collection(args.collection):
        raise RuntimeError(f"Collection does not exist: {args.collection}")
    client.load_collection(args.collection)

    for batch_name in batch_names:
        upload_batch(
            client=client,
            collection=args.collection,
            data_root=data_root,
            registry_path=registry_path,
            registry=registry,
            batch_name=batch_name,
            source=args.source,
            upload_batch_size=args.upload_batch_size,
            sleep_between=args.sleep_between,
        )

    print("All requested batches uploaded.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload prepared local dual-exit embedding batches into an existing Milvus collection."
    )
    parser.add_argument("--uri", default=DEFAULT_URI)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--batches", nargs="*", help="Batch directory names. Default: all ready unregistered batches.")
    parser.add_argument("--source", default="BeIR/nq")
    parser.add_argument("--upload-batch-size", type=int, default=200)
    parser.add_argument("--sleep-between", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=60)

    parser.add_argument("--ssh-tunnel", action="store_true")
    parser.add_argument("--ssh-host", default="43.136.72.230")
    parser.add_argument("--ssh-user", default="ubuntu")
    parser.add_argument("--ssh-password-env", default="MILVUS_SSH_PASSWORD")
    parser.add_argument("--ssh-local-port", type=int, default=19531)
    parser.add_argument("--ssh-remote-host", default="127.0.0.1")
    parser.add_argument("--ssh-remote-port", type=int, default=19530)
    args = parser.parse_args()

    if args.ssh_tunnel:
        uri = f"http://127.0.0.1:{args.ssh_local_port}"
        with SSHTunnel(
            ssh_host=args.ssh_host,
            ssh_user=args.ssh_user,
            local_port=args.ssh_local_port,
            remote_host=args.ssh_remote_host,
            remote_port=args.ssh_remote_port,
            password_env=args.ssh_password_env,
        ):
            run_upload(args, uri)
    else:
        run_upload(args, args.uri)


if __name__ == "__main__":
    main()
