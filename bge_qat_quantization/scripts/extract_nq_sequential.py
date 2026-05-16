import argparse
import json
import os
from pathlib import Path


os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pyarrow as pa
import pyarrow.ipc as ipc


DEFAULT_BATCH_NAME = "nq_extra_30k_seq_v1"
DEFAULT_ARROW_DIR = Path(
    r"E:\AI_Cache\huggingface\datasets\BeIR___nq\corpus\0.0.0"
    r"\b7253e6c379163d024ddb1d6948152a91a2e3b46"
)


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def collect_used_doc_ids() -> set[str]:
    used = set()

    for record in read_jsonl(Path("data/nq_passages_20k.jsonl")) or []:
        used.add(str(record["doc_id"]))

    encoded_root = Path("data/encoded_batches")
    if encoded_root.exists():
        for passages_path in encoded_root.glob("*/passages.jsonl"):
            for record in read_jsonl(passages_path) or []:
                used.add(str(record["doc_id"]))

    return used


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract new BEIR NQ passages sequentially from local cache.")
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--batch-name", default=DEFAULT_BATCH_NAME)
    parser.add_argument("--arrow-dir", default=str(DEFAULT_ARROW_DIR))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path("data/encoded_batches") / args.batch_name
    out_path = out_dir / "passages.jsonl"
    if out_path.exists() and not args.overwrite:
        print(f"[SKIP] {out_path} already exists. Use --overwrite to regenerate.", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    used_doc_ids = collect_used_doc_ids()
    print(f"Used doc_ids loaded: {len(used_doc_ids)}", flush=True)

    arrow_dir = Path(args.arrow_dir)
    arrow_files = sorted(arrow_dir.glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No .arrow files found in {arrow_dir}")

    print("Reading cached BEIR NQ Arrow shards directly...", flush=True)
    for path in arrow_files:
        print(f"  {path.name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)

    written = 0
    seen = 0
    with out_path.open("w", encoding="utf-8") as f:
        for arrow_path in arrow_files:
            with pa.memory_map(str(arrow_path), "r") as source:
                reader = ipc.open_stream(source)
                for batch in reader:
                    for item in batch.to_pylist():
                        doc_id = str(item["_id"])
                        if doc_id in used_doc_ids:
                            seen += 1
                            continue

                        content = (item.get("title", "") + " " + item["text"]).strip()
                        record = {
                            "source_index": seen,
                            "doc_id": doc_id,
                            "title": item.get("title", ""),
                            "content": content,
                        }
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written += 1
                        seen += 1

                        if written % 5000 == 0:
                            print(f"Wrote {written}/{args.sample_size} passages...", flush=True)
                        if written >= args.sample_size:
                            break
                    if written >= args.sample_size:
                        break
            if written >= args.sample_size:
                break

    if written != args.sample_size:
        raise RuntimeError(f"Only wrote {written}; requested {args.sample_size}.")

    print(f"Saved {written} passages to {out_path}", flush=True)


if __name__ == "__main__":
    main()
