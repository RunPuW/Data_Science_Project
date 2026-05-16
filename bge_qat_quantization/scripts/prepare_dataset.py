import json
import os
import random

from datasets import load_dataset


SAMPLE_SIZE = 20000
SEED = 42
OUTPUT_PATH = "data/nq_passages_20k.jsonl"


def main() -> None:
    os.makedirs("data", exist_ok=True)

    print("Loading NQ corpus from BEIR via HuggingFace...")
    dataset = load_dataset("BeIR/nq", "corpus", split="corpus")

    print(f"Total corpus size: {len(dataset)}")

    random.seed(SEED)
    indices = random.sample(range(len(dataset)), SAMPLE_SIZE)
    sampled = dataset.select(indices)

    lengths = []
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for i, item in enumerate(sampled):
            content = (item.get("title", "") + " " + item["text"]).strip()
            record = {
                "id": i,
                "doc_id": item["_id"],
                "title": item.get("title", ""),
                "text": item["text"],
                "content": content,
            }
            lengths.append(len(content))
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {SAMPLE_SIZE} passages to {OUTPUT_PATH}")
    print(
        "Content length: "
        f"min={min(lengths)}, avg={sum(lengths) // len(lengths)}, max={max(lengths)}"
    )


if __name__ == "__main__":
    main()
