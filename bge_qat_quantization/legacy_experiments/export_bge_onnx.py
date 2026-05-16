from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class BgeLastHiddenState(nn.Module):
    def __init__(self, model_dir: Path) -> None:
        super().__init__()
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a BGE AutoModel to ONNX.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = BgeLastHiddenState(args.model_dir).eval()

    texts = ["hello world"] * args.batch_size
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=args.seq_len,
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask", "token_type_ids"]
    inputs = tuple(encoded[name] for name in input_names)

    with torch.inference_mode():
        torch.onnx.export(
            model,
            inputs,
            str(args.output),
            input_names=input_names,
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            },
            opset_version=args.opset,
            do_constant_folding=True,
        )

    print(f"Exported ONNX: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
