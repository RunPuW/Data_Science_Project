"""Export QAT v6 BGE model to ONNX with QDQ nodes for TensorRT INT8.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import FakeQuantize
from transformers import AutoModel, AutoTokenizer

from qat_bge_v6 import (
    TRTQATLinear,
    disable_observer,
    enable_fake_quant,
    make_trt_qconfig,
    replace_linear_with_trt_qat,
)


class BGEEmbeddingWrapper(nn.Module):
    """Wraps encoder to output only normalized CLS embedding.

    This produces a cleaner ONNX graph and avoids exporting unused
    HuggingFace output dict fields.
    """

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=False,
        )
        hidden = outputs[0]
        cls = hidden[:, 0]
        emb = F.normalize(cls, p=2, dim=-1)
        return emb


def validate_qdq_nodes(onnx_path: Path) -> int:
    """Check that ONNX model contains QuantizeLinear/DequantizeLinear nodes."""
    import onnx

    model = onnx.load(str(onnx_path))
    node_types = [n.op_type for n in model.graph.node]
    q_count = node_types.count("QuantizeLinear")
    dq_count = node_types.count("DequantizeLinear")
    total_nodes = len(node_types)

    print(f"\nONNX validation:")
    print(f"  Total nodes: {total_nodes}")
    print(f"  QuantizeLinear: {q_count}")
    print(f"  DequantizeLinear: {dq_count}")

    if q_count == 0:
        raise RuntimeError("No QuantizeLinear nodes found! QDQ export failed.")
    if dq_count == 0:
        raise RuntimeError("No DequantizeLinear nodes found! QDQ export failed.")

    # List unique op types for inspection.
    unique_ops = sorted(set(node_types))
    print(f"  Unique op types: {unique_ops}")

    return q_count


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export QAT v6 BGE to ONNX QDQ.")
    p.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000"),
    )
    p.add_argument(
        "--base-model-dir",
        type=Path,
        default=Path(r"F:\models\bge\bge-base-en-v1.5"),
        help="Original BGE model for fallback tokenizer / config.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000\onnx\model_qdq.onnx"),
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument(
        "--no-constant-folding",
        action="store_true",
        help="Disable ONNX constant folding. Default keeps folding on for TensorRT-friendly constant QDQ scales.",
    )
    p.add_argument(
        "--simplify",
        action="store_true",
        help="Also run onnxsim and save a *_sim.onnx graph next to the export.",
    )
    p.add_argument("--skip-validation", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading QAT model from: {args.model_dir}")

    # Load the saved QAT model.
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True)

    has_trt_qat = any(isinstance(m, TRTQATLinear) for m in model.modules())
    if not has_trt_qat:
        print("Re-applying TRTQATLinear replacement (HF loaded as nn.Linear)...")
        qconfig = make_trt_qconfig()
        replaced = replace_linear_with_trt_qat(model, qconfig)
        print(f"  Re-replaced {len(replaced)} modules.")

        # Try to load the FakeQuantize calibration state from checkpoint.
        ckpt_path = args.model_dir / "model.safetensors"
        if ckpt_path.exists():
            from safetensors.torch import load_file
            state = load_file(str(ckpt_path))
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"  Loaded checkpoint: {len(missing)} missing, {len(unexpected)} unexpected keys.")

    # Wrap for clean ONNX output.
    wrapper = BGEEmbeddingWrapper(model).eval()

    # Freeze observers, keep fake quant enabled — critical for correct export.
    disable_observer(wrapper)
    enable_fake_quant(wrapper)

    # Build dummy inputs.
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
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

    # Export.
    print(f"\nExporting ONNX to: {args.output}")
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            inputs,
            str(args.output),
            input_names=input_names,
            output_names=["embedding"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                "embedding": {0: "batch_size"},
            },
            opset_version=args.opset,
            dynamo=False,
            do_constant_folding=not args.no_constant_folding,
        )

    print(f"ONNX exported: {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")

    # Validate QDQ nodes.
    if not args.skip_validation:
        validate_qdq_nodes(args.output)

    if args.simplify:
        try:
            from onnxsim import simplify
            import onnx

            sim_output = args.output.with_name(f"{args.output.stem}_sim{args.output.suffix}")
            print(f"\nSimplifying ONNX to: {sim_output}")
            model = onnx.load(str(args.output))
            simplified, ok = simplify(model)
            if not ok:
                raise RuntimeError("onnxsim check failed")
            onnx.save(simplified, str(sim_output))
            print(f"Simplified ONNX exported: {sim_output} ({sim_output.stat().st_size / 1e6:.1f} MB)")
            if not args.skip_validation:
                validate_qdq_nodes(sim_output)
        except Exception as exc:
            raise RuntimeError(f"ONNX simplification failed: {exc}") from exc

    # Also export base model (without QDQ) for comparison.
    base_output = args.output.parent / "model_base.onnx"
    if not base_output.exists() and args.base_model_dir.exists():
        print(f"\nAlso exporting base model to: {base_output}")
        base_model = AutoModel.from_pretrained(args.base_model_dir, local_files_only=True)
        base_wrapper = BGEEmbeddingWrapper(base_model).eval()
        with torch.inference_mode():
            torch.onnx.export(
                base_wrapper,
                inputs,
                str(base_output),
                input_names=input_names,
                output_names=["embedding"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "sequence_length"},
                    "attention_mask": {0: "batch_size", 1: "sequence_length"},
                    "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                    "embedding": {0: "batch_size"},
                },
                opset_version=args.opset,
                dynamo=False,
                do_constant_folding=True,
            )
        print(f"Base ONNX exported: {base_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
