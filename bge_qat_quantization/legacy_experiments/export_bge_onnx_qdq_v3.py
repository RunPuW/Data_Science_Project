"""Export BGE QAT v2/v3 checkpoints to ONNX QDQ for TensorRT INT8.

This exporter is explicit about experiment identity:
  * qat-version=v2 is a v2-fix preflight/export, not a v3 result.
  * qat-version=v3 exports the approved v3 model.

Default behavior follows the approved P0/P2 fix:
  * do_constant_folding=True
  * optional onnxsim pass via --simplify
  * no base-model export unless --export-base is explicitly passed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import FakeQuantize
from transformers import AutoModel, AutoTokenizer


DEFAULT_BASE_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5")
DEFAULT_V3_MODEL = Path(r"F:\models\bge\bge-base-en-v1.5-qat-v3-int8")
DEFAULT_V3_OUTPUT = DEFAULT_V3_MODEL / "onnx" / "model_qdq_folded.onnx"


class BGEEmbeddingWrapper(nn.Module):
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
        return F.normalize(hidden[:, 0], p=2, dim=-1)


def disable_observer(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            module.disable_observer()


def enable_fake_quant(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            module.enable_fake_quant()


def load_qat_model(args: argparse.Namespace) -> nn.Module:
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True)

    if args.qat_version == "v2":
        from qat_bge_v2 import make_trt_qconfig, replace_linear_with_trt_qat

        qconfig = make_trt_qconfig()
        replaced = replace_linear_with_trt_qat(model, qconfig)
        print(f"Re-applied v2 TRTQATLinear modules: {len(replaced)}")
    elif args.qat_version == "v3":
        from qat_bge_v3 import make_trt_qconfig, replace_linear_with_v3_qat, set_qat_phase

        qconfig = make_trt_qconfig()
        replaced = replace_linear_with_v3_qat(model, qconfig)
        set_qat_phase(model, 3)
        print(f"Re-applied v3 V3QATLinear modules: {len(replaced)}")
    else:
        raise ValueError(args.qat_version)

    ckpt_path = args.model_dir / "model.safetensors"
    if ckpt_path.exists():
        from safetensors.torch import load_file

        state = load_file(str(ckpt_path))
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded QAT checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print(f"WARNING: checkpoint not found: {ckpt_path}")

    disable_observer(model)
    enable_fake_quant(model)
    model.eval()
    return model


def validate_qdq_nodes(onnx_path: Path) -> dict[str, Any]:
    import onnx

    model = onnx.load(str(onnx_path))
    node_types = [node.op_type for node in model.graph.node]
    q_count = node_types.count("QuantizeLinear")
    dq_count = node_types.count("DequantizeLinear")
    unique_ops = sorted(set(node_types))
    report = {
        "onnx_path": str(onnx_path),
        "total_nodes": len(node_types),
        "quantize_linear": q_count,
        "dequantize_linear": dq_count,
        "unique_ops": unique_ops,
        "qdq_pass": q_count > 0 and dq_count > 0,
    }
    if not report["qdq_pass"]:
        raise RuntimeError(f"QDQ validation failed: {report}")
    print(
        "ONNX QDQ validation: "
        f"Q={q_count}, DQ={dq_count}, total_nodes={len(node_types)}"
    )
    return report


def simplify_onnx(onnx_path: Path) -> Path:
    try:
        import onnx
        from onnxsim import simplify
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "onnxsim is not available. Install onnxsim or rerun without --simplify."
        ) from exc

    model = onnx.load(str(onnx_path))
    simplified, ok = simplify(model)
    if not ok:
        raise RuntimeError("onnxsim simplification check failed.")
    simplified_path = onnx_path.with_name(onnx_path.stem + "_sim.onnx")
    onnx.save(simplified, str(simplified_path))
    print(f"Simplified ONNX saved: {simplified_path}")
    return simplified_path


def export_model(model: nn.Module, tokenizer: Any, args: argparse.Namespace, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    wrapper = BGEEmbeddingWrapper(model).eval()

    encoded = tokenizer(
        ["hello world"] * args.batch_size,
        padding="max_length",
        truncation=True,
        max_length=args.seq_len,
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask", "token_type_ids"]
    inputs = tuple(encoded[name] for name in input_names)
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "token_type_ids": {0: "batch_size", 1: "sequence_length"},
        "embedding": {0: "batch_size"},
    }

    print(
        f"Exporting {args.qat_version} QDQ ONNX: {output} "
        f"(constant_folding={not args.no_constant_folding})"
    )
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            inputs,
            str(output),
            input_names=input_names,
            output_names=["embedding"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            dynamo=False,
            do_constant_folding=not args.no_constant_folding,
        )
    print(f"Exported: {output} ({output.stat().st_size / 1e6:.1f} MB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export BGE QAT v2/v3 ONNX QDQ.")
    parser.add_argument("--qat-version", choices=("v2", "v3"), default="v3")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_V3_MODEL)
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_V3_OUTPUT)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-constant-folding", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    parser.add_argument("--export-base", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model = load_qat_model(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)

    export_model(model, tokenizer, args, args.output)
    final_output = args.output
    if args.simplify:
        final_output = simplify_onnx(args.output)

    report = {
        "experiment": f"{args.qat_version}_qdq_export",
        "model_dir": str(args.model_dir),
        "constant_folding": not args.no_constant_folding,
        "simplified": args.simplify,
        "output": str(final_output),
        "qdq": validate_qdq_nodes(final_output),
    }

    if args.export_base:
        base_model = AutoModel.from_pretrained(args.base_model_dir, local_files_only=True).eval()
        base_tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir, local_files_only=True)
        base_output = args.output.parent / "model_base_fp16.onnx"
        original_version = args.qat_version
        args.qat_version = "base_fp16"
        export_model(base_model, base_tokenizer, args, base_output)
        args.qat_version = original_version
        report["base_export"] = str(base_output)

    report_json = args.report_json or final_output.with_suffix(".report.json")
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved export report: {report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
