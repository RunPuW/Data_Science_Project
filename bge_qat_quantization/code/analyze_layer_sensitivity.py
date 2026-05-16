"""BGE QAT: Layer Sensitivity Analysis

This script loads a trained QAT model and performs a sensitivity analysis
by enabling fake quantization on only one layer at a time, keeping all other
layers in BF16. It helps determine if quantization error is localized or distributed.
"""
import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import FakeQuantize
from transformers import AutoModel, AutoTokenizer

from qat_bge_v4 import (
    TRTQATLinear,
    build_autocast,
    encode_texts,
    make_trt_qconfig,
    replace_linear_with_trt_qat,
)

def set_fake_quant(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            if enabled:
                module.enable_fake_quant()
                module.disable_observer() # Always disable observer during eval
            else:
                module.disable_fake_quant()

def set_single_layer_quant(model: nn.Module, target_layer_idx: int) -> None:
    """Enables fake quant only for the specified layer index, disables for all others."""
    # First disable everywhere
    set_fake_quant(model, False)
    
    # Then enable only for target layer
    # BERT layers are usually named: encoder.layer.0, encoder.layer.1, etc.
    # We find the target layer and enable fake quant for its TRTQATLinear modules.
    layer_name_pattern = re.compile(rf"encoder\.layer\.{target_layer_idx}\.")
    
    for name, module in model.named_modules():
        if isinstance(module, TRTQATLinear) and layer_name_pattern.search(name):
            module.input_fake_quant.enable_fake_quant()
            module.input_fake_quant.disable_observer()
            module.weight_fake_quant.enable_fake_quant()
            module.weight_fake_quant.disable_observer()


def evaluate_cosine(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer,
    holdout_file: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    student.eval()
    autocast_ctx = build_autocast(args, device)
    
    queries = []
    docs = []
    with open(holdout_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            queries.append(data["text"])
            docs.append(data["positive"])
    
    total_cosine = 0.0
    batch_size = 32
    count = 0
    
    for i in range(0, len(queries), batch_size):
        q_batch = [args.query_prefix + q for q in queries[i:i+batch_size]]
        with autocast_ctx, torch.no_grad():
            q_student = encode_texts(student, tokenizer, q_batch, device, args.max_seq_length, args.pooling, True)
            q_teacher = encode_texts(teacher, tokenizer, q_batch, device, args.max_seq_length, args.pooling, True)
            cosine = F.cosine_similarity(q_student, q_teacher, dim=-1).sum().item()
            total_cosine += cosine
            count += len(q_batch)
            
    mean_cosine = total_cosine / count
    return mean_cosine


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(r"F:\models\bge\bge-base-en-v1.5-qat-v4-anchor-1000"))
    parser.add_argument("--holdout-jsonl", type=Path, default=Path(r"F:\bge_qat\data\v4_mini_g7_holdout.jsonl"))
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--query-prefix", default="Represent this sentence for searching relevant passages: ")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)

    print("Loading teacher...")
    teacher = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
    
    print("Loading student...")
    student = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device)
    qconfig = make_trt_qconfig()
    replace_linear_with_trt_qat(student, qconfig)
    
    # Load trained weights
    from safetensors.torch import load_file
    state = load_file(str(args.checkpoint_dir / "model.safetensors"))
    student.load_state_dict(state, strict=False)
    student.eval()

    print("\n--- Starting Layer Sensitivity Analysis ---")
    
    # Baseline 1: All layers FP16
    set_fake_quant(student, False)
    all_fp16_cosine = evaluate_cosine(student, teacher, tokenizer, args.holdout_jsonl, device, args)
    print(f"Baseline (All BF16/FP16): {all_fp16_cosine:.5f}")
    
    # Baseline 2: All layers INT8
    set_fake_quant(student, True)
    for module in student.modules():
        if isinstance(module, FakeQuantize):
            module.disable_observer()
    all_int8_cosine = evaluate_cosine(student, teacher, tokenizer, args.holdout_jsonl, device, args)
    print(f"Baseline (All INT8):     {all_int8_cosine:.5f}")
    
    print("\nEvaluating Individual Layers (1 Layer INT8, 11 Layers BF16/FP16):")
    results = {}
    for layer_idx in range(12):
        set_single_layer_quant(student, layer_idx)
        cosine = evaluate_cosine(student, teacher, tokenizer, args.holdout_jsonl, device, args)
        drop = all_fp16_cosine - cosine
        results[layer_idx] = cosine
        print(f"Layer {layer_idx:>2d} INT8: {cosine:.5f} (Drop from BF16: {drop:.5f})")

    # Let's also do a cumulative drop or reverse drop (All INT8 except 1 layer BF16)
    print("\nEvaluating Leave-One-Out (11 Layers INT8, 1 Layer BF16/FP16):")
    for layer_idx in range(12):
        set_fake_quant(student, True)
        layer_name_pattern = re.compile(rf"encoder\.layer\.{layer_idx}\.")
        for name, module in student.named_modules():
            if isinstance(module, TRTQATLinear) and layer_name_pattern.search(name):
                module.input_fake_quant.disable_fake_quant()
                module.weight_fake_quant.disable_fake_quant()
        cosine = evaluate_cosine(student, teacher, tokenizer, args.holdout_jsonl, device, args)
        gain = cosine - all_int8_cosine
        print(f"Layer {layer_idx:>2d} BF16: {cosine:.5f} (Gain over All INT8: {gain:.5f})")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
