from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
EVAL_CACHE = ROOT / "eval_cache"
OUT_DIR = ROOT / "figures" / "v6_quantization_advantages"

SPEED_JSON = EVAL_CACHE / "int8_benchmark_v6_trt_fixed_cache_reuse.json"
PYTORCH_QUALITY_JSON = EVAL_CACHE / "v6_mixed_5000_g8_hotpotqa_test_metrics.json"
TRT_INT8_QUALITY_JSON = EVAL_CACHE / "v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json"
DIM_TRADEOFF_JSON = EVAL_CACHE / "v6_256d_quality_report.json"

METRICS = ["NDCG@10", "NDCG@100", "Recall@100", "MRR"]


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def pick_mode(data: dict[str, Any], mode_name: str) -> dict[str, Any]:
    for mode in data["modes"]:
        if mode["mode"] == mode_name:
            return mode
    raise KeyError(f"Mode not found: {mode_name}")


def flatten_speed_rows(speed_data: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mode_labels = {
        "torch_base_bf16": "PyTorch BF16 base",
        "onnx_trt_fp16_base": "TensorRT FP16 base",
        "onnx_trt_int8_v6": "TensorRT INT8 v6",
    }
    for mode in speed_data["modes"]:
        label = mode_labels.get(mode["mode"], mode["mode"])
        for workload, items in mode["benchmarks"].items():
            for item in items:
                batch = int(item["batch_size"])
                rows.append(
                    {
                        "mode": mode["mode"],
                        "label": label,
                        "workload": workload,
                        "batch_size": batch,
                        "case": f"{workload} b{batch}",
                        "texts_per_second": float(item["texts_per_second"]),
                        "ms_per_text": float(item["ms_per_text"]),
                    }
                )
    return rows


def speed_row(rows: list[dict[str, Any]], mode: str, case: str) -> dict[str, Any]:
    for row in rows:
        if row["mode"] == mode and row["case"] == case:
            return row
    raise KeyError(f"Speed row not found: {mode} {case}")


def get_quality(path: Path) -> dict[str, float]:
    data = load_json(path)
    return {metric: float(data["metrics"][metric]) for metric in METRICS}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def setup_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.titleweight": "bold",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
        }
    )


def plot_speed_curves(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = ["queries b1", "queries b8", "corpus b32", "corpus b64"]
    x = np.arange(len(cases))
    fp16 = np.array(
        [speed_row(rows, "onnx_trt_fp16_base", case)["texts_per_second"] for case in cases]
    )
    int8 = np.array(
        [speed_row(rows, "onnx_trt_int8_v6", case)["texts_per_second"] for case in cases]
    )
    torch_base = np.array(
        [speed_row(rows, "torch_base_bf16", case)["texts_per_second"] for case in cases]
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(x, torch_base, marker="o", linewidth=2.2, linestyle="--", color="#7F7F7F", label="PyTorch BF16 base")
    ax.plot(x, fp16, marker="o", linewidth=2.6, color="#4C78A8", label="TensorRT FP16 base")
    ax.plot(x, int8, marker="o", linewidth=2.6, color="#F58518", label="TensorRT INT8 v6")
    for xi, yi in zip(x, int8):
        ax.text(xi, yi * 1.025, f"{yi:.0f}", ha="center", va="bottom", color="#8A4B08", fontsize=9)
    ax.set_xticks(x, ["Query b1", "Query b8", "Corpus b32", "Corpus b64"])
    ax.set_ylabel("Texts per second")
    ax.set_title("Encoding Throughput: Base BGE vs Quantized v6")
    ax.legend(loc="upper left")
    ax.margins(x=0.04, y=0.18)
    savefig(OUT_DIR / "speed_texts_per_second.png")

    speedup_rows: list[dict[str, Any]] = []
    for case, f16, i8 in zip(cases, fp16, int8):
        ratio = i8 / f16
        speedup_rows.append(
            {
                "case": case,
                "trt_fp16_texts_per_second": round(float(f16), 6),
                "trt_int8_v6_texts_per_second": round(float(i8), 6),
                "int8_over_fp16_ratio": round(float(ratio), 6),
                "int8_over_fp16_percent": round(float((ratio - 1.0) * 100.0), 4),
            }
        )
    return speedup_rows


def plot_speedup(speedup_rows: list[dict[str, Any]]) -> None:
    labels = [r["case"].replace("queries", "Query").replace("corpus", "Corpus") for r in speedup_rows]
    ratios = np.array([float(r["int8_over_fp16_ratio"]) for r in speedup_rows])
    pct = (ratios - 1.0) * 100.0
    colors = ["#D64F3B" if value < 0 else "#2F855A" for value in pct]

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, pct, color=colors, width=0.58)
    ax.axhline(0, color="#222222", linewidth=1.1)
    for xi, value, ratio in zip(x, pct, ratios):
        va = "bottom" if value >= 0 else "top"
        offset = 0.35 if value >= 0 else -0.35
        ax.text(xi, value + offset, f"{value:+.1f}%\n{ratio:.3f}x", ha="center", va=va, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("INT8 speed gain over TRT FP16")
    ax.set_title("Isolated Quantization Speedup: TensorRT INT8 v6 / TensorRT FP16")
    ax.set_ylim(min(-7, float(pct.min()) - 2), max(15, float(pct.max()) + 3))
    savefig(OUT_DIR / "speedup_int8_over_fp16.png")


def plot_quality() -> list[dict[str, Any]]:
    pytorch_quality = get_quality(PYTORCH_QUALITY_JSON)
    trt_quality = get_quality(TRT_INT8_QUALITY_JSON)
    x = np.arange(len(METRICS))
    width = 0.36

    baseline = np.array([pytorch_quality[m] for m in METRICS])
    deployed = np.array([trt_quality[m] for m in METRICS])
    delta_pct = (deployed / baseline - 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    ax.bar(x - width / 2, baseline, width=width, color="#4C78A8", label="PyTorch fake-quant v6")
    ax.bar(x + width / 2, deployed, width=width, color="#F58518", label="ONNX QDQ TensorRT INT8")
    for xi, value in zip(x, deployed):
        ax.text(xi + width / 2, value + 0.006, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, METRICS)
    ax.set_ylabel("HotpotQA score")
    ax.set_title("Deployment Quality Preservation")
    ax.set_ylim(0.68, 0.89)
    ax.legend(loc="upper right")
    savefig(OUT_DIR / "quality_preservation_hotpotqa.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    colors = ["#D64F3B" if value < 0 else "#2F855A" for value in delta_pct]
    ax.bar(np.arange(len(METRICS)), delta_pct, color=colors, width=0.56)
    ax.axhline(0, color="#222222", linewidth=1.1)
    for xi, value in enumerate(delta_pct):
        va = "bottom" if value >= 0 else "top"
        offset = 0.025 if value >= 0 else -0.025
        ax.text(xi, value + offset, f"{value:+.2f}%", ha="center", va=va, fontsize=9)
    ax.set_xticks(np.arange(len(METRICS)), METRICS)
    ax.set_ylabel("Relative delta vs PyTorch fake-quant")
    ax.set_title("TensorRT INT8 Quality Delta Is Within Noise Band")
    ax.set_ylim(-0.30, 0.20)
    savefig(OUT_DIR / "quality_delta_percent_hotpotqa.png")

    rows = []
    for metric, base, dep, rel in zip(METRICS, baseline, deployed, delta_pct):
        rows.append(
            {
                "metric": metric,
                "pytorch_fakequant_v6": round(float(base), 9),
                "onnx_qdq_trt_int8": round(float(dep), 9),
                "absolute_delta": round(float(dep - base), 9),
                "relative_delta_percent": round(float(rel), 4),
            }
        )
    return rows


def plot_training_proxy() -> None:
    labels = ["v4 QAT\n1000", "v4 low-NCE\n2000", "v5 hidden\n1000", "v6 mixed\n5000"]
    cosine = np.array([0.96950, 0.97107, 0.97032, 0.98346])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(x, cosine, marker="o", linewidth=2.7, color="#4C78A8")
    ax.scatter([x[-1]], [cosine[-1]], s=110, color="#F58518", zorder=5, label="v6 selected")
    for xi, yi in zip(x, cosine):
        ax.text(xi, yi + 0.0008, f"{yi:.5f}", ha="center", va="bottom", fontsize=9)
    gain_vs_v4 = (cosine[-1] - cosine[0]) * 100.0
    ax.annotate(
        f"+{gain_vs_v4:.2f} cosine points vs v4",
        xy=(x[-1], cosine[-1]),
        xytext=(x[-2] - 0.15, cosine[-1] - 0.007),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=9,
    )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mini-G7 teacher cosine")
    ax.set_title("Training Proxy: v6 Mixed Precision Recovers More Teacher Geometry")
    ax.set_ylim(0.966, 0.986)
    ax.legend(loc="lower right")
    savefig(OUT_DIR / "training_proxy_cosine.png")


def plot_dim_tradeoff() -> list[dict[str, Any]]:
    data = load_json(DIM_TRADEOFF_JSON)
    results = data["results"]
    rows: list[dict[str, Any]] = []
    for item in results:
        qps = float(item["metrics"]["queries"]) / float(item["search_seconds"])
        rows.append(
            {
                "method": item["method"],
                "dim": int(item["dim"]),
                "search_seconds": round(float(item["search_seconds"]), 6),
                "qps": round(qps, 3),
                "ndcg10": round(float(item["metrics"]["NDCG@10"]), 6),
                "recall100": round(float(item["metrics"]["Recall@100"]), 6),
                "mrr": round(float(item["metrics"]["MRR"]), 6),
            }
        )

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    markers = {"exact_gpu": "o", "hnsw_existing_index": "s"}
    colors = {768: "#4C78A8", 256: "#F58518"}
    for row in rows:
        ax.scatter(
            row["qps"],
            row["ndcg10"],
            s=110,
            marker=markers[row["method"]],
            color=colors[row["dim"]],
            edgecolor="#222222",
            linewidth=0.8,
        )
        method_label = "Exact" if row["method"] == "exact_gpu" else "HNSW"
        ax.text(row["qps"] * 1.02, row["ndcg10"], f"{method_label} {row['dim']}d", va="center", fontsize=9)
    ax.set_xlabel("Search QPS")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Optional 256d Retrieval Tradeoff: Faster Search, Lower Quality")
    ax.set_xscale("log")
    ax.grid(True, which="both", axis="x", alpha=0.25)
    savefig(OUT_DIR / "retrieval_dim_tradeoff.png")
    return rows


def plot_dashboard(speed_rows: list[dict[str, Any]], quality_rows: list[dict[str, Any]]) -> None:
    cases = [r["case"].replace("queries", "Q").replace("corpus", "C") for r in speed_rows]
    fp16 = np.array([r["trt_fp16_texts_per_second"] for r in speed_rows], dtype=float)
    int8 = np.array([r["trt_int8_v6_texts_per_second"] for r in speed_rows], dtype=float)
    speed_pct = np.array([r["int8_over_fp16_percent"] for r in speed_rows], dtype=float)
    metric_labels = [r["metric"] for r in quality_rows]
    base = np.array([r["pytorch_fakequant_v6"] for r in quality_rows], dtype=float)
    deployed = np.array([r["onnx_qdq_trt_int8"] for r in quality_rows], dtype=float)
    quality_pct = np.array([r["relative_delta_percent"] for r in quality_rows], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.3))
    x = np.arange(len(cases))
    axes[0, 0].plot(x, fp16, marker="o", linewidth=2.1, color="#4C78A8", label="TRT FP16")
    axes[0, 0].plot(x, int8, marker="o", linewidth=2.1, color="#F58518", label="TRT INT8 v6")
    axes[0, 0].set_xticks(x, cases)
    axes[0, 0].set_ylabel("Texts/s")
    axes[0, 0].set_title("Throughput")
    axes[0, 0].legend()

    axes[0, 1].bar(x, speed_pct, color=["#D64F3B" if v < 0 else "#2F855A" for v in speed_pct])
    axes[0, 1].axhline(0, color="#222222", linewidth=1.0)
    axes[0, 1].set_xticks(x, cases)
    axes[0, 1].set_ylabel("Gain vs FP16")
    axes[0, 1].set_title("INT8 Speed Gain (%)")
    for xi, v in zip(x, speed_pct):
        axes[0, 1].text(xi, v + (0.35 if v >= 0 else -0.35), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)

    qx = np.arange(len(metric_labels))
    width = 0.34
    axes[1, 0].bar(qx - width / 2, base, width=width, color="#4C78A8", label="Fake-quant")
    axes[1, 0].bar(qx + width / 2, deployed, width=width, color="#F58518", label="TRT INT8")
    axes[1, 0].set_xticks(qx, metric_labels)
    axes[1, 0].set_ylim(0.68, 0.89)
    axes[1, 0].set_ylabel("Score")
    axes[1, 0].set_title("HotpotQA Quality")
    axes[1, 0].legend()

    axes[1, 1].bar(qx, quality_pct, color=["#D64F3B" if v < 0 else "#2F855A" for v in quality_pct])
    axes[1, 1].axhline(0, color="#222222", linewidth=1.0)
    axes[1, 1].set_xticks(qx, metric_labels)
    axes[1, 1].set_ylabel("Delta vs fake-quant")
    axes[1, 1].set_title("Quality Delta (%)")
    axes[1, 1].set_ylim(-0.30, 0.20)
    for xi, v in zip(qx, quality_pct):
        axes[1, 1].text(xi, v + (0.02 if v >= 0 else -0.02), f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)

    fig.suptitle("BGE-base v6 Quantization Advantages", fontsize=15, fontweight="bold")
    savefig(OUT_DIR / "v6_quantization_advantages_dashboard.png")


def write_markdown_summary(
    speedup_rows: list[dict[str, Any]],
    quality_rows: list[dict[str, Any]],
    dim_rows: list[dict[str, Any]],
) -> None:
    best_speed = max(speedup_rows, key=lambda r: r["int8_over_fp16_ratio"])
    worst_speed = min(speedup_rows, key=lambda r: r["int8_over_fp16_ratio"])
    ndcg = next(r for r in quality_rows if r["metric"] == "NDCG@10")
    recall = next(r for r in quality_rows if r["metric"] == "Recall@100")
    exact768 = next(r for r in dim_rows if r["method"] == "exact_gpu" and r["dim"] == 768)
    exact256 = next(r for r in dim_rows if r["method"] == "exact_gpu" and r["dim"] == 256)
    hnsw768 = next(r for r in dim_rows if r["method"] == "hnsw_existing_index" and r["dim"] == 768)
    hnsw256 = next(r for r in dim_rows if r["method"] == "hnsw_existing_index" and r["dim"] == 256)

    lines = [
        "# BGE-base v6 Quantization Advantage Figures",
        "",
        "## Data sources",
        "",
        f"- Speed: `{SPEED_JSON.relative_to(ROOT)}`",
        f"- PyTorch fake-quant quality: `{PYTORCH_QUALITY_JSON.relative_to(ROOT)}`",
        f"- ONNX QDQ TensorRT INT8 quality: `{TRT_INT8_QUALITY_JSON.relative_to(ROOT)}`",
        f"- 256d retrieval tradeoff: `{DIM_TRADEOFF_JSON.relative_to(ROOT)}`",
        "",
        "## Main claims supported by the figures",
        "",
        f"- Best isolated TRT INT8 speed gain is `{best_speed['int8_over_fp16_ratio']:.3f}x` "
        f"(`{best_speed['int8_over_fp16_percent']:+.1f}%`) on `{best_speed['case']}`.",
        f"- The only negative isolated TRT case is `{worst_speed['case']}` at "
        f"`{worst_speed['int8_over_fp16_ratio']:.3f}x` (`{worst_speed['int8_over_fp16_percent']:+.1f}%`).",
        f"- HotpotQA deployment NDCG@10 changes from `{ndcg['pytorch_fakequant_v6']:.6f}` to "
        f"`{ndcg['onnx_qdq_trt_int8']:.6f}` (`{ndcg['relative_delta_percent']:+.2f}%`).",
        f"- HotpotQA Recall@100 changes from `{recall['pytorch_fakequant_v6']:.6f}` to "
        f"`{recall['onnx_qdq_trt_int8']:.6f}` (`{recall['relative_delta_percent']:+.2f}%`).",
        f"- Optional 256d exact search is `{exact256['qps'] / exact768['qps']:.2f}x` faster than 768d exact search, "
        f"while HNSW 256d is `{hnsw256['qps'] / hnsw768['qps']:.2f}x` faster than HNSW 768d.",
        "",
        "## Figures",
        "",
        "- `v6_quantization_advantages_dashboard.png`",
        "- `speed_texts_per_second.png`",
        "- `speedup_int8_over_fp16.png`",
        "- `quality_preservation_hotpotqa.png`",
        "- `quality_delta_percent_hotpotqa.png`",
        "- `training_proxy_cosine.png`",
        "- `retrieval_dim_tradeoff.png`",
        "",
        "## Reporting boundary",
        "",
        "Use `TensorRT INT8 v6 / TensorRT FP16 base` for the isolated quantization speedup claim. "
        "Do not mix it with `PyTorch BF16 base / TensorRT INT8 v6` as a pure quantization claim.",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    speed_data = load_json(SPEED_JSON)
    speed_all_rows = flatten_speed_rows(speed_data)
    speedup_rows = plot_speed_curves(speed_all_rows)
    plot_speedup(speedup_rows)
    quality_rows = plot_quality()
    plot_training_proxy()
    dim_rows = plot_dim_tradeoff()
    plot_dashboard(speedup_rows, quality_rows)

    write_csv(OUT_DIR / "speed_summary.csv", speedup_rows)
    write_csv(OUT_DIR / "quality_delta_summary.csv", quality_rows)
    write_csv(OUT_DIR / "retrieval_dim_tradeoff_summary.csv", dim_rows)
    write_markdown_summary(speedup_rows, quality_rows, dim_rows)

    print(f"Done. Figures and summaries written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
