from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
EVAL_CACHE = ROOT / "eval_cache"
OUT_DIR = ROOT / "figures" / "v6_vs_original_bge"

SPEED_JSON = EVAL_CACHE / "int8_benchmark_v6_trt_fixed_cache_reuse.json"
V6_FAKEQUANT_JSON = EVAL_CACHE / "v6_mixed_5000_g8_hotpotqa_test_metrics.json"
V6_TRT_INT8_JSON = EVAL_CACHE / "v6_trt_int8_full_g8_seq512_hotpotqa_test_metrics.json"

# The project reports original BGE-base HotpotQA NDCG@10 at about 0.7043.
# See probe_l10_step0_step1_baseline_report.md and walkthrough.md.
# The full four-metric original-BGE JSON is not present in eval_cache, so
# this script only plots NDCG@10 for quality instead of inventing missing metrics.
ORIGINAL_BGE_NDCG10 = 0.7043

# User-provided full/all-layer INT8 QAT result. This is the "one-size-fits-all"
# quantization baseline that v6 was designed to avoid.
ALL_LAYER_INT8_NDCG10 = 0.666410


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_speed_rows(speed_data: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mode in speed_data["modes"]:
        for workload, items in mode["benchmarks"].items():
            for item in items:
                batch = int(item["batch_size"])
                rows.append(
                    {
                        "mode": mode["mode"],
                        "workload": workload,
                        "batch_size": batch,
                        "case": f"{workload} b{batch}",
                        "texts_per_second": float(item["texts_per_second"]),
                        "ms_per_text": float(item["ms_per_text"]),
                    }
                )
    return rows


def find_speed(rows: list[dict[str, Any]], mode: str, case: str) -> float:
    for row in rows:
        if row["mode"] == mode and row["case"] == case:
            return float(row["texts_per_second"])
    raise KeyError(f"{mode} {case}")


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
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
        }
    )


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=240, bbox_inches="tight")
    plt.close()


def plot_quality() -> list[dict[str, Any]]:
    v6_fakequant = float(load_json(V6_FAKEQUANT_JSON)["metrics"]["NDCG@10"])
    v6_trt_int8 = float(load_json(V6_TRT_INT8_JSON)["metrics"]["NDCG@10"])

    labels = [
        "Original BGE\nreported",
        "All-layer\nINT8 QAT",
        "v6 QAT\nfake-quant",
        "v6 ONNX/TRT\nINT8",
    ]
    values = np.array([ORIGINAL_BGE_NDCG10, ALL_LAYER_INT8_NDCG10, v6_fakequant, v6_trt_int8])
    colors = ["#7F7F7F", "#D64F3B", "#4C78A8", "#F58518"]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.6, 5.3))
    ax.bar(x, values, color=colors, width=0.56)
    ax.axhline(ORIGINAL_BGE_NDCG10, color="#555555", linestyle="--", linewidth=1.0)
    for xi, value in zip(x, values):
        delta = value - ORIGINAL_BGE_NDCG10
        rel = delta / ORIGINAL_BGE_NDCG10 * 100.0
        if xi == 0:
            text = f"{value:.4f}\nbaseline"
        else:
            text = f"{value:.6f}\n{delta:+.6f} ({rel:+.2f}%)"
        ax.text(xi, value + 0.0013, text, ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("HotpotQA NDCG@10")
    ax.set_title("Retrieval Quality: Full INT8 Failure vs v6 Quantized Model")
    ax.set_ylim(0.660, 0.713)
    savefig("quality_ndcg10_original_bge_vs_v6.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    gain_labels = ["All-layer INT8 QAT", "v6 QAT fake-quant", "v6 ONNX/TRT INT8"]
    delta_pct = (values[1:] / ORIGINAL_BGE_NDCG10 - 1.0) * 100.0
    ax.bar(gain_labels, delta_pct, color=["#D64F3B", "#4C78A8", "#F58518"], width=0.52)
    ax.axhline(0, color="#222222", linewidth=1.0)
    for xi, value in enumerate(delta_pct):
        ax.text(
            xi,
            value + (0.12 if value >= 0 else -0.12),
            f"{value:+.2f}%",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
        )
    ax.set_ylabel("NDCG@10 gain vs original BGE")
    ax.set_title("Quality Delta: All-layer INT8 Fails, v6 Recovers")
    ax.set_ylim(min(-6.2, float(delta_pct.min()) - 0.6), max(1.0, float(delta_pct.max()) + 0.35))
    savefig("quality_gain_percent_vs_original_bge.png")

    return [
        {
            "model": "original_bge_reported",
            "ndcg10": round(ORIGINAL_BGE_NDCG10, 9),
            "delta_vs_original": 0.0,
            "relative_delta_percent": 0.0,
            "source": "reported_about_0.7043",
        },
        {
            "model": "all_layer_int8_qat",
            "ndcg10": round(ALL_LAYER_INT8_NDCG10, 9),
            "delta_vs_original": round(ALL_LAYER_INT8_NDCG10 - ORIGINAL_BGE_NDCG10, 9),
            "relative_delta_percent": round((ALL_LAYER_INT8_NDCG10 / ORIGINAL_BGE_NDCG10 - 1.0) * 100.0, 4),
            "source": "user_provided_full_quant_result",
        },
        {
            "model": "v6_qat_fakequant",
            "ndcg10": round(v6_fakequant, 9),
            "delta_vs_original": round(v6_fakequant - ORIGINAL_BGE_NDCG10, 9),
            "relative_delta_percent": round((v6_fakequant / ORIGINAL_BGE_NDCG10 - 1.0) * 100.0, 4),
            "source": str(V6_FAKEQUANT_JSON.relative_to(ROOT)),
        },
        {
            "model": "v6_onnx_trt_int8",
            "ndcg10": round(v6_trt_int8, 9),
            "delta_vs_original": round(v6_trt_int8 - ORIGINAL_BGE_NDCG10, 9),
            "relative_delta_percent": round((v6_trt_int8 / ORIGINAL_BGE_NDCG10 - 1.0) * 100.0, 4),
            "source": str(V6_TRT_INT8_JSON.relative_to(ROOT)),
        },
    ]


def plot_speed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = ["queries b1", "queries b8", "corpus b32", "corpus b64"]
    labels = ["Query b1", "Query b8", "Corpus b32", "Corpus b64"]
    base_fp16 = np.array([find_speed(rows, "onnx_trt_fp16_base", case) for case in cases])
    v6_int8 = np.array([find_speed(rows, "onnx_trt_int8_v6", case) for case in cases])
    x = np.arange(len(cases))

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.plot(x, base_fp16, marker="o", linewidth=2.6, color="#7F7F7F", label="Original BGE TensorRT FP16")
    ax.plot(x, v6_int8, marker="o", linewidth=2.6, color="#F58518", label="v6 TensorRT INT8")
    for xi, value in zip(x, v6_int8):
        ax.text(xi, value * 1.025, f"{value:.0f}", ha="center", va="bottom", fontsize=9, color="#8A4B08")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Texts per second")
    ax.set_title("Encoding Speed: Original BGE FP16 vs v6 INT8")
    ax.legend(loc="upper left")
    ax.margins(y=0.18)
    savefig("speed_original_bge_fp16_vs_v6_int8.png")

    ratio = v6_int8 / base_fp16
    gain_pct = (ratio - 1.0) * 100.0
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.bar(x, gain_pct, color=["#D64F3B" if value < 0 else "#2F855A" for value in gain_pct], width=0.56)
    ax.axhline(0, color="#222222", linewidth=1.0)
    for xi, pct, r in zip(x, gain_pct, ratio):
        ax.text(
            xi,
            pct + (0.35 if pct >= 0 else -0.35),
            f"{pct:+.1f}%\n{r:.3f}x",
            ha="center",
            va="bottom" if pct >= 0 else "top",
            fontsize=9,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Speed gain vs original BGE FP16")
    ax.set_title("v6 INT8 Speed Gain Over Original BGE TensorRT FP16")
    ax.set_ylim(min(-7, float(gain_pct.min()) - 2), max(15, float(gain_pct.max()) + 3))
    savefig("speed_gain_percent_vs_original_bge_fp16.png")

    return [
        {
            "case": case,
            "original_bge_trt_fp16_texts_per_second": round(float(fp16), 6),
            "v6_trt_int8_texts_per_second": round(float(int8), 6),
            "v6_int8_over_original_fp16_ratio": round(float(r), 6),
            "v6_int8_over_original_fp16_percent": round(float(p), 4),
        }
        for case, fp16, int8, r, p in zip(cases, base_fp16, v6_int8, ratio, gain_pct)
    ]


def plot_dashboard(quality_rows: list[dict[str, Any]], speed_rows: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))

    q_labels = ["Original\nBGE", "All-layer\nINT8", "v6 QAT\nfake-quant", "v6 TRT\nINT8"]
    q_values = np.array([r["ndcg10"] for r in quality_rows], dtype=float)
    axes[0].bar(np.arange(4), q_values, color=["#7F7F7F", "#D64F3B", "#4C78A8", "#F58518"], width=0.56)
    axes[0].axhline(ORIGINAL_BGE_NDCG10, color="#555555", linestyle="--", linewidth=1.0)
    for xi, value in enumerate(q_values):
        axes[0].text(xi, value + 0.001, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(np.arange(4), q_labels)
    axes[0].set_ylim(0.660, 0.713)
    axes[0].set_ylabel("HotpotQA NDCG@10")
    axes[0].set_title("Quality")

    cases = [r["case"].replace("queries", "Q").replace("corpus", "C") for r in speed_rows]
    x = np.arange(len(speed_rows))
    base = np.array([r["original_bge_trt_fp16_texts_per_second"] for r in speed_rows], dtype=float)
    v6 = np.array([r["v6_trt_int8_texts_per_second"] for r in speed_rows], dtype=float)
    axes[1].plot(x, base, marker="o", linewidth=2.1, color="#7F7F7F", label="Original FP16")
    axes[1].plot(x, v6, marker="o", linewidth=2.1, color="#F58518", label="v6 INT8")
    axes[1].set_xticks(x, cases)
    axes[1].set_ylabel("Texts/s")
    axes[1].set_title("Encoding Throughput")
    axes[1].legend()

    speed_pct = np.array([r["v6_int8_over_original_fp16_percent"] for r in speed_rows], dtype=float)
    axes[2].bar(x, speed_pct, color=["#D64F3B" if value < 0 else "#2F855A" for value in speed_pct], width=0.56)
    axes[2].axhline(0, color="#222222", linewidth=1.0)
    for xi, value in zip(x, speed_pct):
        axes[2].text(xi, value + (0.35 if value >= 0 else -0.35), f"{value:+.1f}%", ha="center", va="bottom" if value >= 0 else "top", fontsize=9)
    axes[2].set_xticks(x, cases)
    axes[2].set_ylabel("Gain vs original FP16")
    axes[2].set_title("Speed Gain")

    fig.suptitle("Original BGE vs v6 Quantized Model (No L10)", fontsize=15, fontweight="bold")
    savefig("v6_vs_original_bge_dashboard.png")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_readme(quality_rows: list[dict[str, Any]], speed_rows: list[dict[str, Any]]) -> None:
    v6_deploy = next(r for r in quality_rows if r["model"] == "v6_onnx_trt_int8")
    v6_fake = next(r for r in quality_rows if r["model"] == "v6_qat_fakequant")
    all_layer = next(r for r in quality_rows if r["model"] == "all_layer_int8_qat")
    best_speed = max(speed_rows, key=lambda r: r["v6_int8_over_original_fp16_ratio"])
    lines = [
        "# Original BGE vs v6 Quantized Model",
        "",
        "This folder compares the pre-quantization BGE baseline, the all-layer INT8 QAT failure baseline, and v6-core. L10 early-exit results are intentionally excluded.",
        "",
        "## Quality",
        "",
        f"- Reported original BGE HotpotQA NDCG@10: `{ORIGINAL_BGE_NDCG10:.4f}`.",
        f"- All-layer INT8 QAT NDCG@10: `{all_layer['ndcg10']:.6f}` "
        f"(`{all_layer['relative_delta_percent']:+.2f}%` vs original BGE).",
        f"- v6 QAT fake-quant NDCG@10: `{v6_fake['ndcg10']:.6f}` "
        f"(`{v6_fake['relative_delta_percent']:+.2f}%` vs original BGE).",
        f"- v6 ONNX/TensorRT INT8 NDCG@10: `{v6_deploy['ndcg10']:.6f}` "
        f"(`{v6_deploy['relative_delta_percent']:+.2f}%` vs original BGE).",
        "",
        "Only NDCG@10 is plotted for original BGE because the local cache does not contain a full original-BGE metrics JSON.",
        "",
        "## Speed",
        "",
        f"- Best v6 INT8 over original BGE TensorRT FP16 throughput gain: "
        f"`{best_speed['v6_int8_over_original_fp16_ratio']:.3f}x` "
        f"(`{best_speed['v6_int8_over_original_fp16_percent']:+.1f}%`) on `{best_speed['case']}`.",
        "- Speed uses the same TensorRT path on both sides: original BGE FP16 vs v6 QDQ INT8.",
        "",
        "## Figures",
        "",
        "- `v6_vs_original_bge_dashboard.png`",
        "- `quality_ndcg10_original_bge_vs_v6.png`",
        "- `quality_gain_percent_vs_original_bge.png`",
        "- `speed_original_bge_fp16_vs_v6_int8.png`",
        "- `speed_gain_percent_vs_original_bge_fp16.png`",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    quality_rows = plot_quality()
    speed_rows = plot_speed(flatten_speed_rows(load_json(SPEED_JSON)))
    plot_dashboard(quality_rows, speed_rows)
    write_csv(OUT_DIR / "quality_ndcg10_summary.csv", quality_rows)
    write_csv(OUT_DIR / "speed_summary.csv", speed_rows)
    write_readme(quality_rows, speed_rows)
    print(f"Done. Figures and summaries written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
