from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures" / "layer_risk_assessment"

L10_RISK_JSON = (
    ROOT
    / "eval_cache"
    / "probe_l10_sensitivity"
    / "probe_l10_dual_layer_sensitivity_q128_d1024.json"
)

# Use the exact name requested by the user. Do not put "v6" in figure titles.
MAIN_MODEL_NAME = "mixed-precisision INT8 BGE"
L10_MODEL_NAME = "probe_L10_vcr_uni"

# The numeric per-layer risk file for the main model is not present in this
# workspace. These are the documented high-risk layers from the saved reports.
MAIN_DOCUMENTED_HIGH_RISK_LAYERS = {2, 8, 9}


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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_DIR / name, dpi=240, bbox_inches="tight")
    plt.close()


def load_l10_rows() -> list[dict[str, float]]:
    payload = load_json(L10_RISK_JSON)
    rows: list[dict[str, float]] = []
    for item in payload["layers"]:
        risk = item["risk"]
        layer = int(item["layer"])
        rows.append(
            {
                "layer": layer,
                "risk_score": float(risk["risk_score"]),
                "final_relative_drop": float(risk["final_relative_drop"]),
                "l10_relative_drop": float(risk["l10_relative_drop"]),
                "normalized_ranking_drop": float(risk["normalized_ranking_drop"]),
                "weighted_final_drop": 0.5 * float(risk["final_relative_drop"]),
                "weighted_l10_drop": 0.5 * float(risk["l10_relative_drop"]),
                "final_spearman_drop": float(risk["final_spearman_drop"]),
                "l10_spearman_drop": float(risk["l10_spearman_drop"]),
            }
        )
    return sorted(rows, key=lambda row: row["layer"])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_main_model_risk_map() -> list[dict[str, Any]]:
    layers = np.arange(12)
    high_risk = np.array([1 if layer in MAIN_DOCUMENTED_HIGH_RISK_LAYERS else 0 for layer in layers])

    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    colors = ["#D64F3B" if value else "#C9CDD3" for value in high_risk]
    ax.bar(layers, high_risk, color=colors, width=0.72, edgecolor="#333333", linewidth=0.5)
    for layer, value in zip(layers, high_risk):
        label = "protect" if value else "quantize"
        y = 1.04 if value else 0.10
        color = "#8A1F11" if value else "#4B5563"
        ax.text(layer, y, label, ha="center", va="bottom", fontsize=8, color=color, rotation=0)
    ax.set_xticks(layers)
    ax.set_yticks([0, 1], ["not selected", "high-risk"])
    ax.set_ylim(0, 1.28)
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Documented risk tier")
    ax.set_title(f"{MAIN_MODEL_NAME}: documented layer risk selection")
    ax.text(
        0.01,
        -0.34,
        "Saved reports identify layers 2, 8, and 9 as quantization-sensitive; "
        "the full numeric per-layer risk table for this model is not present in the local cache.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#444444",
    )
    savefig("mixed_precisision_int8_bge_documented_risk_map.png")

    return [
        {
            "model": MAIN_MODEL_NAME,
            "layer": int(layer),
            "documented_high_risk": int(layer in MAIN_DOCUMENTED_HIGH_RISK_LAYERS),
            "action": "protect_fp16_bf16" if layer in MAIN_DOCUMENTED_HIGH_RISK_LAYERS else "quantize_int8_qdq",
            "source": "saved reports: layers 2/8/9 identified as quantization-sensitive",
        }
        for layer in layers
    ]


def plot_l10_stacked_components(rows: list[dict[str, float]]) -> None:
    layers = np.array([int(r["layer"]) for r in rows])
    weighted_final = np.array([r["weighted_final_drop"] for r in rows])
    weighted_l10 = np.array([r["weighted_l10_drop"] for r in rows])
    ranking = np.array([r["normalized_ranking_drop"] for r in rows])
    risk = np.array([r["risk_score"] for r in rows])

    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    ax.bar(layers, weighted_final, color="#4C78A8", width=0.70, label="0.5 x final relative drop")
    ax.bar(layers, weighted_l10, bottom=weighted_final, color="#F58518", width=0.70, label="0.5 x L10 relative drop")
    ax.bar(layers, ranking, bottom=weighted_final + weighted_l10, color="#54A24B", width=0.70, label="ranking drop")
    ax.plot(layers, risk, color="#222222", marker="o", linewidth=1.8, label="total risk")

    top3 = sorted(rows, key=lambda row: row["risk_score"], reverse=True)[:3]
    for row in top3:
        layer = int(row["layer"])
        ax.text(
            layer,
            row["risk_score"] + 0.0014,
            f"L{layer}\n{row['risk_score']:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#222222",
        )

    ax.set_xticks(layers)
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Risk score and components")
    ax.set_title(f"{L10_MODEL_NAME}: layer risk components")
    ax.legend(loc="upper left", ncols=2)
    ax.set_ylim(0, max(risk) * 1.30)
    savefig("probe_L10_vcr_uni_layer_risk_components.png")


def plot_l10_ranked(rows: list[dict[str, float]]) -> None:
    ranked = sorted(rows, key=lambda row: row["risk_score"])
    layers = [int(r["layer"]) for r in ranked]
    scores = np.array([r["risk_score"] for r in ranked])
    colors = ["#D64F3B" if layer in {2, 8, 9} else "#8CA0B3" for layer in layers]

    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    y = np.arange(len(layers))
    ax.barh(y, scores, color=colors, edgecolor="#333333", linewidth=0.4)
    ax.set_yticks(y, [f"Layer {layer}" for layer in layers])
    ax.set_xlabel("Risk score")
    ax.set_title(f"{L10_MODEL_NAME}: ranked layer risk")
    for yi, score, layer in zip(y, scores, layers):
        ax.text(score + 0.0006, yi, f"{score:.4f}", va="center", fontsize=9)
        if layer in {2, 8, 9}:
            ax.text(score + 0.0065, yi, "shared top set", va="center", fontsize=8, color="#8A1F11")
    ax.set_xlim(0, max(scores) * 1.35)
    savefig("probe_L10_vcr_uni_ranked_layer_risk.png")


def plot_combined(rows: list[dict[str, float]]) -> None:
    layers = np.arange(12)
    main_flag = np.array([1 if layer in MAIN_DOCUMENTED_HIGH_RISK_LAYERS else 0 for layer in layers])
    l10_risk_by_layer = {int(r["layer"]): r["risk_score"] for r in rows}
    l10_risk = np.array([l10_risk_by_layer[int(layer)] for layer in layers])

    fig, axes = plt.subplots(2, 1, figsize=(11.2, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 2.0]})

    axes[0].bar(
        layers,
        main_flag,
        color=["#D64F3B" if value else "#C9CDD3" for value in main_flag],
        width=0.72,
        edgecolor="#333333",
        linewidth=0.5,
    )
    axes[0].set_yticks([0, 1], ["not selected", "high-risk"])
    axes[0].set_ylim(0, 1.25)
    axes[0].set_ylabel(MAIN_MODEL_NAME)
    axes[0].set_title("Layer risk assessment comparison")

    axes[1].bar(
        layers,
        l10_risk,
        color=["#D64F3B" if layer in {2, 8, 9} else "#8CA0B3" for layer in layers],
        width=0.72,
        edgecolor="#333333",
        linewidth=0.5,
    )
    axes[1].plot(layers, l10_risk, color="#222222", marker="o", linewidth=1.5)
    axes[1].set_ylabel(f"{L10_MODEL_NAME}\nrisk score")
    axes[1].set_xlabel("Transformer layer index")
    axes[1].set_xticks(layers)
    for layer in [2, 8, 9]:
        axes[1].text(layer, l10_risk[layer] + 0.0012, f"L{layer}", ha="center", va="bottom", fontsize=9)

    formula = (
        "risk(layer) = 0.5 x final_relative_drop + 0.5 x l10_relative_drop + normalized_ranking_drop\n"
        "normalized_ranking_drop = 0.5 x (1 - final_spearman_to_bf16) + 0.5 x (1 - l10_spearman_to_bf16)"
    )
    axes[1].text(
        0.01,
        -0.34,
        formula,
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#333333",
    )
    savefig("layer_risk_assessment_comparison.png")


def write_formula_md(rows: list[dict[str, float]]) -> None:
    ranked = sorted(rows, key=lambda row: row["risk_score"], reverse=True)
    lines = [
        "# Layer Risk Formula",
        "",
        "## Formula",
        "",
        "```text",
        "risk(layer) =",
        "  0.5 * final_relative_drop",
        "+ 0.5 * l10_relative_drop",
        "+ normalized_ranking_drop",
        "",
        "normalized_ranking_drop =",
        "  0.5 * (1 - final_spearman_to_bf16)",
        "+ 0.5 * (1 - l10_spearman_to_bf16)",
        "```",
        "",
        "For a final-only model, use the same idea with the final branch only:",
        "",
        "```text",
        "risk_final_only(layer) = final_relative_drop + (1 - final_spearman_to_bf16)",
        "```",
        "",
        "## probe_L10_vcr_uni risk ranking",
        "",
        "| Rank | Layer | Risk | Final rel drop | L10 rel drop | Ranking drop |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {int(row['layer'])} | {row['risk_score']:.6f} | "
            f"{row['final_relative_drop']:.6f} | {row['l10_relative_drop']:.6f} | "
            f"{row['normalized_ranking_drop']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## mixed-precisision INT8 BGE note",
            "",
            "The local cache contains the documented selected sensitive set `layers 2/8/9`, "
            "but not a complete numeric per-layer risk table for this model. The figure therefore "
            "plots the documented high-risk selection map rather than fabricated numeric scores.",
            "",
        ]
    )
    (OUT_DIR / "layer_risk_formula.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    l10_rows = load_l10_rows()
    main_rows = plot_main_model_risk_map()
    plot_l10_stacked_components(l10_rows)
    plot_l10_ranked(l10_rows)
    plot_combined(l10_rows)
    write_formula_md(l10_rows)

    write_csv(OUT_DIR / "mixed_precisision_int8_bge_documented_risk_map.csv", main_rows)
    write_csv(OUT_DIR / "probe_L10_vcr_uni_layer_risk.csv", l10_rows)
    print(f"Done. Figures and risk formula written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
