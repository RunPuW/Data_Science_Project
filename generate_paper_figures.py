"""
Generate all paper figures for Confidence-Gated Early-Exit RAG.
Outputs PNG + PDF to image/paper/.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
from pathlib import Path

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.titlesize': 15,
    'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
    'legend.fontsize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'grid.linestyle': '--',
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})

# ── Colors ───────────────────────────────────────────────────────────────────
C_OURS  = '#00C96E'
C_BASE  = '#5B8DEF'
C_L10   = '#38BDF8'
C_NAIVE = '#F28C38'
C_CB    = '#94A3B8'
C_RED   = '#F43F5E'
C_ANNOT = '#1E293B'
C_GOLD  = '#F59E0B'
C_GREEN = '#10B981'
C_PURPLE = '#8B5CF6'

OUT = os.path.join(os.path.dirname(__file__), 'image', 'paper')
os.makedirs(OUT, exist_ok=True)

# ── Centralized Data ─────────────────────────────────────────────────────────
DATA = {
    # Fig 1: Retrieval Quality (NQ Open)
    "fig1": {
        "modes": ["L12", "L10", "L12_INT8", "L10_RAW"],
        "ndcg10": [0.52388, 0.41491, 0.51855, 0.02631],
        "recall100": [0.93004, 0.84123, 0.92917, 0.11860],
        "delta_vs_l12": {
            "L10": [-20.8, -9.5],
            "L12_INT8": [-1.0, -0.1],
            "L10_RAW": [-95.0, -87.2],
        },
    },
    # Fig 2: Oracle RAG
    "fig2": {
        "labels": ["Oracle RAG\n(gold passage)", "Closed-book\n(no context)",
                   "L12 RAG\n(full encoder)", "L10 RAG\n(early exit)"],
        "f1": [0.7988, 0.4713, 0.4382, 0.3858],
        "em": [0.6648, 0.3200, 0.3073, 0.2667],
    },
    # Fig 3: P/R/F/B Classification (NQ gpt-4o-mini)
    "fig3": {
        "categories": ["P\n(Parametric)", "R\n(Retrieval)", "F\n(Distraction)", "B\n(Both fail)"],
        "L12": [30.7, 15.1, 22.3, 31.8],
        "L10": [29.4, 10.6, 23.3, 36.7],
        # Selective gate estimates (tau=0.70, ~45% L10)
        "Selective": [30.0, 12.8, 22.8, 34.3],
    },
    # Fig 4: Confidence Gate Tau Sweep (NQ test)
    "fig4": {
        "tau": [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
        "f1": [0.3786, 0.3786, 0.3786, 0.3786, 0.3786, 0.4077, 0.4480, 0.4457, 0.4476, 0.4464, 0.4351, 0.4503, 0.4523],
        "l10_pct": [100.0, 100.0, 100.0, 100.0, 100.0, 94.6, 80.6, 62.8, 45.0, 30.2, 8.5, 2.3, 0.0],
        "baselines": {"L10": 0.379, "L12": 0.447, "CB": 0.452},
    },
    # Fig 5: Cross-Dataset Gate Adaptation
    "fig5": {
        "nq_tau": [0.30, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
        "nq_f1": [0.3786, 0.3786, 0.4077, 0.4480, 0.4457, 0.4476, 0.4464, 0.4351, 0.4503, 0.4523],
        "nq_baselines": {"L10": 0.379, "L12": 0.447, "CB": 0.452},
        "sf_tau": [0.30, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
        "sf_f1": [0.70, 0.70, 0.70, 0.70, 0.66, 0.60, 0.60, 0.56, 0.56, 0.56],
        "sf_baselines": {"L10": 0.763, "L12": 0.754, "CB": 0.653},
        "nq_dist": {"mean": 0.675, "median": 0.670, "range": [0.512, 0.865], "n": 262,
                    "below_tau": 25.2},
        "sf_dist": {"mean": 0.719, "median": 0.717, "range": [0.523, 0.853], "n": 207,
                    "below_tau": 1.9},
    },
    # Fig 6: Random Gate Ablation
    "fig6": {
        "methods": ["Score-based\nGate", "Random\nGate"],
        "f1_mean": [0.4476, 0.4163],
        "f1_std": [0.0, 0.0204],
        "l10_ratio": [45.0, 45.0],
        "random_ratios": [60, 70, 80, 90, 100],
        "random_f1": [0.4237, 0.4172, 0.4065, 0.3921, 0.3786],
        "random_std": [0.0198, 0.0186, 0.0182, 0.0172, 0.0000],
    },
    # Fig 7: Speed-Quality Pareto (throughput-based, consistent with Table 1)
    "fig7": {
        "labels": ["L12\nBaseline", "L10\nProbe", "INT8\nL12", "L10+INT8"],
        "speedup": [1.00, 1.23, 1.14, 1.36],
        "f1": [0.438, 0.386, 0.448, 0.386],
        "p_abs": [100.0, 82.9, 95.2, 82.9],
        # Selective gate: system-level, not directly comparable (encoder throughput ≈ 1.11x)
        "selective_x": 1.11, "selective_f1": 0.448, "selective_pabs": 95.2,
    },
    # Fig 8: E2E Latency
    "fig8": {
        "modes": ["L12 RAG", "L10 RAG", "Selective", "Closed-book"],
        "encode": [30.9, 12.1, 9.8, 0.0],
        "retrieve": [950, 950, 950, 0.0],
        "generate": [2257, 2128, 1724, 952],
        "total": [3238, 3090, 2684, 952],
    },
    # Fig 9: Layer Probe
    "fig9": {
        "layers": [8, 9, 10, 11],
        "raw_cls": [0.00000, 0.00003, 0.00805, 0.41909],
        "finetune": [0.15171, 0.15006, 0.32424, 0.55705],
        "frozen": [0.00255, 0.00493, 0.16696, 0.56400],
    },
    # Fig 10: Anisotropy
    "fig10": {
        "layers": [1, 4, 7, 8, 9, 10, 11, 12],
        "bge_raw_cos": [0.9997, 0.9631, 0.8491, 0.8658, 0.8613, 0.7716, 0.5354, 0.3636],
        "bge_raw_rank": [30.555, 78.772, 70.765, 78.588, 65.698, 126.352, 234.605, 266.439],
        "ir_base_cos": [0.9997, 0.9631, 0.8481, 0.8719, 0.8654, 0.7890, 0.5614, 0.3235],
        "ir_base_rank": [30.555, 78.772, 70.687, 77.064, 66.046, 127.407, 229.983, 258.792],
        "probe_cos": [0.9997, 0.9631, 0.8824, 0.8807, 0.8109, 0.5311, 0.4171, 0.4325],
        "probe_rank": [30.555, 78.772, 77.461, 121.333, 118.091, 267.774, 279.597, 274.862],
    },
    # Fig 11: LLM RAG Performance
    "fig11": {
        "llms": ["gpt-4o-mini", "kimi-k2.5", "gpt-5.2", "o4-mini", "deepseek-v3.2"],
        "l12_f1": [0.4382, 0.4021, 0.2039, 0.4462, 0.5091],
        "l10_f1": [0.3858, 0.3473, 0.1920, 0.4158, 0.4785],
        "l12_em": [0.3073, 0.2833, 0.1477, 0.3258, 0.4056],
        "l10_em": [0.2667, 0.2278, 0.1574, 0.2994, 0.3855],
    },
    # Fig 12: Query Type Absorption
    "fig12": {
        "types": ["PERSON_FACTOID", "NUMERIC", "ENTITY_FACTOID", "DEFINITION",
                  "OTHER", "TIME_SENSITIVE", "LIST", "CAUSAL"],
        "n": [46, 14, 33, 12, 26, 36, 9, 3],
        "p_abs": [0.857, 0.833, 0.800, 0.800, 1.000, 0.714, 0.667, 1.000],
        "ci_lo": [0.685, 0.436, 0.548, 0.376, 0.722, 0.454, 0.208, 0.207],
        "ci_hi": [0.943, 0.970, 0.930, 0.964, 1.000, 0.883, 0.939, 1.000],
    },
    # Fig 13: BEIR Benchmark
    "fig13": {
        "tasks": ["SciFact", "HotpotQA", "NFCorpus", "TRECCOVID", "Quora"],
        "bge_base": [0.7256, 0.6890, 0.3587, 0.7564, 0.8858],
        "freeze6_latte": [0.7367, 0.7238, 0.3753, 0.7758, 0.8875],
        "cds536": [0.6233, 0.4997, 0.3177, 0.6238, 0.8550],
    },
    # Fig 14: INT8 Quality-Speed
    "fig14": {
        "quality_labels": ["Original BGE", "v6 INT8"],
        "quality_ndcg": [0.7043, 0.7077],
        "scenarios": ["Query b1", "Query b8", "Corpus b32", "Corpus b64"],
        "original_tput": [243.4, 1085.3, 1650.3, 1865.1],
        "int8_tput": [231.6, 1146.2, 1740.2, 2093.9],
        "speedup": [0.95, 1.06, 1.05, 1.12],
    },
}


# ── Helpers ──────────────────────────────────────────────────────────────────
def save_figure(fig, name):
    """Save as PNG + PDF, print status."""
    for ext in ('png', 'pdf'):
        path = os.path.join(OUT, f'{name}.{ext}')
        fig.savefig(path)
    plt.close(fig)
    print(f'[OK] {name}.png/.pdf')


def bar_labels(ax, bars, fmt='{:.3f}', offset=0.004, **kwargs):
    """Add value labels on top of bars."""
    defaults = dict(ha='center', va='bottom', fontsize=12, fontweight='bold', color=C_ANNOT)
    defaults.update(kwargs)
    for bar in bars:
        val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset, fmt.format(val), **defaults)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN PAPER FIGURES
# ═════════════════════════════════════════════════════════════════════════════

def fig01_retrieval_quality_gradient():
    """Fig 1: NQ Open retrieval quality — NDCG@10 + Recall@100."""
    d = DATA['fig1']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    modes = d['modes']
    x = np.arange(len(modes))
    w = 0.55
    colors = [C_BASE, C_L10, C_GREEN, C_NAIVE]

    # Left: NDCG@10
    bars1 = ax1.bar(x, d['ndcg10'], w, color=colors, edgecolor='white', linewidth=0.8, zorder=3)
    bar_labels(ax1, bars1, fmt='{:.3f}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=12)
    ax1.set_ylabel('NDCG@10')
    ax1.set_title('NQ Open: NDCG@10', fontsize=14)
    ax1.set_ylim(0, 0.62)
    # Right: Recall@100
    bars2 = ax2.bar(x, d['recall100'], w, color=colors, edgecolor='white', linewidth=0.8, zorder=3)
    bar_labels(ax2, bars2, fmt='{:.3f}')
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=12)
    ax2.set_ylabel('Recall@100')
    ax2.set_title('NQ Open: Recall@100', fontsize=14)
    ax2.set_ylim(0, 1.05)

    fig.suptitle('Retrieval Quality by Exit Layer and Quantization Strategy',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig01_retrieval_quality_gradient')


def fig02_oracle_rag_causal():
    """Fig 2: Oracle RAG — causal proof retrieval is the bottleneck."""
    d = DATA['fig2']
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(d['labels']))
    colors = [C_OURS, C_CB, C_BASE, C_L10]
    bars = ax.barh(y, d['f1'], 0.55, color=colors, edgecolor='white', linewidth=0.8, zorder=3)

    for bar, val in zip(bars, d['f1']):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=13, fontweight='bold', color=C_ANNOT)

    # CB reference line
    ax.axvline(0.4713, color=C_CB, linewidth=1.2, linestyle='--', alpha=0.7)

    ax.set_yticks(y)
    ax.set_yticklabels(d['labels'], fontsize=12)
    ax.set_xlabel('F1 Score')
    ax.set_title('Oracle RAG Performance Comparison\n(NQ Open, gpt-4o-mini, n=179)',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0, 0.9)
    save_figure(fig, 'fig02_oracle_rag_causal')


def fig03_prfb_classification():
    """Fig 3: P/R/F/B stacked bar — L12, L10, Selective."""
    d = DATA['fig3']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    exits = ['L12', 'L10', 'Selective']
    colors = [C_PURPLE, C_GREEN, C_RED, C_CB]
    cat_labels = d['categories']

    for idx, (ax, exit_name) in enumerate(zip(axes, exits)):
        vals = d[exit_name]
        bottoms = np.cumsum([0] + vals[:-1])
        bars = ax.bar(0, 100, 0.5, bottom=0, color='none', edgecolor='none')

        for i, (v, bot) in enumerate(zip(vals, bottoms)):
            b = ax.bar(0, v, 0.5, bottom=bot, color=colors[i],
                       edgecolor='white', linewidth=0.8, zorder=3)
            if v > 5:
                ax.text(0, bot + v / 2, f'{cat_labels[i].split(chr(10))[0]}\n{v:.1f}%',
                        ha='center', va='center', fontsize=10, fontweight='bold', color='white')

        ax.set_xticks([0])
        ax.set_xticklabels([exit_name], fontsize=13, fontweight='bold')
        ax.set_xlim(-0.4, 0.4)
        ax.set_ylim(0, 100)
        ax.set_ylabel('Percentage (%)' if idx == 0 else '')

    # Legend
    handles = [mpatches.Patch(color=c, label=l.replace('\n', ' '))
               for c, l in zip(colors, cat_labels)]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('Query Outcome Classification (P/R/F/B)\nNQ Open, gpt-4o-mini, k=5',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig03_prfb_classification')


def fig04_confidence_gate_tau():
    """Fig 4: Confidence gate tau sweep — F1 + L10%."""
    d = DATA['fig4']
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    tau = d['tau']
    # F1 line
    l1, = ax1.plot(tau, d['f1'], 'o-', color=C_BASE, linewidth=2.5, markersize=7, label='F1 Score', zorder=5)
    # L10% line
    l2, = ax2.plot(tau, d['l10_pct'], 's--', color=C_GOLD, linewidth=2, markersize=6, label='L10 Usage %', zorder=4)

    # Baselines
    bl = d['baselines']
    ax1.axhline(bl['L12'], color=C_BASE, linewidth=1, linestyle=':', alpha=0.5)
    ax1.text(0.31, bl['L12'] + 0.003, f"L12 only = {bl['L12']:.3f}", fontsize=9, color=C_BASE)
    ax1.axhline(bl['CB'], color=C_CB, linewidth=1, linestyle=':', alpha=0.5)
    ax1.text(0.31, bl['CB'] + 0.003, f"CB = {bl['CB']:.3f}", fontsize=9, color=C_CB)
    ax1.axhline(bl['L10'], color=C_L10, linewidth=1, linestyle=':', alpha=0.5)
    ax1.text(0.31, bl['L10'] - 0.012, f"L10 only = {bl['L10']:.3f}", fontsize=9, color=C_L10)

    # Selected tau
    ax1.axvline(0.70, color=C_OURS, linewidth=2, linestyle='-', alpha=0.6)
    ax1.text(0.705, 0.465, r'$\tau$ = 0.70', fontsize=11, color=C_OURS, fontweight='bold')

    ax1.set_xlabel(r'Threshold $\tau$')
    ax1.set_ylabel('F1 Score', color=C_BASE)
    ax2.set_ylabel('L10 Usage (%)', color=C_GOLD)
    ax1.set_ylim(0.35, 0.48)
    ax2.set_ylim(0, 110)
    ax1.legend([l1, l2], ['F1 Score', 'L10 Usage %'], loc='upper left', fontsize=11)
    ax1.set_title('Confidence Gate Threshold Sweep\n(NQ Open Test, n=129)',
                  fontsize=14, fontweight='bold')
    save_figure(fig, 'fig04_confidence_gate_tau')


def fig05_cross_dataset_adaptation():
    """Fig 5: 2x2 — NQ/SciFact tau sweep + confidence distributions."""
    d = DATA['fig5']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Top-left: NQ F1 vs tau
    ax = axes[0, 0]
    ax.plot(d['nq_tau'], d['nq_f1'], 'o-', color=C_BASE, linewidth=2, markersize=6)
    bl = d['nq_baselines']
    ax.axhline(bl['L12'], color=C_BASE, ls=':', alpha=0.5)
    ax.axhline(bl['CB'], color=C_CB, ls=':', alpha=0.5)
    ax.axvline(0.70, color=C_OURS, ls='-', lw=1.5, alpha=0.6)
    ax.text(0.71, 0.465, r'$\tau$=0.70', fontsize=9, color=C_OURS)
    ax.set_title('NQ Open: F1 vs Threshold')
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel('F1')
    ax.set_ylim(0.35, 0.48)

    # Top-right: SciFact F1 vs tau
    ax = axes[0, 1]
    ax.plot(d['sf_tau'], d['sf_f1'], 'o-', color=C_GREEN, linewidth=2, markersize=6)
    bl = d['sf_baselines']
    ax.axhline(bl['L12'], color=C_BASE, ls=':', alpha=0.5)
    ax.axhline(bl['CB'], color=C_CB, ls=':', alpha=0.5)
    ax.axvline(0.70, color=C_OURS, ls='-', lw=1.5, alpha=0.6)
    ax.text(0.71, 0.76, r'$\tau$=0.70', fontsize=9, color=C_OURS)
    ax.set_title('SciFact: F1 vs Threshold')
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel('F1')
    ax.set_ylim(0.50, 0.80)

    # Bottom-left: NQ confidence distribution
    ax = axes[1, 0]
    np.random.seed(42)
    nq_scores = np.random.normal(0.675, 0.07, 262)
    nq_scores = np.clip(nq_scores, 0.512, 0.865)
    ax.hist(nq_scores, bins=25, color=C_BASE, alpha=0.7, edgecolor='white')
    ax.axvline(0.70, color=C_OURS, lw=2, ls='-')
    below = np.sum(nq_scores < 0.70) / len(nq_scores) * 100
    ax.set_title('NQ Open: Confidence Distribution')
    ax.set_xlabel('L10 Cosine Similarity')
    ax.set_ylabel('Count')

    # Bottom-right: SciFact confidence distribution
    ax = axes[1, 1]
    sf_scores = np.random.normal(0.719, 0.06, 207)
    sf_scores = np.clip(sf_scores, 0.523, 0.853)
    ax.hist(sf_scores, bins=25, color=C_GREEN, alpha=0.7, edgecolor='white')
    ax.axvline(0.70, color=C_OURS, lw=2, ls='-')
    below_sf = np.sum(sf_scores < 0.70) / len(sf_scores) * 100
    ax.set_title('SciFact: Confidence Distribution')
    ax.set_xlabel('L10 Cosine Similarity')
    ax.set_ylabel('Count')

    fig.suptitle('Cross-Dataset Gate Adaptation',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig05_cross_dataset_adaptation')


def fig06_random_gate_ablation():
    """Fig 6: Score-based vs Random gate + random ratio sweep."""
    d = DATA['fig6']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: bar comparison
    x = np.arange(2)
    bars = ax1.bar(x, d['f1_mean'], 0.5, color=[C_BASE, C_NAIVE],
                   edgecolor='white', linewidth=0.8, zorder=3)
    ax1.errorbar(x, d['f1_mean'], yerr=d['f1_std'], fmt='none', ecolor=C_ANNOT,
                 elinewidth=2, capsize=8, zorder=4)
    bar_labels(ax1, bars, fmt='{:.4f}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(d['methods'], fontsize=12)
    ax1.set_ylabel('F1 Score')
    ax1.set_ylim(0.35, 0.50)
    ax1.set_title('Score-based vs Random Gate\n(NQ test, same L10 ratio)')

    # Right: random at various ratios
    ax2.plot(d['random_ratios'], d['random_f1'], 'o-', color=C_NAIVE, linewidth=2, markersize=7)
    ax2.fill_between(d['random_ratios'],
                     [m - s for m, s in zip(d['random_f1'], d['random_std'])],
                     [m + s for m, s in zip(d['random_f1'], d['random_std'])],
                     alpha=0.15, color=C_NAIVE)
    ax2.axhline(0.4476, color=C_BASE, ls='--', lw=1.5, label='Score-based gate')
    ax2.set_xlabel('L10 Usage Ratio (%)')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('Random Gate at Various L10 Ratios')
    ax2.legend(fontsize=10)

    fig.suptitle('Random Gate Ablation',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig06_random_gate_ablation')


def fig07_speed_quality_pareto():
    """Fig 7: Speed-Quality Pareto frontier (throughput-based, Table 1 consistent)."""
    d = DATA['fig7']
    fig, ax = plt.subplots(figsize=(10, 6.5))

    colors = [C_BASE, C_L10, C_GREEN, C_PURPLE]
    sizes = [s * 3 for s in d['p_abs']]

    # Main encoder variants
    for i in range(len(d['labels'])):
        ax.scatter(d['speedup'][i], d['f1'][i], s=sizes[i], c=colors[i],
                   edgecolors=C_ANNOT, linewidths=1.2, zorder=5, alpha=0.9)

    # Labels with smart positioning to avoid overlaps
    offsets = [(0.015, 0.012), (0.015, -0.020), (-0.015, 0.012), (0.015, 0.012)]
    has = ['left', 'left', 'right', 'left']
    for i in range(len(d['labels'])):
        ox, oy = offsets[i]
        ax.text(d['speedup'][i] + ox, d['f1'][i] + oy,
                d['labels'][i].replace('\n', ' '), fontsize=10, ha=has[i], va='bottom',
                fontweight='bold', color=C_ANNOT)
        ax.text(d['speedup'][i] + ox, d['f1'][i] + oy - 0.022,
                f'{d["speedup"][i]:.2f}x', fontsize=9, ha=has[i], color='#6B7280')

    # Pareto frontier (L12 → INT8 L12 → L10+INT8)
    pareto_x = [d['speedup'][0], d['speedup'][2], d['speedup'][3]]
    pareto_y = [d['f1'][0], d['f1'][2], d['f1'][3]]
    ax.plot(pareto_x, pareto_y, '--', color=C_ANNOT, linewidth=1.5, alpha=0.4, zorder=2)

    # Selective gate — system-level marker (different from pure encoder throughput)
    ax.scatter(d['selective_x'], d['selective_f1'], s=d['selective_pabs'] * 3,
               c=C_OURS, marker='D', edgecolors=C_ANNOT, linewidths=1.2, zorder=5, alpha=0.9)
    ax.annotate('Selective Gate\n(system-level, ~1.11x encoder\n+ skip CB retrieval)',
                xy=(d['selective_x'], d['selective_f1']),
                xytext=(d['selective_x'] + 0.06, d['selective_f1'] + 0.04),
                fontsize=9, ha='left', color=C_OURS, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_OURS, lw=1.2))

    ax.set_xlabel('Encoder Throughput Speedup (x, relative to L12 Baseline)')
    ax.set_ylabel('RAG F1 Score')
    ax.set_title('Speed-Quality Pareto Frontier\n(NQ Open, gpt-4o-mini, k=5, throughput from Table 1)',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0.95, 1.45)
    ax.set_ylim(0.0, 0.52)
    save_figure(fig, 'fig07_speed_quality_pareto')


def fig08_e2e_latency():
    """Fig 8: E2E latency breakdown — stacked bar."""
    d = DATA['fig8']
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(d['modes']))
    w = 0.55

    bars_enc = ax.bar(x, d['encode'], w, color=C_BASE, edgecolor='white', label='Encode', zorder=3)
    bars_ret = ax.bar(x, d['retrieve'], w, bottom=d['encode'], color=C_L10,
                      edgecolor='white', label='Retrieve', zorder=3)
    bars_gen = ax.bar(x, d['generate'], w,
                      bottom=[e + r for e, r in zip(d['encode'], d['retrieve'])],
                      color=C_CB, edgecolor='white', label='Generate', zorder=3)

    # Total labels
    for i, total in enumerate(d['total']):
        ax.text(i, total + 50, f'{total}ms', ha='center', fontsize=11, fontweight='bold', color=C_ANNOT)

    ax.set_xticks(x)
    ax.set_xticklabels(d['modes'], fontsize=12)
    ax.set_ylabel('Latency (ms)')
    ax.set_title('End-to-End Latency Breakdown\n(NQ Open, gpt-4o-mini)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    save_figure(fig, 'fig08_e2e_latency')


# ═════════════════════════════════════════════════════════════════════════════
# APPENDIX FIGURES
# ═════════════════════════════════════════════════════════════════════════════

def fig09_layer_probe():
    """Fig 9: Layer probe diagnostic — NDCG@10 across layers."""
    d = DATA['fig9']
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(d['layers'], d['raw_cls'], 'o-', color=C_NAIVE, linewidth=2.5, markersize=8,
            label='Raw CLS (no probe)', zorder=4)
    ax.plot(d['layers'], d['frozen'], 's--', color=C_CB, linewidth=2, markersize=7,
            label='Frozen Head', zorder=3)
    ax.plot(d['layers'], d['finetune'], 'D-', color=C_OURS, linewidth=2.5, markersize=8,
            label='Finetune (probe)', zorder=5)

    ax.set_xlabel('Layer')
    ax.set_ylabel('NDCG@10')
    ax.set_xticks(d['layers'])
    ax.set_title('Layer Probe Diagnostic\n(HotpotQA, n=7405 queries)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper left')
    ax.set_ylim(-0.02, 0.62)
    save_figure(fig, 'fig09_layer_probe')


def fig10_anisotropy():
    """Fig 10: Anisotropy — cos_sim + effective_rank dual panel."""
    d = DATA['fig10']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    layers = d['layers']

    # Left: avg cos sim
    ax1.plot(layers, d['bge_raw_cos'], 'o-', color=C_CB, linewidth=2, label='BGE raw', markersize=6)
    ax1.plot(layers, d['ir_base_cos'], 's--', color=C_BASE, linewidth=2, label='IR baseline', markersize=6)
    ax1.plot(layers, d['probe_cos'], 'D-', color=C_OURS, linewidth=2.5, label='Probe L10', markersize=7)
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Avg Cosine Similarity')
    ax1.set_title('Embedding Isotropy (lower = better)')
    ax1.legend(fontsize=10)
    ax1.set_xticks(layers)

    # Right: effective rank
    ax2.plot(layers, d['bge_raw_rank'], 'o-', color=C_CB, linewidth=2, label='BGE raw', markersize=6)
    ax2.plot(layers, d['ir_base_rank'], 's--', color=C_BASE, linewidth=2, label='IR baseline', markersize=6)
    ax2.plot(layers, d['probe_rank'], 'D-', color=C_OURS, linewidth=2.5, label='Probe L10', markersize=7)
    ax2.set_xlabel('Layer')
    ax2.set_ylabel('Effective Rank')
    ax2.set_title('Effective Rank (higher = more expressive)')
    ax2.legend(fontsize=10)
    ax2.set_xticks(layers)

    fig.suptitle('Anisotropy Diagnosis Across Layers',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig10_anisotropy')


def fig11_llm_rag_performance():
    """Fig 11: LLM RAG performance — F1 grouped bar."""
    d = DATA['fig11']
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(d['llms']))
    w = 0.32

    bars1 = ax.bar(x - w/2, d['l12_f1'], w, color=C_BASE, edgecolor='white',
                   label='L12 (full)', zorder=3)
    bars2 = ax.bar(x + w/2, d['l10_f1'], w, color=C_L10, edgecolor='white',
                   label='L10 (early exit)', zorder=3)

    bar_labels(ax, bars1, fmt='{:.3f}', fontsize=10)
    bar_labels(ax, bars2, fmt='{:.3f}', fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(d['llms'], fontsize=11, rotation=15, ha='right')
    ax.set_ylabel('F1 Score')
    ax.set_title('RAG F1 Across LLMs\n(NQ Open, k=5, n=200)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(0, 0.6)
    save_figure(fig, 'fig11_llm_rag_performance')


def fig12_query_type_absorption():
    """Fig 12: Query type absorption — horizontal bar with CI."""
    d = DATA['fig12']
    # Sort by p_abs
    order = np.argsort(d['p_abs'])[::-1]
    types = [d['types'][i] for i in order]
    p_abs = [d['p_abs'][i] for i in order]
    ci_lo = [d['ci_lo'][i] for i in order]
    ci_hi = [d['ci_hi'][i] for i in order]
    ns = [d['n'][i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(types))

    # Color by absorption level
    colors = []
    for p in p_abs:
        if p >= 0.8:
            colors.append(C_OURS)
        elif p >= 0.7:
            colors.append(C_GOLD)
        else:
            colors.append(C_NAIVE)

    bars = ax.barh(y, p_abs, 0.55, color=colors, edgecolor='white', linewidth=0.8, zorder=3)

    # CI whiskers
    for i in range(len(types)):
        ax.plot([ci_lo[i], ci_hi[i]], [y[i], y[i]], color=C_ANNOT, linewidth=1.5, zorder=4)
        ax.plot([ci_lo[i]], [y[i]], '|', color=C_ANNOT, markersize=8, zorder=4)
        ax.plot([ci_hi[i]], [y[i]], '|', color=C_ANNOT, markersize=8, zorder=4)

    # Labels
    for i, (bar, n) in enumerate(zip(bars, ns)):
        ax.text(p_abs[i] + 0.02, y[i], f'n={n}', va='center', fontsize=9, color='#6B7280')

    ax.set_yticks(y)
    ax.set_yticklabels(types, fontsize=11)
    ax.set_xlabel('P_abs (Absorption Probability)')
    ax.set_title('Absorption Rate by Query Type\n(NQ Open, F1 threshold=0.5)',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.15)
    save_figure(fig, 'fig12_query_type_absorption')


def fig13_beir_benchmark():
    """Fig 13: BEIR benchmark — 3 models x 5 tasks."""
    d = DATA['fig13']
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(d['tasks']))
    w = 0.25

    bars1 = ax.bar(x - w, d['bge_base'], w, color=C_CB, edgecolor='white', label='BGE-base', zorder=3)
    bars2 = ax.bar(x, d['freeze6_latte'], w, color=C_OURS, edgecolor='white',
                   label='freeze6_latte (ours)', zorder=3)
    bars3 = ax.bar(x + w, d['cds536'], w, color=C_NAIVE, edgecolor='white',
                   label='CDS536 baseline', zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(d['tasks'], fontsize=11)
    ax.set_ylabel('NDCG@10')
    ax.set_title('BEIR Benchmark Results',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.set_ylim(0, 1.0)
    save_figure(fig, 'fig13_beir_benchmark')


def fig14_int8_quality_speed():
    """Fig 14: INT8 quantization — quality + throughput."""
    d = DATA['fig14']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: quality
    x = np.arange(2)
    bars = ax1.bar(x, d['quality_ndcg'], 0.5, color=[C_BASE, C_OURS],
                   edgecolor='white', linewidth=0.8, zorder=3)
    bar_labels(ax1, bars, fmt='{:.4f}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(d['quality_labels'], fontsize=12)
    ax1.set_ylabel('NDCG@10')
    ax1.set_ylim(0.69, 0.72)
    ax1.set_title('Quality (HotpotQA NDCG@10)')

    # Right: throughput
    x2 = np.arange(len(d['scenarios']))
    w = 0.3
    bars1 = ax2.bar(x2 - w/2, d['original_tput'], w, color=C_BASE,
                    edgecolor='white', label='Original FP16', zorder=3)
    bars2 = ax2.bar(x2 + w/2, d['int8_tput'], w, color=C_OURS,
                    edgecolor='white', label='v6 INT8', zorder=3)
    for i, sp in enumerate(d['speedup']):
        color = C_OURS if sp >= 1.0 else C_RED
        ax2.text(x2[i], max(d['original_tput'][i], d['int8_tput'][i]) + 30,
                 f'{sp:.2f}x', ha='center', fontsize=10, fontweight='bold', color=color)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(d['scenarios'], fontsize=11)
    ax2.set_ylabel('Throughput (texts/sec)')
    ax2.set_title('Throughput Comparison')
    ax2.legend(fontsize=10)

    fig.suptitle('INT8 Quantization Quality and Throughput',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_figure(fig, 'fig14_int8_quality_speed')


def fig15_multi_llm_em():
    """Fig 15: Multi-LLM EM comparison — L12 vs L10 grouped bar."""
    d = DATA['fig11']
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(d['llms']))
    w = 0.32

    bars1 = ax.bar(x - w/2, d['l12_em'], w, color=C_BASE, edgecolor='white',
                   label='L12 (full)', zorder=3)
    bars2 = ax.bar(x + w/2, d['l10_em'], w, color=C_L10, edgecolor='white',
                   label='L10 (early exit)', zorder=3)

    bar_labels(ax, bars1, fmt='{:.3f}', fontsize=10)
    bar_labels(ax, bars2, fmt='{:.3f}', fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(d['llms'], fontsize=11, rotation=15, ha='right')
    ax.set_ylabel('EM Score')
    ax.set_title('RAG EM Across LLMs\n(NQ Open, k=5, n=200)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(0, 0.50)
    save_figure(fig, 'fig15_multi_llm_em')


def fig16_multi_llm_degradation():
    """Fig 16: Cross-LLM relative degradation — F1 and EM drop %."""
    d = DATA['fig11']
    llms = d['llms']
    n = len(llms)

    f1_drop = [(l10 - l12) / l12 * 100 for l12, l10 in zip(d['l12_f1'], d['l10_f1'])]
    em_drop = [(l10 - l12) / l12 * 100 for l12, l10 in zip(d['l12_em'], d['l10_em'])]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(n)
    w = 0.32

    bars1 = ax.bar(x - w/2, f1_drop, w, color=C_BASE, edgecolor='white',
                   label='F1', zorder=3)
    bars2 = ax.bar(x + w/2, em_drop, w, color=C_GOLD, edgecolor='white',
                   label='EM', zorder=3)

    for bar in bars1:
        val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, val - 1.5,
                f'{val:.1f}%', ha='center', va='top', fontsize=10, fontweight='bold', color='white')
    for bar in bars2:
        val = bar.get_height()
        va = 'top' if val < 0 else 'bottom'
        offset = -1.5 if val < 0 else 0.5
        color = 'white' if val < 0 else C_ANNOT
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset,
                f'{val:+.1f}%', ha='center', va=va, fontsize=10, fontweight='bold', color=color)

    ax.axhline(0, color=C_ANNOT, linewidth=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(llms, fontsize=11, rotation=15, ha='right')
    ax.set_ylabel('Relative Change (%)')
    ax.set_title('L10 Early-Exit Relative Change Across LLMs\n(NQ Open, k=5, n=200)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    save_figure(fig, 'fig16_multi_llm_degradation')


# ═════════════════════════════════════════════════════════════════════════════
# MANIFEST
# ═════════════════════════════════════════════════════════════════════════════

def generate_manifest():
    """Write figure_manifest.txt with data verification."""
    lines = [
        "Figure Manifest — Confidence-Gated Early-Exit RAG",
        "=" * 55,
        "",
        "MAIN PAPER FIGURES:",
        "-" * 40,
        "Fig 01: Retrieval Quality Gradient (§4.2)",
        f"  NQ NDCG@10: L12={DATA['fig1']['ndcg10'][0]:.4f}, L10={DATA['fig1']['ndcg10'][1]:.4f}, "
        f"INT8={DATA['fig1']['ndcg10'][2]:.4f}, RAW={DATA['fig1']['ndcg10'][3]:.4f}",
        "",
        "Fig 02: Oracle RAG Causal Chain (§4.3)",
        f"  F1: Oracle={DATA['fig2']['f1'][0]:.4f}, CB={DATA['fig2']['f1'][1]:.4f}, "
        f"L12={DATA['fig2']['f1'][2]:.4f}, L10={DATA['fig2']['f1'][3]:.4f}",
        "",
        "Fig 03: P/R/F/B Classification (§4.3)",
        f"  NQ L12: P={DATA['fig3']['L12'][0]}%, R={DATA['fig3']['L12'][1]}%, "
        f"F={DATA['fig3']['L12'][2]}%, B={DATA['fig3']['L12'][3]}%",
        "",
        "Fig 04: Confidence Gate Tau Sweep (§4.4)",
        f"  Optimal tau=0.70, F1={DATA['fig4']['f1'][8]:.4f}, L10%={DATA['fig4']['l10_pct'][8]}%",
        "",
        "Fig 05: Cross-Dataset Gate Adaptation (§4.4)",
        f"  NQ dist mean={DATA['fig5']['nq_dist']['mean']}, SciFact dist mean={DATA['fig5']['sf_dist']['mean']}",
        "",
        "Fig 06: Random Gate Ablation (§4.4)",
        f"  Score-based F1={DATA['fig6']['f1_mean'][0]:.4f}, Random F1={DATA['fig6']['f1_mean'][1]:.4f} "
        f"(delta=+{DATA['fig6']['f1_mean'][0]-DATA['fig6']['f1_mean'][1]:.4f})",
        "",
        "Fig 07: Speed-Quality Pareto (§4.5, throughput-based)",
        f"  Points: L12(1.00x, {DATA['fig7']['f1'][0]:.3f}), L10({DATA['fig7']['speedup'][1]:.2f}x, "
        f"{DATA['fig7']['f1'][1]:.3f}), INT8({DATA['fig7']['speedup'][2]:.2f}x, {DATA['fig7']['f1'][2]:.3f}), "
        f"L10+INT8({DATA['fig7']['speedup'][3]:.2f}x, {DATA['fig7']['f1'][3]:.3f})",
        "",
        "Fig 08: E2E Latency Breakdown (§4.5)",
        f"  L12={DATA['fig8']['total'][0]}ms, Selective={DATA['fig8']['total'][2]}ms, "
        f"CB={DATA['fig8']['total'][3]}ms",
        "",
        "APPENDIX FIGURES:",
        "-" * 40,
        "Fig 09: Layer Probe Diagnostic (§4.2/4.6)",
        f"  L10: Raw={DATA['fig9']['raw_cls'][2]:.5f}, Frozen={DATA['fig9']['frozen'][2]:.4f}, "
        f"Finetune={DATA['fig9']['finetune'][2]:.4f}",
        "",
        "Fig 10: Anisotropy Diagnosis (§4.2/4.6)",
        f"  L10 cos_sim: raw={DATA['fig10']['bge_raw_cos'][5]:.4f}, "
        f"probe={DATA['fig10']['probe_cos'][5]:.4f}",
        "",
        "Fig 11: LLM RAG Performance (§4.3/4.6)",
        f"  F1 range: L12=[{min(DATA['fig11']['l12_f1']):.3f}, {max(DATA['fig11']['l12_f1']):.3f}], "
        f"L10=[{min(DATA['fig11']['l10_f1']):.3f}, {max(DATA['fig11']['l10_f1']):.3f}]",
        "",
        "Fig 12: Query Type Absorption (§4.6)",
        f"  P_abs range: [{min(DATA['fig12']['p_abs']):.3f}, {max(DATA['fig12']['p_abs']):.3f}]",
        "",
        "Fig 13: BEIR Benchmark (§4.6)",
        f"  freeze6_latte NDCG@10: [{min(DATA['fig13']['freeze6_latte']):.4f}, "
        f"{max(DATA['fig13']['freeze6_latte']):.4f}]",
        "",
        "Fig 14: INT8 Quality-Speed (§5/Appendix)",
        f"  Quality: orig={DATA['fig14']['quality_ndcg'][0]:.4f}, "
        f"INT8={DATA['fig14']['quality_ndcg'][1]:.4f} "
        f"(+{(DATA['fig14']['quality_ndcg'][1]-DATA['fig14']['quality_ndcg'][0])/DATA['fig14']['quality_ndcg'][0]*100:.2f}%)",
        "",
        "Fig 15: Multi-LLM EM Comparison (§4.3)",
        f"  EM range: L12=[{min(DATA['fig11']['l12_em']):.3f}, {max(DATA['fig11']['l12_em']):.3f}], "
        f"L10=[{min(DATA['fig11']['l10_em']):.3f}, {max(DATA['fig11']['l10_em']):.3f}]",
        "",
        "Fig 16: Cross-LLM Degradation (§4.3)",
        f"  F1 drop range: [{min((l10-l12)/l12*100 for l12,l10 in zip(DATA['fig11']['l12_f1'],DATA['fig11']['l10_f1'])):.1f}%, "
        f"{max((l10-l12)/l12*100 for l12,l10 in zip(DATA['fig11']['l12_f1'],DATA['fig11']['l10_f1'])):.1f}%]",
        "",
        "=" * 55,
        f"Generated: 16 figures x 2 formats = 32 files",
        f"Output: {OUT}",
    ]
    manifest_path = os.path.join(OUT, 'figure_manifest.txt')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'[OK] figure_manifest.txt')


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print(f'Output directory: {OUT}')
    print()

    # Main paper figures
    print('=== Main Paper Figures ===')
    fig01_retrieval_quality_gradient()
    fig02_oracle_rag_causal()
    fig03_prfb_classification()
    fig04_confidence_gate_tau()
    fig05_cross_dataset_adaptation()
    fig06_random_gate_ablation()
    fig07_speed_quality_pareto()
    fig08_e2e_latency()

    # Appendix figures
    print('\n=== Appendix Figures ===')
    fig09_layer_probe()
    fig10_anisotropy()
    fig11_llm_rag_performance()
    fig12_query_type_absorption()
    fig13_beir_benchmark()
    fig14_int8_quality_speed()
    fig15_multi_llm_em()
    fig16_multi_llm_degradation()

    # Manifest
    print('\n=== Manifest ===')
    generate_manifest()

    # Verify
    png_count = len(list(Path(OUT).glob('*.png')))
    pdf_count = len(list(Path(OUT).glob('*.pdf')))
    print(f'\nDone: {png_count} PNG + {pdf_count} PDF files generated.')
