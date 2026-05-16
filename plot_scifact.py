import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':15,
    'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,
    'legend.fontsize':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'grid.alpha':0.22,'grid.linestyle':'--',
    'figure.dpi':150,'savefig.dpi':300,'savefig.bbox':'tight','savefig.facecolor':'white',
})

C_OURS  = '#00C96E'
C_BASE  = '#5B8DEF'
C_NAIVE = '#F28C38'
C_CB    = '#94A3B8'
C_L10   = '#38BDF8'
C_ANNOT = '#1E293B'
C_RED   = '#F43F5E'
OUT     = r'F:\536rag'

fig, axes = plt.subplots(1, 3, figsize=(15, 5.8),
                         gridspec_kw={'width_ratios': [1.6, 1, 1]})

# ── Left: main bar chart ────────────────────────────────────────────────────
ax = axes[0]

labels = [
    'Closed-book\n(no retrieval)',
    'L12 RAG\n(full encoder)',
    'L10 RAG\n(early exit)',
    'Gated L10\n(ours, τ=0.60)',
]
f1_vals = [0.590, 0.732, 0.744, 0.763]
colors  = [C_CB,  C_BASE, C_L10, C_OURS]
x = np.arange(len(labels))
w = 0.55

bars = ax.bar(x, f1_vals, w, color=colors, edgecolor='white',
              linewidth=0.8, zorder=3, alpha=0.92)

# Value labels on top
for bar, val in zip(bars, f1_vals):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.004,
            f'{val:.3f}', ha='center', va='bottom',
            fontsize=13, fontweight='bold', color=C_ANNOT)

# Highlight "ours" bar
ax.bar(3, f1_vals[3], w, color='none', edgecolor=C_OURS,
       linewidth=2.5, zorder=4)

# +29.3% arrow: closed-book -> gated
ax.annotate('',
            xy=(3, f1_vals[3]),
            xytext=(0, f1_vals[0]),
            arrowprops=dict(arrowstyle='<->',
                            color=C_OURS, lw=2.0,
                            connectionstyle='arc3,rad=-0.25'))
ax.text(1.5, 0.685,
        '+29.3% F1\n(+0.173 absolute)',
        ha='center', fontsize=11.5, fontweight='bold', color=C_OURS,
        bbox=dict(boxstyle='round,pad=0.35', fc='#ECFDF5',
                  ec=C_OURS, lw=1.5))

# L12 reference line
ax.axhline(0.732, color=C_BASE, linewidth=1.1, linestyle='--',
           alpha=0.6, label='L12 RAG reference (0.732)')

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11.5)
ax.set_ylabel('F1 Score', fontsize=13)
ax.set_ylim(0.50, 0.84)
ax.set_title('SciFact: All Methods\n(Scientific Fact-Checking, n=168)',
             fontsize=14, pad=10)
ax.legend(loc='lower right', framealpha=0.85, fontsize=10)

# "Retrieval-friendly" badge
ax.text(3.38, 0.53,
        'Retrieval-\nfriendly\ndataset',
        ha='center', fontsize=9.5, color='#059669',
        bbox=dict(boxstyle='round,pad=0.3', fc='#ECFDF5',
                  ec='#059669', lw=1.0))

# ── Middle: Gate behavior pie ───────────────────────────────────────────────
ax2 = axes[1]

sizes  = [98, 2]
clrs   = [C_OURS, C_CB]
labels2 = ['L10 RAG\n(98%)', 'Closed-book\nfallback (2%)']
explode = (0.04, 0.12)

wedges, texts, autotexts = ax2.pie(
    sizes, labels=labels2, colors=clrs, explode=explode,
    autopct='%1.0f%%', startangle=90,
    textprops={'fontsize': 12},
    pctdistance=0.65,
    wedgeprops=dict(edgecolor='white', linewidth=2),
)
autotexts[0].set_fontsize(14)
autotexts[0].set_fontweight('bold')
autotexts[0].set_color('white')
autotexts[1].set_fontsize(11)
autotexts[1].set_color(C_ANNOT)

ax2.set_title('Gate Decision\n(SciFact, τ = 0.60)',
              fontsize=14, pad=10)

# Annotation: gate dormant
ax2.text(0, -1.52,
         'Gate nearly dormant:\nHigh retrieval confidence\nthroughout SciFact',
         ha='center', fontsize=10.5, color='#6B7280', fontstyle='italic')

# ── Right: NQ vs SciFact contrast (P/R/F rates) ───────────────────────────
ax3 = axes[2]

categories = ['R (retrieval\nhelps)', 'F (distraction)']
nq_vals    = [15.1, 22.3]
sf_vals    = [26.8, 15.5]
xc = np.arange(2)
wc = 0.32

b1 = ax3.bar(xc - wc/2, nq_vals, wc,
             label='NQ Open (factoid)', color='#F59E0B',
             edgecolor='white', linewidth=0.8, alpha=0.88)
b2 = ax3.bar(xc + wc/2, sf_vals, wc,
             label='SciFact (scientific)', color='#10B981',
             edgecolor='white', linewidth=0.8, alpha=0.88)

for bar, val in zip(b1, nq_vals):
    ax3.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.4,
             f'{val}%', ha='center', va='bottom',
             fontsize=12, fontweight='bold', color='#92400E')

for bar, val in zip(b2, sf_vals):
    ax3.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.4,
             f'{val}%', ha='center', va='bottom',
             fontsize=12, fontweight='bold', color='#065F46')

# Arrows showing the flip
ax3.annotate('', xy=(0 + wc/2, sf_vals[0]),
             xytext=(0 - wc/2, nq_vals[0]),
             arrowprops=dict(arrowstyle='->', color='#10B981', lw=2.0))
ax3.annotate('', xy=(1 + wc/2, sf_vals[1]),
             xytext=(1 - wc/2, nq_vals[1]),
             arrowprops=dict(arrowstyle='->', color='#10B981', lw=2.0))

ax3.set_xticks(xc)
ax3.set_xticklabels(categories, fontsize=12)
ax3.set_ylabel('Percentage of Queries (%)', fontsize=13)
ax3.set_title('Why SciFact Behaves Differently\n(R > F: retrieval helps more than hurts)',
              fontsize=13, pad=10)
ax3.set_ylim(0, 35)
ax3.legend(fontsize=10.5, loc='upper left')

# Flip annotation
ax3.text(0.5, 29.5,
         'Pattern flips:\nSciFact R > F\nNQ: F > R',
         ha='center', fontsize=10.5,
         color=C_ANNOT, fontstyle='italic',
         bbox=dict(boxstyle='round,pad=0.3',
                   fc='#F0FDF4', ec='#10B981', lw=1.0))

# ── Overall title ────────────────────────────────────────────────────────────
fig.suptitle(
    'SciFact Cross-Dataset Validation: Gate Self-Adapts to Retrieval-Friendly Tasks',
    fontsize=15, fontweight='bold', y=1.01
)

plt.tight_layout()
plt.savefig(f'{OUT}\\fig8_scifact.png')
plt.close()
print('[OK] fig8_scifact.png')
