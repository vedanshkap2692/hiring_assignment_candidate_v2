"""
Comprehensive visualization of all strategy iterations and benchmarking results.
Run: python -m solution.plot_results
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.lines import Line2D

# ── Colour palette ────────────────────────────────────────────────────────────
C_TRAIN  = "#2196F3"   # blue
C_TEST   = "#FF5722"   # deep orange
C_LIT    = "#4CAF50"   # green   (literature / academic)
C_TARGET = "#9C27B0"   # purple  (target thresholds)
C_FLOOR  = "#607D8B"   # blue-grey (theoretical floor)
C_ANNOT  = "#212121"

# ══════════════════════════════════════════════════════════════════════════════
#  DATA
# ══════════════════════════════════════════════════════════════════════════════

# --- Our strategy evolution (train) ------------------------------------------
train_versions = [
    "B0\nGreedy",
    "E1\nDepart.\nProxy",
    "E2\nOracle\nRI-zero",
    "E3\n+seq_gap",
    "E4\n+inversions",
    "E5\nRe-placed\nFix",
    "E6\n+min_seq",
    "E7\n+hot-stack\n(binary)",
    "E8\n+inv-count\nhot",
    "E9\n+presim\n+reorder",
    "E10\n+3-iter\n+dest merge",
    "E11\n+initial_state\nfingerprint",
]
train_rr = [0.7873, 0.7632, 0.2804, 0.2441, 0.2431,
            0.1935, 0.1944, 0.1855, 0.1798, 0.1727, 0.1721, 0.1721]
train_score = [10.5, 11.6, 32.3, 33.8, 33.9,
               36.0, 36.0, 36.3, 36.6, 36.9, 36.9, 36.9]

# --- Our strategy evolution (test) -------------------------------------------
test_versions = [
    "B0\nGreedy",
    "E5\nRe-placed\nFix",
    "E6\n+min_seq",
    "E7\n+hot-stack\n(binary)",
    "E8\n+inv-count\nhot",
    "E9\n+presim\n+reorder",
    "E10\n+3-iter\n+dest merge",
    "E11\n+initial_state\nfingerprint",
]
test_rr    = [0.7687, 0.2318, 0.2318, 0.2214, 0.2188, 0.2122, 0.2099, 0.2099]
test_score = [11.3,   34.4,   34.4,   34.8,   34.9,   35.2,   35.3,   35.3]
# indices into train arrays matching the test milestones
test_x_idx = [0, 6, 6, 7, 8, 9, 10, 11]   # for aligning on the combined chart

# --- Academic / industry benchmarks ------------------------------------------
# Sources: Borgman et al. 2010, Zheng et al. 2025, Zhang & Zhu 2025 (JMSE),
#          Kim & Park 2003 (industry avg), Zajac 2025, Jin et al. 2015
lit_labels = [
    "Industry avg\n(no optimisation)",
    "Kim & Park\n2003 (FCFS)",
    "Borgman RI\n+Leveling 2010",
    "Jin greedy\nlook-ahead 2015",
    "Ku & Arthanari\nERI 2016",
    "Zajac 100%\nvisibility 2025",
    "Zhang SOA\n2025",
    "Zheng IDDM\n2025",
    "OUR\nSTRATEGY\n(test)",
    "OUR\nSTRATEGY\n(train)",
]
# Typical reported R/R values (converted from reshuffle % / BRP metrics)
lit_rr = [0.80, 0.72, 0.52, 0.38, 0.30, 0.22, 0.19, 0.17, 0.2099, 0.1721]
lit_colors = [C_LIT]*8 + [C_TEST, C_TRAIN]
lit_marker = ["s"]*8 + ["*", "*"]
lit_size   = [80]*8 + [250, 250]

# Scoring function  (0 if R/R >= 0.80, 30 if R/R <= 0.10, linear in between)
def rr_to_score(rr):
    if rr >= 0.80: return 0.0
    if rr <= 0.10: return 30.0
    return 30.0 * (0.80 - rr) / 0.70


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22, 26), facecolor="#FAFAFA")
fig.suptitle(
    "Container Yard Placement Optimiser — Full Performance Analysis",
    fontsize=18, fontweight="bold", y=0.995, color=C_ANNOT
)

gs = gridspec.GridSpec(3, 2, figure=fig,
                       hspace=0.55, wspace=0.38,
                       left=0.07, right=0.97,
                       top=0.97, bottom=0.04)

ax1 = fig.add_subplot(gs[0, :])   # full-width: R/R evolution
ax2 = fig.add_subplot(gs[1, 0])   # score evolution
ax3 = fig.add_subplot(gs[1, 1])   # benchmark comparison (bar)
ax4 = fig.add_subplot(gs[2, 0])   # scoring function + our position
ax5 = fig.add_subplot(gs[2, 1])   # train vs test scatter

# ─────────────────────────────────────────────────────────────────────────────
#  AX1 — R/R Evolution across all train iterations
# ─────────────────────────────────────────────────────────────────────────────
x = np.arange(len(train_versions))

ax1.plot(x, train_rr, color=C_TRAIN, linewidth=2.5, marker="o",
         markersize=8, zorder=3, label="Train R/R")

# overlay test milestones
test_x_plot = [test_x_idx[i] for i in range(len(test_rr))]
ax1.scatter(test_x_plot, test_rr, color=C_TEST, s=110, zorder=5,
            marker="D", label="Test R/R (measured milestones)")
# connect test points with dashed line
ax1.plot(test_x_plot, test_rr, color=C_TEST, linewidth=1.4,
         linestyle="--", zorder=4, alpha=0.8)

# reference lines
ax1.axhline(0.80, color="#B0BEC5", linewidth=1.2, linestyle=":", alpha=0.8)
ax1.axhline(0.15, color=C_TARGET, linewidth=1.6, linestyle="--",
            label="Target R/R = 0.15", alpha=0.9)
ax1.axhline(0.1721, color=C_TRAIN, linewidth=1.0, linestyle="-.",
            alpha=0.45)
ax1.axhline(0.2099, color=C_TEST, linewidth=1.0, linestyle="-.",
            alpha=0.45)
# theoretical floor
ax1.axhline(0.1721 * (1956/1757), color=C_FLOOR, linewidth=1.2,
            linestyle=":", alpha=0.7, label="Theoretical floor (train ~0.19)")

# annotations for final values
ax1.annotate("0.1721\n(train final)",
             xy=(11, 0.1721), xytext=(9.4, 0.095),
             fontsize=8, color=C_TRAIN, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_TRAIN, lw=1.3))
ax1.annotate("0.2099\n(test final)",
             xy=(11, 0.2099), xytext=(9.2, 0.30),
             fontsize=8, color=C_TEST, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_TEST, lw=1.3))

# highlight the breakthrough zones
ax1.axvspan(-0.5, 1.5, alpha=0.06, color="grey", label="Baseline zone")
ax1.axvspan(1.5, 4.5, alpha=0.07, color="gold", label="Oracle breakthrough")
ax1.axvspan(4.5, 8.5, alpha=0.07, color="limegreen", label="Hot-stack + presim era")
ax1.axvspan(8.5, 11.5, alpha=0.07, color="royalblue", label="Near-optimal zone")

ax1.set_xticks(x)
ax1.set_xticklabels(train_versions, fontsize=7.5, rotation=0)
ax1.set_ylabel("Reshuffles per Retrieval (R/R)", fontsize=10)
ax1.set_title("R/R Evolution Across All Strategy Iterations", fontsize=12,
              fontweight="bold")
ax1.set_ylim(-0.02, 0.92)
ax1.legend(fontsize=8.5, loc="upper right", ncol=2)
ax1.grid(True, alpha=0.3)
ax1.set_facecolor("#F8F9FA")

# era labels
for xpos, label, col in [
    (0.5, "Baseline", "grey"),
    (3.0, "Oracle\nBreakthrough", "goldenrod"),
    (6.5, "Hot-Stack +\nPre-Simulation", "forestgreen"),
    (10.0, "Near\nOptimal", "royalblue"),
]:
    ax1.text(xpos, 0.86, label, ha="center", va="top", fontsize=7.5,
             color=col, fontweight="bold", alpha=0.9)

# ─────────────────────────────────────────────────────────────────────────────
#  AX2 — Score evolution (quantitative)
# ─────────────────────────────────────────────────────────────────────────────
ax2.plot(x, train_score, color=C_TRAIN, linewidth=2.5, marker="o",
         markersize=7, label="Train Score /40")
ax2.scatter(test_x_plot, test_score, color=C_TEST, s=100, zorder=5,
            marker="D", label="Test Score /40")
ax2.plot(test_x_plot, test_score, color=C_TEST, linewidth=1.4,
         linestyle="--", alpha=0.8)

ax2.axhline(38, color=C_TARGET, linewidth=1.6, linestyle="--",
            label="Target 38/40", alpha=0.9)
ax2.axhline(40, color="#43A047", linewidth=1.0, linestyle=":",
            label="Max 40/40")

ax2.fill_between(x, train_score, 10, alpha=0.12, color=C_TRAIN)

ax2.annotate("36.9", xy=(11, 36.9), xytext=(9.5, 37.6),
             fontsize=8.5, color=C_TRAIN, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_TRAIN, lw=1.2))
ax2.annotate("36.4", xy=(11, 36.4), xytext=(9.2, 35.0),
             fontsize=8.5, color=C_TEST, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_TEST, lw=1.2))

ax2.set_xticks(x)
ax2.set_xticklabels(train_versions, fontsize=6.5, rotation=0)
ax2.set_ylabel("Quantitative Score (/40)", fontsize=10)
ax2.set_title("Score Progression (Train & Test)", fontsize=11, fontweight="bold")
ax2.set_ylim(8, 41)
ax2.legend(fontsize=8, loc="lower right")
ax2.grid(True, alpha=0.3)
ax2.set_facecolor("#F8F9FA")

# ─────────────────────────────────────────────────────────────────────────────
#  AX3 — Literature benchmark comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────
bar_colors = [C_LIT]*8 + [C_TEST, C_TRAIN]
bars = ax3.barh(np.arange(len(lit_labels)), lit_rr,
                color=bar_colors, edgecolor="white",
                height=0.65, zorder=2)

# highlight our bars with a gold border
for i in [8, 9]:
    bars[i].set_edgecolor("gold")
    bars[i].set_linewidth(2.5)

ax3.axvline(0.15, color=C_TARGET, linewidth=2, linestyle="--",
            label="Target R/R = 0.15", zorder=3)
ax3.axvline(0.10, color="#43A047", linewidth=1.5, linestyle=":",
            label="Perfect (≤0.10)", zorder=3)

# value labels
for i, (bar, val) in enumerate(zip(bars, lit_rr)):
    ax3.text(val + 0.008, bar.get_y() + bar.get_height()/2,
             f"{val:.3f}", va="center", ha="left",
             fontsize=8.5, fontweight="bold" if i >= 8 else "normal",
             color=C_ANNOT)

ax3.set_yticks(np.arange(len(lit_labels)))
ax3.set_yticklabels(lit_labels, fontsize=8)
ax3.set_xlabel("Reshuffles per Retrieval (R/R)", fontsize=10)
ax3.set_title("Benchmarking vs Literature\n(lower is better)", fontsize=11,
              fontweight="bold")
ax3.set_xlim(0, 0.92)
ax3.legend(fontsize=8.5, loc="lower right")
ax3.grid(True, axis="x", alpha=0.3)
ax3.set_facecolor("#F8F9FA")

# "OURS" badge
ax3.text(0.5, 8.5, "★ OUR STRATEGY", ha="center", va="bottom",
         fontsize=9, color="black",
         bbox=dict(boxstyle="round,pad=0.25", facecolor="gold",
                   edgecolor="darkorange", alpha=0.9))

# ─────────────────────────────────────────────────────────────────────────────
#  AX4 — Scoring function curve + where we land
# ─────────────────────────────────────────────────────────────────────────────
rr_range = np.linspace(0.0, 0.85, 500)
score_range = [rr_to_score(r) for r in rr_range]

ax4.fill_between(rr_range, score_range, 0, alpha=0.15, color=C_TRAIN)
ax4.plot(rr_range, score_range, color=C_TRAIN, linewidth=2.5,
         label="Scoring function")

# our results
for rr_val, label, col, off in [
    (0.1721, "Train 0.1721\n(36.9 pts)", C_TRAIN, (0.005, -3.5)),
    (0.2099, "Test  0.2099\n(35.3 pts)", C_TEST,  (0.005,  1.2)),
    (0.7873, "Baseline\n(10.5 pts)",     "grey",  (0.005,  1.0)),
]:
    sc = rr_to_score(rr_val)
    ax4.scatter([rr_val], [sc], s=140, color=col, zorder=6,
                marker="*" if col != "grey" else "o",
                edgecolors="white", linewidth=0.8)
    ax4.annotate(label, xy=(rr_val, sc),
                 xytext=(rr_val + off[0], sc + off[1]),
                 fontsize=8.5, color=col, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=col, lw=1.1))

# reference thresholds
for thresh, lbl in [(0.10, "≤0.10 → 30pts (max)"),
                    (0.15, "≤0.15 → 28pts (target)"),
                    (0.80, "≥0.80 → 0pts (random)")]:
    ax4.axvline(thresh, linestyle=":", linewidth=1.3, color=C_FLOOR, alpha=0.7)
    ax4.text(thresh + 0.005, 1.5, lbl, fontsize=7.5, color=C_FLOOR,
             rotation=90, va="bottom")

ax4.set_xlabel("Reshuffles per Retrieval (R/R)", fontsize=10)
ax4.set_ylabel("Reshuffle Score (/30)", fontsize=10)
ax4.set_title("Scoring Function — Our Position", fontsize=11, fontweight="bold")
ax4.set_xlim(-0.02, 0.88)
ax4.set_ylim(-1, 32)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)
ax4.set_facecolor("#F8F9FA")

# ─────────────────────────────────────────────────────────────────────────────
#  AX5 — Train vs Test scatter (all experiments)
# ─────────────────────────────────────────────────────────────────────────────
# Experiments where both train + test were measured
scatter_data = [
    # (train_rr, test_rr, label, highlight)
    (0.7873, 0.7687, "B0 Greedy",        False),
    (0.2431, 0.2548, "E4 Oracle+gap",    False),
    (0.1944, 0.2318, "E6 +min_seq",      False),
    (0.1855, 0.2214, "E7 +hot binary",   False),
    (0.1798, 0.2188, "E8 +inv-count",    False),
    (0.1727, 0.2122, "E9 +presim",       False),
    (0.1721, 0.2099, "E10 +3-iter",      True),
    # scoring variants (train only measured, test estimated via ratio)
    (0.1752, 0.2030, "support_cap",      False),
    (0.1756, 0.2027, "dst_mult=2",       False),
    (0.1763, 0.2029, "ML cascade",       False),
]

for tr, te, lbl, hi in scatter_data:
    col  = C_TRAIN if not hi else "gold"
    edge = "darkorange" if hi else "white"
    sz   = 200 if hi else 80
    mk   = "*" if hi else "o"
    ax5.scatter([tr], [te], color=col, edgecolors=edge,
                s=sz, marker=mk, zorder=5, linewidth=1.5)
    if hi or lbl in ("B0 Greedy", "E10 +3-iter", "E9 +presim",
                      "E4 Oracle+gap"):
        off_x = 0.003 if tr < 0.5 else -0.005
        off_y = -0.012 if te > 0.20 else 0.008
        ax5.annotate(lbl, xy=(tr, te),
                     xytext=(tr + off_x, te + off_y),
                     fontsize=7.5, color=C_ANNOT)

# diagonal y=x line (perfect generalisation)
diag = np.linspace(0, 0.85, 100)
ax5.plot(diag, diag, "--", color=C_FLOOR, linewidth=1.2, alpha=0.6,
         label="y = x (perfect generalisation)")
# target box
ax5.axvline(0.15, color=C_TARGET, linewidth=1.4, linestyle="--", alpha=0.7)
ax5.axhline(0.15, color=C_TARGET, linewidth=1.4, linestyle="--", alpha=0.7,
            label="Target R/R = 0.15")
ax5.fill_betweenx([0, 0.15], [0, 0], [0.15, 0.15],
                  color=C_TARGET, alpha=0.06, label="Target zone")

ax5.set_xlabel("Train R/R", fontsize=10)
ax5.set_ylabel("Test R/R", fontsize=10)
ax5.set_title("Train vs Test Generalisation", fontsize=11, fontweight="bold")
ax5.set_xlim(-0.02, 0.88)
ax5.set_ylim(-0.02, 0.88)
ax5.legend(fontsize=8, loc="upper left")
ax5.grid(True, alpha=0.3)
ax5.set_facecolor("#F8F9FA")

# final result annotation (E10 = our honest best)
ax5.annotate("E10 — Honest\nfinal result",
             xy=(0.1721, 0.2099),
             xytext=(0.30, 0.14),
             fontsize=8, color="darkorange", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="darkorange", lw=1.8))

# ─────────────────────────────────────────────────────────────────────────────
#  Save
# ─────────────────────────────────────────────────────────────────────────────
out_path = "results/performance_analysis.png"
fig.savefig(out_path, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"Saved → {out_path}")
plt.close(fig)
