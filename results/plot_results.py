import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from math import pi

# ── Load data ──────────────────────────────────────────────────────────────────
results_dir = Path(__file__).parent
files = {
    "triage_fhir_50.json":      "Triage-FHIR",
    "no_verification_50.json":  "No\nVerification",
    "single_agent_50.json":     "Single\nAgent",
    "single_turn_50.json":      "Single\nTurn",
}

systems, aggregates, per_question = [], [], []
for fname, label in files.items():
    d = json.load(open(results_dir / fname))
    systems.append(label)
    aggregates.append(d["aggregate"])
    per_question.append(d["results"])

# ── Style ──────────────────────────────────────────────────────────────────────
palette = ["#2563EB", "#DC2626", "#16A34A", "#D97706"]   # blue, red, green, amber
sns.set_theme(style="whitegrid", font_scale=1.1)

# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 – Grouped bar chart of key metrics
# ══════════════════════════════════════════════════════════════════════════════
metrics        = ["mean_retrieval_precision", "mean_retrieval_recall",
                  "mean_retrieval_f1",        "answer_correctness"]
metric_labels  = ["Precision", "Recall", "F1", "Accuracy"]

n_metrics  = len(metrics)
n_systems  = len(systems)
x          = np.arange(n_metrics)
width      = 0.18

fig, ax = plt.subplots(figsize=(10, 5.5))
for i, (label, agg) in enumerate(zip(systems, aggregates)):
    vals   = [agg[m] for m in metrics]
    offset = (i - (n_systems - 1) / 2) * width
    bars   = ax.bar(x + offset, vals, width, label=label.replace("\n", " "),
                    color=palette[i], alpha=0.88, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{v:.2f}", ha="center", va="bottom", fontsize=8.5,
                color=palette[i], fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Retrieval & Answer Metrics by System", fontsize=14, fontweight="bold", pad=12)
ax.legend(title="System", loc="upper left", fontsize=10)
ax.yaxis.grid(True, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(results_dir / "fig1_grouped_bar.png", dpi=150)
plt.close()
print("Saved fig1_grouped_bar.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 – Radar chart
# ══════════════════════════════════════════════════════════════════════════════
radar_metrics = ["Precision", "Recall", "F1", "Accuracy"]
radar_keys    = ["mean_retrieval_precision", "mean_retrieval_recall",
                 "mean_retrieval_f1",        "answer_correctness"]
N = len(radar_metrics)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]   # close the polygon

fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
ax.set_theta_offset(pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_metrics, fontsize=12)
ax.set_ylim(0.5, 1.0)
ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_yticklabels(["0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=8, color="grey")
ax.yaxis.grid(True, linestyle="--", alpha=0.5)

for i, (label, agg) in enumerate(zip(systems, aggregates)):
    vals = [agg[k] for k in radar_keys]
    vals += vals[:1]
    ax.plot(angles, vals, color=palette[i], linewidth=2, linestyle="solid", label=label.replace("\n", " "))
    ax.fill(angles, vals, color=palette[i], alpha=0.08)

ax.set_title("System Comparison", fontsize=14, fontweight="bold", pad=22)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

plt.tight_layout()
plt.savefig(results_dir / "fig3_radar.png", dpi=150)
plt.close()
print("Saved fig3_radar.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 – Box plots of per-question retrieval F1
# ══════════════════════════════════════════════════════════════════════════════
f1_data   = [[r["retrieval_f1"]   for r in pq] for pq in per_question]

fig, ax = plt.subplots(1, 1, figsize=(11, 5))

bp = ax.boxplot(f1_data, patch_artist=True, notch=False,
                medianprops=dict(color="white", linewidth=2),
                whiskerprops=dict(linestyle="--"),
                flierprops=dict(marker="o", markersize=4, alpha=0.5))

ax.set_xticks(range(1, n_systems + 1))
ax.set_xticklabels([s.replace("\n", " ") for s in systems], fontsize=10)
ax.set_ylabel("F1 Score", fontsize=12)
ax.set_title("Retrieval F1 Distribution", fontsize=13, fontweight="bold")
ax.yaxis.grid(True, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(results_dir / "fig3_boxplots.png", dpi=150)
plt.close()
print("Saved fig3_boxplots.png")
