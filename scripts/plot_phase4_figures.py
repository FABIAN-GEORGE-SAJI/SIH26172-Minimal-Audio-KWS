#!/usr/bin/env python3
"""
Phase 4 - Task 5.1: Generate Publication Figures
1. reports/figures/02_structure_vs_size_curve.png (5 Families Comparison)
2. reports/figures/05_unsupervised_topology_vs_discrimination.png (Thesis Figure)
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9.5

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.config import PROJECT_ROOT
proj_dir = PROJECT_ROOT
reports_dir = proj_dir / "reports"
fig_dir = reports_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

df_all = pd.read_csv(reports_dir / "phase4_all_families_results.csv")
df_cluster = pd.read_csv(reports_dir / "phase4_unsupervised_clustering.csv")

# 5 Families Style Specification (Prefix matching guarantees robust join across all CSV naming variants)
FAMILIES = [
    {"prefix": "Family A", "label": "Family A (DSP Pruning)",       "color": "#1f77b4", "marker": "o", "lw": 2.5, "ls": "-"},
    {"prefix": "Family B", "label": "Family B (PCA Linear)",        "color": "#2ca02c", "marker": "s", "lw": 2.0, "ls": "--"},
    {"prefix": "Family C", "label": "Family C (Conv2D AE Audited)", "color": "#d62728", "marker": "^", "lw": 2.0, "ls": "-."},
    {"prefix": "Family D", "label": "Family D (Gaussian RP / JL)",  "color": "#9467bd", "marker": "D", "lw": 1.8, "ls": ":"},
    {"prefix": "Family E", "label": "Family E (Out-of-Sample UMAP)","color": "#ff7f0e", "marker": "v", "lw": 1.8, "ls": "-"},
]

# -----------------------------------------------------------------------------
# Figure 2: Updated 4-Panel Structure vs Size Curve across 5 Families
# -----------------------------------------------------------------------------
print("Generating 02_structure_vs_size_curve.png...")
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Panel (a): Out-of-sample Variance Explained (R^2)
ax = axes[0, 0]
for fam in FAMILIES:
    sub = df_all[df_all["family"].str.startswith(fam["prefix"])].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["variance_explained_r2"], marker=fam["marker"],
                color=fam["color"], label=fam["label"], lw=fam["lw"], ls=fam["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Held-Out Test Variance $R^2$")
ax.set_title("(a) Out-of-Sample Reconstruction Variance ($R^2$)", fontweight="bold")
ax.set_ylim(-0.04, 1.08)
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)

# Panel (b): Manifold Trustworthiness & Continuity
ax = axes[0, 1]
for fam in FAMILIES:
    sub = df_all[df_all["family"].str.startswith(fam["prefix"])].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["trustworthiness_k15"], marker=fam["marker"],
                color=fam["color"], label=fam["label"], lw=fam["lw"], ls=fam["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Manifold Trustworthiness ($k=15$)")
ax.set_title("(b) Local Topology Preservation (Trustworthiness $k=15$)", fontweight="bold")
ax.set_ylim(0.48, 1.06)
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)

# Panel (c): Operational Wake Discrimination (Test PR-AUC)
ax = axes[1, 0]
for fam in FAMILIES:
    sub = df_all[df_all["family"].str.startswith(fam["prefix"])].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["test_pr_auc"], marker=fam["marker"],
                color=fam["color"], label=fam["label"], lw=fam["lw"], ls=fam["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Held-Out Test PR-AUC")
ax.set_title("(c) Operational Wake Discrimination: Held-Out Test PR-AUC", fontweight="bold")
ax.set_ylim(-0.02, 1.06)
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)

# Annotate Optimal Elbow on PR-AUC
elbow = df_all[(df_all["family"].str.startswith("Family A")) & (df_all["config"] == "pruned_8x26")].iloc[0]
ax.scatter([elbow["dim_d"]], [elbow["test_pr_auc"]], color="gold", edgecolor="black", s=160, zorder=5)
ax.annotate(f"Optimal Elbow (8x26)\nd=208, PR-AUC={elbow['test_pr_auc']:.3f}\n(Exceeds d=4040 Baseline)",
            xy=(elbow["dim_d"], elbow["test_pr_auc"]),
            xytext=(10, 0.82),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
            fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="orange"))

# Panel (d): Operational Sensitivity (Val-Calibrated TPR @ 1.0% FAR)
ax = axes[1, 1]
for fam in FAMILIES:
    sub = df_all[df_all["family"].str.startswith(fam["prefix"])].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["val_calib_tpr_1pct_far"] * 100, marker=fam["marker"],
                color=fam["color"], label=fam["label"], lw=fam["lw"], ls=fam["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Test TPR @ 1.0% Val-Calibrated FAR (%)")
ax.set_title("(d) Operational Wake Sensitivity: TPR @ 1.0% FAR (%)", fontweight="bold")
ax.set_ylim(-3, 105)
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)

ax.scatter([elbow["dim_d"]], [elbow["val_calib_tpr_1pct_far"] * 100], color="gold", edgecolor="black", s=160, zorder=5)
ax.annotate(f"Peak Sensitivity: {elbow['val_calib_tpr_1pct_far']*100:.1f}%\n208 Bytes INT8 (19.4x compact)",
            xy=(elbow["dim_d"], elbow["val_calib_tpr_1pct_far"] * 100),
            xytext=(8, 80),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
            fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="orange"))

# Build single shared horizontal legend at the top
handles, labels = axes[0, 0].get_legend_handles_labels()
collapse_patch = mpatches.Patch(color="mistyrose", alpha=0.6, label="Acoustic Collapse Zone ($d < 52$)")
handles.append(collapse_patch)
labels.append("Acoustic Collapse Zone ($d < 52$)")

fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
           ncol=3, frameon=True, fontsize=10.0)

fig.suptitle("Structure vs. Size Pareto Frontier across 5 Audio Representation Families",
             fontsize=14, fontweight="bold", y=0.995)
fig.subplots_adjust(top=0.91, bottom=0.06, left=0.07, right=0.97, hspace=0.25, wspace=0.18)

fig.savefig(fig_dir / "02_structure_vs_size_curve.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved 02_structure_vs_size_curve.png successfully!")

# -----------------------------------------------------------------------------
# Figure 5: Unsupervised Topology vs Discrimination (Thesis Figure)
# -----------------------------------------------------------------------------
print("Generating 05_unsupervised_topology_vs_discrimination.png...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

# Panel 1: Global Variance R^2 vs Wake PR-AUC (Metric Divergence)
for fam in FAMILIES:
    sub = df_all[df_all["family"].str.startswith(fam["prefix"])].sort_values("dim_d")
    if len(sub) > 0:
        ax1.scatter(sub["variance_explained_r2"], sub["test_pr_auc"],
                    s=75, color=fam["color"], label=fam["label"],
                    edgecolors="black", linewidths=0.6, alpha=0.85, zorder=3)
        ax1.plot(sub["variance_explained_r2"], sub["test_pr_auc"],
                 color=fam["color"], lw=1.3, ls=fam["ls"], alpha=0.65, zorder=2)

ax1.set_xlabel("Global Reconstruction Variance ($R^2$ on Test)")
ax1.set_ylabel("Wake Discrimination (Test PR-AUC)")
ax1.set_title("(a) Metric Divergence: Global Reconstruction vs. Wake Discrimination", fontweight="bold")
ax1.set_xlim(-0.04, 1.06)
ax1.set_ylim(-0.04, 1.08)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

# Annotate Family A Elbow
ax1.annotate("Family A Regularization (8×26):\nModest R² (0.21) achieves\nPeak PR-AUC (0.891)",
             xy=(0.2143, 0.8910), xytext=(0.42, 0.95),
             arrowprops=dict(facecolor="black", shrink=0.08, width=1.2, headwidth=5),
             fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f5d0", edgecolor="#2ca02c"))

# Annotate Family C Divergence
ax1.annotate("Family C Divergence:\nHigh R² (0.54), but PR-AUC (0.737)\nlower than Family A (0.891)",
             xy=(0.5421, 0.7373), xytext=(0.65, 0.58),
             arrowprops=dict(facecolor="black", shrink=0.08, width=1.2, headwidth=5),
             fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="mistyrose", edgecolor="red"))

# Panel 2: Unsupervised Clustering Wake Purity vs Dimension (K-Means K=10)
km10_data = df_cluster[(df_cluster["algorithm"] == "K-Means") & (df_cluster["K"] == 10)].sort_values("dim_d")
for fam in FAMILIES:
    sub = km10_data[km10_data["family"].str.startswith(fam["prefix"])].sort_values("dim_d")
    if len(sub) > 0:
        ax2.plot(sub["dim_d"], sub["top_cluster_wake_purity"] * 100, marker=fam["marker"],
                 color=fam["color"], label=fam["label"], lw=fam["lw"], ls=fam["ls"], ms=6)

ax2.axhline(6.50, color="gray", linestyle="--", lw=1.5, label="Random Anchor Baseline (6.50%)")
ax2.axvline(212.33, color="teal", linestyle="-.", lw=1.8, label="Linear Participation Ratio ($PR=212.3$)")
ax2.text(225, 52.5, "PR = 212.3", color="teal", fontsize=9.5, fontweight="bold", va="center")

ax2.set_xscale("log")
ax2.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax2.set_ylabel("Top-Cluster Wake Purity (% 'marvin' in K=10 cluster)")
ax2.set_title("(b) Unsupervised Clustering: Natural Wake Word Concentration", fontweight="bold")
ax2.set_ylim(0, 56)
ax2.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax2.grid(True, which="both", linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", frameon=True, fontsize=9.0)

# Annotate actual coordinates from reports/phase4_unsupervised_clustering.csv
ax2.annotate("Full MFCC Baseline (40×101):\n50.0% wake purity vs. 6.5% random\n(Elbow 8×26: 13.9% purity)",
             xy=(4040, 50.0), xytext=(220, 38),
             arrowprops=dict(facecolor="black", shrink=0.08, width=1.2, headwidth=5),
             fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="orange"))

fig.subplots_adjust(top=0.90, bottom=0.10, left=0.07, right=0.97, wspace=0.20)
fig.savefig(fig_dir / "05_unsupervised_topology_vs_discrimination.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved 05_unsupervised_topology_vs_discrimination.png successfully!")
