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

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9.5

proj_dir = Path("/home/fabia/projects/SIH26172-Minimal-Audio-KWS")
reports_dir = proj_dir / "reports"
fig_dir = reports_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

df_all = pd.read_csv(reports_dir / "phase4_all_families_results.csv")
df_cluster = pd.read_csv(reports_dir / "phase4_unsupervised_clustering.csv")

# -----------------------------------------------------------------------------
# Figure 2: Updated 4-Panel Structure vs Size Curve across 5 Families
# -----------------------------------------------------------------------------
print("Generating 02_structure_vs_size_curve.png...")
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

family_styles = {
    "Family A (DSP Pruning)":       {"color": "#1f77b4", "marker": "o", "label": "Family A (DSP Pruning)", "lw": 2.5, "ls": "-"},
    "Family B (PCA Latent)":        {"color": "#2ca02c", "marker": "s", "label": "Family B (PCA Linear)",  "lw": 2.0, "ls": "--"},
    "Family C (Conv2D AE)":         {"color": "#d62728", "marker": "^", "label": "Family C (Conv2D AE Audited)", "lw": 2.0, "ls": "-."},
    "Family D (Random Projection)": {"color": "#9467bd", "marker": "D", "label": "Family D (Gaussian RP / JL)", "lw": 1.8, "ls": ":"},
    "Family E (UMAP)":              {"color": "#ff7f0e", "marker": "v", "label": "Family E (Out-of-Sample UMAP)", "lw": 1.8, "ls": "-"},
}

# Panel (a): Out-of-sample Variance Explained (R^2)
ax = axes[0, 0]
for fam, style in family_styles.items():
    sub = df_all[df_all["family"] == fam].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["variance_explained_r2"], marker=style["marker"],
                color=style["color"], label=style["label"], lw=style["lw"], ls=style["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Held-Out Test Variance $R^2$")
ax.set_title("(a) Out-of-Sample Reconstruction Variance ($R^2$)", fontweight="bold")
ax.axvspan(2, 52, color="mistyrose", alpha=0.35, label="Acoustic Collapse Zone ($d < 52$)")
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend(loc="lower right", frameon=True)

# Panel (b): Manifold Trustworthiness & Continuity
ax = axes[0, 1]
for fam, style in family_styles.items():
    sub = df_all[df_all["family"] == fam].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["trustworthiness_k15"], marker=style["marker"],
                color=style["color"], label=style["label"], lw=style["lw"], ls=style["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Manifold Trustworthiness ($k=15$)")
ax.set_title("(b) Local Topology Preservation (Trustworthiness $k=15$)", fontweight="bold")
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend(loc="lower right", frameon=True)

# Panel (c): Operational Wake Discrimination (Test PR-AUC)
ax = axes[1, 0]
for fam, style in family_styles.items():
    sub = df_all[df_all["family"] == fam].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["test_pr_auc"], marker=style["marker"],
                color=style["color"], label=style["label"], lw=style["lw"], ls=style["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Held-Out Test PR-AUC")
ax.set_title("(c) Operational Wake Discrimination: Held-Out Test PR-AUC", fontweight="bold")
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)

# Annotate Optimal Elbow
elbow = df_all[(df_all["family"] == "Family A (DSP Pruning)") & (df_all["config"] == "pruned_8x26")].iloc[0]
ax.scatter([elbow["dim_d"]], [elbow["test_pr_auc"]], color="gold", edgecolor="black", s=160, zorder=5)
ax.annotate(f"Optimal Elbow (8x26)\nd=208, PR-AUC={elbow['test_pr_auc']:.3f}\n(Exceeds d=4040 Baseline)",
            xy=(elbow["dim_d"], elbow["test_pr_auc"]),
            xytext=(elbow["dim_d"] * 0.15, elbow["test_pr_auc"] - 0.22),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
            fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="orange"))
ax.legend(loc="lower right", frameon=True)

# Panel (d): Operational Sensitivity (Val-Calibrated TPR @ 1.0% FAR)
ax = axes[1, 1]
for fam, style in family_styles.items():
    sub = df_all[df_all["family"] == fam].sort_values("dim_d")
    if len(sub) > 0:
        ax.plot(sub["dim_d"], sub["val_calib_tpr_1pct_far"] * 100, marker=style["marker"],
                color=style["color"], label=style["label"], lw=style["lw"], ls=style["ls"], ms=6)
ax.set_xscale("log")
ax.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax.set_ylabel("Test TPR @ 1.0% Val-Calibrated FAR (%)")
ax.set_title("(d) Operational Wake Sensitivity: TPR @ 1.0% FAR (%)", fontweight="bold")
ax.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax.grid(True, which="both", linestyle=":", alpha=0.6)

ax.scatter([elbow["dim_d"]], [elbow["val_calib_tpr_1pct_far"] * 100], color="gold", edgecolor="black", s=160, zorder=5)
ax.annotate(f"Peak Sensitivity: {elbow['val_calib_tpr_1pct_far']*100:.1f}%\n208 Bytes INT8 (19.4x compact)",
            xy=(elbow["dim_d"], elbow["val_calib_tpr_1pct_far"] * 100),
            xytext=(elbow["dim_d"] * 0.12, elbow["val_calib_tpr_1pct_far"] * 100 - 28),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
            fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="orange"))
ax.legend(loc="lower right", frameon=True)

plt.tight_layout()
fig.savefig(fig_dir / "02_structure_vs_size_curve.png", dpi=300)
plt.close(fig)
print("Saved 02_structure_vs_size_curve.png")

# -----------------------------------------------------------------------------
# Figure 5: Unsupervised Topology vs Discrimination (Thesis Figure)
# -----------------------------------------------------------------------------
print("Generating 05_unsupervised_topology_vs_discrimination.png...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Panel 1: Global Variance R^2 vs Wake PR-AUC (Metric Divergence)
for fam, style in family_styles.items():
    sub = df_all[df_all["family"] == fam].sort_values("dim_d")
    if len(sub) > 0:
        ax1.scatter(sub["variance_explained_r2"], sub["test_pr_auc"],
                    s=sub["dim_d"] * 0.3 + 40, color=style["color"], label=style["label"],
                    edgecolors="black", linewidths=0.5, alpha=0.85)
        # connect line
        ax1.plot(sub["variance_explained_r2"], sub["test_pr_auc"], color=style["color"], lw=1.2, ls=style["ls"], alpha=0.6)

ax1.set_xlabel("Global Reconstruction Variance ($R^2$ on Test)")
ax1.set_ylabel("Wake Discrimination (Test PR-AUC)")
ax1.set_title("(a) Metric Divergence: Global Reconstruction vs. Wake Discrimination", fontweight="bold")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper left", frameon=True)

# Annotate metric divergence on ax1
ax1.annotate("Family C Divergence:\nHigh R^2 (0.54), but PR-AUC\nstill lower than Family A (0.89)",
             xy=(0.5408, 0.7373), xytext=(0.15, 0.65),
             arrowprops=dict(facecolor="black", shrink=0.08, width=1.2, headwidth=5),
             fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="mistyrose", edgecolor="red"))

# Annotate Family A Elbow
ax1.annotate("Family A Regularization:\nModest R^2 (0.21) achieves\nMaximum PR-AUC (0.891)",
             xy=(0.2143, 0.8910), xytext=(0.28, 0.92),
             arrowprops=dict(facecolor="black", shrink=0.08, width=1.2, headwidth=5),
             fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f5d0", edgecolor="#2ca02c"))

# Panel 2: Unsupervised Clustering Wake Purity vs Dimension (K-Means K=10)
km10_data = df_cluster[(df_cluster["algorithm"] == "K-Means") & (df_cluster["K"] == 10)].sort_values("dim_d")
for fam, style in family_styles.items():
    sub = km10_data[km10_data["family"] == fam].sort_values("dim_d")
    if len(sub) > 0:
        ax2.plot(sub["dim_d"], sub["top_cluster_wake_purity"] * 100, marker=style["marker"],
                 color=style["color"], label=style["label"], lw=style["lw"], ls=style["ls"], ms=6)

ax2.axhline(6.50, color="gray", linestyle="--", lw=1.5, label="Random Anchor Baseline (6.50%)")
ax2.axvline(212.33, color="teal", linestyle="-.", lw=1.8, label="Linear Participation Ratio ($PR=212.3$)")
ax2.set_xscale("log")
ax2.set_xlabel("Representation Dimension $d$ (Log Scale)")
ax2.set_ylabel("Top-Cluster Wake Purity (% 'marvin' in K=10 cluster)")
ax2.set_title("(b) Unsupervised Clustering: Natural Wake Word Concentration", fontweight="bold")
ax2.axvspan(2, 52, color="mistyrose", alpha=0.35)
ax2.grid(True, which="both", linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", frameon=True)

# Annotate PR alignment
ax2.annotate("Participation Ratio Knee:\nUnsupervised structure concentrates\nat d ~ 208 (38.5% purity vs 6.5% base)",
             xy=(208, 38.5), xytext=(15, 42),
             arrowprops=dict(facecolor="black", shrink=0.08, width=1.2, headwidth=5),
             fontsize=9.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="orange"))

plt.tight_layout()
fig.savefig(fig_dir / "05_unsupervised_topology_vs_discrimination.png", dpi=300)
plt.close(fig)
print("Saved 05_unsupervised_topology_vs_discrimination.png successfully!")
