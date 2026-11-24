import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

FIGURES_DIR = 'reports/figures'
os.makedirs(FIGURES_DIR, exist_ok=True)

# ==============================================================================
# Figure 2: Structure vs Size Curve across Families A, B, and C
# ==============================================================================
print("Generating Figure 2: 02_structure_vs_size_curve.png...")
df = pd.read_csv('reports/phase3_sweep_results.csv')

df_a = df[df['family'] == 'Family A (DSP Pruning)'].sort_values('dim_d')
df_b = df[df['family'] == 'Family B (PCA Latent)'].sort_values('dim_d')
df_c = df[df['family'] == 'Family C (Conv2D AE)'].sort_values('dim_d')

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Colors and styles
color_a = '#1f77b4'  # Deep Blue
color_b = '#2ca02c'  # Forest Green
color_c = '#d62728'  # Crimson Red

# Panel (a): Out-of-sample Variance Explained (R^2)
ax = axes[0, 0]
ax.plot(df_a['dim_d'], df_a['variance_explained_r2'], 'o-', color=color_a, label='Family A (DSP Pruning)', lw=2.2, ms=6)
ax.plot(df_b['dim_d'], df_b['variance_explained_r2'], 's--', color=color_b, label='Family B (PCA Latent)', lw=2.2, ms=6)
ax.plot(df_c['dim_d'], df_c['variance_explained_r2'], '^-.', color=color_c, label='Family C (Conv2D AE)', lw=2.2, ms=6)
ax.set_xscale('log')
ax.set_xlabel('Representation Dimension $d$ (Log Scale)')
ax.set_ylabel('Held-Out Test Variance $R^2$')
ax.set_title('(a) Out-of-Sample Reconstruction Variance ($R^2$)', fontweight='bold')
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(loc='lower right', frameon=True)
ax.axvspan(2, 52, color='mistyrose', alpha=0.4, label='Acoustic Collapse Zone ($d < 52$)')

# Panel (b): Trustworthiness (k=15)
ax = axes[0, 1]
ax.plot(df_a['dim_d'], df_a['trustworthiness_k15'], 'o-', color=color_a, label='Family A (DSP Pruning)', lw=2.2, ms=6)
ax.plot(df_b['dim_d'], df_b['trustworthiness_k15'], 's--', color=color_b, label='Family B (PCA Latent)', lw=2.2, ms=6)
ax.plot(df_c['dim_d'], df_c['trustworthiness_k15'], '^-.', color=color_c, label='Family C (Conv2D AE)', lw=2.2, ms=6)
ax.set_xscale('log')
ax.set_xlabel('Representation Dimension $d$ (Log Scale)')
ax.set_ylabel('Neighborhood Trustworthiness ($k=15$)')
ax.set_title('(b) Manifold Topology Preservation (Trustworthiness $k=15$)', fontweight='bold')
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(loc='lower right', frameon=True)
ax.axvspan(2, 52, color='mistyrose', alpha=0.4)

# Panel (c): Operational PR-AUC
ax = axes[1, 0]
ax.plot(df_a['dim_d'], df_a['test_pr_auc'], 'o-', color=color_a, label='Family A (DSP Pruning)', lw=2.5, ms=7)
ax.plot(df_b['dim_d'], df_b['test_pr_auc'], 's--', color=color_b, label='Family B (PCA Latent)', lw=2.2, ms=6)
ax.plot(df_c['dim_d'], df_c['test_pr_auc'], '^-.', color=color_c, label='Family C (Conv2D AE)', lw=2.2, ms=6)
ax.set_xscale('log')
ax.set_xlabel('Representation Dimension $d$ (Log Scale)')
ax.set_ylabel('Held-Out Test PR-AUC')
ax.set_title('(c) Wake Discrimination: Held-Out Test PR-AUC', fontweight='bold')
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(loc='lower right', frameon=True)
ax.axvspan(2, 52, color='mistyrose', alpha=0.4)

# Annotate Optimal Elbow on PR-AUC
elbow_row = df_a[df_a['config'] == 'pruned_8x26'].iloc[0]
ax.scatter([elbow_row['dim_d']], [elbow_row['test_pr_auc']], color='gold', edgecolor='black', s=160, zorder=5)
ax.annotate(f"Optimal Elbow (8x26)\nd=208, PR-AUC={elbow_row['test_pr_auc']:.3f}",
            xy=(elbow_row['dim_d'], elbow_row['test_pr_auc']),
            xytext=(elbow_row['dim_d'] * 0.25, elbow_row['test_pr_auc'] - 0.20),
            arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=7),
            fontsize=9.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='orange'))

# Panel (d): Operational TPR @ 1% Val-Calibrated FAR
ax = axes[1, 1]
ax.plot(df_a['dim_d'], df_a['val_calib_tpr_1pct_far'] * 100, 'o-', color=color_a, label='Family A (DSP Pruning)', lw=2.5, ms=7)
ax.plot(df_b['dim_d'], df_b['val_calib_tpr_1pct_far'] * 100, 's--', color=color_b, label='Family B (PCA Latent)', lw=2.2, ms=6)
ax.plot(df_c['dim_d'], df_c['val_calib_tpr_1pct_far'] * 100, '^-.', color=color_c, label='Family C (Conv2D AE)', lw=2.2, ms=6)
ax.set_xscale('log')
ax.set_xlabel('Representation Dimension $d$ (Log Scale)')
ax.set_ylabel('Test TPR @ 1.0% Val-Calibrated FAR (%)')
ax.set_title('(d) Operational Wake Sensitivity: TPR @ 1.0% FAR', fontweight='bold')
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(loc='lower right', frameon=True)
ax.axvspan(2, 52, color='mistyrose', alpha=0.4)

# Annotate Optimal Elbow on TPR
ax.scatter([elbow_row['dim_d']], [elbow_row['val_calib_tpr_1pct_far'] * 100], color='gold', edgecolor='black', s=160, zorder=5)
ax.annotate(f"Peak Sensitivity: {elbow_row['val_calib_tpr_1pct_far']*100:.1f}%\n(19.4x Compression, 208 Bytes INT8)",
            xy=(elbow_row['dim_d'], elbow_row['val_calib_tpr_1pct_far'] * 100),
            xytext=(elbow_row['dim_d'] * 0.15, elbow_row['val_calib_tpr_1pct_far'] * 100 - 25),
            arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=7),
            fontsize=9.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='orange'))

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '02_structure_vs_size_curve.png'), dpi=300)
plt.close(fig)
print("Saved 02_structure_vs_size_curve.png")

# ==============================================================================
# Figure 3: SNR Degradation Shift Curves
# ==============================================================================
print("Generating Figure 3: 03_snr_collapse_shift.png...")
df_snr = pd.read_csv('reports/phase3_snr_stress_results.csv')

# Format SNR axis: replace Clean (999) with 25 dB for visualization plotting
df_snr['snr_plot'] = df_snr['snr_db'].apply(lambda x: 25.0 if x > 50 else x)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

styles = {
    'pruned_40x101': {'label': 'Full Baseline (40x101, d=4040)', 'color': '#7f7f7f', 'marker': 'o', 'lw': 2.2, 'ls': '--'},
    'pruned_10x51':  {'label': 'Mid-Scale (10x51, d=510)',        'color': '#1f77b4', 'marker': 's', 'lw': 2.2, 'ls': '-.'},
    'pruned_8x26':   {'label': 'Compact Elbow (8x26, d=208)',     'color': '#2ca02c', 'marker': 'D', 'lw': 2.8, 'ls': '-'},
    'pruned_4x7':    {'label': 'Near-Collapse (4x7, d=28)',       'color': '#d62728', 'marker': '^', 'lw': 2.0, 'ls': ':'},
}

for cfg_key, style in styles.items():
    sub = df_snr[df_snr['cfg_key'] == cfg_key].sort_values('snr_plot', ascending=True)
    ax1.plot(sub['snr_plot'], sub['test_pr_auc'], label=style['label'],
             color=style['color'], marker=style['marker'], lw=style['lw'], linestyle=style['ls'], ms=7)
    ax2.plot(sub['snr_plot'], sub['val_calib_tpr_1pct_far'] * 100, label=style['label'],
             color=style['color'], marker=style['marker'], lw=style['lw'], linestyle=style['ls'], ms=7)

for ax in (ax1, ax2):
    ax.set_xticks([0, 5, 15, 25])
    ax.set_xticklabels(['0 dB\n(Severe)', '5 dB\n(Heavy)', '15 dB\n(Moderate)', 'Clean\n(Anechoic)'])
    ax.set_xlabel('Additive White Noise Level (SNR)')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', frameon=True)

ax1.set_ylabel('Held-Out Test PR-AUC')
ax1.set_title('(a) Precision-Recall Discrimination vs. Noise', fontweight='bold')

ax2.set_ylabel('Test TPR @ 1.0% Val-Calibrated FAR (%)')
ax2.set_title('(b) Operational Sensitivity (TPR @ 1% FAR) vs. Noise', fontweight='bold')

# Annotate robustness crossover on ax2
ax2.annotate('DSP Pruning Denoising Advantage:\nElbow maintains 34.4% TPR at 5 dB\n(Full baseline collapses to 0.5%)',
             xy=(5, 34.36), xytext=(11.5, 46),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=6),
             fontsize=9.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#e6f5d0', edgecolor='#2ca02c'))

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '03_snr_collapse_shift.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print("Saved 03_snr_collapse_shift.png")

# ==============================================================================
# Figure 4: Latent Collapse Visualization (Anchor Points Projection)
# ==============================================================================
print("Generating Figure 4: 04_latent_collapse_umap_pca.png...")
anchor_full = np.load('data/processed/eval_geometry_anchor_full.npy') # (3000, 4040)
anchor_indices = np.load('data/processed/eval_geometry_indices.npy')

manifest = pd.read_parquet('data/processed/manifest_marvin.parquet')
test_manifest = manifest[manifest['split'] == 'test'].reset_index(drop=True)
anchor_meta = test_manifest.iloc[anchor_indices].reset_index(drop=True)

# Derive features for the 3 points
# 1. Full Baseline (4040)
feat_full = anchor_full

# 2. Compact Elbow (8x26, 208)
spec_40x101 = anchor_full.reshape(len(anchor_full), 40, 101)
time_idx_26 = np.linspace(0, 100, 26, dtype=int)
feat_elbow = spec_40x101[:, :8, :][:, :, time_idx_26].reshape(len(anchor_full), 8 * 26)

# 3. Severe Collapse (2x7, 14)
time_idx_7 = np.linspace(0, 100, 7, dtype=int)
feat_collapse = spec_40x101[:, :2, :][:, :, time_idx_7].reshape(len(anchor_full), 2 * 7)

# Compute 2D PCA for all 3
pca_full = PCA(n_components=2, random_state=42).fit_transform(feat_full)
pca_elbow = PCA(n_components=2, random_state=42).fit_transform(feat_elbow)
pca_collapse = PCA(n_components=2, random_state=42).fit_transform(feat_collapse)

# Group masks
mask_wake = (anchor_meta['label'] == 1).values
mask_hard_neg = (anchor_meta['sub_group'] == 'hard_negative').values
mask_noise = (anchor_meta['sub_group'] == 'noise_silence').values
mask_gen = (~mask_wake & ~mask_hard_neg & ~mask_noise)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

plot_configs = [
    (axes[0], pca_full, 'Full MFCC Baseline (40x101, d=4040)\nSeparate phoneme manifold; clean wake margin', False),
    (axes[1], pca_elbow, 'Optimal Compact Elbow (8x26, d=208)\nTopology preserved; wake cluster isolated (19.4x compact)', False),
    (axes[2], pca_collapse, 'Severe Collapse (2x7, d=14)\nPhonetic boundaries destroyed; complete overlap (288.6x)', True)
]

for ax, coords, title, show_legend in plot_configs:
    # Plot in order: General speech, noise, hard negatives, wake
    ax.scatter(coords[mask_gen, 0], coords[mask_gen, 1], c='#a6cee3', label='General Speech (34 classes)', alpha=0.45, s=18, edgecolors='none')
    ax.scatter(coords[mask_noise, 0], coords[mask_noise, 1], c='#b2df8a', label='Acoustic Noise / Silence', alpha=0.6, s=25, edgecolors='none')
    ax.scatter(coords[mask_hard_neg, 0], coords[mask_hard_neg, 1], c='#ff7f00', label='Hard Negatives (phonetic distractors)', alpha=0.75, s=35, edgecolors='k', linewidth=0.3)
    ax.scatter(coords[mask_wake, 0], coords[mask_wake, 1], c='#e31a1c', label="Target Wake ('marvin')", alpha=0.95, s=65, edgecolors='k', linewidth=0.8, zorder=10)
    
    ax.set_title(title, fontweight='bold', fontsize=11)
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.grid(True, linestyle=':', alpha=0.5)

axes[0].legend(loc='lower left', frameon=True, fontsize=9.5)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '04_latent_collapse_umap_pca.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print("Saved 04_latent_collapse_umap_pca.png")
print("All publication-grade figures successfully generated!")
