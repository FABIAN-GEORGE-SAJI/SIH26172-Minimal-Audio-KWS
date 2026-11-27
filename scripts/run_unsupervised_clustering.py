#!/usr/bin/env python3
"""
Phase 4 - Task 3: Purely Unsupervised Clustering & Structure Collapse Audit
Evaluates K-Means (K=2, K=10) and GMM (K=2, K=10) across representative points of Families A-E.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import umap

SEED = 42
np.random.seed(SEED)

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.config import PROJECT_ROOT
proj_dir = PROJECT_ROOT
processed_dir = proj_dir / "data/processed"
reports_dir = proj_dir / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

# 1. Load Anchor Data & Ground Truth Metadata
print("Loading 3,000-sample test anchor and metadata...")
eval_indices = np.load(processed_dir / "eval_geometry_indices.npy")
X_anchor_full = np.load(processed_dir / "eval_geometry_anchor_full.npy") # (3000, 4040)

manifest = pd.read_parquet(processed_dir / "manifest_marvin.parquet")
test_manifest = manifest[manifest['split'] == 'test'].reset_index(drop=True)
anchor_df = test_manifest.iloc[eval_indices].reset_index(drop=True)

y_wake = (anchor_df['label'] == 1).values.astype(int) # (3000,)
y_word = anchor_df['word'].values # (3000,)
baseline_wake_pct = np.mean(y_wake) * 100 # 6.50%
print(f"Loaded anchor with {len(y_wake)} clips (195 target wake = {baseline_wake_pct:.2f}% baseline).")

# 2. Extract Features for Representative Points Across Families
rep_features = {}

# Family A: Front-End DSP Pruning
spec_40x101 = X_anchor_full.reshape(3000, 40, 101)
configs_a = [
    ("Family A (40x101, Baseline)", 40, 101, 4040),
    ("Family A (10x51, Mid-Scale)", 10, 51, 510),
    ("Family A (8x26, Optimal Elbow)", 8, 26, 208),
    ("Family A (8x13, Compact)", 8, 13, 104),
    ("Family A (4x7, Cliff)", 4, 7, 28),
    ("Family A (2x7, Collapse)", 2, 7, 14),
]
for name, c, t, d in configs_a:
    time_idx = np.linspace(0, 100, t, dtype=int)
    feat = spec_40x101[:, :c, :][:, :, time_idx].reshape(3000, c * t)
    rep_features[name] = {"family": "Family A (DSP Pruning)", "dim_d": d, "features": StandardScaler().fit_transform(feat)}

# Family B: PCA Latents (fit PCA on X_anchor_full or top components)
pca_model = PCA(n_components=256, random_state=42)
pca_anchor_256 = pca_model.fit_transform(X_anchor_full)
for d in [256, 64, 16, 2]:
    name = f"Family B (PCA d={d})"
    rep_features[name] = {"family": "Family B (PCA Latent)", "dim_d": d, "features": StandardScaler().fit_transform(pca_anchor_256[:, :d])}

# Family C: Conv2D AE Latents
class ConvAE(nn.Module):
    def __init__(self, d: int = 64):
        super().__init__()
        self.d = d
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(2, 2), padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=3, stride=(2, 2), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, 2), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
        )
        self.fc_enc = nn.Linear(64 * 5 * 13, d)
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_enc(self.encoder_conv(x).flatten(1))

device = torch.device("cpu")
anchor_tensor = torch.from_numpy(spec_40x101).unsqueeze(1).float() # (3000, 1, 40, 101)
ckpt_dir_c = processed_dir / "checkpoints_family_c"

for d in [256, 64, 16, 2]:
    name = f"Family C (Conv-AE d={d})"
    ae_ckpt = ckpt_dir_c / f"ae_convae_d{d}.pt"
    if ae_ckpt.exists():
        ae = ConvAE(d=d)
        ae.load_state_dict(torch.load(ae_ckpt, map_location="cpu"), strict=False)
        ae.eval()
        with torch.no_grad():
            z_c = ae.encode(anchor_tensor).numpy()
        rep_features[name] = {"family": "Family C (Conv2D AE)", "dim_d": d, "features": StandardScaler().fit_transform(z_c)}

# Family D: Gaussian Random Projection
for d in [256, 64, 16, 2]:
    name = f"Family D (RP d={d})"
    rng = np.random.RandomState(SEED + d)
    W_rp = (rng.randn(4040, d) / np.sqrt(d)).astype(np.float32)
    z_d = np.matmul(X_anchor_full, W_rp)
    rep_features[name] = {"family": "Family D (Random Projection)", "dim_d": d, "features": StandardScaler().fit_transform(z_d)}

# Family E: Out-of-Sample UMAP (fit on PCA-64 anchor for consistency)
pca_anchor_64 = pca_anchor_256[:, :64]
for d in [32, 16, 8, 2]:
    name = f"Family E (UMAP d={d})"
    um = umap.UMAP(n_components=d, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42)
    z_e = um.fit_transform(pca_anchor_64)
    rep_features[name] = {"family": "Family E (UMAP)", "dim_d": d, "features": StandardScaler().fit_transform(z_e)}

print(f"Total representative representations constructed: {len(rep_features)}")

# 3. Execute Clustering Algorithms & Log Metrics
clustering_results = []

for rep_name, meta in rep_features.items():
    X = meta["features"]
    d = meta["dim_d"]
    fam = meta["family"]
    print(f"Clustering {rep_name} (d={d})...")

    # Evaluate for K in [2, 10] using both KMeans and GMM
    for k in [2, 10]:
        # K-Means
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        km_labels = km.fit_predict(X)

        # GMM (diagonal covariance for speed and numerical stability)
        gmm = GaussianMixture(n_components=k, covariance_type="diag", random_state=SEED)
        gmm_labels = gmm.fit_predict(X)

        for alg_name, labels in [("K-Means", km_labels), ("GMM (diag)", gmm_labels)]:
            # NMI and ARI against binary wake vs non-wake
            nmi_wake = float(normalized_mutual_info_score(y_wake, labels))
            ari_wake = float(adjusted_rand_score(y_wake, labels))

            # NMI and ARI against 35-word ground truth
            nmi_word = float(normalized_mutual_info_score(y_word, labels))
            ari_word = float(adjusted_rand_score(y_word, labels))

            # Top-Cluster Wake Purity & Concentration
            purities = []
            concentrations = []
            total_wake = np.sum(y_wake)
            for c_id in range(k):
                mask = (labels == c_id)
                cluster_size = np.sum(mask)
                wake_in_cluster = np.sum(y_wake[mask])
                purity = (wake_in_cluster / cluster_size) if cluster_size > 0 else 0.0
                concentration = (wake_in_cluster / total_wake) if total_wake > 0 else 0.0
                purities.append(purity)
                concentrations.append(concentration)
            
            top_purity = float(np.max(purities))
            top_concentration = float(np.max(concentrations))

            # Unsupervised Cluster Silhouette & Davies-Bouldin
            try:
                sil = float(silhouette_score(X, labels, metric="euclidean"))
            except Exception:
                sil = 0.0
            try:
                db = float(davies_bouldin_score(X, labels))
            except Exception:
                db = 999.0

            clustering_results.append({
                "representation": rep_name,
                "family": fam,
                "dim_d": d,
                "algorithm": alg_name,
                "K": k,
                "nmi_binary_wake": nmi_wake,
                "ari_binary_wake": ari_wake,
                "nmi_multiclass_word": nmi_word,
                "ari_multiclass_word": ari_word,
                "top_cluster_wake_purity": top_purity,
                "top_cluster_wake_concentration": top_concentration,
                "cluster_silhouette": sil,
                "cluster_davies_bouldin": db,
            })

df_clustering = pd.DataFrame(clustering_results)
df_clustering.to_csv(reports_dir / "phase4_unsupervised_clustering.csv", index=False)
print(f"Saved {len(df_clustering)} clustering evaluation rows to reports/phase4_unsupervised_clustering.csv!")
print("Task 3 Completed Successfully!")
