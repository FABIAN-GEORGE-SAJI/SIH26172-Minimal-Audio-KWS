"""Compute 3D coordinates (pca_z, umap_z) for the 3,000-clip anchor manifold.

Preserves all existing columns and metadata, adding:
- pca_z: float32 (3rd PCA component)
- umap_z: float32 (3rd UMAP component)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.config import PROJECT_ROOT, DATA_PROCESSED_DIR, DEMO_ASSETS_DIR

SEED = 42

def prune_mfcc(feats: np.ndarray, C: int, T: int) -> np.ndarray:
    feats_c = feats[:, :C, :]
    if feats_c.shape[-1] == T:
        return feats_c
    with torch.no_grad():
        t_in = torch.from_numpy(feats_c)
        t_out = F.adaptive_avg_pool1d(t_in, T)
        return t_out.numpy()

def main():
    parquet_path = DEMO_ASSETS_DIR / "anchor_2d_embeddings.parquet"
    print(f"Loading existing embeddings from {parquet_path}...")
    df_existing = pd.read_parquet(parquet_path)
    
    anchor_file = DATA_PROCESSED_DIR / "eval_geometry_anchor_full.npy"
    if not anchor_file.exists():
        print(f"Error: {anchor_file} does not exist!")
        sys.exit(1)
        
    X_anchor = np.load(anchor_file) # (3000, 4040)
    spec_anchor = X_anchor.reshape(3000, 40, 101)
    
    target_dims_a = [
        ("Family A (40x101, d=4040)", 40, 101, 4040),
        ("Family A (8x26, d=208)", 8, 26, 208),
        ("Family A (4x13, d=52)", 4, 13, 52),
        ("Family A (4x7, d=28)", 4, 7, 28),
        ("Family A (2x7, d=14)", 2, 7, 14),
    ]
    
    pca_full_model = PCA(n_components=256, random_state=SEED)
    pca_anchor_all = pca_full_model.fit_transform(X_anchor)
    
    pca_z_dict = {}
    umap_z_dict = {}
    
    print("\nComputing 3D coordinates for Family A...")
    for label_name, c, t, d in target_dims_a:
        print(f"  {label_name}...")
        feat = prune_mfcc(spec_anchor, c, t).reshape(3000, c * t)
        feat_s = StandardScaler().fit_transform(feat)
        
        n_comp_pca = min(3, feat_s.shape[1])
        pca3 = PCA(n_components=n_comp_pca, random_state=SEED).fit_transform(feat_s)
        pca_z = pca3[:, 2] if n_comp_pca >= 3 else np.zeros(3000, dtype=np.float32)
        
        umap3 = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(feat_s)
        umap_z = umap3[:, 2]
        
        pca_z_dict[label_name] = pca_z
        umap_z_dict[label_name] = umap_z
        
    print("\nComputing 3D coordinates for Family B...")
    for d in [256, 64, 16, 2]:
        label_name = f"Family B (PCA d={d})"
        print(f"  {label_name}...")
        feat_s = StandardScaler().fit_transform(pca_anchor_all[:, :d])
        
        n_comp_pca = min(3, d)
        pca3 = PCA(n_components=n_comp_pca, random_state=SEED).fit_transform(feat_s)
        pca_z = pca3[:, 2] if n_comp_pca >= 3 else np.zeros(3000, dtype=np.float32)
        
        if d >= 3:
            umap3 = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(feat_s)
            umap_z = umap3[:, 2]
        else:
            umap_z = np.zeros(3000, dtype=np.float32)
            
        pca_z_dict[label_name] = pca_z
        umap_z_dict[label_name] = umap_z
        
    # Map back to df_existing
    print("\nMapping z-coordinates into dataframe...")
    pca_z_col = np.zeros(len(df_existing), dtype=np.float32)
    umap_z_col = np.zeros(len(df_existing), dtype=np.float32)
    
    for rep_name in df_existing["representation"].unique():
        mask = (df_existing["representation"] == rep_name).values
        if rep_name in pca_z_dict:
            pca_z_col[mask] = pca_z_dict[rep_name]
            umap_z_col[mask] = umap_z_dict[rep_name]
            
    df_existing["pca_z"] = pca_z_col.round(4)
    df_existing["umap_z"] = umap_z_col.round(4)
    
    # Save back
    df_existing.to_parquet(parquet_path, index=False)
    print(f"\nSuccessfully saved updated embeddings to {parquet_path}")
    print(f"Columns: {df_existing.columns.tolist()}")
    print(f"Sample rows:\n{df_existing[['representation', 'pca_x', 'pca_y', 'pca_z', 'umap_x', 'umap_y', 'umap_z']].head(2)}")

if __name__ == "__main__":
    main()
