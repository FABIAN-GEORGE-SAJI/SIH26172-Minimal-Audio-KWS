#!/usr/bin/env python3
"""
Phase 4 - Task 2: Family E — Out-of-Sample UMAP (Local-Topology Manifold Learning)
Sweep across 5 dimensions: [32, 16, 8, 4, 2].
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, davies_bouldin_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import umap

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.metrics import calibrate_and_evaluate_scores, compute_geometry_metrics

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

from src.config import PROJECT_ROOT
proj_dir = PROJECT_ROOT
processed_dir = proj_dir / "data/processed"
mfcc_dir = processed_dir / "mfcc_full"
reports_dir = proj_dir / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

print("Loading datasets and evaluation anchors for Family E...")
eval_indices = np.load(processed_dir / "eval_geometry_indices.npy")
X_anchor = np.load(processed_dir / "eval_geometry_anchor_full.npy")
knn_anchor = np.load(processed_dir / "eval_geometry_knn15.npy")

scaler = np.load(mfcc_dir / "scaler_full_mfcc.npz")
train_mean = scaler["mean"].astype(np.float32)
train_std = scaler["std"].astype(np.float32)

y_train = np.load(mfcc_dir / "train_labels.npy")
y_val = np.load(mfcc_dir / "val_labels.npy")
sub_val = np.load(mfcc_dir / "val_sub_groups.npy", allow_pickle=True)
y_test = np.load(mfcc_dir / "test_labels.npy")
sub_test = np.load(mfcc_dir / "test_sub_groups.npy", allow_pickle=True)
y_eval = y_test[eval_indices]

train_raw = np.lib.format.open_memmap(mfcc_dir / "train_mfcc.npy", mode="r")
val_raw = np.lib.format.open_memmap(mfcc_dir / "val_mfcc.npy", mode="r")
test_raw = np.lib.format.open_memmap(mfcc_dir / "test_mfcc.npy", mode="r")

N_train = len(train_raw)
N_val = len(val_raw)
N_test = len(test_raw)

# Stratified train subset of 15,000 clips: all 1,710 marvin + 13,290 non-wake
idx_wake = np.where(y_train == 1)[0]
idx_nonwake = np.where(y_train == 0)[0]
rng = np.random.RandomState(42)
idx_nonwake_sample = rng.choice(idx_nonwake, size=15000 - len(idx_wake), replace=False)
subset_train_idx = np.sort(np.concatenate([idx_wake, idx_nonwake_sample]))
y_train_subset = y_train[subset_train_idx]

train_sub_std = ((train_raw[subset_train_idx] - train_mean) / train_std).reshape(len(subset_train_idx), -1).astype(np.float32)
val_std_full = ((val_raw[:] - train_mean) / train_std).reshape(N_val, -1).astype(np.float32)
test_std_full = ((test_raw[:] - train_mean) / train_std).reshape(N_test, -1).astype(np.float32)
var_test_full = float(np.var(test_std_full))

# Fit PCA-64 on train subset for UMAP stability
print(f"Fitting PCA-64 on {len(subset_train_idx)} samples for UMAP stability...")
t0_pca = time.perf_counter()
pca64 = PCA(n_components=64, svd_solver="randomized", random_state=42)
train_pca64 = pca64.fit_transform(train_sub_std)
val_pca64 = pca64.transform(val_std_full)
test_pca64 = pca64.transform(test_std_full)
print(f"PCA-64 fit & transform completed in {time.perf_counter() - t0_pca:.2f} s")

def train_and_eval_probe(Z_train_s, y_tr, Z_val_s, y_v, sub_v, Z_test_s, y_te, sub_te):
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=30, random_state=42, early_stopping=False)
    mlp.fit(Z_train_s, y_tr)
    scores_v = mlp.predict_proba(Z_val_s)[:, 1]
    scores_te = mlp.predict_proba(Z_test_s)[:, 1]
    return calibrate_and_evaluate_scores(y_v, scores_v, sub_v, y_te, scores_te, sub_te)

dim_e_list = [32, 16, 8, 4, 2]
results_e = []

for d in dim_e_list:
    config_name = f"umap_d{d}"
    print(f"\n--- Family E Grid Point: d = {d} (Compression Ratio: {4040.0/d:.1f}x) ---")
    t0 = time.perf_counter()

    um = umap.UMAP(
        n_components=d,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
        low_memory=True,
        transform_seed=42,
    )
    Z_train_sub = np.array(um.fit_transform(train_pca64), copy=True)
    t_fit = time.perf_counter() - t0
    print(f"UMAP fit on 15,000 samples in {t_fit:.1f} s")

    print(f"Transforming val and test sets...")
    Z_val = np.array(um.transform(val_pca64), copy=True)
    Z_test = np.array(um.transform(test_pca64), copy=True)

    # Geometry on 3,000 anchor
    Z_eval = Z_test[eval_indices]
    geo = compute_geometry_metrics(Z_eval, X_anchor, knn_anchor, y_eval, k=15)
    try:
        db = float(davies_bouldin_score(Z_eval, y_eval))
    except Exception:
        db = 999.0
    geo["davies_bouldin_wake"] = db

    # Ridge reconstruction R^2 on test
    ridge = Ridge(alpha=100.0, fit_intercept=False)
    ridge.fit(Z_train_sub, train_sub_std)
    X_test_recon = ridge.predict(Z_test)
    mse_recon = float(np.mean((test_std_full - X_test_recon) ** 2))
    r2_test = float(max(0.0, 1.0 - (mse_recon / var_test_full)))
    print(f"Reconstruction R^2: {r2_test:.4f}")

    # Standardize latents before probe
    sc = StandardScaler()
    Z_train_s = sc.fit_transform(Z_train_sub)
    Z_val_s = sc.transform(Z_val)
    Z_test_s = sc.transform(Z_test)

    op_metrics = train_and_eval_probe(Z_train_s, y_train_subset, Z_val_s, y_val, sub_val, Z_test_s, y_test, sub_test)

    print(f"Results: ROC-AUC={op_metrics['test_roc_auc']:.4f} | PR-AUC={op_metrics['test_pr_auc']:.4f} | TPR@1%FAR={op_metrics['val_calib_tpr_1pct_far']*100:.2f}% | Trustworthiness={geo['trustworthiness_k15']:.4f}")

    row = {
        "family": "Family E (UMAP)",
        "config": config_name,
        "C": None,
        "T": None,
        "dim_d": d,
        "bytes_fp32": d * 4,
        "bytes_int8": d * 1,
        "compression_ratio": 4040.0 / d,
        "extra_frontend_bytes_fp32": (4040 * 64 + 15000 * 64) * 4,
        "variance_explained_r2": r2_test,
        "knn15_overlap": geo["knn15_overlap"],
        "trustworthiness_k15": geo["trustworthiness_k15"],
        "continuity_k15": geo["continuity_k15"],
        "silhouette_wake": geo["silhouette_wake"],
        "davies_bouldin_wake": geo["davies_bouldin_wake"],
        "fisher_ratio": geo["fisher_ratio"],
        "test_roc_auc": op_metrics["test_roc_auc"],
        "test_pr_auc": op_metrics["test_pr_auc"],
        "val_calib_tpr_1pct_far": op_metrics["val_calib_tpr_1pct_far"],
        "obs_test_far_1pct": op_metrics["obs_test_far_1pct"],
        "val_calib_tpr_05pct_far": op_metrics["val_calib_tpr_05pct_far"],
        "hard_neg_fpr_1pct": op_metrics["hard_neg_fpr_1pct"],
        "model_parameters": 0,
        "model_size_kb": ((4040 * 64 + 15000 * 64) * 4) / 1024.0,
        "training_time_sec": t_fit,
    }
    results_e.append(row)

df_e = pd.DataFrame(results_e)
df_e.to_csv(reports_dir / "phase4_family_e_results.csv", index=False)
print("Saved reports/phase4_family_e_results.csv successfully!")

# Merge Families A - E into reports/phase4_all_families_results.csv
df_sweep = pd.read_csv(reports_dir / "phase3_sweep_results.csv")
df_d = pd.read_csv(reports_dir / "phase4_family_d_results.csv")
df_all = pd.concat([df_sweep, df_d, df_e], ignore_index=True)
df_all.to_csv(reports_dir / "phase4_all_families_results.csv", index=False)
print(f"Successfully consolidated {len(df_all)} experiments across 5 families into phase4_all_families_results.csv!")
print("Task 2 Completed Successfully!")
