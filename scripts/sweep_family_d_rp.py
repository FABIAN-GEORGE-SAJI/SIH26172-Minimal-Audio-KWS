#!/usr/bin/env python3
"""
Phase 4 - Task 2: Family D — Gaussian Random Projection (Johnson-Lindenstrauss Control)
Sweep across 9 dimensions: [512, 256, 128, 64, 32, 16, 8, 4, 2].
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.metrics import calibrate_and_evaluate_scores, compute_geometry_metrics

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from src.config import PROJECT_ROOT
proj_dir = PROJECT_ROOT
processed_dir = proj_dir / "data/processed"
mfcc_dir = processed_dir / "mfcc_full"
reports_dir = proj_dir / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
checkpoint_dir_d = processed_dir / "checkpoints_family_d"
checkpoint_dir_d.mkdir(parents=True, exist_ok=True)

# Load data and metadata
print("Loading datasets and evaluation anchors for Family D...")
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

test_std_full = ((test_raw[:] - train_mean) / train_std).reshape(N_test, -1).astype(np.float32)
var_test_full = float(np.var(test_std_full))

class StandardizedMLPProbe(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_and_eval_probe(Z_train_s, y_tr, Z_val_s, y_v, sub_v, Z_test_s, y_te, sub_te, d, ckpt_path):
    train_probe_ds = TensorDataset(torch.from_numpy(Z_train_s).float(), torch.from_numpy(y_tr).float())
    val_probe_ds = TensorDataset(torch.from_numpy(Z_val_s).float(), torch.from_numpy(y_v).float())
    test_probe_ds = TensorDataset(torch.from_numpy(Z_test_s).float(), torch.from_numpy(y_te).float())

    train_probe_loader = DataLoader(train_probe_ds, batch_size=256, shuffle=True, pin_memory=True)
    val_probe_loader = DataLoader(val_probe_ds, batch_size=256, shuffle=False)
    test_probe_loader = DataLoader(test_probe_ds, batch_size=256, shuffle=False)

    probe = StandardizedMLPProbe(in_features=d).to(device)
    pos_weight = torch.tensor([(len(y_tr) - np.sum(y_tr)) / (np.sum(y_tr) + 1e-5)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_prauc = -1.0
    for ep in range(epochs):
        probe.train()
        for bx, by in train_probe_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = probe(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        probe.eval()
        val_scores = []
        with torch.no_grad():
            for bx, _ in val_probe_loader:
                val_scores.append(torch.sigmoid(probe(bx.to(device))).cpu().numpy())
        val_scores = np.concatenate(val_scores)
        ep_prauc = average_precision_score(y_v, val_scores)
        if ep_prauc > best_val_prauc:
            best_val_prauc = ep_prauc
            torch.save(probe.state_dict(), ckpt_path)

    probe.load_state_dict(torch.load(ckpt_path))
    probe.eval()
    with torch.no_grad():
        val_scores = []
        for bx, _ in val_probe_loader:
            val_scores.append(torch.sigmoid(probe(bx.to(device))).cpu().numpy())
        scores_v = np.concatenate(val_scores)

        test_scores = []
        for bx, _ in test_probe_loader:
            test_scores.append(torch.sigmoid(probe(bx.to(device))).cpu().numpy())
        scores_te = np.concatenate(test_scores)

    return calibrate_and_evaluate_scores(y_v, scores_v, sub_v, y_te, scores_te, sub_te)


# Fast GPU linear projection implementation of Gaussian Random Projection
# W ~ N(0, 1/d) shape (4040, d)
print("Standardizing splits...")
train_std_full = ((train_raw[:] - train_mean) / train_std).reshape(N_train, -1).astype(np.float32)
val_std_full = ((val_raw[:] - train_mean) / train_std).reshape(N_val, -1).astype(np.float32)

dim_d_list = [512, 256, 128, 64, 32, 16, 8, 4, 2]
results_d = []

for d in dim_d_list:
    config_name = f"rp_d{d}"
    print(f"\n--- Family D Grid Point: d = {d} (Compression Ratio: {4040.0/d:.1f}x) ---")
    t0 = time.perf_counter()

    # Deterministic Gaussian Random Matrix: shape (4040, d)
    rng = np.random.RandomState(SEED + d)
    W_rp = (rng.randn(4040, d) / np.sqrt(d)).astype(np.float32)

    # Project via PyTorch GPU for speed
    with torch.no_grad():
        W_t = torch.from_numpy(W_rp).to(device)
        Z_train = torch.matmul(torch.from_numpy(train_std_full).to(device), W_t).cpu().numpy()
        Z_val = torch.matmul(torch.from_numpy(val_std_full).to(device), W_t).cpu().numpy()
        Z_test = torch.matmul(torch.from_numpy(test_std_full).to(device), W_t).cpu().numpy()
        del W_t

    t_proj = time.perf_counter() - t0
    print(f"Random Projection computed in {t_proj:.2f} s")

    # Linear reconstruction R^2 on test via train-fitted Ridge (using 10,000 samples)
    ridge = Ridge(alpha=100.0, fit_intercept=False)
    sub_idx = np.random.RandomState(42).choice(N_train, size=min(10000, N_train), replace=False)
    ridge.fit(Z_train[sub_idx], train_std_full[sub_idx])
    X_test_recon = ridge.predict(Z_test)
    mse_recon = float(np.mean((test_std_full - X_test_recon) ** 2))
    r2_test = float(max(0.0, 1.0 - (mse_recon / var_test_full)))
    print(f"Reconstruction R^2: {r2_test:.4f}")

    # Geometry on 3,000 anchor
    Z_eval = Z_test[eval_indices]
    geo = compute_geometry_metrics(Z_eval, X_anchor, knn_anchor, y_eval, k=15)
    try:
        db = float(davies_bouldin_score(Z_eval, y_eval))
    except Exception:
        db = 999.0
    geo["davies_bouldin_wake"] = db

    # Standardize latents before probe
    sc = StandardScaler()
    Z_train_s = sc.fit_transform(Z_train)
    Z_val_s = sc.transform(Z_val)
    Z_test_s = sc.transform(Z_test)

    ckpt_path = checkpoint_dir_d / f"mlp_{config_name}_best.pt"
    op_metrics = train_and_eval_probe(Z_train_s, y_train, Z_val_s, y_val, sub_val, Z_test_s, y_test, sub_test, d, ckpt_path)

    matrix_bytes = d * 4040 * 4

    print(f"Results: ROC-AUC={op_metrics['test_roc_auc']:.4f} | PR-AUC={op_metrics['test_pr_auc']:.4f} | TPR@1%FAR={op_metrics['val_calib_tpr_1pct_far']*100:.2f}% | Trustworthiness={geo['trustworthiness_k15']:.4f}")

    row = {
        "family": "Family D (Random Projection)",
        "config": config_name,
        "C": None,
        "T": None,
        "dim_d": d,
        "bytes_fp32": d * 4,
        "bytes_int8": d * 1,
        "compression_ratio": 4040.0 / d,
        "extra_frontend_bytes_fp32": matrix_bytes,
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
        "model_size_kb": matrix_bytes / 1024.0,
        "training_time_sec": t_proj,
    }
    results_d.append(row)

df_d = pd.DataFrame(results_d)
df_d.to_csv(reports_dir / "phase4_family_d_results.csv", index=False)
print("Saved reports/phase4_family_d_results.csv successfully!")
