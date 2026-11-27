#!/usr/bin/env python3
"""Execute Family B: Linear Latent Projection Sweep (PCA / SVD) across 9 dimensions."""

import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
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


class MLPProbe(nn.Module):
    """Compact 2-layer MLP probe for 1D latent projections."""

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


def main():
    from src.config import PROJECT_ROOT
    proj_dir = PROJECT_ROOT
    processed_dir = proj_dir / "data/processed"
    mfcc_dir = processed_dir / "mfcc_full"
    reports_dir = proj_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Family B PCA Sweep running on {device}...")

    # Load labels and evaluation anchors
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

    # Open memory-mapped raw MFCCs
    train_raw = np.lib.format.open_memmap(mfcc_dir / "train_mfcc.npy", mode="r")
    val_raw = np.lib.format.open_memmap(mfcc_dir / "val_mfcc.npy", mode="r")
    test_raw = np.lib.format.open_memmap(mfcc_dir / "test_mfcc.npy", mode="r")

    # Fit PCA strictly on train standardized flattened features
    print("Fitting GPU PCA (q=512) strictly on train standardized MFCCs...")
    t0 = time.perf_counter()
    train_tensor = torch.from_numpy(((train_raw[:] - train_mean) / train_std).reshape(len(train_raw), -1)).to(device)
    U, S, V = torch.pca_lowrank(train_tensor, q=512, center=False, niter=5)
    t_pca_fit = time.perf_counter() - t0
    print(f"PCA-512 fit in {t_pca_fit:.2f} s. Components V shape: {V.shape}")

    # Project train, val, and test onto top 512 components
    print("Projecting splits onto top 512 principal directions...")
    with torch.no_grad():
        Z_train_512 = torch.matmul(train_tensor, V).cpu().numpy()
        del train_tensor

        val_tensor = torch.from_numpy(((val_raw[:] - train_mean) / train_std).reshape(len(val_raw), -1)).to(device)
        Z_val_512 = torch.matmul(val_tensor, V).cpu().numpy()
        del val_tensor

        test_std_full = ((test_raw[:] - train_mean) / train_std).reshape(len(test_raw), -1)
        test_tensor = torch.from_numpy(test_std_full).to(device)
        Z_test_512 = torch.matmul(test_tensor, V).cpu().numpy()
        del test_tensor

    var_test_full = float(np.var(test_std_full))
    V_np = V.cpu().numpy()  # (4040, 512)

    # Latent dimensions sweep
    dimensions = [512, 256, 128, 64, 32, 16, 8, 4, 2]
    results = []

    pos_weight = torch.tensor([(len(y_train) - 1710) / 1710.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    checkpoint_dir = processed_dir / "checkpoints_family_b"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for d in dimensions:
        config_name = f"pca_d{d}"
        print(f"\n=======================================================")
        print(f"Family B Grid Point: d = {d} (Compression Ratio: {4040.0/d:.1f}x)")
        print(f"=======================================================")

        Z_tr_d = Z_train_512[:, :d]
        Z_v_d = Z_val_512[:, :d]
        Z_te_d = Z_test_512[:, :d]
        V_d = V_np[:, :d]  # (4040, d)

        # 1. Variance Explained (Out-of-sample R^2 on test via inverse transform)
        test_recon = np.matmul(Z_te_d, V_d.T)
        mse_recon = float(np.mean((test_std_full - test_recon) ** 2))
        r2_test = float(max(0.0, 1.0 - (mse_recon / var_test_full)))
        print(f"Held-out Test Reconstruction R^2: {r2_test:.4f}")

        # 2. Neighborhood Preservation & Classifier-Free Wake Separation (on 3,000 anchor)
        Z_eval = Z_te_d[eval_indices]
        geo_metrics = compute_geometry_metrics(Z_eval, X_anchor, knn_anchor, y_eval, k=15)
        print(f"Geometry: kNN-15 Overlap = {geo_metrics['knn15_overlap']*100:.2f}%, Trustworthiness = {geo_metrics['trustworthiness_k15']:.4f}, Silhouette = {geo_metrics['silhouette_wake']:.4f}")

        # 3. Train MLP Probe on d-dimensional latents
        train_ds = TensorDataset(torch.from_numpy(Z_tr_d).float(), torch.from_numpy(y_train).float())
        val_ds = TensorDataset(torch.from_numpy(Z_v_d).float(), torch.from_numpy(y_val).float())
        test_ds = TensorDataset(torch.from_numpy(Z_te_d).float(), torch.from_numpy(y_test).float())

        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

        model = MLPProbe(in_features=d).to(device)
        model_params = sum(p.numel() for p in model.parameters())
        model_size_kb = model_params * 4 / 1024.0

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        epochs = 12
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_prauc = -1.0
        best_ckpt = checkpoint_dir / f"mlp_{config_name}_best.pt"

        t_train_start = time.perf_counter()
        for ep in range(epochs):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            # Val evaluation at epoch end
            model.eval()
            val_scores = []
            with torch.no_grad():
                for bx, _ in val_loader:
                    val_scores.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
            val_scores = np.concatenate(val_scores)
            ep_prauc = average_precision_score(y_val, val_scores)
            if ep_prauc > best_val_prauc:
                best_val_prauc = ep_prauc
                torch.save(model.state_dict(), best_ckpt)

        train_time = time.perf_counter() - t_train_start
        print(f"MLP trained in {train_time:.1f} s (Best Val PR-AUC = {best_val_prauc:.4f})")

        # Load best checkpoint and evaluate on Val and Test
        model.load_state_dict(torch.load(best_ckpt))
        model.eval()
        with torch.no_grad():
            val_scores_list = []
            for bx, _ in val_loader:
                val_scores_list.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
            scores_val = np.concatenate(val_scores_list)

            test_scores_list = []
            for bx, _ in test_loader:
                test_scores_list.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
            scores_test = np.concatenate(test_scores_list)

        op_metrics = calibrate_and_evaluate_scores(y_val, scores_val, sub_val, y_test, scores_test, sub_test)
        print(f"Operational: Test ROC-AUC = {op_metrics['test_roc_auc']:.4f}, Test PR-AUC = {op_metrics['test_pr_auc']:.4f}, TPR@1%FAR = {op_metrics['val_calib_tpr_1pct_far']*100:.2f}%, Hard-Neg FPR = {op_metrics['hard_neg_fpr_1pct']*100:.2f}%")

        # Log row
        row = {
            "family": "Family B (PCA / SVD)",
            "config": config_name,
            "C": None,
            "T": None,
            "dim_d": d,
            "bytes_fp32": d * 4,
            "bytes_int8": d * 1,
            "compression_ratio": 4040.0 / d,
            "extra_frontend_bytes_fp32": 4 * 4040 * d,
            "variance_explained_r2": r2_test,
            "knn15_overlap": geo_metrics["knn15_overlap"],
            "trustworthiness_k15": geo_metrics["trustworthiness_k15"],
            "continuity_k15": geo_metrics["continuity_k15"],
            "silhouette_wake": geo_metrics["silhouette_wake"],
            "fisher_ratio": geo_metrics["fisher_ratio"],
            "test_roc_auc": op_metrics["test_roc_auc"],
            "test_pr_auc": op_metrics["test_pr_auc"],
            "val_calib_tpr_1pct_far": op_metrics["val_calib_tpr_1pct_far"],
            "obs_test_far_1pct": op_metrics["obs_test_far_1pct"],
            "val_calib_tpr_05pct_far": op_metrics["val_calib_tpr_05pct_far"],
            "hard_neg_fpr_1pct": op_metrics["hard_neg_fpr_1pct"],
            "model_parameters": model_params,
            "model_size_kb": model_size_kb,
            "training_time_sec": train_time,
        }
        results.append(row)

    # Save to intermediate CSV
    df_res = pd.DataFrame(results)
    out_csv = reports_dir / "phase3_family_b_results.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nFamily B Sweep completed! Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
