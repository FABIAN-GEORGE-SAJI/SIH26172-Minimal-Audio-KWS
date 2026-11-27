#!/usr/bin/env python3
"""Execute Family A: Front-End DSP Pruning Sweep across 12 (C, T) configurations."""

import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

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


class AdaptiveDSCNN(nn.Module):
    """Adaptive Depthwise-Separable CNN that scales cleanly from 40x101 down to 2x7."""

    def __init__(self, in_c: int, in_t: int):
        super().__init__()
        # Determine strides based on input resolution
        stride_c = 2 if in_c >= 16 else 1
        stride_t = 2 if in_t >= 25 else 1

        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=(stride_c, stride_t), padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )

        stride2_c = 2 if in_c >= 24 else 1
        stride2_t = 2 if in_t >= 40 else 1

        self.block1 = nn.Sequential(
            nn.Conv2d(24, 24, kernel_size=3, stride=1, padding=1, groups=24, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=(stride2_c, stride2_t), padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, groups=48, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.head(x).squeeze(-1)


def prune_mfcc(feats: np.ndarray, C: int, T: int) -> np.ndarray:
    """Slice DCT channels to C and adaptively pool time to T."""
    # Input feats: (N, 40, 101)
    # Slice channels
    feats_c = feats[:, :C, :]  # (N, C, 101)
    if feats_c.shape[-1] == T:
        return feats_c
    # Fast temporal pooling via PyTorch
    with torch.no_grad():
        t_in = torch.from_numpy(feats_c)
        t_out = F.adaptive_avg_pool1d(t_in, T)
        return t_out.numpy()


class PrunedDataset(Dataset):
    def __init__(self, pruned_feats: np.ndarray, labels: np.ndarray):
        self.feats = pruned_feats
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Shape: (1, C, T)
        x = torch.from_numpy(self.feats[idx]).unsqueeze(0)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


def main():
    from src.config import PROJECT_ROOT
    proj_dir = PROJECT_ROOT
    processed_dir = proj_dir / "data/processed"
    mfcc_dir = processed_dir / "mfcc_full"
    reports_dir = proj_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Family A DSP Pruning Sweep running on {device}...")

    # Load labels and evaluation anchors
    eval_indices = np.load(processed_dir / "eval_geometry_indices.npy")
    X_anchor = np.load(processed_dir / "eval_geometry_anchor_full.npy")
    knn_anchor = np.load(processed_dir / "eval_geometry_knn15.npy")

    scaler = np.load(mfcc_dir / "scaler_full_mfcc.npz")
    train_mean = scaler["mean"]
    train_std = scaler["std"]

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

    # Standardize full test for R^2 calculation: (N_test, 4040)
    test_std_full = ((test_raw[:] - train_mean) / train_std).reshape(len(test_raw), -1)
    var_test_full = float(np.var(test_std_full))

    # Fast subset for training Ridge linear map for Variance Explained (10,000 samples)
    rng = np.random.default_rng(SEED)
    subset_train_idx = rng.choice(len(train_raw), size=10000, replace=False)
    train_sub_std_full = ((train_raw[subset_train_idx] - train_mean) / train_std).reshape(10000, -1)

    # 12-point grid
    grid = [
        (40, 101),
        (20, 101),
        (20, 51),
        (13, 51),
        (10, 51),
        (10, 26),
        (8, 26),
        (8, 13),
        (6, 13),
        (4, 13),
        (4, 7),
        (2, 7),
    ]

    results = []
    checkpoint_dir = processed_dir / "checkpoints_family_a"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    pos_weight = torch.tensor([(len(y_train) - 1710) / 1710.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for C, T in grid:
        d = C * T
        config_name = f"pruned_{C}x{T}"
        print(f"\n=======================================================")
        print(f"Family A Grid Point: (C={C}, T={T}) -> dim_d = {d} (Ratio: {4040/d:.1f}x)")
        print(f"=======================================================")

        # 1. Prune and standardize features
        # Note: We prune from standardized MFCCs
        # Precompute standardized pruned features
        t0 = time.perf_counter()
        train_std_pruned = prune_mfcc(((train_raw[:] - train_mean) / train_std), C, T)
        val_std_pruned = prune_mfcc(((val_raw[:] - train_mean) / train_std), C, T)
        test_std_pruned = prune_mfcc(((test_raw[:] - train_mean) / train_std), C, T)
        print(f"Pruning done in {time.perf_counter() - t0:.2f} s. Train shape: {train_std_pruned.shape}")

        # 2. Variance Explained (Out-of-sample R^2 on test via train-fitted Ridge map)
        train_sub_pruned_flat = train_std_pruned[subset_train_idx].reshape(10000, -1)
        test_pruned_flat = test_std_pruned.reshape(len(test_raw), -1)

        ridge = Ridge(alpha=1.0, random_state=SEED)
        ridge.fit(train_sub_pruned_flat, train_sub_std_full)
        test_recon = ridge.predict(test_pruned_flat)
        mse_recon = float(np.mean((test_std_full - test_recon) ** 2))
        r2_test = float(max(0.0, 1.0 - (mse_recon / var_test_full)))
        print(f"Held-out Test Reconstruction R^2: {r2_test:.4f}")

        # 3. Neighborhood Preservation & Classifier-Free Wake Separation (on 3,000 anchor)
        Z_eval = test_pruned_flat[eval_indices]  # Shape: (3000, d)
        geo_metrics = compute_geometry_metrics(Z_eval, X_anchor, knn_anchor, y_eval, k=15)
        print(f"Geometry: kNN-15 Overlap = {geo_metrics['knn15_overlap']*100:.2f}%, Trustworthiness = {geo_metrics['trustworthiness_k15']:.4f}, Silhouette = {geo_metrics['silhouette_wake']:.4f}")

        # 4. Train Adaptive DS-CNN Probe
        train_ds = PrunedDataset(train_std_pruned, y_train)
        val_ds = PrunedDataset(val_std_pruned, y_val)
        test_ds = PrunedDataset(test_std_pruned, y_test)

        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

        model = AdaptiveDSCNN(in_c=C, in_t=T).to(device)
        model_params = sum(p.numel() for p in model.parameters())
        model_size_kb = model_params * 4 / 1024.0

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        epochs = 10
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_prauc = -1.0
        best_ckpt = checkpoint_dir / f"dscnn_{config_name}_best.pt"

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
            from sklearn.metrics import average_precision_score
            ep_prauc = average_precision_score(y_val, val_scores)
            if ep_prauc > best_val_prauc:
                best_val_prauc = ep_prauc
                torch.save(model.state_dict(), best_ckpt)

        train_time = time.perf_counter() - t_train_start
        print(f"Model trained in {train_time:.1f} s (Best Val PR-AUC = {best_val_prauc:.4f})")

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
            "family": "Family A (DSP Pruning)",
            "config": config_name,
            "C": C,
            "T": T,
            "dim_d": d,
            "bytes_fp32": d * 4,
            "bytes_int8": d * 1,
            "compression_ratio": 4040.0 / d,
            "extra_frontend_bytes_fp32": 0,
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
    out_csv = reports_dir / "phase3_family_a_results.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nFamily A Sweep completed! Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
