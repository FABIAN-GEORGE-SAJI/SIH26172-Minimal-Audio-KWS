#!/usr/bin/env python3
"""Execute full reference geometry and multi-probe evaluation on canonical Full MFCC."""

import json
import math
import os
import random
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Set strict global seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class MMapMFCCDataset(Dataset):
    """Memory-efficient PyTorch Dataset reading from memory-mapped MFCC arrays."""

    def __init__(self, mmap_path: Path, labels_path: Path, mean: np.ndarray, std: np.ndarray, is_2d: bool = True):
        self.feats = np.lib.format.open_memmap(mmap_path, mode="r")
        self.labels = np.load(labels_path)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.is_2d = is_2d

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        # Raw shape: (40, 101)
        x = (self.feats[idx] - self.mean) / self.std
        y = self.labels[idx]
        if self.is_2d:
            x_tensor = torch.from_numpy(x).unsqueeze(0)  # Shape: (1, 40, 101)
        else:
            x_tensor = torch.from_numpy(x.reshape(-1))   # Shape: (4040,)
        return x_tensor, torch.tensor(y, dtype=torch.float32)


class DSCNNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn_dw = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn_dw(self.dw(x)))
        x = self.relu(self.bn_pw(self.pw(x)))
        return x


class CompactDSCNN(nn.Module):
    """Compact 2D Depthwise-Separable CNN edge wake-word classifier (<50 KB)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=5, stride=(1, 2), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DSCNNBlock(24, 32, stride=1),
            DSCNNBlock(32, 48, stride=(2, 2)),
            DSCNNBlock(48, 64, stride=1),
            DSCNNBlock(64, 64, stride=1),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.gap(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.head(x).squeeze(-1)


class LinearProbe(nn.Module):
    """Linear projection probe operating on flattened standardized MFCCs."""

    def __init__(self, in_features: int = 4040):
        super().__init__()
        self.fc = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)


def evaluate_with_val_calibration(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    sub_val: np.ndarray,
    y_test: np.ndarray,
    scores_test: np.ndarray,
    sub_test: np.ndarray,
):
    """Calibrate FAR operating thresholds strictly on val and evaluate on test."""
    roc_auc_val = roc_auc_score(y_val, scores_val)
    pr_auc_val = average_precision_score(y_val, scores_val)
    roc_auc_test = roc_auc_score(y_test, scores_test)
    pr_auc_test = average_precision_score(y_test, scores_test)

    # Compute ROC curves
    fpr_val_curve, tpr_val_curve, thresh_val_curve = roc_curve(y_val, scores_val)
    fpr_test_curve, tpr_test_curve, _ = roc_curve(y_test, scores_test)

    # 1. Calibrate threshold for FAR <= 1.0% (0.010) on val
    idx_1pct = np.where(fpr_val_curve <= 0.010)[0]
    thresh_1pct = thresh_val_curve[idx_1pct[-1]] if len(idx_1pct) > 0 else 1.0
    tpr_val_1pct = tpr_val_curve[idx_1pct[-1]] if len(idx_1pct) > 0 else 0.0

    # 2. Calibrate threshold for FAR <= 0.5% (0.005) on val
    idx_05pct = np.where(fpr_val_curve <= 0.005)[0]
    thresh_05pct = thresh_val_curve[idx_05pct[-1]] if len(idx_05pct) > 0 else 1.0
    tpr_val_05pct = tpr_val_curve[idx_05pct[-1]] if len(idx_05pct) > 0 else 0.0

    # Apply val-calibrated thresholds to TEST
    pred_test_1pct = (scores_test >= thresh_1pct).astype(int)
    pred_test_05pct = (scores_test >= thresh_05pct).astype(int)

    n_wake_test = np.sum(y_test == 1)
    n_non_wake_test = np.sum(y_test == 0)

    tpr_test_at_val_1pct = np.sum((pred_test_1pct == 1) & (y_test == 1)) / n_wake_test
    obs_far_test_1pct = np.sum((pred_test_1pct == 1) & (y_test == 0)) / n_non_wake_test

    tpr_test_at_val_05pct = np.sum((pred_test_05pct == 1) & (y_test == 1)) / n_wake_test
    obs_far_test_05pct = np.sum((pred_test_05pct == 1) & (y_test == 0)) / n_non_wake_test

    # Sub-group breakdown on TEST at val-calibrated 1% FAR threshold
    subgroups = ["hard_negative", "general_speech", "noise_silence"]
    sub_fprs_test_1pct = {}
    sub_fprs_test_05pct = {}
    for sg in subgroups:
        mask = (sub_test == sg) & (y_test == 0)
        n_sg = np.sum(mask)
        if n_sg > 0:
            sub_fprs_test_1pct[sg] = float(np.sum((pred_test_1pct == 1) & mask) / n_sg)
            sub_fprs_test_05pct[sg] = float(np.sum((pred_test_05pct == 1) & mask) / n_sg)
        else:
            sub_fprs_test_1pct[sg] = 0.0
            sub_fprs_test_05pct[sg] = 0.0

    # Sub-group breakdown on VAL at 1% FAR threshold
    pred_val_1pct = (scores_val >= thresh_1pct).astype(int)
    sub_fprs_val_1pct = {}
    for sg in subgroups:
        mask = (sub_val == sg) & (y_val == 0)
        n_sg = np.sum(mask)
        if n_sg > 0:
            sub_fprs_val_1pct[sg] = float(np.sum((pred_val_1pct == 1) & mask) / n_sg)
        else:
            sub_fprs_val_1pct[sg] = 0.0

    return {
        "val": {
            "roc_auc": float(roc_auc_val),
            "pr_auc": float(pr_auc_val),
            "calibrated_thresh_1pct": float(thresh_1pct),
            "tpr_at_1pct_far": float(tpr_val_1pct),
            "calibrated_thresh_05pct": float(thresh_05pct),
            "tpr_at_05pct_far": float(tpr_val_05pct),
            "sub_group_fpr_1pct": sub_fprs_val_1pct,
            "fpr_curve": fpr_val_curve,
            "tpr_curve": tpr_val_curve,
        },
        "test": {
            "roc_auc": float(roc_auc_test),
            "pr_auc": float(pr_auc_test),
            "tpr_at_val_calibrated_1pct_far": float(tpr_test_at_val_1pct),
            "observed_test_far_1pct": float(obs_far_test_1pct),
            "tpr_at_val_calibrated_05pct_far": float(tpr_test_at_val_05pct),
            "observed_test_far_05pct": float(obs_far_test_05pct),
            "sub_group_fpr_at_val_1pct": sub_fprs_test_1pct,
            "sub_group_fpr_at_val_05pct": sub_fprs_test_05pct,
            "fpr_curve": fpr_test_curve,
            "tpr_curve": tpr_test_curve,
        },
    }


def main():
    proj_dir = Path("/home/fabia/projects/SIH26172-Minimal-Audio-KWS")
    processed_dir = proj_dir / "data/processed"
    mfcc_dir = processed_dir / "mfcc_full"
    reports_dir = proj_dir / "reports/figures"
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing baseline evaluation on device: {device}")

    # Load scaler and split labels
    scaler_npz = np.load(mfcc_dir / "scaler_full_mfcc.npz")
    train_mean = scaler_npz["mean"]  # (40, 101)
    train_std = scaler_npz["std"]    # (40, 101)

    y_val = np.load(mfcc_dir / "val_labels.npy")
    sub_val = np.load(mfcc_dir / "val_sub_groups.npy", allow_pickle=True)
    y_test = np.load(mfcc_dir / "test_labels.npy")
    sub_test = np.load(mfcc_dir / "test_sub_groups.npy", allow_pickle=True)

    # -------------------------------------------------------------
    # 1. Feature-Space Geometry Baseline (Classifier-Free)
    # -------------------------------------------------------------
    print("\n=== 1. Computing Reference Geometry Baseline (Classifier-Free) ===")
    test_mfcc_mmap = np.lib.format.open_memmap(mfcc_dir / "test_mfcc.npy", mode="r")

    # Deterministic stratified evaluation subset of test (~3000 samples)
    # All 195 test marvin + stratified sample of non-wake
    test_wake_idx = np.where(y_test == 1)[0]
    test_non_wake_idx = np.where(y_test == 0)[0]

    # Sub-group stratifications within test non-wake
    hard_idx = np.where((y_test == 0) & (sub_test == "hard_negative"))[0]
    gen_idx = np.where((y_test == 0) & (sub_test == "general_speech"))[0]
    noise_idx = np.where((y_test == 0) & (sub_test == "noise_silence"))[0]

    rng = np.random.default_rng(SEED)
    selected_hard = rng.choice(hard_idx, size=min(500, len(hard_idx)), replace=False)
    selected_noise = noise_idx  # all 65 noise clips
    remaining_budget = 3000 - len(test_wake_idx) - len(selected_hard) - len(selected_noise)
    selected_gen = rng.choice(gen_idx, size=min(remaining_budget, len(gen_idx)), replace=False)

    eval_indices = np.sort(np.concatenate([test_wake_idx, selected_hard, selected_gen, selected_noise]))
    eval_indices_path = processed_dir / "eval_geometry_indices.npy"
    np.save(eval_indices_path, eval_indices)
    print(f"Saved eval_geometry_indices.npy: {len(eval_indices)} samples ({len(test_wake_idx)} wake, {len(eval_indices)-len(test_wake_idx)} non-wake)")

    # Standardize eval subset using train-fitted scaler
    raw_eval_feats = test_mfcc_mmap[eval_indices]  # (3000, 40, 101)
    std_eval_feats = (raw_eval_feats - train_mean) / train_std
    flat_eval_feats = std_eval_feats.reshape(len(eval_indices), -1)  # (3000, 4040)
    y_eval = y_test[eval_indices]

    # Compute Silhouette Score (Euclidean on standardized Full MFCCs)
    t0 = time.perf_counter()
    sil_score = float(silhouette_score(flat_eval_feats, y_eval, metric="euclidean"))
    t_sil = time.perf_counter() - t0
    print(f"Full MFCC Silhouette Score (wake vs non-wake): {sil_score:.4f} (computed in {t_sil:.2f} s)")

    # Compute Fisher Discriminant Ratio (FDR)
    wake_mask = (y_eval == 1)
    mu_1 = np.mean(flat_eval_feats[wake_mask], axis=0)
    var_1 = np.var(flat_eval_feats[wake_mask], axis=0)
    mu_0 = np.mean(flat_eval_feats[~wake_mask], axis=0)
    var_0 = np.var(flat_eval_feats[~wake_mask], axis=0)

    per_dim_fdr = (mu_1 - mu_0) ** 2 / (var_1 + var_0 + 1e-8)
    mean_fdr = float(np.mean(per_dim_fdr))
    global_fdr = float(np.sum((mu_1 - mu_0) ** 2) / (np.sum(var_1) + np.sum(var_0) + 1e-8))
    print(f"Fisher Discriminant Ratio: Mean per-dim FDR = {mean_fdr:.4f}, Global FDR = {global_fdr:.4f}")

    # Compute and save exact ground-truth k-NN matrix (k=15)
    print("Computing exact ground-truth k-NN neighbour matrix (k=15, Euclidean)...")
    knn = NearestNeighbors(n_neighbors=15, metric="euclidean", n_jobs=-1)
    knn.fit(flat_eval_feats)
    knn15_matrix = knn.kneighbors(return_distance=False)  # Shape: (3000, 15)
    knn_path = processed_dir / "eval_geometry_knn15.npy"
    np.save(knn_path, knn15_matrix)
    print(f"Saved ground-truth k-NN anchor to: {knn_path} (Shape: {knn15_matrix.shape})")

    # -------------------------------------------------------------
    # 2. Linear Probe Baseline (PyTorch GPU on 85,130 samples)
    # -------------------------------------------------------------
    print("\n=== 2. Training Linear Probe Baseline (GPU) ===")
    train_ds_1d = MMapMFCCDataset(mfcc_dir / "train_mfcc.npy", mfcc_dir / "train_labels.npy", train_mean, train_std, is_2d=False)
    val_ds_1d = MMapMFCCDataset(mfcc_dir / "val_mfcc.npy", mfcc_dir / "val_labels.npy", train_mean, train_std, is_2d=False)
    test_ds_1d = MMapMFCCDataset(mfcc_dir / "test_mfcc.npy", mfcc_dir / "test_labels.npy", train_mean, train_std, is_2d=False)

    train_loader_1d = DataLoader(train_ds_1d, batch_size=512, shuffle=True, num_workers=4, pin_memory=True)
    val_loader_1d = DataLoader(val_ds_1d, batch_size=512, shuffle=False, num_workers=2)
    test_loader_1d = DataLoader(test_ds_1d, batch_size=512, shuffle=False, num_workers=2)

    linear_model = LinearProbe(in_features=4040).to(device)
    pos_weight_val = (len(train_ds_1d) - 1710) / 1710.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
    optimizer = torch.optim.AdamW(linear_model.parameters(), lr=1e-3, weight_decay=1e-3)

    t0 = time.perf_counter()
    linear_model.train()
    for epoch in range(10):
        for bx, by in train_loader_1d:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = linear_model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    t_linear_train = time.perf_counter() - t0
    print(f"Linear probe trained in {t_linear_train:.2f} s")

    # Linear probe evaluation
    linear_model.eval()
    with torch.no_grad():
        val_scores_linear = []
        for bx, _ in val_loader_1d:
            val_scores_linear.append(torch.sigmoid(linear_model(bx.to(device))).cpu().numpy())
        scores_val_lr = np.concatenate(val_scores_linear)

        test_scores_linear = []
        for bx, _ in test_loader_1d:
            test_scores_linear.append(torch.sigmoid(linear_model(bx.to(device))).cpu().numpy())
        scores_test_lr = np.concatenate(test_scores_linear)

    metrics_linear = evaluate_with_val_calibration(y_val, scores_val_lr, sub_val, y_test, scores_test_lr, sub_test)

    # -------------------------------------------------------------
    # 3. Edge-Class Neural Baseline (Compact DS-CNN in PyTorch on RTX 5070)
    # -------------------------------------------------------------
    print("\n=== 3. Training Edge-Class Compact DS-CNN on RTX 5070 ===")
    train_ds_2d = MMapMFCCDataset(mfcc_dir / "train_mfcc.npy", mfcc_dir / "train_labels.npy", train_mean, train_std, is_2d=True)
    val_ds_2d = MMapMFCCDataset(mfcc_dir / "val_mfcc.npy", mfcc_dir / "val_labels.npy", train_mean, train_std, is_2d=True)
    test_ds_2d = MMapMFCCDataset(mfcc_dir / "test_mfcc.npy", mfcc_dir / "test_labels.npy", train_mean, train_std, is_2d=True)

    train_loader_2d = DataLoader(train_ds_2d, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
    val_loader_2d = DataLoader(val_ds_2d, batch_size=256, shuffle=False, num_workers=2)
    test_loader_2d = DataLoader(test_ds_2d, batch_size=256, shuffle=False, num_workers=2)

    dscnn_model = CompactDSCNN().to(device)
    dscnn_params = sum(p.numel() for p in dscnn_model.parameters())
    dscnn_size_kb = sum(p.numel() * 4 for p in dscnn_model.parameters()) / 1024.0
    print(f"DS-CNN Model Architecture: {dscnn_params:,} parameters ({dscnn_size_kb:.2f} KB FP32)")

    optimizer_cnn = torch.optim.AdamW(dscnn_model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_cnn, T_max=epochs)

    best_val_prauc = -1.0
    best_checkpoint_path = processed_dir / "dscnn_best.pt"

    t0_cnn = time.perf_counter()
    for ep in range(epochs):
        dscnn_model.train()
        running_loss = 0.0
        for bx, by in train_loader_2d:
            bx, by = bx.to(device), by.to(device)
            optimizer_cnn.zero_grad()
            logits = dscnn_model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer_cnn.step()
            running_loss += loss.item() * len(bx)
        scheduler.step()

        # Validation at epoch end
        dscnn_model.eval()
        ep_val_scores = []
        with torch.no_grad():
            for bx, _ in val_loader_2d:
                ep_val_scores.append(torch.sigmoid(dscnn_model(bx.to(device))).cpu().numpy())
        ep_scores_val = np.concatenate(ep_val_scores)
        ep_prauc = average_precision_score(y_val, ep_scores_val)
        ep_roc = roc_auc_score(y_val, ep_scores_val)
        print(f"  Epoch {ep+1:02d}/{epochs:02d} | Train Loss: {running_loss/len(train_ds_2d):.4f} | Val ROC-AUC: {ep_roc:.4f} | Val PR-AUC: {ep_prauc:.4f}")

        if ep_prauc > best_val_prauc:
            best_val_prauc = ep_prauc
            torch.save(dscnn_model.state_dict(), best_checkpoint_path)

    t_cnn_train = time.perf_counter() - t0_cnn
    print(f"DS-CNN training completed in {t_cnn_train:.2f} s. Loaded best checkpoint from: {best_checkpoint_path}")

    dscnn_model.load_state_dict(torch.load(best_checkpoint_path))
    dscnn_model.eval()
    with torch.no_grad():
        val_scores_cnn = []
        for bx, _ in val_loader_2d:
            val_scores_cnn.append(torch.sigmoid(dscnn_model(bx.to(device))).cpu().numpy())
        scores_val_cnn = np.concatenate(val_scores_cnn)

        test_scores_cnn = []
        for bx, _ in test_loader_2d:
            test_scores_cnn.append(torch.sigmoid(dscnn_model(bx.to(device))).cpu().numpy())
        scores_test_cnn = np.concatenate(test_scores_cnn)

    metrics_dscnn = evaluate_with_val_calibration(y_val, scores_val_cnn, sub_val, y_test, scores_test_cnn, sub_test)

    # -------------------------------------------------------------
    # 4. Results Comparison Table
    # -------------------------------------------------------------
    print("\n" + "=" * 90)
    print(f"{'Probe':<16} | {'Split':<5} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'Val-Calib TPR@1%':<17} | {'Obs Test FAR':<12} | {'Hard-Neg FPR':<12}")
    print("-" * 90)
    
    # Linear
    print(f"{'Linear Probe':<16} | Val   | {metrics_linear['val']['roc_auc']:7.4f} | {metrics_linear['val']['pr_auc']:7.4f} | {metrics_linear['val']['tpr_at_1pct_far']*100:15.2f}% | {'N/A (calib)':<12} | {metrics_linear['val']['sub_group_fpr_1pct']['hard_negative']*100:10.2f}%")
    print(f"{'Linear Probe':<16} | Test  | {metrics_linear['test']['roc_auc']:7.4f} | {metrics_linear['test']['pr_auc']:7.4f} | {metrics_linear['test']['tpr_at_val_calibrated_1pct_far']*100:15.2f}% | {metrics_linear['test']['observed_test_far_1pct']*100:10.2f}% | {metrics_linear['test']['sub_group_fpr_at_val_1pct']['hard_negative']*100:10.2f}%")
    print("-" * 90)
    # DS-CNN
    print(f"{'Compact DS-CNN':<16} | Val   | {metrics_dscnn['val']['roc_auc']:7.4f} | {metrics_dscnn['val']['pr_auc']:7.4f} | {metrics_dscnn['val']['tpr_at_1pct_far']*100:15.2f}% | {'N/A (calib)':<12} | {metrics_dscnn['val']['sub_group_fpr_1pct']['hard_negative']*100:10.2f}%")
    print(f"{'Compact DS-CNN':<16} | Test  | {metrics_dscnn['test']['roc_auc']:7.4f} | {metrics_dscnn['test']['pr_auc']:7.4f} | {metrics_dscnn['test']['tpr_at_val_calibrated_1pct_far']*100:15.2f}% | {metrics_dscnn['test']['observed_test_far_1pct']*100:10.2f}% | {metrics_dscnn['test']['sub_group_fpr_at_val_1pct']['hard_negative']*100:10.2f}%")
    print("=" * 90)

    # -------------------------------------------------------------
    # 5. Publication-Grade Diagnostic Figure
    # -------------------------------------------------------------
    fig_path = reports_dir / "01_baseline_mfcc_overview.png"
    print(f"\nGenerating publication-grade diagnostic figure -> {fig_path}")

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))

    # Panel A: Side-by-side Full MFCC Spectrograms (marvin vs. hard-negative vs. noise)
    marvin_idx = np.where((y_test == 1))[0][0]
    hard_idx = np.where((y_test == 0) & (sub_test == "hard_negative"))[0][0]
    noise_idx = np.where((y_test == 0) & (sub_test == "noise_silence"))[0][0]

    mfcc_m = test_mfcc_mmap[marvin_idx]
    mfcc_h = test_mfcc_mmap[hard_idx]
    mfcc_n = test_mfcc_mmap[noise_idx]

    # Combine into 3 side-by-side strips
    composite = np.concatenate([mfcc_m, np.full((40, 4), np.nan), mfcc_h, np.full((40, 4), np.nan), mfcc_n], axis=1)
    im = axes[0, 0].imshow(composite, origin="lower", aspect="auto", cmap="magma")
    axes[0, 0].set_title("(A) Side-by-Side MFCC Spectrograms\n[Left: 'marvin' | Middle: 'seven' (Hard Neg) | Right: Background Noise]", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Time Frames (10 ms hop)")
    axes[0, 0].set_ylabel("MFCC Index (0-39)")
    plt.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # Panel B: ROC Curves (Test)
    axes[0, 1].plot(metrics_linear["test"]["fpr_curve"], metrics_linear["test"]["tpr_curve"], label=f"Linear Test (AUC = {metrics_linear['test']['roc_auc']:.3f})", color="#1f77b4", linewidth=2)
    axes[0, 1].plot(metrics_dscnn["test"]["fpr_curve"], metrics_dscnn["test"]["tpr_curve"], label=f"DS-CNN Test (AUC = {metrics_dscnn['test']['roc_auc']:.3f})", color="#d62728", linewidth=2)
    axes[0, 1].axvline(0.010, color="gray", linestyle="--", label="1.0% FAR Budget")
    axes[0, 1].axvline(0.005, color="lightgray", linestyle=":", label="0.5% FAR Budget")
    axes[0, 1].set_xlim([0.0, 0.05])
    axes[0, 1].set_ylim([0.4, 1.01])
    axes[0, 1].set_title("(B) ROC Curves in Low-FAR Operating Region (FAR <= 5%)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("False Alarm Rate (FAR)")
    axes[0, 1].set_ylabel("True Positive Rate (Recall)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="lower right", fontsize=9)

    # Panel C: Precision-Recall Curves (Test)
    pr_lr, rec_lr, _ = precision_recall_curve(y_test, scores_test_lr)
    pr_cnn, rec_cnn, _ = precision_recall_curve(y_test, scores_test_cnn)
    axes[1, 0].plot(rec_lr, pr_lr, label=f"Linear Test (AP = {metrics_linear['test']['pr_auc']:.3f})", color="#1f77b4", linewidth=2)
    axes[1, 0].plot(rec_cnn, pr_cnn, label=f"DS-CNN Test (AP = {metrics_dscnn['test']['pr_auc']:.3f})", color="#d62728", linewidth=2)
    axes[1, 0].set_title("(C) Precision-Recall Curves (Test Split)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Recall (TPR)")
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="lower left", fontsize=9)

    # Panel D: Detection Error Tradeoff (DET: FRR vs FAR on Log-Scale)
    # FRR = 1 - TPR
    frr_lr = np.clip(1.0 - metrics_linear["test"]["tpr_curve"], 1e-4, 1.0)
    far_lr = np.clip(metrics_linear["test"]["fpr_curve"], 1e-4, 1.0)
    frr_cnn = np.clip(1.0 - metrics_dscnn["test"]["tpr_curve"], 1e-4, 1.0)
    far_cnn = np.clip(metrics_dscnn["test"]["fpr_curve"], 1e-4, 1.0)

    axes[1, 1].loglog(far_lr, frr_lr, label="Linear Probe DET", color="#1f77b4", linewidth=2)
    axes[1, 1].loglog(far_cnn, frr_cnn, label="Compact DS-CNN DET", color="#d62728", linewidth=2)

    # Highlight calibrated operating points
    obs_far_1pct_cnn = metrics_dscnn["test"]["observed_test_far_1pct"]
    obs_frr_1pct_cnn = 1.0 - metrics_dscnn["test"]["tpr_at_val_calibrated_1pct_far"]
    obs_far_05pct_cnn = metrics_dscnn["test"]["observed_test_far_05pct"]
    obs_frr_05pct_cnn = 1.0 - metrics_dscnn["test"]["tpr_at_val_calibrated_05pct_far"]

    axes[1, 1].plot(obs_far_1pct_cnn, obs_frr_1pct_cnn, "r*", markersize=12, label=f"DS-CNN @ Val 1% FAR (FRR={obs_frr_1pct_cnn*100:.1f}%)")
    axes[1, 1].plot(obs_far_05pct_cnn, obs_frr_05pct_cnn, "ro", markersize=9, label=f"DS-CNN @ Val 0.5% FAR (FRR={obs_frr_05pct_cnn*100:.1f}%)")

    axes[1, 1].axvline(0.010, color="gray", linestyle="--", alpha=0.7)
    axes[1, 1].axvline(0.005, color="lightgray", linestyle=":", alpha=0.7)
    axes[1, 1].set_xlim([1e-3, 0.2])
    axes[1, 1].set_ylim([1e-2, 1.0])
    axes[1, 1].set_title("(D) Detection Error Tradeoff (DET Curve: FRR vs. FAR)", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("False Alarm Rate (FAR / FPR)")
    axes[1, 1].set_ylabel("False Reject Rate (FRR = 1 - TPR)")
    axes[1, 1].grid(True, which="both", alpha=0.3)
    axes[1, 1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Publication-grade diagnostic figure successfully saved to: {fig_path}")

    # Save summary results JSON
    results_summary = {
        "reference_geometry": {
            "eval_samples": len(eval_indices),
            "wake_count": int(np.sum(y_eval == 1)),
            "non_wake_count": int(np.sum(y_eval == 0)),
            "silhouette_score": sil_score,
            "mean_per_dim_fdr": mean_fdr,
            "global_fdr": global_fdr,
            "knn_k": 15,
            "eval_indices_path": str(eval_indices_path.relative_to(proj_dir)),
            "knn_anchor_path": str(knn_path.relative_to(proj_dir)),
        },
        "linear_probe": {
            "val": {k: v for k, v in metrics_linear["val"].items() if not isinstance(v, np.ndarray)},
            "test": {k: v for k, v in metrics_linear["test"].items() if not isinstance(v, np.ndarray)},
            "training_time_sec": t_linear_train,
        },
        "compact_dscnn_probe": {
            "val": {k: v for k, v in metrics_dscnn["val"].items() if not isinstance(v, np.ndarray)},
            "test": {k: v for k, v in metrics_dscnn["test"].items() if not isinstance(v, np.ndarray)},
            "parameters": dscnn_params,
            "fp32_size_kb": dscnn_size_kb,
            "training_time_sec": t_cnn_train,
            "best_val_prauc": float(best_val_prauc),
        },
    }

    results_json_path = processed_dir / "baseline_results.json"
    with open(results_json_path, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Summary metrics saved to: {results_json_path}")


if __name__ == "__main__":
    main()
