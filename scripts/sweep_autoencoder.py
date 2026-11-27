#!/usr/bin/env python3
"""Execute Family C: Non-Linear Conv2D Bottleneck Autoencoder Sweep across 8 dimensions."""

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
from torch.utils.data import DataLoader, Dataset, TensorDataset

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


class MMapMFCC2DDataset(Dataset):
    def __init__(self, mmap_path: Path, mean: np.ndarray, std: np.ndarray):
        self.feats = np.lib.format.open_memmap(mmap_path, mode="r")
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, idx):
        x = (self.feats[idx] - self.mean) / self.std
        return torch.from_numpy(x).unsqueeze(0)  # (1, 40, 101)


class ConvAE(nn.Module):
    """Clean 2D Convolutional Autoencoder for time-frequency acoustic compression."""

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
        self.fc_dec = nn.Linear(d, 64 * 5 * 13)

        self.dec_block1 = nn.Sequential(
            nn.Upsample(size=(10, 26), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
        )
        self.dec_block2 = nn.Sequential(
            nn.Upsample(size=(20, 51), mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
        )
        self.dec_block3 = nn.Sequential(
            nn.Upsample(size=(40, 101), mode="bilinear", align_corners=False),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder_conv(x)
        return self.fc_enc(h.flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 64, 5, 13)
        h = self.dec_block1(h)
        h = self.dec_block2(h)
        return self.dec_block3(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class MLPProbe(nn.Module):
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
    print(f"Family C Conv-AE Sweep running on {device}...")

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

    train_ds = MMapMFCC2DDataset(mfcc_dir / "train_mfcc.npy", train_mean, train_std)
    val_ds = MMapMFCC2DDataset(mfcc_dir / "val_mfcc.npy", train_mean, train_std)
    test_ds = MMapMFCC2DDataset(mfcc_dir / "test_mfcc.npy", train_mean, train_std)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    # Flattened test features for R^2 calculation
    test_raw = np.lib.format.open_memmap(mfcc_dir / "test_mfcc.npy", mode="r")
    test_std_full = ((test_raw[:] - train_mean) / train_std).reshape(len(test_raw), -1)
    var_test_full = float(np.var(test_std_full))

    # 8 bottleneck dimensions
    dimensions = [256, 128, 64, 32, 16, 8, 4, 2]
    results = []

    pos_weight = torch.tensor([(len(y_train) - 1710) / 1710.0], device=device)
    criterion_probe = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_ae = nn.MSELoss()

    checkpoint_dir = processed_dir / "checkpoints_family_c"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for d in dimensions:
        config_name = f"convae_d{d}"
        print(f"\n=======================================================")
        print(f"Family C Grid Point: d = {d} (Compression Ratio: {4040.0/d:.1f}x)")
        print(f"=======================================================")

        ae_model = ConvAE(d=d).to(device)
        enc_params = sum(p.numel() for p in ae_model.encoder_conv.parameters()) + sum(p.numel() for p in ae_model.fc_enc.parameters())
        enc_size_kb = enc_params * 4 / 1024.0
        print(f"Encoder params: {enc_params:,} ({enc_size_kb:.2f} KB)")

        # 1. Train Autoencoder strictly unsupervised on train
        optimizer_ae = torch.optim.AdamW(ae_model.parameters(), lr=2e-3, weight_decay=1e-5)
        epochs_ae = 10
        scheduler_ae = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_ae, T_max=epochs_ae)

        t_ae_start = time.perf_counter()
        for ep in range(epochs_ae):
            ae_model.train()
            running_loss = 0.0
            for bx in train_loader:
                bx = bx.to(device)
                optimizer_ae.zero_grad()
                recon = ae_model(bx)
                loss = criterion_ae(recon, bx)
                loss.backward()
                optimizer_ae.step()
                running_loss += loss.item() * len(bx)
            scheduler_ae.step()
            train_loss = running_loss / len(train_ds)

        t_ae_train = time.perf_counter() - t_ae_start
        print(f"Autoencoder trained in {t_ae_train:.1f} s (Final Train MSE: {train_loss:.4f})")

        # 2. Extract Latent Embeddings & Compute Test Reconstruction R^2
        ae_model.eval()
        with torch.no_grad():
            # Test reconstruction & embeddings
            test_recon_list = []
            z_test_list = []
            for bx in test_loader:
                bx = bx.to(device)
                z = ae_model.encode(bx)
                r = ae_model.decode(z)
                z_test_list.append(z.cpu().numpy())
                test_recon_list.append(r.cpu().numpy())
            Z_test = np.concatenate(z_test_list)
            X_test_recon = np.concatenate(test_recon_list).reshape(len(test_raw), -1)

            # Train and Val embeddings
            z_train_list = []
            for bx in train_loader:
                z_train_list.append(ae_model.encode(bx.to(device)).cpu().numpy())
            Z_train = np.concatenate(z_train_list)

            z_val_list = []
            for bx in val_loader:
                z_val_list.append(ae_model.encode(bx.to(device)).cpu().numpy())
            Z_val = np.concatenate(z_val_list)

        mse_recon = float(np.mean((test_std_full - X_test_recon) ** 2))
        r2_test = float(max(0.0, 1.0 - (mse_recon / var_test_full)))
        print(f"Held-out Test Reconstruction R^2: {r2_test:.4f}")

        # 3. Neighborhood Preservation & Classifier-Free Wake Separation (on 3,000 anchor)
        Z_eval = Z_test[eval_indices]
        geo_metrics = compute_geometry_metrics(Z_eval, X_anchor, knn_anchor, y_eval, k=15)
        print(f"Geometry: kNN-15 Overlap = {geo_metrics['knn15_overlap']*100:.2f}%, Trustworthiness = {geo_metrics['trustworthiness_k15']:.4f}, Silhouette = {geo_metrics['silhouette_wake']:.4f}")

        # 4. Train MLP Probe on Frozen Autoencoder Latents
        train_probe_ds = TensorDataset(torch.from_numpy(Z_train).float(), torch.from_numpy(y_train).float())
        val_probe_ds = TensorDataset(torch.from_numpy(Z_val).float(), torch.from_numpy(y_val).float())
        test_probe_ds = TensorDataset(torch.from_numpy(Z_test).float(), torch.from_numpy(y_test).float())

        train_probe_loader = DataLoader(train_probe_ds, batch_size=256, shuffle=True, pin_memory=True)
        val_probe_loader = DataLoader(val_probe_ds, batch_size=256, shuffle=False)
        test_probe_loader = DataLoader(test_probe_ds, batch_size=256, shuffle=False)

        probe_model = MLPProbe(in_features=d).to(device)
        optimizer_probe = torch.optim.AdamW(probe_model.parameters(), lr=2e-3, weight_decay=1e-4)
        epochs_probe = 12
        scheduler_probe = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_probe, T_max=epochs_probe)

        best_val_prauc = -1.0
        best_probe_ckpt = checkpoint_dir / f"mlp_{config_name}_best.pt"

        t_probe_start = time.perf_counter()
        for ep in range(epochs_probe):
            probe_model.train()
            for bx, by in train_probe_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer_probe.zero_grad()
                logits = probe_model(bx)
                loss = criterion_probe(logits, by)
                loss.backward()
                optimizer_probe.step()
            scheduler_probe.step()

            # Val evaluation at epoch end
            probe_model.eval()
            val_scores = []
            with torch.no_grad():
                for bx, _ in val_probe_loader:
                    val_scores.append(torch.sigmoid(probe_model(bx.to(device))).cpu().numpy())
            val_scores = np.concatenate(val_scores)
            ep_prauc = average_precision_score(y_val, val_scores)
            if ep_prauc > best_val_prauc:
                best_val_prauc = ep_prauc
                torch.save(probe_model.state_dict(), best_probe_ckpt)

        train_probe_time = time.perf_counter() - t_probe_start
        print(f"MLP Probe trained in {train_probe_time:.1f} s (Best Val PR-AUC = {best_val_prauc:.4f})")

        # Load best probe checkpoint and evaluate
        probe_model.load_state_dict(torch.load(best_probe_ckpt))
        probe_model.eval()
        with torch.no_grad():
            val_scores_list = []
            for bx, _ in val_probe_loader:
                val_scores_list.append(torch.sigmoid(probe_model(bx.to(device))).cpu().numpy())
            scores_val = np.concatenate(val_scores_list)

            test_scores_list = []
            for bx, _ in test_probe_loader:
                test_scores_list.append(torch.sigmoid(probe_model(bx.to(device))).cpu().numpy())
            scores_test = np.concatenate(test_scores_list)

        op_metrics = calibrate_and_evaluate_scores(y_val, scores_val, sub_val, y_test, scores_test, sub_test)
        print(f"Operational: Test ROC-AUC = {op_metrics['test_roc_auc']:.4f}, Test PR-AUC = {op_metrics['test_pr_auc']:.4f}, TPR@1%FAR = {op_metrics['val_calib_tpr_1pct_far']*100:.2f}%, Hard-Neg FPR = {op_metrics['hard_neg_fpr_1pct']*100:.2f}%")

        # Log row
        row = {
            "family": "Family C (Conv2D AE)",
            "config": config_name,
            "C": None,
            "T": None,
            "dim_d": d,
            "bytes_fp32": d * 4,
            "bytes_int8": d * 1,
            "compression_ratio": 4040.0 / d,
            "extra_frontend_bytes_fp32": enc_params * 4,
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
            "model_parameters": enc_params,
            "model_size_kb": enc_size_kb,
            "training_time_sec": t_ae_train + train_probe_time,
        }
        results.append(row)

    # Save to intermediate CSV
    df_res = pd.DataFrame(results)
    out_csv = reports_dir / "phase3_family_c_results.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nFamily C Sweep completed! Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
