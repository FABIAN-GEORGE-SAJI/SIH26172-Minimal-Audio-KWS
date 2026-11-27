#!/usr/bin/env python3
"""Phase 5: Native DSP verification and multi-seed robustness benchmark.

Trains the identical 7,137-param DSCNNProbe on three feature pipelines:
  (a) Full MFCC (40×101): baseline full-resolution MFCC
  (b) Post-hoc Pruned (8×26): slice first 8 coefficients then adaptive-avg-pool to 26 frames
  (c) True Native Compact DSP (8×26, hop=640, n_mels=32): compute 8×26 directly from PCM

Each pipeline is evaluated across 3 seeds (42, 123, 777).
Additionally, a paired bootstrap 95% CI for ΔPR-AUC (8×26 vs 40×101) is computed on seed 42.

Saves: reports/phase5_native_dsp_and_multiseed.csv
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
from src.config import PROJECT_ROOT
from src.metrics import calibrate_and_evaluate_scores

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
processed_dir = PROJECT_ROOT / "data" / "processed"
mfcc_dir = processed_dir / "mfcc_full"
reports_dir = PROJECT_ROOT / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 30
LR = 1e-3
BATCH = 128
PATIENCE = 7


# ---------------------------------------------------------------------------
# Model (verbatim from sweep_dsp_pruning.py / inference.py)
# ---------------------------------------------------------------------------

class DSCNNProbe(nn.Module):
    def __init__(self, in_c: int, in_t: int):
        super().__init__()
        stride_c = 2 if in_c >= 16 else 1
        stride_t = 2 if in_t >= 25 else 1
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=(stride_c, stride_t), padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        stride2_c = 2 if in_c >= 24 else 1
        stride2_t = 2 if in_t >= 40 else 1
        self.block1 = nn.Sequential(
            nn.Conv2d(24, 24, 3, 1, 1, groups=24, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, (stride2_c, stride2_t), 1, groups=32, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.block3 = nn.Sequential(
            nn.Conv2d(48, 48, 3, 1, 1, groups=48, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        x = self.stem(x); x = self.block1(x); x = self.block2(x); x = self.block3(x)
        x = self.gap(x); x = x.flatten(1); x = self.dropout(x)
        return self.head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FeatDataset(Dataset):
    def __init__(self, feats, labels):
        self.feats = feats
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.feats[idx]).unsqueeze(0).float()
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


# ---------------------------------------------------------------------------
# Post-hoc pruning
# ---------------------------------------------------------------------------

def prune_mfcc(feats: np.ndarray, C: int, T: int) -> np.ndarray:
    feats_c = feats[:, :C, :]
    if feats_c.shape[-1] == T:
        return feats_c
    with torch.no_grad():
        return F.adaptive_avg_pool1d(torch.from_numpy(feats_c), T).numpy()


# ---------------------------------------------------------------------------
# Native compact DSP extraction (batch, GPU-accelerated)
# ---------------------------------------------------------------------------

def extract_native_compact_batch(waveforms: np.ndarray, device, n_mfcc=8, hop=640,
                                  n_fft=512, win_length=400, n_mels=32, sr=16000):
    """Extract native compact MFCC for an entire split from raw audio files.

    waveforms: (N, 16000) float32 raw audio
    Returns: (N, n_mfcc, n_frames) numpy array
    """
    import torchaudio.transforms as T
    transform = T.MFCC(
        sample_rate=sr, n_mfcc=n_mfcc,
        melkwargs={"n_fft": n_fft, "win_length": win_length,
                   "hop_length": hop, "n_mels": n_mels, "center": True}
    ).to(device)

    all_feats = []
    bs = 256
    for start in range(0, len(waveforms), bs):
        batch = torch.from_numpy(waveforms[start:start+bs]).to(device)
        with torch.no_grad():
            out = transform(batch).cpu().numpy()
        all_feats.append(out)
    return np.concatenate(all_feats, axis=0)


# ---------------------------------------------------------------------------
# Train + evaluate one config at one seed
# ---------------------------------------------------------------------------

def train_and_evaluate(train_feats, train_labels, val_feats, val_labels, val_sub,
                       test_feats, test_labels, test_sub, C, T, seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    model = DSCNNProbe(C, T).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()

    train_ds = FeatDataset(train_feats, train_labels)
    val_ds = FeatDataset(val_feats, val_labels)
    test_ds = FeatDataset(test_feats, test_labels)

    g = torch.Generator(); g.manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0,
                           pin_memory=True, generator=g)
    val_dl = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=True)

    best_val_ap = -1.0
    best_state = None
    wait = 0

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Val PR-AUC for early stopping
        model.eval()
        val_scores, val_y = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                val_scores.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy())
                val_y.append(yb.numpy())
        val_scores = np.concatenate(val_scores)
        val_y = np.concatenate(val_y)
        from sklearn.metrics import average_precision_score
        val_ap = average_precision_score(val_y, val_scores)

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Reload best
    model.load_state_dict(best_state)
    model.eval()

    # Collect scores
    def collect_scores(dl):
        scores, ys = [], []
        with torch.no_grad():
            for xb, yb in dl:
                scores.append(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy())
                ys.append(yb.numpy())
        return np.concatenate(scores), np.concatenate(ys)

    val_scores, val_y = collect_scores(val_dl)
    test_scores, test_y = collect_scores(test_dl)

    metrics = calibrate_and_evaluate_scores(val_y, val_scores, val_sub, test_y, test_scores, test_sub)
    return metrics, test_scores, test_y


# ---------------------------------------------------------------------------
# Paired bootstrap CI
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(scores_a, scores_b, y_true, B=2000, alpha=0.05, seed=42):
    """Bootstrap 95% CI for ΔPR-AUC = AP(scores_b) - AP(scores_a)."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if y_b.sum() == 0 or y_b.sum() == n:
            continue
        ap_a = average_precision_score(y_b, scores_a[idx])
        ap_b = average_precision_score(y_b, scores_b[idx])
        deltas.append(ap_b - ap_a)
    deltas = np.array(deltas)
    lo = float(np.percentile(deltas, 100 * alpha / 2))
    hi = float(np.percentile(deltas, 100 * (1 - alpha / 2)))
    return float(np.mean(deltas)), lo, hi


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Phase 5: Native DSP & Multi-Seed Verification on {DEVICE}")
    print(f"Project root: {PROJECT_ROOT}")
    print()

    # Load pre-extracted full MFCC and raw waveforms
    scaler = np.load(mfcc_dir / "scaler_full_mfcc.npz")
    train_mean, train_std = scaler["mean"], scaler["std"]
    std_safe = np.where(train_std == 0, 1.0, train_std)

    y_train = np.load(mfcc_dir / "train_labels.npy")
    y_val = np.load(mfcc_dir / "val_labels.npy")
    y_test = np.load(mfcc_dir / "test_labels.npy")
    sub_val = np.load(mfcc_dir / "val_sub_groups.npy", allow_pickle=True)
    sub_test = np.load(mfcc_dir / "test_sub_groups.npy", allow_pickle=True)

    # Memory-mapped full MFCCs
    train_raw = np.lib.format.open_memmap(mfcc_dir / "train_mfcc.npy", mode="r")
    val_raw = np.lib.format.open_memmap(mfcc_dir / "val_mfcc.npy", mode="r")
    test_raw = np.lib.format.open_memmap(mfcc_dir / "test_mfcc.npy", mode="r")

    # Standardize full MFCCs
    print("Standardizing full MFCCs...")
    train_std_full = ((train_raw[:] - train_mean) / std_safe).astype(np.float32)
    val_std_full = ((val_raw[:] - train_mean) / std_safe).astype(np.float32)
    test_std_full = ((test_raw[:] - train_mean) / std_safe).astype(np.float32)

    # Pre-compute post-hoc pruned 8×26
    print("Pre-computing post-hoc pruned 8×26...")
    train_pruned = prune_mfcc(train_std_full, 8, 26)
    val_pruned = prune_mfcc(val_std_full, 8, 26)
    test_pruned = prune_mfcc(test_std_full, 8, 26)

    # Pre-compute native compact DSP 8×26 from raw waveforms
    print("Extracting native compact DSP features from raw audio (this uses waveforms, not MFCCs)...")
    # Load raw waveforms from the manifest
    manifest = pd.read_parquet(processed_dir / "manifest_marvin.parquet")
    raw_audio_dir = PROJECT_ROOT / "data" / "raw" / "speech_commands_v2"

    def load_waveforms_for_split(split_name):
        from src.dataset import load_and_standardize_audio
        df = manifest[manifest["split"] == split_name].reset_index(drop=True)
        waves = np.zeros((len(df), 16000), dtype=np.float32)
        for i, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {split_name} audio"):
            fp = raw_audio_dir / row["file_path"] if not Path(row["file_path"]).is_absolute() else Path(row["file_path"])
            if not fp.exists():
                fp = PROJECT_ROOT / row["file_path"]
            waves[i] = load_and_standardize_audio(fp)
        return waves

    print("  Loading train waveforms...")
    train_waves = load_waveforms_for_split("train")
    print("  Loading val waveforms...")
    val_waves = load_waveforms_for_split("val")
    print("  Loading test waveforms...")
    test_waves = load_waveforms_for_split("test")

    print("  Computing native compact MFCCs (hop=640, n_mels=32)...")
    train_native = extract_native_compact_batch(train_waves, DEVICE)
    val_native = extract_native_compact_batch(val_waves, DEVICE)
    test_native = extract_native_compact_batch(test_waves, DEVICE)

    # Fit scaler on native compact training features
    print(f"  Native compact shape: {train_native.shape}")
    native_mean = train_native.mean(axis=0)
    native_std = train_native.std(axis=0)
    native_std_safe = np.where(native_std == 0, 1.0, native_std)
    train_native_std = ((train_native - native_mean) / native_std_safe).astype(np.float32)
    val_native_std = ((val_native - native_mean) / native_std_safe).astype(np.float32)
    test_native_std = ((test_native - native_mean) / native_std_safe).astype(np.float32)

    # -------------------------------------------------------------------
    # Run evaluations
    # -------------------------------------------------------------------
    pipelines = {
        "Full MFCC (40×101)": {"C": 40, "T": 101, "train": train_std_full, "val": val_std_full, "test": test_std_full},
        "Post-hoc Pruned (8×26)": {"C": 8, "T": 26, "train": train_pruned, "val": val_pruned, "test": test_pruned},
        "Native Compact DSP (8×26)": {"C": 8, "T": test_native_std.shape[2], "train": train_native_std, "val": val_native_std, "test": test_native_std},
    }

    results = []
    seed42_scores = {}  # for bootstrap CI

    for pipe_name, pipe in pipelines.items():
        C, T_frames = pipe["C"], pipe["T"]
        for seed in SEEDS:
            print(f"\n{'='*70}")
            print(f"Training: {pipe_name} | Seed {seed} | (C={C}, T={T_frames})")
            print(f"{'='*70}")
            t0 = time.time()
            metrics, test_scores, test_y = train_and_evaluate(
                pipe["train"], y_train, pipe["val"], y_val, sub_val,
                pipe["test"], y_test, sub_test, C, T_frames, seed
            )
            elapsed = time.time() - t0
            row = {
                "pipeline": pipe_name, "seed": seed, "C": C, "T": T_frames,
                "dim_d": C * T_frames,
                "test_pr_auc": metrics["test_pr_auc"],
                "test_roc_auc": metrics["test_roc_auc"],
                "val_calib_tpr_1pct_far": metrics["val_calib_tpr_1pct_far"],
                "training_time_sec": round(elapsed, 1),
            }
            results.append(row)
            print(f"  PR-AUC={metrics['test_pr_auc']:.4f} | ROC-AUC={metrics['test_roc_auc']:.4f} "
                  f"| TPR@1%FAR={metrics['val_calib_tpr_1pct_far']*100:.2f}% | {elapsed:.0f}s")

            if seed == 42:
                seed42_scores[pipe_name] = (test_scores, test_y)

    # -------------------------------------------------------------------
    # Aggregate statistics
    # -------------------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv(reports_dir / "phase5_native_dsp_and_multiseed.csv", index=False)

    print("\n" + "=" * 90)
    print("MULTI-SEED RESULTS SUMMARY (mean ± std across seeds 42, 123, 777)")
    print("=" * 90)
    print(f"{'Pipeline':<30} {'Test PR-AUC':>18} {'Test ROC-AUC':>18} {'TPR@1%FAR':>18}")
    print("-" * 90)

    for pipe_name in pipelines:
        sub = df[df["pipeline"] == pipe_name]
        for metric, fmt in [("test_pr_auc", ".4f"), ("test_roc_auc", ".4f"), ("val_calib_tpr_1pct_far", ".2%")]:
            vals = sub[metric].values
            if metric == "val_calib_tpr_1pct_far":
                mean_str = f"{np.mean(vals)*100:.2f}%"
                std_str = f"±{np.std(vals)*100:.2f}%"
            else:
                mean_str = f"{np.mean(vals):.4f}"
                std_str = f"±{np.std(vals):.4f}"
        pr = sub["test_pr_auc"].values
        roc = sub["test_roc_auc"].values
        tpr = sub["val_calib_tpr_1pct_far"].values
        print(f"{pipe_name:<30} {np.mean(pr):.4f}±{np.std(pr):.4f}    "
              f"{np.mean(roc):.4f}±{np.std(roc):.4f}    "
              f"{np.mean(tpr)*100:.2f}%±{np.std(tpr)*100:.2f}%")

    # -------------------------------------------------------------------
    # Paired bootstrap CI for ΔPR-AUC (8×26 vs 40×101) on seed 42
    # -------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("PAIRED BOOTSTRAP 95% CI FOR ΔPR-AUC (seed=42, B=2000)")
    print("=" * 90)

    for comparison_name in ["Post-hoc Pruned (8×26)", "Native Compact DSP (8×26)"]:
        scores_baseline, y_baseline = seed42_scores["Full MFCC (40×101)"]
        scores_compact, y_compact = seed42_scores[comparison_name]
        mean_delta, lo, hi = paired_bootstrap_ci(scores_baseline, scores_compact, y_baseline, B=2000)
        print(f"  {comparison_name} vs Full MFCC:")
        print(f"    Mean ΔPR-AUC = {mean_delta:+.4f}  95% CI = [{lo:+.4f}, {hi:+.4f}]")

    print(f"\nResults saved to: {reports_dir / 'phase5_native_dsp_and_multiseed.csv'}")


if __name__ == "__main__":
    main()
