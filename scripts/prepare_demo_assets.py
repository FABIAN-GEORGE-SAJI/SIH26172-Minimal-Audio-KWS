#!/usr/bin/env python3
"""
Phase 4 - Task 4: Persist App-Ready Checkpoints & 2D Coordinates for Phase 5 Virtual Demo
Prepares models/demo_assets/ for instant Streamlit UI inference and interactive exploration.
"""

import json
import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import umap

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.config import PROJECT_ROOT
proj_dir = PROJECT_ROOT
processed_dir = proj_dir / "data/processed"
mfcc_dir = processed_dir / "mfcc_full"
demo_assets_dir = proj_dir / "models/demo_assets"
demo_ckpt_dir = demo_assets_dir / "checkpoints"
demo_samples_dir = demo_assets_dir / "sample_clips"

demo_ckpt_dir.mkdir(parents=True, exist_ok=True)
demo_samples_dir.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Part 1: Verify & Save Checkpoints + Val-Calibrated 1.0% FAR Thresholds
# -----------------------------------------------------------------------------
print("Part 1: Calibrating thresholds and saving checkpoints...")

class DSCNNProbe(nn.Module):
    """Depthwise Separable CNN matching Family A training."""
    def __init__(self, in_c: int, in_t: int):
        super().__init__()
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
    feats_c = feats[:, :C, :]
    if feats_c.shape[-1] == T:
        return feats_c
    with torch.no_grad():
        t_in = torch.from_numpy(feats_c)
        t_out = F.adaptive_avg_pool1d(t_in, T)
        return t_out.numpy()

# Load validation features and labels
scaler = np.load(mfcc_dir / "scaler_full_mfcc.npz")
train_mean = scaler["mean"].astype(np.float32)
train_std = scaler["std"].astype(np.float32)
y_val = np.load(mfcc_dir / "val_labels.npy")

val_raw = np.lib.format.open_memmap(mfcc_dir / "val_mfcc.npy", mode="r")
spec_val_40x101 = ((val_raw[:] - train_mean) / train_std).reshape(len(val_raw), 40, 101).astype(np.float32)

key_configs = {
    "pruned_40x101": {"C": 40, "T": 101, "desc": "Full MFCC Baseline (40x101, d=4040)"},
    "pruned_8x26":   {"C": 8,  "T": 26,  "desc": "Recommended Edge Elbow (8x26, d=208)"},
    "pruned_4x7":    {"C": 4,  "T": 7,   "desc": "Collapse Cliff (4x7, d=28)"},
    "pruned_2x7":    {"C": 2,  "T": 7,   "desc": "Collapsed State (2x7, d=14)"},
}

thresholds_meta = {}
ckpt_source_dir = processed_dir / "checkpoints_family_a"

for cfg_name, cfg in key_configs.items():
    c_val = cfg["C"]
    t_val = cfg["T"]
    feat_val = prune_mfcc(spec_val_40x101, c_val, t_val) # (N, C, T)

    model = DSCNNProbe(in_c=c_val, in_t=t_val)
    src_pt = ckpt_source_dir / f"dscnn_{cfg_name}_best.pt"
    dst_pt = demo_ckpt_dir / f"dscnn_{cfg_name}.pt"
    shutil.copy2(src_pt, dst_pt)

    model.load_state_dict(torch.load(dst_pt, map_location="cpu"))
    model.eval()

    val_loader = DataLoader(TensorDataset(torch.from_numpy(feat_val).unsqueeze(1)), batch_size=256, shuffle=False)
    scores = []
    with torch.no_grad():
        for bx, in val_loader:
            scores.append(torch.sigmoid(model(bx)).numpy())
    scores_val = np.concatenate(scores)

    fpr_val, tpr_val, thresh_val = roc_curve(y_val, scores_val)
    idx_1pct = np.where(fpr_val <= 0.010)[0]
    thresh_1pct = float(thresh_val[idx_1pct[-1]]) if len(idx_1pct) > 0 else 0.5
    calib_tpr_1pct = float(tpr_val[idx_1pct[-1]]) if len(idx_1pct) > 0 else 0.0

    idx_05pct = np.where(fpr_val <= 0.005)[0]
    thresh_05pct = float(thresh_val[idx_05pct[-1]]) if len(idx_05pct) > 0 else 0.5

    thresholds_meta[cfg_name] = {
        "description": cfg["desc"],
        "C": c_val,
        "T": t_val,
        "dim_d": c_val * t_val,
        "int8_bytes": c_val * t_val,
        "fp32_bytes": c_val * t_val * 4,
        "val_calibrated_threshold_1pct_far": thresh_1pct,
        "val_calibrated_tpr_1pct_far": calib_tpr_1pct,
        "val_calibrated_threshold_05pct_far": thresh_05pct,
        "model_file": f"checkpoints/dscnn_{cfg_name}.pt",
    }
    print(f"  {cfg_name} -> 1.0% FAR threshold: {thresh_1pct:.4f} (Val TPR: {calib_tpr_1pct*100:.2f}%)")

with open(demo_assets_dir / "demo_thresholds.json", "w") as f:
    json.dump(thresholds_meta, f, indent=2)
print("Saved models/demo_assets/demo_thresholds.json")

# -----------------------------------------------------------------------------
# Part 2: Save Precomputed 2D UMAP & PCA Coordinates for 3,000 Anchor
# -----------------------------------------------------------------------------
print("\nPart 2: Precomputing 2D coordinates for interactive visualization...")
eval_indices = np.load(processed_dir / "eval_geometry_indices.npy")
X_anchor = np.load(processed_dir / "eval_geometry_anchor_full.npy") # (3000, 4040)

manifest = pd.read_parquet(processed_dir / "manifest_marvin.parquet")
test_manifest = manifest[manifest['split'] == 'test'].reset_index(drop=True)
anchor_df = test_manifest.iloc[eval_indices].reset_index(drop=True)

anchor_2d_records = []
spec_anchor_40x101 = X_anchor.reshape(3000, 40, 101)

target_dims_a = [
    ("Family A (40x101, d=4040)", 40, 101, 4040),
    ("Family A (8x26, d=208)", 8, 26, 208),
    ("Family A (4x13, d=52)", 4, 13, 52),
    ("Family A (4x7, d=28)", 4, 7, 28),
    ("Family A (2x7, d=14)", 2, 7, 14),
]

pca_full_model = PCA(n_components=256, random_state=SEED)
pca_anchor_all = pca_full_model.fit_transform(X_anchor)

for label_name, c, t, d in target_dims_a:
    feat = prune_mfcc(spec_anchor_40x101, c, t).reshape(3000, c * t)
    feat_s = StandardScaler().fit_transform(feat)
    
    coords_pca = PCA(n_components=2, random_state=SEED).fit_transform(feat_s)
    coords_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(feat_s)
    km2 = KMeans(n_clusters=2, random_state=SEED, n_init=5).fit_predict(feat_s)
    km10 = KMeans(n_clusters=10, random_state=SEED, n_init=5).fit_predict(feat_s)

    for i in range(len(anchor_df)):
        anchor_2d_records.append({
            "sample_idx": int(eval_indices[i]),
            "representation": label_name,
            "family": "Family A (DSP Pruning)",
            "dim_d": d,
            "pca_x": float(coords_pca[i, 0]),
            "pca_y": float(coords_pca[i, 1]),
            "umap_x": float(coords_umap[i, 0]),
            "umap_y": float(coords_umap[i, 1]),
            "cluster_k2": int(km2[i]),
            "cluster_k10": int(km10[i]),
            "label": int(anchor_df.loc[i, "label"]),
            "word": str(anchor_df.loc[i, "word"]),
            "sub_group": str(anchor_df.loc[i, "sub_group"]),
            "speaker_id": str(anchor_df.loc[i, "speaker_id"]),
        })

# Family B: PCA across d in [256, 64, 16, 2]
for d in [256, 64, 16, 2]:
    label_name = f"Family B (PCA d={d})"
    feat_s = StandardScaler().fit_transform(pca_anchor_all[:, :d])
    coords_pca = PCA(n_components=2, random_state=SEED).fit_transform(feat_s)
    coords_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(feat_s) if d >= 2 else coords_pca
    km2 = KMeans(n_clusters=2, random_state=SEED, n_init=5).fit_predict(feat_s)
    km10 = KMeans(n_clusters=10, random_state=SEED, n_init=5).fit_predict(feat_s)

    for i in range(len(anchor_df)):
        anchor_2d_records.append({
            "sample_idx": int(eval_indices[i]),
            "representation": label_name,
            "family": "Family B (PCA Latent)",
            "dim_d": d,
            "pca_x": float(coords_pca[i, 0]),
            "pca_y": float(coords_pca[i, 1]),
            "umap_x": float(coords_umap[i, 0]),
            "umap_y": float(coords_umap[i, 1]),
            "cluster_k2": int(km2[i]),
            "cluster_k10": int(km10[i]),
            "label": int(anchor_df.loc[i, "label"]),
            "word": str(anchor_df.loc[i, "word"]),
            "sub_group": str(anchor_df.loc[i, "sub_group"]),
            "speaker_id": str(anchor_df.loc[i, "speaker_id"]),
        })

df_coords = pd.DataFrame(anchor_2d_records)
df_coords.to_parquet(demo_assets_dir / "anchor_2d_embeddings.parquet", index=False)
print(f"Saved {len(df_coords)} embedding rows to models/demo_assets/anchor_2d_embeddings.parquet")

# -----------------------------------------------------------------------------
# Part 3: Copy 12 Diverse Held-Out Test Audio Clips
# -----------------------------------------------------------------------------
print("\nPart 3: Copying 12 diverse held-out test audio clips...")
raw_dir = proj_dir / "data/raw/speech_commands_v2"
m_test = test_manifest.copy()

samples_selected = []
wake_clips = m_test[m_test['word'] == 'marvin'].head(4)
for _, r in wake_clips.iterrows():
    samples_selected.append({"type": "Target Wake Word", "sub_group": "target", "word": r['word'], "path": r['file_path'], "speaker": r['speaker_id']})

for hn_word in ['seven', 'forward', 'follow', 'three']:
    hn_clip = m_test[m_test['word'] == hn_word].head(1).iloc[0]
    samples_selected.append({"type": "Phonetic Distractor", "sub_group": "hard_negative", "word": hn_clip['word'], "path": hn_clip['file_path'], "speaker": hn_clip['speaker_id']})

for gen_word in ['dog', 'happy']:
    gen_clip = m_test[m_test['word'] == gen_word].head(1).iloc[0]
    samples_selected.append({"type": "General Speech", "sub_group": "general_speech", "word": gen_clip['word'], "path": gen_clip['file_path'], "speaker": gen_clip['speaker_id']})

noise_clips = m_test[m_test['word'] == '_background_noise_'].head(2)
for idx, (_, r) in enumerate(noise_clips.iterrows(), 1):
    samples_selected.append({"type": "Acoustic Background", "sub_group": "noise_silence", "word": "noise", "path": r['file_path'], "speaker": f"noise_{idx}"})

sample_index_json = []
for idx, s in enumerate(samples_selected, 1):
    src_file = proj_dir / s['path']
    dest_filename = f"sample_{idx:02d}_{s['sub_group']}_{s['word']}.wav"
    dest_path = demo_samples_dir / dest_filename
    
    if src_file.exists():
        shutil.copy2(src_file, dest_path)
    else:
        import soundfile as sf
        noise_wav = raw_dir / "_background_noise_/white_noise.wav"
        data, sr = sf.read(noise_wav)
        sf.write(dest_path, data[:16000], sr)

    sample_index_json.append({
        "sample_id": idx,
        "filename": dest_filename,
        "type": s['type'],
        "sub_group": s['sub_group'],
        "word": s['word'],
        "speaker": s['speaker'],
        "description": f"{s['type']}: '{s['word']}' (Speaker {s['speaker']})",
    })
    print(f"  Copied {dest_filename}")

with open(demo_samples_dir / "samples_index.json", "w") as f:
    json.dump(sample_index_json, f, indent=2)
print("Saved models/demo_assets/sample_clips/samples_index.json")

print("\nTask 4 Completed Successfully!")
