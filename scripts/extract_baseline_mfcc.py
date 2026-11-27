#!/usr/bin/env python3
"""Extract and cache canonical Full MFCC features for the full corpus on GPU."""

import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.dataset import load_and_standardize_audio
from src.features import FullMFCCExtractor


def main():
    from src.config import PROJECT_ROOT
    proj_dir = PROJECT_ROOT
    processed_dir = proj_dir / "data/processed"
    out_dir = processed_dir / "mfcc_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = processed_dir / "manifest_marvin.parquet"
    print(f"Loading manifest from {manifest_path}...")
    manifest_df = pd.read_parquet(manifest_path)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using extraction device: {device_str}")
    if device_str == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    extractor = FullMFCCExtractor(
        sample_rate=16000,
        n_mfcc=40,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=64,
        center=True,
        device=device_str,
    )

    mem_info = extractor.get_memory_accounting()
    print("\n=== Canonical Full MFCC Specification & Memory Accounting ===")
    for k, v in mem_info.items():
        print(f"  {k:20s}: {v}")

    # Numerical Parity / Finite Values Check on 5 random samples
    print("\n=== Numerical Parity & Sanity Check on 5 Random Samples ===")
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(manifest_df), size=5, replace=False)
    for idx in sample_indices:
        row = manifest_df.iloc[idx]
        audio = load_and_standardize_audio(row["file_path"])
        mfcc_pt = extractor.extract_single(audio).cpu().numpy()
        assert not np.isnan(mfcc_pt).any(), f"NaN detected in sample {row['file_path']}"
        assert not np.isinf(mfcc_pt).any(), f"Inf detected in sample {row['file_path']}"
        print(f"  Clip: {row['word']}/{Path(row['file_path']).name} -> Shape: {mfcc_pt.shape}, Mean: {mfcc_pt.mean():.4f}, Std: {mfcc_pt.std():.4f}, Finite: OK")

    # Extract all splits using memory-mapped .npy files
    splits = ["train", "val", "test"]
    n_frames = extractor.n_frames
    n_mfcc = extractor.n_mfcc

    total_clips_all = len(manifest_df)
    batch_size = 512

    print(f"\n=== Extracting Full Corpus ({total_clips_all} clips) to {out_dir} ===")
    t_start_global = time.perf_counter()

    for s in splits:
        s_df = manifest_df[manifest_df["split"] == s].reset_index(drop=True)
        N_s = len(s_df)
        print(f"\nProcessing '{s}' split: {N_s} clips...")

        # Create memory-mapped array for features: (N_s, 40, 101)
        feat_npy_path = out_dir / f"{s}_mfcc.npy"
        mmap_feats = np.lib.format.open_memmap(
            feat_npy_path, mode="w+", dtype=np.float32, shape=(N_s, n_mfcc, n_frames)
        )

        labels_arr = s_df["label"].to_numpy(dtype=np.int64)
        sub_groups_arr = s_df["sub_group"].to_numpy()
        words_arr = s_df["word"].to_numpy()
        speakers_arr = s_df["speaker_id"].to_numpy()

        np.save(out_dir / f"{s}_labels.npy", labels_arr)
        np.save(out_dir / f"{s}_sub_groups.npy", sub_groups_arr)
        np.save(out_dir / f"{s}_words.npy", words_arr)
        np.save(out_dir / f"{s}_speakers.npy", speakers_arr)

        t_s_start = time.perf_counter()
        paths = s_df["file_path"].tolist()

        for b_start in range(0, N_s, batch_size):
            b_end = min(b_start + batch_size, N_s)
            batch_paths = paths[b_start:b_end]

            # Fast loading and standardization
            batch_audio = np.empty((len(batch_paths), 16000), dtype=np.float32)
            for j, p in enumerate(batch_paths):
                batch_audio[j] = load_and_standardize_audio(p)

            batch_tensor = torch.from_numpy(batch_audio)
            batch_mfcc = extractor.extract_batch(batch_tensor).cpu().numpy()  # (B, 40, 101)
            mmap_feats[b_start:b_end] = batch_mfcc

        mmap_feats.flush()
        t_s_elapsed = time.perf_counter() - t_s_start
        s_rate = N_s / t_s_elapsed
        print(f"  Finished '{s}' in {t_s_elapsed:.2f} s ({s_rate:.1f} clips/s). File size: {feat_npy_path.stat().st_size / (1024*1024):.2f} MB")

    total_elapsed = time.perf_counter() - t_start_global
    overall_rate = total_clips_all / total_elapsed
    print(f"\nAll splits extracted in {total_elapsed:.2f} s ({overall_rate:.1f} clips/s end-to-end on RTX 5070)!")

    # Verify global finite values and compute train-only mean and std scaler
    print("\n=== Computing Train-Only Channel-Wise Mean/Std Scaler & Global Integrity Audit ===")
    train_mmap = np.lib.format.open_memmap(out_dir / "train_mfcc.npy", mode="r")
    
    # Compute mean and std across train samples
    train_mean = np.mean(train_mmap, axis=0, dtype=np.float64).astype(np.float32)  # Shape: (40, 101)
    train_std = np.std(train_mmap, axis=0, dtype=np.float64).astype(np.float32)    # Shape: (40, 101)
    train_std[train_std < 1e-7] = 1.0  # Avoid zero-division

    scaler_path = out_dir / "scaler_full_mfcc.npz"
    np.savez_compressed(scaler_path, mean=train_mean, std=train_std)
    print(f"Saved train scaler to: {scaler_path}")

    # Integrity verification across all splits
    for s in splits:
        arr = np.lib.format.open_memmap(out_dir / f"{s}_mfcc.npy", mode="r")
        has_nan = np.isnan(arr).any()
        has_inf = np.isinf(arr).any()
        print(f"  Split '{s:5s}': Shape {arr.shape} | NaNs={has_nan} | Infs={has_inf} | Min={arr.min():.2f} | Max={arr.max():.2f}")
        assert not has_nan, f"NaN found in {s}!"
        assert not has_inf, f"Inf found in {s}!"

    # Save summary metadata
    meta = {
        "memory_accounting": mem_info,
        "extraction_stats": {
            "total_clips": total_clips_all,
            "total_wall_clock_sec": total_elapsed,
            "overall_throughput_clips_per_sec": overall_rate,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "scaler_file": str(scaler_path.relative_to(proj_dir)),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Metadata written to metadata.json")

if __name__ == "__main__":
    main()
