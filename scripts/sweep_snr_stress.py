#!/usr/bin/env python3
"""Controlled Noise / SNR Stress Test across 4 representative Family A operating points."""

import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from tqdm import tqdm

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src.dataset import load_and_standardize_audio
from src.features import FullMFCCExtractor
from src.metrics import calibrate_and_evaluate_scores
from scripts.sweep_dsp_pruning import AdaptiveDSCNN, prune_mfcc

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix 1.0s speech and noise at exact target SNR in dB."""
    p_speech = np.mean(speech ** 2)
    p_noise = np.mean(noise ** 2)
    if p_speech < 1e-9:
        return speech
    if p_noise < 1e-9:
        return speech

    target_p_noise = p_speech / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_p_noise / p_noise)
    mixed = speech + scale * noise
    return mixed.astype(np.float32)


def main():
    from src.config import PROJECT_ROOT
    proj_dir = PROJECT_ROOT
    raw_dir = proj_dir / "data/raw/speech_commands_v2"
    processed_dir = proj_dir / "data/processed"
    mfcc_dir = processed_dir / "mfcc_full"
    reports_dir = proj_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"SNR Stress Test running on {device}...")

    manifest_df = pd.read_parquet(processed_dir / "manifest_marvin.parquet")
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)

    scaler = np.load(mfcc_dir / "scaler_full_mfcc.npz")
    train_mean = scaler["mean"].astype(np.float32)
    train_std = scaler["std"].astype(np.float32)

    y_val = np.load(mfcc_dir / "val_labels.npy")
    sub_val = np.load(mfcc_dir / "val_sub_groups.npy", allow_pickle=True)
    y_test = np.load(mfcc_dir / "test_labels.npy")
    sub_test = np.load(mfcc_dir / "test_sub_groups.npy", allow_pickle=True)

    # Held-out test noise file
    noise_file = raw_dir / "_background_noise_/white_noise.wav"
    noise_audio, sr = sf.read(str(noise_file), dtype="float32")
    n_noise_windows = len(noise_audio) // 16000

    extractor = FullMFCCExtractor(
        sample_rate=16000,
        n_mfcc=40,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=64,
        center=True,
        device=str(device),
    )

    # 4 Representative operating points
    configs = [
        {"name": "Full Baseline (40x101)", "C": 40, "T": 101, "dim_d": 4040, "cfg_key": "pruned_40x101"},
        {"name": "Mid-Scale (10x51)", "C": 10, "T": 51, "dim_d": 510, "cfg_key": "pruned_10x51"},
        {"name": "Compact Elbow (8x26)", "C": 8, "T": 26, "dim_d": 208, "cfg_key": "pruned_8x26"},
        {"name": "Near-Collapse (4x7)", "C": 4, "T": 7, "dim_d": 28, "cfg_key": "pruned_4x7"},
    ]

    # Pre-load clean val features and get val scores to lock calibration thresholds
    val_raw = np.lib.format.open_memmap(mfcc_dir / "val_mfcc.npy", mode="r")
    val_std_full = (val_raw[:] - train_mean) / train_std

    # Load trained models and precompute validation scores
    models = {}
    val_scores_dict = {}
    checkpoint_dir = processed_dir / "checkpoints_family_a"

    for cfg in configs:
        k = cfg["cfg_key"]
        C, T = cfg["C"], cfg["T"]
        model = AdaptiveDSCNN(in_c=C, in_t=T).to(device)
        ckpt_path = checkpoint_dir / f"dscnn_{k}_best.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        models[k] = model

        # Compute val scores
        val_pruned = prune_mfcc(val_std_full, C, T)
        val_t = torch.from_numpy(val_pruned).unsqueeze(1).to(device)
        with torch.no_grad():
            v_scores = []
            for i in range(0, len(val_t), 256):
                bx = val_t[i : i + 256]
                v_scores.append(torch.sigmoid(model(bx)).cpu().numpy())
            val_scores_dict[k] = np.concatenate(v_scores)

    # Pre-load clean test audio waveforms
    test_paths = test_df["file_path"].tolist()
    print("Loading all test waveforms into memory for fast mixing...")
    test_audios = np.stack([load_and_standardize_audio(p) for p in test_paths])
    N_test = len(test_audios)

    snr_levels = ["Clean", 15.0, 5.0, 0.0]
    results = []

    for snr in snr_levels:
        snr_label = "Clean" if snr == "Clean" else f"{int(snr)} dB"
        print(f"\n=======================================================")
        print(f"Evaluating Noise Condition: SNR = {snr_label}")
        print(f"=======================================================")

        # Mix test audios if not clean
        t0 = time.perf_counter()
        if snr == "Clean":
            mixed_audios = test_audios
        else:
            mixed_audios = np.empty_like(test_audios)
            for i in range(N_test):
                # Deterministic noise window selection based on clip index
                w_idx = i % n_noise_windows
                noise_slice = noise_audio[w_idx * 16000 : (w_idx + 1) * 16000]
                # If speech clip is background noise/silence, leave as is
                if test_df.iloc[i]["sub_group"] == "noise_silence":
                    mixed_audios[i] = test_audios[i]
                else:
                    mixed_audios[i] = mix_snr(test_audios[i], noise_slice, float(snr))

        # Extract full MFCC on mixed test audios
        mixed_tensor = torch.from_numpy(mixed_audios)
        test_mfccs = []
        with torch.no_grad():
            for i in range(0, N_test, 256):
                bx = mixed_tensor[i : i + 256].to(device)
                test_mfccs.append(extractor.extract_batch(bx).cpu().numpy())
        test_mfcc_arr = np.concatenate(test_mfccs, axis=0)  # (N_test, 40, 101)
        test_std_mixed = (test_mfcc_arr - train_mean) / train_std
        print(f"Mixed MFCC extracted in {time.perf_counter() - t0:.2f} s")

        # Evaluate each of the 4 models
        for cfg in configs:
            k = cfg["cfg_key"]
            C, T = cfg["C"], cfg["T"]
            d = cfg["dim_d"]
            model = models[k]
            v_scores = val_scores_dict[k]

            test_pruned = prune_mfcc(test_std_mixed, C, T)
            test_t = torch.from_numpy(test_pruned).unsqueeze(1).to(device)

            with torch.no_grad():
                te_scores = []
                for i in range(0, len(test_t), 256):
                    bx = test_t[i : i + 256]
                    te_scores.append(torch.sigmoid(model(bx)).cpu().numpy())
                scores_test = np.concatenate(te_scores)

            op_metrics = calibrate_and_evaluate_scores(y_val, v_scores, sub_val, y_test, scores_test, sub_test)
            print(f"  {cfg['name']:25s} | Test ROC: {op_metrics['test_roc_auc']:.4f} | PR-AUC: {op_metrics['test_pr_auc']:.4f} | TPR@1%FAR: {op_metrics['val_calib_tpr_1pct_far']*100:.2f}% | Obs Test FAR: {op_metrics['obs_test_far_1pct']*100:.2f}% | Hard-Neg FPR: {op_metrics['hard_neg_fpr_1pct']*100:.2f}%")

            results.append({
                "config_name": cfg["name"],
                "cfg_key": k,
                "C": C,
                "T": T,
                "dim_d": d,
                "snr_condition": snr_label,
                "snr_db": 999.0 if snr == "Clean" else float(snr),
                "test_roc_auc": op_metrics["test_roc_auc"],
                "test_pr_auc": op_metrics["test_pr_auc"],
                "val_calib_tpr_1pct_far": op_metrics["val_calib_tpr_1pct_far"],
                "obs_test_far_1pct": op_metrics["obs_test_far_1pct"],
                "val_calib_tpr_05pct_far": op_metrics["val_calib_tpr_05pct_far"],
                "obs_test_far_05pct": op_metrics["obs_test_far_05pct"],
                "hard_neg_fpr_1pct": op_metrics["hard_neg_fpr_1pct"],
            })

    out_csv = reports_dir / "phase3_snr_stress_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\nSNR Stress Sweep completed! Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
