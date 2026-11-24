#!/usr/bin/env python3
"""Build full corpus manifest and verify zero-leakage speaker disjointness for KWS."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

def main():
    raw_dir = Path("/home/fabia/projects/SIH26172-Minimal-Audio-KWS/data/raw/speech_commands_v2")
    processed_dir = Path("/home/fabia/projects/SIH26172-Minimal-Audio-KWS/data/processed")
    noise_slice_dir = processed_dir / "noise_slices"
    processed_dir.mkdir(parents=True, exist_ok=True)
    noise_slice_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse official held-out split files
    val_files = set((raw_dir / "validation_list.txt").read_text().splitlines())
    test_files = set((raw_dir / "testing_list.txt").read_text().splitlines())
    val_files = {f.strip() for f in val_files if f.strip()}
    test_files = {f.strip() for f in test_files if f.strip()}

    print(f"Loaded {len(val_files)} validation entries and {len(test_files)} testing entries.")

    # 2. Enumerate all word speech wav files across all 35 classes
    records = []
    hard_negative_words = {"seven", "forward", "follow", "three", "tree"}
    target_word = "marvin"

    for wav_path in raw_dir.rglob("*.wav"):
        rel_posix = wav_path.relative_to(raw_dir).as_posix()
        if rel_posix.startswith("_background_noise_"):
            continue

        parts = rel_posix.split("/")
        word = parts[0]
        filename = parts[1]
        speaker_id = filename.split("_nohash_")[0]

        if rel_posix in val_files:
            split = "val"
        elif rel_posix in test_files:
            split = "test"
        else:
            split = "train"

        label = 1 if word == target_word else 0
        if label == 1:
            sub_group = "target"
        elif word in hard_negative_words:
            sub_group = "hard_negative"
        else:
            sub_group = "general_speech"

        records.append({
            "file_path": str(wav_path.resolve()),
            "relative_path": rel_posix,
            "word": word,
            "speaker_id": speaker_id,
            "split": split,
            "label": label,
            "sub_group": sub_group,
        })

    full_speech_df = pd.DataFrame(records)
    print(f"Total speech clips enumerated: {len(full_speech_df)}")

    # 3. Speaker disjointness leakage audit
    train_spk = set(full_speech_df[full_speech_df["split"] == "train"]["speaker_id"])
    val_spk = set(full_speech_df[full_speech_df["split"] == "val"]["speaker_id"])
    test_spk = set(full_speech_df[full_speech_df["split"] == "test"]["speaker_id"])

    print("\n--- Speaker Disjointness Leakage Audit ---")
    print(f"Unique Train Speakers: {len(train_spk)}")
    print(f"Unique Val Speakers  : {len(val_spk)}")
    print(f"Unique Test Speakers : {len(test_spk)}")
    
    overlap_tr_val = train_spk & val_spk
    overlap_tr_test = train_spk & test_spk
    overlap_val_test = val_spk & test_spk

    print(f"Train & Val Speaker Overlap : {len(overlap_tr_val)}")
    print(f"Train & Test Speaker Overlap: {len(overlap_tr_test)}")
    print(f"Val & Test Speaker Overlap  : {len(overlap_val_test)}")

    assert len(overlap_tr_val) == 0, f"LEAKAGE DETECTED: {len(overlap_tr_val)} overlapping speakers between train and val!"
    assert len(overlap_tr_test) == 0, f"LEAKAGE DETECTED: {len(overlap_tr_test)} overlapping speakers between train and test!"
    assert len(overlap_val_test) == 0, f"LEAKAGE DETECTED: {len(overlap_val_test)} overlapping speakers between val and test!"
    print("Zero speaker leakage verified across all splits!")

    # 4. Clean background noise partitioning by source WAV file
    # Train gets 4 files, Val gets 1 file, Test gets 1 file
    noise_file_split = {
        "doing_the_dishes.wav": "train",
        "dude_miaowing.wav": "train",
        "exercise_bike.wav": "train",
        "pink_noise.wav": "train",
        "running_tap.wav": "val",
        "white_noise.wav": "test",
    }
    print("\n--- Background Noise File-Level Allocation ---")
    for fname, s in noise_file_split.items():
        print(f"  {fname:25s} -> {s}")

    bg_noise_dir = raw_dir / "_background_noise_"
    for split in ["train", "val", "test"]:
        (noise_slice_dir / split).mkdir(parents=True, exist_ok=True)

    noise_records = []
    noise_count_by_split = {"train": 0, "val": 0, "test": 0}

    for bg_file in sorted(bg_noise_dir.glob("*.wav")):
        split = noise_file_split[bg_file.name]
        audio, sr = sf.read(str(bg_file), dtype="float32")
        stem = bg_file.stem
        n_windows = len(audio) // 16000

        for i in range(n_windows):
            start = i * 16000
            end = start + 16000
            window = audio[start:end]

            out_path = noise_slice_dir / split / f"{stem}_win_{i:03d}.wav"
            sf.write(str(out_path), window, 16000)
            noise_count_by_split[split] += 1

            noise_records.append({
                "file_path": str(out_path.resolve()),
                "relative_path": str(out_path.relative_to(processed_dir)),
                "word": "_noise_",
                "speaker_id": f"noise_{stem}",
                "split": split,
                "label": 0,
                "sub_group": "noise_silence",
            })

    # Add synthetic silence clips
    silence_cfg = {"train": 10, "val": 5, "test": 5}
    for split, count in silence_cfg.items():
        for i in range(count):
            out_path = noise_slice_dir / split / f"silence_{i:02d}.wav"
            sf.write(str(out_path), np.zeros(16000, dtype="float32"), 16000)
            noise_count_by_split[split] += 1
            noise_records.append({
                "file_path": str(out_path.resolve()),
                "relative_path": str(out_path.relative_to(processed_dir)),
                "word": "_silence_",
                "speaker_id": "silence",
                "split": split,
                "label": 0,
                "sub_group": "noise_silence",
            })

    print(f"Noise & silence clips created: train={noise_count_by_split['train']}, val={noise_count_by_split['val']}, test={noise_count_by_split['test']}")

    # 5. Combine all speech clips and noise clips without any negative subsampling
    noise_df = pd.DataFrame(noise_records)
    final_manifest = pd.concat([full_speech_df, noise_df], ignore_index=True)

    # Save manifest
    parquet_path = processed_dir / "manifest_marvin.parquet"
    csv_path = processed_dir / "manifest_marvin.csv"
    final_manifest.to_parquet(parquet_path, index=False)
    final_manifest.to_csv(csv_path, index=False)

    print(f"\nManifest saved to:")
    print(f"  - {parquet_path}")
    print(f"  - {csv_path}")

    # Detailed counts breakdown
    print("\n=== Full Corpus Manifest Distribution Summary ===")
    summary = final_manifest.groupby(["split", "label", "sub_group"]).size().unstack(fill_value=0)
    print(summary)
    
    print("\n=== Wake vs. Non-Wake Counts & Imbalance Ratio ===")
    total_by_split = final_manifest.groupby("split")["label"].value_counts().unstack(fill_value=0)
    total_by_split["Total"] = total_by_split[0] + total_by_split[1]
    total_by_split["Wake %"] = (total_by_split[1] / total_by_split["Total"] * 100).round(2)
    total_by_split["Ratio (Non-Wake : Wake)"] = (total_by_split[0] / total_by_split[1]).round(1)
    print(total_by_split)

if __name__ == "__main__":
    main()
