"""Virtual edge-model inference for the SIH26172 / G7 showcase.

This module reproduces, step for step, the pipeline the Family A checkpoints
were trained with:

    16 kHz mono 1.0 s waveform
      -> (optional) calibrated additive white Gaussian noise at a target SNR
      -> torchaudio.transforms.MFCC (40 coeffs x 101 frames)
      -> train-fitted standardisation (scaler_full_mfcc.npz: mean/std, (40, 101))
      -> Family A ``prune_mfcc`` (first C coefficients, adaptive-average-pool to T frames)
      -> ``DSCNNProbe`` (depthwise-separable CNN, 7,137 parameters)
      -> sigmoid -> compare with the frozen val-calibrated 1.0 % FAR threshold

``DSCNNProbe`` and ``prune_mfcc`` are copied verbatim from the handoff manifest so
state-dict keys and numerics match the saved checkpoints exactly.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

log = logging.getLogger("sih26172.inference")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

TARGET_SR = 16_000
TARGET_SAMPLES = 16_000
PCM16_SCALE = 32768.0  # soundfile decodes int16 as value / 32768
SILENCE_POWER_FLOOR = 1e-8  # -80 dBFS RMS reference used only for digital-silence clips

#: Order in which the four edge models are always evaluated and displayed.
MODEL_ORDER: Tuple[str, ...] = ("pruned_40x101", "pruned_8x26", "pruned_4x7", "pruned_2x7")

MODEL_LABELS: Dict[str, str] = {
    "pruned_40x101": "Full Baseline (40×101)",
    "pruned_8x26": "Optimal Elbow (8×26)",
    "pruned_4x7": "Collapse Cliff (4×7)",
    "pruned_2x7": "Collapsed State (2×7)",
}

RECOMMENDED_KEY = "pruned_8x26"

#: Keys whose standardised feature maps are returned to the browser for Step 2.
HEATMAP_KEYS: Tuple[str, ...] = ("pruned_40x101", "pruned_8x26", "pruned_4x7")

#: Noise conditions, in display order. ``None`` means "no noise injected".
SNR_CONDITIONS: Dict[str, Optional[float]] = {
    "Clean": None,
    "15 dB": 15.0,
    "5 dB": 5.0,
    "0 dB": 0.0,
}


class AudioDecodeError(ValueError):
    """Raised when uploaded / recorded bytes cannot be decoded as audio."""


class InferenceUnavailable(RuntimeError):
    """Raised when the engine could not be initialised (missing assets)."""


# --------------------------------------------------------------------------- #
# Verbatim model + pruning code from HANDOFF_MANIFEST.md
# --------------------------------------------------------------------------- #

class DSCNNProbe(nn.Module):
    """
    Depthwise Separable CNN matching Family A checkpoints.
    Total Parameters: 7,137 (27.88 KB FP32 / 6.97 KB INT8).
    """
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
        # Input shape: (Batch, 1, in_c, in_t)
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.head(x).squeeze(-1)  # Output shape: (Batch,) logits


def prune_mfcc(feats: np.ndarray, C: int, T: int) -> np.ndarray:
    """
    feats: shape (N, 40, 101) standardized full MFCC
    Returns: shape (N, C, T) pruned feature representation
    """
    feats_c = feats[:, :C, :]
    if feats_c.shape[-1] == T:
        return feats_c
    with torch.no_grad():
        t_in = torch.from_numpy(feats_c)
        t_out = F.adaptive_avg_pool1d(t_in, T)
        return t_out.numpy()


# --------------------------------------------------------------------------- #
# Audio I/O helpers
# --------------------------------------------------------------------------- #

def decode_audio(data: bytes) -> Tuple[np.ndarray, int, int]:
    """Decode audio bytes -> (mono float32 samples, sample_rate, original_channels).

    Uses ``soundfile`` (libsndfile: WAV PCM/float, FLAC, OGG) when available and
    falls back to the standard-library ``wave`` module for integer PCM WAV.
    """
    if not data:
        raise AudioDecodeError("Empty audio payload.")

    try:
        import soundfile as sf  # type: ignore
    except ImportError:  # pragma: no cover - soundfile is a project dependency
        sf = None

    if sf is not None:
        try:
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except Exception as exc:  # libsndfile raises RuntimeError / LibsndfileError
            raise AudioDecodeError(f"Could not decode audio: {exc}") from exc
        channels = int(audio.shape[1])
        mono = audio.mean(axis=1) if channels > 1 else audio[:, 0]
        return np.ascontiguousarray(mono, dtype=np.float32), int(sr), channels

    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels, width, sr, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            raw = wf.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise AudioDecodeError(f"Could not decode WAV: {exc}") from exc
    if width == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        arr = v.astype(np.float32) / 8388608.0
    elif width == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioDecodeError(f"Unsupported WAV sample width: {width} bytes.")
    arr = arr.reshape(-1, channels)
    mono = arr.mean(axis=1) if channels > 1 else arr[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr), int(channels)


def limit_peak(x: np.ndarray) -> np.ndarray:
    """Scale down *only* if the peak exceeds 1.0 (never amplifies quiet clips)."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        return (x / peak).astype(np.float32)
    return x.astype(np.float32, copy=False)


def standardize_waveform(audio: np.ndarray, sr: int, channels: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Bring any decoded clip to exactly 16 kHz mono, 16,000 float32 samples.

    * resample to 16 kHz when needed (torchaudio sinc resampler, anti-aliased)
    * longer than 1 s  -> deterministic centre crop
    * shorter than 1 s -> deterministic symmetric zero pad
      (identical to ``src.dataset.load_and_standardize_audio``)
    * peak-limit to |x| <= 1.0 only if the signal clips; quiet clips are untouched
    """
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    info: Dict[str, Any] = {
        "original_sample_rate": int(sr),
        "original_channels": int(channels),
        "original_duration_s": round(len(audio) / float(sr), 4) if sr else 0.0,
        "resampled": False,
        "length_action": "exact",
        "peak_limited": False,
    }
    if audio.size == 0:
        raise AudioDecodeError("Audio contains no samples.")

    if sr != TARGET_SR:
        t = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
        audio = torchaudio.functional.resample(t, orig_freq=int(sr), new_freq=TARGET_SR).squeeze(0).numpy()
        info["resampled"] = True

    n = len(audio)
    if n > TARGET_SAMPLES:
        start = (n - TARGET_SAMPLES) // 2
        audio = audio[start:start + TARGET_SAMPLES]
        info["length_action"] = "center-cropped"
    elif n < TARGET_SAMPLES:
        pad_total = TARGET_SAMPLES - n
        pad_left = pad_total // 2
        audio = np.pad(audio, (pad_left, pad_total - pad_left), mode="constant", constant_values=0.0)
        info["length_action"] = "zero-padded"

    peak_before = float(np.max(np.abs(audio)))
    if peak_before > 1.0:
        info["peak_limited"] = True
    audio = limit_peak(audio)
    return np.ascontiguousarray(audio, dtype=np.float32), info


def parse_snr(label: Optional[str]) -> Tuple[str, Optional[float]]:
    """Normalise ``'Clean' | '15 dB' | '5dB' | '0'`` to a canonical (label, dB) pair."""
    if label is None or str(label).strip() == "" or str(label).strip().lower() in {"clean", "none", "off"}:
        return "Clean", None
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*(?:db)?\s*", str(label), flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Unknown SNR condition {label!r}; use one of {list(SNR_CONDITIONS)}.")
    db = float(m.group(1))
    for canon, val in SNR_CONDITIONS.items():
        if val is not None and abs(val - db) < 1e-9:
            return canon, val
    raise ValueError(f"Unsupported SNR {db:g} dB; use one of {list(SNR_CONDITIONS)}.")


def add_white_noise(wave_16k: np.ndarray, snr_db: float, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Mix calibrated white Gaussian noise into a clip at an exact target SNR.

    SNR = 10 log10(P_signal / P_noise) with P = mean(x^2) over the 1.0 s window.
    The drawn noise is rescaled to the *exact* target power, so the realised SNR equals
    the requested one (up to float32 rounding) rather than only in expectation.
    Digital-silence clips use a -80 dBFS reference power so noise is still well defined.
    """
    x = wave_16k.astype(np.float64)
    p_sig = float(np.mean(x ** 2))
    floored = p_sig < SILENCE_POWER_FLOOR
    p_ref = SILENCE_POWER_FLOOR if floored else p_sig
    p_noise = p_ref / (10.0 ** (snr_db / 10.0))

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x.shape[0])
    noise *= math.sqrt(p_noise / float(np.mean(noise ** 2)))

    mixed = x + noise
    measured = 10.0 * math.log10(p_ref / float(np.mean(noise ** 2)))
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:  # scale signal+noise together: SNR is unchanged
        mixed = mixed / peak
    return mixed.astype(np.float32), {
        "signal_power": p_sig,
        "noise_power": p_noise,
        "measured_snr_db": round(measured, 4),
        "silence_floor_used": bool(floored),
    }


def quantize_pcm16(x: np.ndarray) -> np.ndarray:
    """float [-1, 1] -> int16 PCM (the exact samples that are played back)."""
    return np.clip(np.round(x.astype(np.float64) * PCM16_SCALE), -32768, 32767).astype(np.int16)


def encode_wav(pcm16: np.ndarray, sample_rate: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.astype("<i2").tobytes())
    return buf.getvalue()


def _db(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-9))


def _compute_waveform_preview(wave_16k: np.ndarray, n_points: int = 400) -> List[float]:
    """Downsample waveform to a fixed-length peak envelope for instant canvas rendering.

    Each output point is the signed-peak of its bin (preserves visual shape).
    Values are in [-1, 1].
    """
    n = len(wave_16k)
    if n <= n_points:
        return [round(float(x), 4) for x in wave_16k]
    bin_size = n / n_points
    out = []
    for i in range(n_points):
        start = int(i * bin_size)
        end = int((i + 1) * bin_size)
        chunk = wave_16k[start:end]
        if len(chunk) == 0:
            out.append(0.0)
        else:
            # Pick the sample with the largest absolute value (keeps polarity)
            idx = int(np.argmax(np.abs(chunk)))
            out.append(round(float(chunk[idx]), 4))
    return out


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #

class InferenceEngine:
    """Loads scaler, MFCC front-end, thresholds and all four checkpoints once (CPU)."""

    def __init__(self, project_root: Path):
        self.root = Path(project_root)
        self.demo_dir = self.root / "models" / "demo_assets"
        self.scaler_path = self.root / "data" / "processed" / "mfcc_full" / "scaler_full_mfcc.npz"
        self.thresholds_path = self.demo_dir / "demo_thresholds.json"
        self._lock = threading.Lock()  # serialise inference so reported latencies are clean

        missing = [p for p in (self.scaler_path, self.thresholds_path) if not p.exists()]
        if missing:
            raise InferenceUnavailable("Missing inference assets: " + ", ".join(str(p) for p in missing))

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

        with open(self.thresholds_path, "r", encoding="utf-8") as fh:
            self.thresholds: Dict[str, Dict[str, Any]] = json.load(fh)

        scaler = np.load(self.scaler_path)
        self.mean = np.asarray(scaler["mean"], dtype=np.float32).reshape(40, 101)
        self.std = np.asarray(scaler["std"], dtype=np.float32).reshape(40, 101)
        self._std_safe = np.where(self.std == 0.0, 1.0, self.std).astype(np.float32)

        self.mfcc = T.MFCC(
            sample_rate=TARGET_SR,
            n_mfcc=40,
            melkwargs={
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
                "n_mels": 64,
                "center": True,
            },
        )

        self.models: Dict[str, DSCNNProbe] = {}
        for key in MODEL_ORDER:
            cfg = self.thresholds.get(key)
            if cfg is None:
                raise InferenceUnavailable(f"{key} missing from demo_thresholds.json")
            ckpt = self.demo_dir / cfg["model_file"]
            if not ckpt.exists():
                raise InferenceUnavailable(f"Missing checkpoint: {ckpt}")
            model = DSCNNProbe(in_c=int(cfg["C"]), in_t=int(cfg["T"]))
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" not in state and "model_state_dict" not in state:
                pass
            elif isinstance(state, dict):  # tolerate wrapped checkpoints
                state = state.get("model_state_dict") or state.get("state_dict")
            model.load_state_dict(state)
            model.eval()
            self.models[key] = model

        self._warmup()
        log.info("Inference engine ready: %s", ", ".join(self.models))

    # ------------------------------------------------------------------ #

    def _warmup(self) -> None:
        silence = np.zeros(TARGET_SAMPLES, dtype=np.float32)
        for _ in range(2):
            self._forward(silence)

    def describe(self) -> List[Dict[str, Any]]:
        """Static per-model metadata for the UI (labels, bytes, frozen thresholds)."""
        out = []
        for key in MODEL_ORDER:
            cfg = self.thresholds[key]
            out.append({
                "key": key,
                "label": MODEL_LABELS[key],
                "description": cfg["description"],
                "C": int(cfg["C"]),
                "T": int(cfg["T"]),
                "dim_d": int(cfg["dim_d"]),
                "int8_bytes": int(cfg["int8_bytes"]),
                "fp32_bytes": int(cfg["fp32_bytes"]),
                "threshold": float(cfg["val_calibrated_threshold_1pct_far"]),
                "val_tpr_1pct_far": float(cfg["val_calibrated_tpr_1pct_far"]),
                "recommended": key == RECOMMENDED_KEY,
            })
        return out

    def _features(self, wave_16k: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        wav_t = torch.from_numpy(np.ascontiguousarray(wave_16k, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            mfcc_raw = self.mfcc(wav_t).squeeze(0).numpy()  # (40, 101)
        mfcc_std = ((mfcc_raw - self.mean) / self._std_safe).astype(np.float32)
        return mfcc_std, (time.perf_counter() - t0) * 1000.0

    def _forward(self, wave_16k: np.ndarray) -> Dict[str, Any]:
        mfcc_std, mfcc_ms = self._features(wave_16k)
        results: List[Dict[str, Any]] = []
        maps: Dict[str, np.ndarray] = {}
        for key in MODEL_ORDER:
            cfg = self.thresholds[key]
            C, Tt = int(cfg["C"]), int(cfg["T"])
            t0 = time.perf_counter()
            feat = prune_mfcc(mfcc_std[None, ...], C, Tt)  # (1, C, T)
            x = torch.from_numpy(np.ascontiguousarray(feat)).unsqueeze(1).float()
            with torch.inference_mode():
                prob = float(torch.sigmoid(self.models[key](x)).item())
            latency_ms = (time.perf_counter() - t0) * 1000.0
            thr = float(cfg["val_calibrated_threshold_1pct_far"])
            results.append({
                "key": key,
                "label": MODEL_LABELS[key],
                "description": cfg["description"],
                "C": C,
                "T": Tt,
                "dim_d": int(cfg["dim_d"]),
                "int8_bytes": int(cfg["int8_bytes"]),
                "fp32_bytes": int(cfg["fp32_bytes"]),
                "probability": prob,
                "threshold": thr,
                "wake_detected": bool(prob >= thr),
                "margin": prob - thr,
                "latency_ms": round(latency_ms, 3),
                "recommended": key == RECOMMENDED_KEY,
            })
            if key in HEATMAP_KEYS:
                maps[key] = feat[0]
        return {"models": results, "maps": maps, "mfcc_ms": round(mfcc_ms, 3)}

    # ------------------------------------------------------------------ #

    def evaluate(self, wave_16k: np.ndarray, snr: Optional[str] = "Clean",
                 source_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run all four models on a standardised 16 kHz / 16,000-sample clip."""
        if wave_16k.shape != (TARGET_SAMPLES,):
            raise ValueError(f"Expected {TARGET_SAMPLES} samples, got shape {wave_16k.shape}.")
        snr_label, snr_db = parse_snr(snr)

        noise_info: Dict[str, Any] = {}
        evaluated = wave_16k.astype(np.float32)
        if snr_db is not None:
            digest = hashlib.sha256(evaluated.tobytes() + snr_label.encode()).digest()
            seed = int.from_bytes(digest[:8], "little")
            evaluated, noise_info = add_white_noise(evaluated, snr_db, seed)

        # What the browser plays back is *exactly* what the models see: quantise once.
        pcm16 = quantize_pcm16(evaluated)
        evaluated = (pcm16.astype(np.float32) / PCM16_SCALE).astype(np.float32)

        with self._lock:
            out = self._forward(evaluated)

        rms = float(np.sqrt(np.mean(evaluated.astype(np.float64) ** 2)))

        # Waveform preview: 400-point peak/RMS envelope for instant canvas rendering
        waveform_preview = _compute_waveform_preview(evaluated, n_points=400)

        return {
            "snr": snr_label,
            "snr_db": snr_db,
            "noise": noise_info,
            "sample_rate": TARGET_SR,
            "n_samples": int(evaluated.shape[0]),
            "duration_s": evaluated.shape[0] / TARGET_SR,
            "audio_wav_b64": base64.b64encode(encode_wav(pcm16)).decode("ascii"),
            "waveform_preview": waveform_preview,
            "input_stats": {
                "peak": round(float(np.max(np.abs(evaluated))), 5),
                "rms_dbfs": round(_db(rms), 2),
            },
            "source": source_info or {},
            "mfcc_ms": out["mfcc_ms"],
            "models": out["models"],
            "features": {k: np.round(v, 3).tolist() for k, v in out["maps"].items()},
        }

    def evaluate_bytes(self, data: bytes, snr: Optional[str] = "Clean") -> Dict[str, Any]:
        audio, sr, channels = decode_audio(data)
        wave_16k, info = standardize_waveform(audio, sr, channels)
        return self.evaluate(wave_16k, snr, info)
