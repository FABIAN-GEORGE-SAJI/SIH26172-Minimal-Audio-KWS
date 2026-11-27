"""Feature extraction modules and memory accounting for edge KWS."""

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torchaudio.transforms as T

from src.dataset import load_and_standardize_audio


class FullMFCCExtractor:
    """Standardized Canonical Full MFCC feature extractor."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 64,
        center: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.center = center
        self.device = torch.device(device)
        self.config_id = f"mfcc_sr{sample_rate}_m{n_mfcc}_fft{n_fft}_win{win_length}_hop{hop_length}_mel{n_mels}"

        self.transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "win_length": win_length,
                "hop_length": hop_length,
                "n_mels": n_mels,
                "center": center,
            },
        ).to(self.device)

        dummy = torch.zeros((1, sample_rate), device=self.device)
        with torch.no_grad():
            dummy_out = self.transform(dummy)
        self.n_frames = dummy_out.shape[-1]
        self.flattened_dim = self.n_mfcc * self.n_frames
        self.float32_bytes_per_sample = self.flattened_dim * 4
        self.int8_bytes_per_sample = self.flattened_dim * 1

    def get_memory_accounting(self) -> Dict[str, Union[int, float, str, Tuple[int, int]]]:
        """Return exact tensor dimensions and memory footprint."""
        return {
            "config_id": self.config_id,
            "sample_rate": self.sample_rate,
            "n_mfcc": self.n_mfcc,
            "win_length": self.win_length,
            "hop_length": self.hop_length,
            "n_mels": self.n_mels,
            "n_frames": self.n_frames,
            "tensor_shape": (self.n_mfcc, self.n_frames),
            "flattened_dim": self.flattened_dim,
            "float32_bytes": self.float32_bytes_per_sample,
            "float32_kb": self.float32_bytes_per_sample / 1024.0,
            "int8_bytes": self.int8_bytes_per_sample,
            "int8_kb": self.int8_bytes_per_sample / 1024.0,
        }

    def extract_single(self, waveform: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Extract MFCC from single 1D waveform (16000 samples)."""
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        with torch.no_grad():
            out = self.transform(waveform)
        return out.squeeze(0)  # Shape: (n_mfcc, n_frames)

    def extract_batch(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Extract MFCC from batched waveforms (B, 16000). Shape out: (B, n_mfcc, n_frames)."""
        waveforms = waveforms.to(self.device)
        with torch.no_grad():
            out = self.transform(waveforms)
        return out


class NativeCompactMFCCExtractor:
    """True native compact DSP frontend: computes 8×26 MFCC directly from PCM.

    Uses a larger hop length (640 samples = 40 ms stride) so that a 1-second
    16 kHz clip naturally yields 26 frames WITHOUT computing 101 frames first
    and then pooling.  The mel filterbank uses 32 bands (vs. 64 in the full
    baseline) since only 8 DCT coefficients are retained.

    This is the edge-realistic frontend: an MCU would configure these exact
    STFT / mel parameters in hardware, never touching the full 40×101 path.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 8,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 640,
        n_mels: int = 32,
        center: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.center = center
        self.device = torch.device(device)
        self.config_id = (
            f"native_mfcc_sr{sample_rate}_m{n_mfcc}_fft{n_fft}"
            f"_win{win_length}_hop{hop_length}_mel{n_mels}"
        )

        self.transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "win_length": win_length,
                "hop_length": hop_length,
                "n_mels": n_mels,
                "center": center,
            },
        ).to(self.device)

        # Probe actual output shape
        dummy = torch.zeros((1, sample_rate), device=self.device)
        with torch.no_grad():
            dummy_out = self.transform(dummy)
        self.n_frames = dummy_out.shape[-1]
        self.flattened_dim = self.n_mfcc * self.n_frames
        self.float32_bytes_per_sample = self.flattened_dim * 4
        self.int8_bytes_per_sample = self.flattened_dim * 1

    def get_memory_accounting(self) -> Dict[str, Union[int, float, str, Tuple[int, int]]]:
        """Return exact tensor dimensions and memory footprint."""
        return {
            "config_id": self.config_id,
            "sample_rate": self.sample_rate,
            "n_mfcc": self.n_mfcc,
            "win_length": self.win_length,
            "hop_length": self.hop_length,
            "n_mels": self.n_mels,
            "n_frames": self.n_frames,
            "tensor_shape": (self.n_mfcc, self.n_frames),
            "flattened_dim": self.flattened_dim,
            "float32_bytes": self.float32_bytes_per_sample,
            "float32_kb": self.float32_bytes_per_sample / 1024.0,
            "int8_bytes": self.int8_bytes_per_sample,
            "int8_kb": self.int8_bytes_per_sample / 1024.0,
        }

    def extract_single(self, waveform: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Extract native compact MFCC from single 1D waveform (16000 samples)."""
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        with torch.no_grad():
            out = self.transform(waveform)
        return out.squeeze(0)  # Shape: (n_mfcc, n_frames)

    def extract_batch(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Extract native compact MFCC from batched waveforms (B, 16000)."""
        waveforms = waveforms.to(self.device)
        with torch.no_grad():
            out = self.transform(waveforms)
        return out  # Shape: (B, n_mfcc, n_frames)


def extract_native_compact_mfcc(
    waveform: Union[np.ndarray, torch.Tensor],
    sr: int = 16000,
    n_mfcc: int = 8,
    hop_length: int = 640,
    n_fft: int = 512,
    win_length: int = 400,
    n_mels: int = 32,
) -> np.ndarray:
    """Convenience function: extract native compact 8×26 MFCC from a single waveform.

    Computes the MFCC directly with hop=640 (40 ms stride) so that 16,000
    samples at 16 kHz yield exactly 26 frames.  Returns shape (n_mfcc, n_frames).
    """
    if isinstance(waveform, np.ndarray):
        waveform = torch.from_numpy(waveform.astype(np.float32))
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    transform = T.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc,
        melkwargs={
            "n_fft": n_fft,
            "win_length": win_length,
            "hop_length": hop_length,
            "n_mels": n_mels,
            "center": True,
        },
    )
    with torch.no_grad():
        out = transform(waveform)
    return out.squeeze(0).numpy()  # (n_mfcc, n_frames)
