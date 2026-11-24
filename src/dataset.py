"""Dataset utilities and loading for Speech Commands v2 KWS."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset


def load_and_standardize_audio(
    file_path: Union[str, Path],
    target_sr: int = 16000,
    target_samples: int = 16000,
) -> np.ndarray:
    """Load an audio file, convert to mono float32, and standardize to exact target length.
    
    If length > target_samples: deterministic center-crop.
    If length < target_samples: deterministic zero-pad (left/right symmetric).
    """
    file_path = str(file_path)
    audio, sr = sf.read(file_path, dtype="float32")
    
    # Convert multi-channel to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
        
    # Resample if needed (Speech Commands v2 is natively 16kHz)
    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        
    n_samples = len(audio)
    if n_samples == target_samples:
        return audio
    elif n_samples > target_samples:
        start = (n_samples - target_samples) // 2
        return audio[start : start + target_samples]
    else:
        pad_total = target_samples - n_samples
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(audio, (pad_left, pad_right), mode="constant", constant_values=0.0)


class KWSDataset(Dataset):
    """PyTorch Dataset for Keyword Spotting from manifest."""

    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: Optional[Union[str, Path]] = None,
        transform=None,
    ):
        self.df = df.reset_index(drop=True)
        self.base_dir = Path(base_dir) if base_dir else Path("/")
        self.transform = transform
        
        self.file_paths = self.df["file_path"].tolist()
        self.labels = self.df["label"].to_numpy(dtype=np.int64)
        self.sub_groups = self.df["sub_group"].tolist()
        self.words = self.df["word"].tolist()
        self.speakers = self.df["speaker_id"].tolist()

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path = self.file_paths[idx]
        full_path = path if Path(path).is_absolute() else self.base_dir / path
        
        audio = load_and_standardize_audio(full_path)
        tensor = torch.from_numpy(audio)
        
        if self.transform is not None:
            tensor = self.transform(tensor)
            
        return tensor, self.labels[idx], self.sub_groups[idx]
