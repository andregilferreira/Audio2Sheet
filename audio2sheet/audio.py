"""Audio loading/saving helpers (no ffmpeg needed for wav/mp3/flac/ogg)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def load(path: Path, sr: Optional[int] = None, mono: bool = True,
         start: Optional[float] = None, end: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """Load audio. Returns (samples, sr); samples is (n,) if mono else (channels, n)."""
    import librosa

    offset = float(start or 0.0)
    duration = None if end is None else max(0.0, float(end) - offset)
    y, sr = librosa.load(str(path), sr=sr, mono=mono, offset=offset, duration=duration)
    if y.size == 0:
        raise ValueError(f"No audio loaded from {path} (check --start/--end)")
    return y, sr


def save(path: Path, y: np.ndarray, sr: int) -> Path:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    data = y.T if y.ndim == 2 else y        # soundfile wants (frames, channels)
    sf.write(str(path), data, sr)
    return path
