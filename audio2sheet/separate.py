"""Source separation with Demucs (stems: vocals, bass, other, drums; guitar/piano with htdemucs_6s)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import audio

STEMS_4 = ("vocals", "bass", "other", "drums")
STEMS_6 = ("vocals", "bass", "other", "drums", "guitar", "piano")


def stem_parts(stem: str) -> list:
    """'guitar+other' -> ['guitar', 'other']. Combined stems are summed after separation."""
    return [s.strip() for s in stem.split("+") if s.strip()]


def model_for_stem(stem: str) -> str:
    return "htdemucs_6s" if any(s in ("guitar", "piano") for s in stem_parts(stem)) else "htdemucs"


def separate(wav_path: Path, stem: str, workdir: Path, log=print, tracker=None) -> Path:
    """Run Demucs on wav_path and write only the requested stem (or the sum of 'a+b'). Returns the wav path.
    'guitar+other' suits the guitarra portuguesa: htdemucs_6s splits it between those two stems."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as e:
        raise RuntimeError("Demucs is not installed (pip install demucs torch)") from e

    name = model_for_stem(stem)
    log(f"[separate] loading Demucs model '{name}' (downloads on first use)")
    model = get_model(name)
    model.eval()
    parts = stem_parts(stem)
    bad = [s for s in parts if s not in model.sources]
    if not parts or bad:
        raise ValueError(f"Stem '{stem}' not available in {name}: {model.sources}")

    if tracker:
        tracker.update(message=f"Model '{name}' loaded; reading and resampling the audio ...")
    y, sr = audio.load(wav_path, sr=model.samplerate, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    if y.shape[0] == 1:
        y = np.concatenate([y, y])
    wav = torch.tensor(y[:2], dtype=torch.float32)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    log(f"[separate] extracting '{stem}' stem ...")
    with torch.no_grad():
        from .progress import DemucsProgress
        with DemucsProgress(tracker, f"Separating the {stem.replace('+', ' + ')} stem"):
            sources = apply_model(model, wav[None], device="cpu", split=True, overlap=0.25,
                                  progress=tracker is not None)[0]
    sources = sources * std + mean
    out = sum(sources[model.sources.index(s)] for s in parts).cpu().numpy()

    out_path = workdir / f"{wav_path.stem}_{stem}.wav"
    return audio.save(out_path, out, model.samplerate)
