"""Variable tempo (rubato): beat tracking -> seconds-to-beats map used before quantizing."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np


def beat_times(wav_path: Path, log=print) -> np.ndarray:
    """Beat positions in seconds. Uses madmom if installed (better on expressive music), else librosa."""
    try:
        from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor
        act = RNNBeatProcessor()(str(wav_path))
        beats = DBNBeatTrackingProcessor(fps=100)(act)
        log("[tempo] beat tracking: madmom")
        return np.asarray(beats, dtype=float)
    except ImportError:
        pass
    import librosa

    from . import audio

    y, sr = audio.load(wav_path, sr=22050, mono=True)
    # mean (not librosa's default median) over bands: narrow-band plucks/clicks still register
    env = librosa.onset.onset_strength(y=y, sr=sr, aggregate=np.mean)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, units="time", tightness=50)  # loose: follows rubato
    log("[tempo] beat tracking: librosa")
    return np.asarray(beats, dtype=float)


def build(beats: np.ndarray, change_threshold: float = 0.08
          ) -> Tuple[Callable[[float], float], float, List[Tuple[float, float]]]:
    """Return (seconds->beats function, median bpm, tempo marks [(beat, bpm)])."""
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 4:
        raise ValueError("not enough beats detected for a tempo map (use --bpm)")
    ioi = np.diff(beats)
    first_ioi, last_ioi = float(np.median(ioi[:4])), float(np.median(ioi[-4:]))
    idx = np.arange(len(beats), dtype=float)
    # first detected beat is a downbeat guess; notes before it fall into a pickup, shifted to a full bar
    lead = int(np.ceil((beats[0] / first_ioi) / 4.0) * 4) if beats[0] > 0.05 else 0

    def to_beats(t: float) -> float:
        if t < beats[0]:
            b = (t - beats[0]) / first_ioi
        elif t > beats[-1]:
            b = idx[-1] + (t - beats[-1]) / last_ioi
        else:
            b = float(np.interp(t, beats, idx))
        return b + lead

    bpm = float(round(60.0 / np.median(ioi)))
    marks: List[Tuple[float, float]] = []
    for bar_start in range(0, len(ioi), 4):
        local = 60.0 / float(np.median(ioi[bar_start:bar_start + 4]))
        if not marks or abs(local - marks[-1][1]) / marks[-1][1] > change_threshold:
            marks.append((float(bar_start + lead), float(round(local))))
    if lead:
        marks[0] = (0.0, marks[0][1])          # cover the pickup bar(s) too
    return to_beats, bpm, marks
