"""Generate a known test melody as a sine-wave wav.

    python tests/make_melody.py out.wav
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MELODY = ["C4", "D4", "E4", "F4", "G4", "A4", "G4", "E4", "C4"]
BPM = 120


def note_to_midi(name: str) -> int:
    names = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    return 12 * (int(name[-1]) + 1) + names[name[0]]


def synth(notes=MELODY, bpm=BPM, sr=22050, beats_each=1.0, harmonics=True) -> np.ndarray:
    seg_len = int(sr * 60 / bpm * beats_each)
    t = np.arange(seg_len) / sr
    fade = int(0.01 * sr)
    env = np.ones(seg_len)
    env[:fade] = np.linspace(0, 1, fade)
    env[-4 * fade:] = np.linspace(1, 0, 4 * fade)
    out = []
    for n in notes:
        f = 440.0 * 2 ** ((note_to_midi(n) - 69) / 12)
        w = np.sin(2 * np.pi * f * t)
        if harmonics:   # a touch of overtones so it sounds like an instrument
            w += 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
        out.append(0.3 * w * env)
    pad = np.zeros(int(0.25 * sr))
    return np.concatenate([pad, *out, pad]).astype(np.float32)


def write(path: Path, **kw) -> Path:
    import soundfile as sf

    sr = kw.pop("sr", 22050)
    sf.write(str(path), synth(sr=sr, **kw), sr)
    return path


if __name__ == "__main__":
    print(write(Path(sys.argv[1] if len(sys.argv) > 1 else "melody.wav")))
