"""Chord recognition: beat-synchronous chroma + template matching + Viterbi smoothing."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .score import ChordSeg

ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUALITIES = {            # intervals, weight (7ths slightly penalised so plain triads win ties)
    "": ((0, 4, 7), 1.0),
    "m": ((0, 3, 7), 1.0),
    "7": ((0, 4, 7, 10), 0.93),
    "m7": ((0, 3, 7, 10), 0.93),
}


def _templates():
    labels, mats, weights = [], [], []
    for r, root in enumerate(ROOTS):
        for q, (ivs, w) in QUALITIES.items():
            t = np.zeros(12)
            for i in ivs:
                t[(r + i) % 12] = 1.0
            t[r] += 0.5                       # emphasise the root
            labels.append(root + q)
            mats.append(t / np.linalg.norm(t))
            weights.append(w)
    return labels, np.array(mats), np.array(weights)


def transpose_label(label: str, semitones: int) -> str:
    if not label or label == "N":
        return label
    root_len = 2 if label[1:2] in ("#", "b") else 1
    root = label[:root_len]
    enh = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
    root = enh.get(root, root)
    return ROOTS[(ROOTS.index(root) + semitones) % 12] + label[root_len:]


def detect_chords(wav_path: Path, beat_times: Optional[np.ndarray] = None, sevenths: bool = True,
                  self_prob: float = 0.8, log=print) -> List[ChordSeg]:
    import librosa

    from . import audio

    sr, hop = 22050, 512
    y, sr = audio.load(wav_path, sr=sr, mono=True)
    log("[chords] estimating chords")
    y_h = librosa.effects.harmonic(y, margin=4)
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=hop)
    n_frames = chroma.shape[1]
    duration = len(y) / sr

    if beat_times is None:
        _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop)
        beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    beat_times = np.asarray(beat_times, dtype=float)
    if len(beat_times) < 4:          # no usable beat grid: fixed half-second windows
        beat_times = np.arange(0, duration, 0.5)
    bounds = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
    bounds = np.unique(np.clip(bounds, 0, n_frames))
    sync = librosa.util.sync(chroma, bounds, aggregate=np.median, pad=True)
    seg_times = np.concatenate([[0.0], librosa.frames_to_time(bounds, sr=sr, hop_length=hop), [duration]])
    seg_times = np.unique(np.clip(seg_times, 0, duration))
    n = min(sync.shape[1], len(seg_times) - 1)
    sync, seg_times = sync[:, :n], seg_times[: n + 1]

    labels, T, w = _templates()
    if not sevenths:
        keep = [i for i, l in enumerate(labels) if not l.endswith("7")]
        labels, T, w = [labels[i] for i in keep], T[keep], w[keep]
    energy = np.linalg.norm(sync, axis=0)
    norm = sync / np.maximum(energy, 1e-9)
    scores = (T @ norm) * w[:, None]                         # cosine similarity
    # "no chord" state for silence
    labels = labels + ["N"]
    silence = (energy < 0.1 * (np.median(energy) + 1e-9)).astype(float)
    scores = np.vstack([scores, 0.5 + 0.5 * silence])
    prob = np.exp(12 * scores)
    prob /= prob.sum(axis=0, keepdims=True)
    trans = librosa.sequence.transition_loop(len(labels), self_prob)
    path = librosa.sequence.viterbi(prob, trans)

    segs: List[ChordSeg] = []
    for i, s in enumerate(path):
        lab = labels[s]
        t0, t1 = float(seg_times[i]), float(seg_times[i + 1])
        if segs and segs[-1].label == lab:
            segs[-1].end = t1
        else:
            segs.append(ChordSeg(t0, t1, lab))
    segs = [s for s in segs if s.label != "N"]
    log(f"[chords] {len(segs)} chord changes: " + " ".join(s.label for s in segs[:16]) + (" ..." if len(segs) > 16 else ""))
    return segs
