"""Audio -> notes. Polyphonic: Spotify basic-pitch. Monophonic: librosa pyin or CREPE."""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from .notes import Note, sort_notes

MIN_NOTE_SEC = 0.06


def transcribe_poly(wav_path: Path, log=print) -> List[Note]:
    try:
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import predict
    except ImportError as e:
        raise RuntimeError("basic-pitch is not installed (pip install 'basic-pitch[onnx]')") from e
    log("[transcribe] basic-pitch (polyphonic)")
    # Always use the bundled ONNX model: if TensorFlow is installed (e.g. for CREPE) basic-pitch
    # would otherwise pick its TF saved model, which newer TensorFlow versions can't load.
    model = build_icassp_2022_model_path(FilenameSuffix.onnx)
    _, _, note_events = predict(str(wav_path), model)
    notes = [Note(float(s), float(e), int(p), int(round(80 + 47 * min(1.0, float(a)))))
             for s, e, p, a, *_ in note_events]
    return sort_notes(n for n in notes if n.duration >= MIN_NOTE_SEC)


def _f0_pyin(y: np.ndarray, sr: int, hop: int):
    import librosa

    f0, voiced, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
                                 sr=sr, hop_length=hop)
    return f0, voiced


def _f0_crepe(y: np.ndarray, sr: int, hop: int):
    try:
        import crepe
    except ImportError as e:
        raise RuntimeError("CREPE is not installed (pip install crepe tensorflow); use --mono-engine pyin") from e
    step_ms = 1000.0 * hop / sr
    _, freq, conf, _ = crepe.predict(y, sr, viterbi=True, step_size=step_ms, verbose=0)
    voiced = conf > 0.5
    f0 = np.where(voiced, freq, np.nan)
    return f0, voiced


def transcribe_mono(wav_path: Path, engine: str = "pyin", log=print) -> List[Note]:
    """Single-melody transcription: frame pitch track -> segmented notes."""
    import librosa
    import scipy.signal

    from . import audio

    sr, hop = 22050, 256
    y, sr = audio.load(wav_path, sr=sr, mono=True)
    log(f"[transcribe] {engine} (monophonic)")
    f0, voiced = (_f0_crepe if engine == "crepe" else _f0_pyin)(y, sr, hop)

    midi = np.full(len(f0), -1, dtype=int)
    ok = voiced & np.isfinite(f0)
    midi[ok] = np.round(librosa.hz_to_midi(f0[ok])).astype(int)
    if len(midi) >= 5:   # remove 1-2 frame glitches
        midi = scipy.signal.medfilt(midi, 5).astype(int)

    # note boundaries: pitch changes, unvoiced gaps, and onsets (so repeated notes split)
    onset_frames = set(librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, backtrack=False).tolist())
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms = np.pad(rms, (0, max(0, len(midi) - len(rms))))[: len(midi)]

    notes, cur, start_i = [], -1, 0
    frame_t = lambda i: i * hop / sr

    def close(i):
        if cur >= 0 and frame_t(i) - frame_t(start_i) >= MIN_NOTE_SEC:
            seg = rms[start_i:i]
            vel = int(np.clip(40 + 600 * float(seg.mean() if seg.size else 0.1), 40, 120))
            notes.append(Note(frame_t(start_i), frame_t(i), int(cur), vel))

    for i, m in enumerate(midi):
        if m != cur or (m >= 0 and i in onset_frames and i - start_i > 3):
            close(i)
            cur, start_i = m, i
    close(len(midi))
    return sort_notes(notes)
