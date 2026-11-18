"""Render the transcription to audio (FluidSynth if available, else a built-in synth) and build a
side-by-side comparison wav (left = original, right = transcription)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from . import audio

SR = 44100
SOUNDFONT_DIR = Path.home() / ".audio2sheet" / "soundfonts"


def find_fluidsynth() -> Optional[str]:
    exe = shutil.which("fluidsynth")
    if exe:
        return exe
    for p in (r"C:\Program Files\FluidSynth\bin\fluidsynth.exe", r"C:\tools\fluidsynth\bin\fluidsynth.exe",
              str(Path.home() / ".audio2sheet" / "fluidsynth" / "bin" / "fluidsynth.exe")):
        if Path(p).exists():
            return p
    return None


def find_soundfont(explicit: Optional[Path] = None) -> Optional[Path]:
    for cand in (explicit, os.environ.get("A2S_SOUNDFONT")):
        if cand and Path(cand).exists():
            return Path(cand)
    if SOUNDFONT_DIR.exists():
        sf2 = sorted(SOUNDFONT_DIR.glob("*.sf2")) + sorted(SOUNDFONT_DIR.glob("*.sf3"))
        if sf2:
            return sf2[0]
    return None


def _builtin_synth(midi_path: Path) -> np.ndarray:
    """Additive synth with a soft decay - plain but clearly pitched (no external tools)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    out = np.zeros(int(SR * (pm.get_end_time() + 1.0)))
    for inst in pm.instruments:
        for n in inst.notes:
            f = pretty_midi.note_number_to_hz(n.pitch)
            length = int(SR * (n.end - n.start + 0.15))
            t = np.arange(length) / SR
            env = np.exp(-3.0 * t) * np.minimum(1, t / 0.005)
            env[-int(0.15 * SR):] *= np.linspace(1, 0, int(0.15 * SR))
            w = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.15 * np.sin(6 * np.pi * f * t)
            i0 = int(SR * n.start)
            out[i0:i0 + length] += (n.velocity / 127) * 0.2 * w * env
    peak = np.abs(out).max()
    return (out / peak * 0.8 if peak > 0 else out).astype(np.float32)


def render_midi(midi_path: Path, wav_path: Path, soundfont: Optional[Path] = None, log=print) -> Path:
    fs, sf2 = find_fluidsynth(), find_soundfont(soundfont)
    if fs and sf2:
        log(f"[render] FluidSynth + {sf2.name}")
        r = subprocess.run([fs, "-ni", "-g", "0.8", "-F", str(wav_path), "-r", str(SR), str(sf2), str(midi_path)],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 0 and wav_path.exists():
            return wav_path
        log(f"[render] FluidSynth failed ({r.stderr.strip()[:200]}); using built-in synth")
    else:
        missing = "FluidSynth" if not fs else "a soundfont (.sf2)"
        log(f"[render] {missing} not found - using the built-in synth (see README to install)")
    return audio.save(wav_path, _builtin_synth(midi_path), SR)


def compare_wav(original: Path, rendered: Path, out_path: Path) -> Path:
    """Stereo file: left = original mix, right = transcription; length of the original, both normalised.
    The render is cut to the original's length (FluidSynth adds a release/reverb tail)."""
    a, _ = audio.load(original, sr=SR, mono=True)
    b, _ = audio.load(rendered, sr=SR, mono=True)
    n = len(a)
    b = np.pad(b[:n], (0, max(0, n - len(b))))
    norm = lambda x: x / (np.abs(x).max() + 1e-9) * 0.8
    return audio.save(out_path, np.stack([norm(a), norm(b)]).astype(np.float32), SR)
