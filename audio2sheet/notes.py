"""Internal note representation: a flat list of timed notes (in seconds).

Every transcription engine produces this, every post-processing step consumes it,
and score.py turns it into notation. Keeping time in seconds (not beats) lets later
steps such as tempo maps decide how to quantize.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


@dataclass
class Note:
    start: float        # seconds
    end: float          # seconds
    pitch: int          # MIDI number
    velocity: int = 80
    lyric: Optional[Tuple[str, str]] = None   # (text, syllabic: single|begin|middle|end)
    tremolo: bool = False                     # set by tremolo detection (fado mode)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def copy(self, **changes) -> "Note":
        return replace(self, **changes)


def sort_notes(notes: Iterable[Note]) -> List[Note]:
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def skyline(notes: List[Note], window: float = 0.05) -> List[Note]:
    """Melody line: at each onset cluster keep only the highest note; cut overlaps."""
    out: List[Note] = []
    for n in sort_notes(notes):
        if out and n.start - out[-1].start < window:
            if n.pitch > out[-1].pitch:
                out[-1] = n.copy()
            continue
        out.append(n.copy())
    for a, b in zip(out, out[1:]):
        if a.end > b.start:
            a.end = max(a.start + 0.01, b.start)
    return out


def transpose_notes(notes: List[Note], semitones: int) -> List[Note]:
    return [n.copy(pitch=n.pitch + semitones) for n in notes if 0 <= n.pitch + semitones <= 127]


def write_midi(notes: List[Note], path: Path, bpm: float = 120.0, program: int = 0) -> Path:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=program)
    for n in sort_notes(notes):
        if n.end > n.start:
            inst.notes.append(pretty_midi.Note(velocity=int(max(1, min(127, n.velocity))),
                                               pitch=int(n.pitch), start=float(n.start), end=float(n.end)))
    pm.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


def read_midi(path: Path) -> List[Note]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    out = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        out += [Note(n.start, n.end, n.pitch, n.velocity) for n in inst.notes]
    return sort_notes(out)
