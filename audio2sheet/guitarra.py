"""Portuguese guitar post-processing on transcribed notes.

- split_voice: keep the guitarra's melody (highest voice above --split-pitch), drop viola chords/bass
- merge_octave_duplicates / fix_octave_jumps: paired courses tuned in octaves produce ghost octaves
- merge_tremolo: fast repeated same-pitch notes -> one sustained note with a tremolo mark
"""
from __future__ import annotations

from typing import List, Optional, Union

import numpy as np

from .notes import Note, sort_notes

_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_to_midi(x: Union[str, int]) -> int:
    """'E4' -> 64, 'F#3' -> 54, 'Bb4' -> 70, 64 -> 64."""
    if isinstance(x, int) or str(x).lstrip("-").isdigit():
        return int(x)
    s = str(x).strip()
    try:
        step = _STEPS[s[0].upper()]
        rest = s[1:]
        while rest and rest[0] in "#b":
            step += 1 if rest[0] == "#" else -1
            rest = rest[1:]
        return 12 * (int(rest) + 1) + step
    except (KeyError, IndexError, ValueError):
        raise ValueError(f"invalid pitch '{x}' (use a note name with octave like E4, F#3, Bb4, or a MIDI number)")


def _clusters(notes: List[Note], window: float) -> List[List[Note]]:
    out: List[List[Note]] = []
    for n in sort_notes(notes):
        if out and n.start - out[-1][0].start < window:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def merge_octave_duplicates(notes: List[Note], window: float = 0.04, context: float = 1.0) -> List[Note]:
    """Notes starting together that are exactly 1-2 octaves apart -> one note, in the octave closest to the
    surrounding melody."""
    notes = sort_notes(notes)
    drop = set()
    for i, a in enumerate(notes):
        if i in drop:
            continue
        for j in range(i + 1, len(notes)):
            b = notes[j]
            if b.start - a.start >= window:
                break
            if j in drop or abs(a.pitch - b.pitch) not in (12, 24):
                continue
            ctx = [n.pitch for k, n in enumerate(notes) if k not in (i, j) and k not in drop
                   and abs(n.start - a.start) <= context and abs(n.start - a.start) >= window]
            ref = np.median(ctx) if ctx else max(a.pitch, b.pitch)
            loser = j if abs(a.pitch - ref) <= abs(b.pitch - ref) else i
            keeper = i if loser == j else j
            notes[keeper] = notes[keeper].copy(end=max(a.end, b.end), velocity=max(a.velocity, b.velocity))
            drop.add(loser)
            if loser == i:
                break
    return [n for k, n in enumerate(notes) if k not in drop]


def split_voice(notes: List[Note], split_pitch: int, window: float = 0.05, bridge: float = 0.15,
                max_leap: int = 7) -> List[Note]:
    """Keep the top note of each onset cluster if >= split_pitch. A top note below the threshold is kept
    only when it links two kept melody notes (gaps <= bridge s, leaps <= max_leap) so runs aren't cut."""
    tops = [max(c, key=lambda n: n.pitch) for c in _clusters(notes, window)]
    keep = [t.pitch >= split_pitch for t in tops]
    for i, t in enumerate(tops):
        if keep[i]:
            continue
        prev = next((tops[j] for j in range(i - 1, -1, -1) if keep[j]), None)
        nxt = next((tops[j] for j in range(i + 1, len(tops)) if keep[j]), None)
        if prev and nxt and t.start - prev.end <= bridge and nxt.start - t.end <= bridge \
                and abs(t.pitch - prev.pitch) <= max_leap and abs(nxt.pitch - t.pitch) <= max_leap:
            keep[i] = True
    mel = [t.copy() for t, k in zip(tops, keep) if k]
    for a, b in zip(mel, mel[1:]):            # monophonic line: no overlaps
        if a.end > b.start:
            a.end = max(a.start + 0.01, b.start)
    return mel


def fix_octave_jumps(melody: List[Note], min_jump: int = 10, near: int = 7) -> List[Note]:
    """A single note that leaps ~an octave away while its two neighbours are close together is folded back."""
    mel = [n.copy() for n in sort_notes(melody)]
    for i in range(1, len(mel) - 1):
        p0, p, p1 = mel[i - 1].pitch, mel[i].pitch, mel[i + 1].pitch
        if abs(p - p0) >= min_jump and abs(p - p1) >= min_jump and abs(p0 - p1) <= near:
            ref = (p0 + p1) / 2
            best = min((p - 12, p + 12, p), key=lambda q: abs(q - ref))
            mel[i].pitch = best
    return mel


def merge_tremolo(melody: List[Note], rate: float = 8.0, min_notes: int = 4) -> List[Note]:
    """Runs of >= min_notes same-pitch notes faster than `rate` per second -> one note marked tremolo."""
    mel = sort_notes(melody)
    max_ioi = 1.0 / rate
    out: List[Note] = []
    i = 0
    while i < len(mel):
        j = i
        while j + 1 < len(mel) and mel[j + 1].pitch == mel[i].pitch and mel[j + 1].start - mel[j].start <= max_ioi:
            j += 1
        if j - i + 1 >= min_notes:
            out.append(mel[i].copy(end=mel[j].end, tremolo=True,
                                   velocity=int(np.mean([n.velocity for n in mel[i:j + 1]]))))
        else:
            out += [n.copy() for n in mel[i:j + 1]]
        i = j + 1
    return out
