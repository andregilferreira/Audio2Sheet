"""--simplify: fewer, longer notes that are easier to read."""
from __future__ import annotations

from typing import Callable, List

from .notes import Note, sort_notes


def simplify(notes: List[Note], to_beats: Callable[[float], float], log=print) -> List[Note]:
    """Drop notes shorter than a 16th, merge same-pitch repeats separated by small gaps.

    The coarser 8th-note grid is applied later by the score builder (grid=2).
    """
    sixteenth = 0.25
    kept = [n for n in sort_notes(notes) if to_beats(n.end) - to_beats(n.start) >= sixteenth * 0.9]
    merged: List[Note] = []
    last_by_pitch = {}
    for n in kept:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and to_beats(n.start) - to_beats(prev.end) < sixteenth and not prev.lyric and not n.lyric:
            prev.end = max(prev.end, n.end)
            continue
        m = n.copy()
        merged.append(m)
        last_by_pitch[n.pitch] = m
    log(f"[simplify] {len(notes)} -> {len(merged)} notes")
    return sort_notes(merged)
