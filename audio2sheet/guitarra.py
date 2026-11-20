"""Portuguese guitar post-processing on transcribed notes.

- split_voice: keep the guitarra's melody (highest voice above --split-pitch), drop viola chords/bass
- merge_octave_duplicates / fix_octave_jumps: paired courses tuned in octaves produce ghost octaves
- merge_tremolo: fast repeated same-pitch notes -> one sustained note with a tremolo mark
"""
from __future__ import annotations

import math
from dataclasses import dataclass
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


@dataclass
class TrackParams:
    """Weights of the melody tracker. Tuned with tools/eval_melody.py (leave-one-out over tabs/reference)."""
    floor: int = 55            # G3: candidates below this are never melody (viola bass / chords)
    bias: float = 1.0          # reward for each note taken into the melody (vs. treating it as accompaniment)
    w_vel: float = 2.0         # louder notes are more likely melody
    w_top: float = 0.3         # the highest note of a simultaneous group is more likely melody
    w_dur: float = 0.5         # longer notes (seconds, capped at 1) are more likely melody
    w_low: float = 0.6         # per semitone below the local register floor: low notes are usually accompaniment
    soft_floor: int = 64       # E4: fixed register floor when below is None
    below: Optional[int] = 4   # adaptive floor = local melody register (`reg_pct` percentile of the top voice
    reg_pct: float = 75.0      # within +-reg_window s) minus this many semitones
    reg_window: float = 5.0
    w_leap: float = 0.5        # per semitone of leap beyond a 4th
    w_lick: float = 0.5        # weight of the lick model's log-probability
    phrase_gap: float = 1.2    # seconds of silence after which leaps/licks start fresh
    beam: int = 64


def _register_floors(clusters, p: "TrackParams") -> List[float]:
    if p.below is None:
        return [p.soft_floor] * len(clusters)
    t = np.array([c[0].start for c in clusters])
    tops = np.array([max(n.pitch for n in c) for c in clusters], dtype=float)
    lo = np.searchsorted(t, t - p.reg_window)
    hi = np.searchsorted(t, t + p.reg_window, side="right")
    return [float(np.percentile(tops[a:b], p.reg_pct)) - p.below for a, b in zip(lo, hi)]


def track_melody(notes: List[Note], model=None, params: Optional[TrackParams] = None,
                 window: float = 0.05) -> List[Note]:
    """Pick the guitarra melody out of polyphonic notes with a beam search.

    At each group of simultaneous onsets the tracker either takes one note into the melody or treats the
    whole group as accompaniment. A note's score combines loudness, length, being on top, register, the
    size of the leap from the previous melody note and (with `model`, a licks.LickModel) how typical the
    resulting interval pattern is. Unlike split_voice, no fixed split pitch: a melody that dips to A3
    stays in, a high viola chord tone that breaks the line goes out.
    """
    p = params or TrackParams()
    clusters = _clusters(notes, window)
    if not clusters:
        return []
    floors = _register_floors(clusters, p)
    n_ctx = max(1, model.order - 1) if model is not None else 1
    # hypothesis key: (last pitch, recent intervals) -> (score, last end time, backpointer chain)
    beams: dict = {(None, ()): (0.0, -1e9, None)}
    for cl, soft_floor in zip(clusters, floors):
        top = max(n.pitch for n in cl)
        cands = [n for n in cl if n.pitch >= p.floor]
        new: dict = {}

        def push(key, val):
            if key not in new or val[0] > new[key][0]:
                new[key] = val

        for (last, ctx), (sc, last_end, chain) in beams.items():
            push((last, ctx), (sc, last_end, chain))                         # group = accompaniment
            for n in cands:
                gain = p.bias + p.w_vel * (n.velocity - 80) / 47 + p.w_dur * min(1.0, n.duration) \
                    + (p.w_top if n.pitch == top else 0.0) - p.w_low * max(0, soft_floor - n.pitch)
                fresh = last is None or n.start - last_end > p.phrase_gap
                new_ctx = ()
                if not fresh:
                    iv = n.pitch - last
                    gain -= p.w_leap * max(0, abs(iv) - 5)
                    if model is not None and p.w_lick:
                        gain += p.w_lick * (model.logprob(ctx, iv) + math.log(25))   # 0 = as likely as a uniform guess
                    new_ctx = (ctx + (max(-12, min(12, iv)),))[-n_ctx:]
                push((n.pitch, new_ctx), (sc + gain, n.end, (n, chain)))
        beams = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:p.beam])
    best = max(beams.values(), key=lambda v: v[0])[2]
    mel = []
    while best:
        mel.append(best[0].copy())
        best = best[1]
    mel.reverse()
    for a, b in zip(mel, mel[1:]):            # monophonic line: no overlaps
        if a.end > b.start:
            a.end = max(a.start + 0.01, b.start)
    return mel


def fill_gaps(base: List[Note], extra: List[Note], min_gap: float = 1.0, margin: float = 0.15) -> List[Note]:
    """Keep `base` (e.g. split_voice) and add the notes of `extra` (e.g. track_melody) that fall inside holes
    of base longer than min_gap seconds: where the melody went below the split pitch and split_voice lost it."""
    base = sort_notes(base)
    edges = [-1e9] + [n.start for n in base] + [1e9]
    ends = [-1e9] + [n.end for n in base] + [1e9]
    holes = [(ends[i] + margin, edges[i + 1] - margin) for i in range(len(edges) - 1)
             if edges[i + 1] - max(edges[i], ends[i]) >= min_gap]
    add = [n.copy() for n in extra if any(a <= n.start <= b for a, b in holes)]
    out = sort_notes(base + add)
    for a, b in zip(out, out[1:]):
        if a.end > b.start:
            a.end = max(a.start + 0.01, b.start)
    return out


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
