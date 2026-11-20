"""Tablature: fret assignment by dynamic programming, ASCII tab and a MusicXML TAB staff."""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .score import Event

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


@dataclass
class Tuning:
    name: str
    strings: List[int]          # open-string MIDI pitches, string 1 (highest) first
    max_fret: int = 19
    max_span: int = 4


TUNINGS = {
    "guitar": Tuning("Guitar (EADGBE)", [64, 59, 55, 50, 45, 40], 19, 4),
    "bass": Tuning("Bass (EADG)", [43, 38, 33, 28], 20, 4),
    # Portuguese guitar, 6 double courses, 1st (highest) course first. Courses 4-6 are octave pairs;
    # the tab uses the main string's pitch. Coimbra is a whole tone below Lisboa.
    "guitarra-lisboa": Tuning("Guitarra portuguesa, Lisboa (B A E B A D)", [71, 69, 64, 59, 57, 50], 17, 4),
    "guitarra-coimbra": Tuning("Guitarra portuguesa, Coimbra (A G D A G C)", [69, 67, 62, 57, 55, 48], 17, 4),
}
TUNING_VARIANTS = {"guitarra": ("coimbra", "lisboa")}


def get_tuning(instrument: str, variant: Optional[str] = None, max_fret: Optional[int] = None) -> Tuning:
    if instrument in TUNING_VARIANTS:
        variant = variant or TUNING_VARIANTS[instrument][0]
        key = f"{instrument}-{variant}"
    else:
        key = instrument
    if key not in TUNINGS:
        raise ValueError(f"unknown tab instrument/tuning '{key}'. Options: {', '.join(TUNINGS)}")
    t = TUNINGS[key]
    return Tuning(t.name, list(t.strings), max_fret or t.max_fret, t.max_span)


# --------------------------------------------------------------------------- fingering

def _fit_range(p: int, lo: int, hi: int) -> int:
    while p < lo:
        p += 12
    while p > hi:
        p -= 12
    return p


def _candidates(pitches: Sequence[int], opens: List[int], tun: Tuning, max_rel: int, keep: int = 16):
    """All playable (string, fret) assignments for a chord, cheapest first."""
    per_pitch = [[(s + 1, p - o) for s, o in enumerate(opens) if 0 <= p - o <= max_rel] for p in pitches]
    combos = []
    for combo in itertools.product(*per_pitch):
        strings = [c[0] for c in combo]
        if len(set(strings)) != len(strings):
            continue
        fretted = [f for _, f in combo if f > 0]
        if fretted and max(fretted) - min(fretted) > tun.max_span - 1:
            continue
        combos.append(combo)
    combos.sort(key=_local_cost)
    return combos[:keep]


def _local_cost(combo) -> float:
    fretted = [f for _, f in combo if f > 0]
    span = (max(fretted) - min(fretted)) if fretted else 0
    opens = len(combo) - len(fretted)
    return 0.1 * span - 0.15 * opens + 0.2 * sum(f > 12 for f in fretted)


def _hand_positions(combo, span: int, max_pos: int) -> List[int]:
    """Hand positions h (index finger fret) whose window [h, h+span-1] covers every fretted note."""
    fretted = [f for _, f in combo if f > 0]
    if not fretted:
        return list(range(1, max_pos + 1))          # open strings: hand can be anywhere
    return list(range(max(1, max(fretted) - span + 1), min(fretted) + 1))


def _shift_cost(h1: int, h2: int) -> float:
    d = abs(h1 - h2)
    return d + (0.5 if d else 0.0)                  # any shift costs, big ones more


def assign_frets(events: List[Event], tun: Tuning, capo: int = 0, log=print, fingering="auto",
                 w_string: float = 2.0) -> List[Event]:
    """Fill ev.tab (and fold out-of-range pitches by octaves). Minimises hand-position changes and, with a
    fingering model (default for guitarra tunings: the one learned from tab PDFs, see fingering.py),
    prefers the strings real tabs use for each note."""
    if fingering == "auto":
        from . import fingering as fg
        fingering = fg.load() if fg.fits(tun.strings) else None
    opens = [o + capo for o in tun.strings]
    lo, hi = min(opens), max(opens) + tun.max_fret - capo
    shifted = 0
    cands_all = []
    for ev in events:
        fixed = sorted({_fit_range(p, lo, hi) for p in ev.pitches})
        shifted += sum(1 for p in ev.pitches if not lo <= p <= hi)
        ev.pitches = fixed
        cands = _candidates(fixed, opens, tun, tun.max_fret - capo)
        while not cands and len(ev.pitches) > 1:    # chord unplayable: drop the lowest note
            ev.pitches = ev.pitches[1:]
            cands = _candidates(ev.pitches, opens, tun, tun.max_fret - capo)
        cands_all.append(cands)
    if shifted:
        log(f"[tab] {shifted} notes outside the {tun.name} range were moved by octaves")

    # Viterbi over states (candidate, hand position): minimise position shifts,
    # with a mild preference for low positions and open strings.
    max_pos = min(12, tun.max_fret - capo)
    idx = [i for i, c in enumerate(cands_all) if c]
    if not idx:
        return events
    states_all = [[(ci, h) for ci, c in enumerate(cands_all[i]) for h in _hand_positions(c, tun.max_span, max_pos)]
                  for i in idx]
    def local(i, st):
        combo = cands_all[i][st[0]]
        c = _local_cost(combo) + 0.05 * st[1]
        if fingering is not None and w_string:
            c -= w_string * sum(fingering.logp(s, f, opens) for s, f in combo)
        return c

    cost = [local(idx[0], st) for st in states_all[0]]
    back = []
    for k in range(1, len(idx)):
        prev_states, cur_states = states_all[k - 1], states_all[k]
        new_cost, ptr = [], []
        for st in cur_states:
            best = min(range(len(prev_states)), key=lambda j: cost[j] + _shift_cost(prev_states[j][1], st[1]))
            new_cost.append(cost[best] + _shift_cost(prev_states[best][1], st[1]) + local(idx[k], st))
            ptr.append(best)
        cost = new_cost
        back.append(ptr)
    choice = [min(range(len(cost)), key=cost.__getitem__)]
    for ptr in reversed(back):
        choice.append(ptr[choice[-1]])
    choice.reverse()
    for k, (i, j) in enumerate(zip(idx, choice)):
        events[i].tab = list(cands_all[i][states_all[k][j][0]])   # same order as ev.pitches
    return events


# --------------------------------------------------------------------------- ASCII

def string_labels(tun: Tuning) -> List[str]:
    names = [NAMES[o % 12] for o in tun.strings]
    out = [n.lower() if i == 0 and n in names[1:] else n for i, n in enumerate(names)]
    if len(set(out)) < len(out):                    # e.g. guitarra A G D A G C: number the courses
        out = [f"{i + 1}{n}" for i, n in enumerate(names)]
    width = max(len(n) for n in out)
    return [n.ljust(width) for n in out]


def ascii_tab(events: List[Event], tun: Tuning, capo: int = 0, div: int = 4, beats_per_bar: int = 4,
              bars_per_line: int = 4, title: str = "") -> str:
    n_str = len(tun.strings)
    cols_per_bar = beats_per_bar * div
    last = max((ev.onset for ev in events), default=0)
    n_bars = int(last // beats_per_bar) + 1
    grid = [[["---"] * cols_per_bar for _ in range(n_bars)] for _ in range(n_str)]
    for ev in events:
        bar = int(ev.onset // beats_per_bar)
        col = int(round((ev.onset - bar * beats_per_bar) * div))
        col = min(col, cols_per_bar - 1)
        for s, f in ev.tab:
            mark = (str(f) + ("~" if ev.tremolo else "")).ljust(3, "-")[:3]
            grid[s - 1][bar][col] = mark
    labels = string_labels(tun)
    header = [title] if title else []
    header.append(f"Tuning: {tun.name} ({' '.join(NAMES[o % 12] for o in reversed(tun.strings))}, low to high)"
                  + (f"   Capo: {capo}" if capo else ""))
    lines = header + [""]
    for b0 in range(0, n_bars, bars_per_line):
        for s in range(n_str):
            lines.append(labels[s] + "|" + "|".join("".join(grid[s][b]) for b in range(b0, min(n_bars, b0 + bars_per_line))) + "|")
        lines.append("")
    if any(ev.tremolo for ev in events):
        lines.append("~ = tremolo")
    return "\n".join(lines)


# --------------------------------------------------------------------------- MusicXML

def tab_part(events: List[Event], tun: Tuning, key_obj, name: str = "Tab"):
    from music21 import clef, instrument, layout, meter

    from .score import events_to_part

    part = events_to_part(events, clef.TabClef(), key_obj, tab=True)
    part.insert(0, layout.StaffLayout(staffLines=len(tun.strings)))
    part.insert(0, meter.TimeSignature("4/4"))
    inst = instrument.Instrument()
    inst.partName = name
    part.insert(0, inst)
    part.partName = name
    return part


def add_tuning_to_musicxml(xml_path: Path, tun: Tuning, capo: int = 0) -> None:
    """music21 doesn't write <staff-tuning>; insert it so MuseScore shows the right strings."""
    from music21 import pitch

    txt = xml_path.read_text(encoding="utf-8")
    n = len(tun.strings)
    tuning_xml = ""
    for line in range(1, n + 1):                     # line 1 = lowest string
        p = pitch.Pitch(midi=tun.strings[n - line])
        alter = f"<tuning-alter>{int(p.alter)}</tuning-alter>" if p.alter else ""
        tuning_xml += (f'<staff-tuning line="{line}"><tuning-step>{p.step}</tuning-step>{alter}'
                       f"<tuning-octave>{p.octave}</tuning-octave></staff-tuning>")
    if capo:
        tuning_xml += f"<capo>{capo}</capo>"
    txt, count = re.subn(rf"(<staff-details[^>]*>\s*<staff-lines>{n}</staff-lines>)", r"\1" + tuning_xml, txt, count=1)
    if count:
        xml_path.write_text(txt, encoding="utf-8")


def write_ascii(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path
