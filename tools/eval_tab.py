"""Compare a transcription with a reference melody (tabs/reference/*.json).

The transcription can be the app's .mid, .musicxml or ASCII tab (.txt). Its top voice is taken
(highest note at each onset), then the reference is located inside it with a local alignment
(Smith-Waterman), so no timing or section info is needed. Pitches are compared as sounding pitch,
so tab fingering/tuning differences don't count as errors.

    python tools/eval_tab.py tabs/reference/balada89_intro.json output/eval/balada89/balada89.mid
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import os

# Evaluation audio/stems are large and rebuildable: keep them OUT of the (OneDrive-synced) project.
EVAL_DIR = Path(os.environ.get("A2S_EVAL_DIR") or
                Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Audio2Sheet" / "eval")

NAMES = "C C# D D# E F F# G G# A A# B".split()
FLAT = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def name_to_midi(n: str) -> int:
    m = re.fullmatch(r"([A-G][#b]?)(-?\d)", n.strip())
    if not m:
        raise ValueError(f"bad note name {n!r}")
    pc = FLAT.get(m.group(1), m.group(1))
    return NAMES.index(pc) + 12 * (int(m.group(2)) + 1)


def midi_to_name(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


# ------------------------------------------------------------------ loading
def load_reference(path: Path) -> Tuple[List[int], List[bool], List[int]]:
    """-> pitches, optional flags, bar number of each note (sounding pitch)."""
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    t = ref.get("transpose", 0)
    t = 0 if t == "auto" else int(t)   # 'auto' is resolved by align_auto()
    pitches, optional, bars = [], [], []
    for b, bar in enumerate(ref["bars"]):
        for n in bar:
            opt = n.startswith("g:")
            pitches.append(name_to_midi(n[2:] if opt else n) + t)
            optional.append(opt)
            bars.append(b)
    return pitches, optional, bars


def top_voice(events: List[Tuple[float, int]], tol: float = 0.03) -> List[int]:
    """events = (onset, pitch). Keep the highest pitch per onset cluster."""
    out: List[Tuple[float, int]] = []
    for on, p in sorted(events):
        if out and on - out[-1][0] <= tol:
            if p > out[-1][1]:
                out[-1] = (out[-1][0], p)
        else:
            out.append((on, p))
    return [p for _, p in out]


def load_midi(path: Path) -> List[int]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    return top_voice([(n.start, n.pitch) for inst in pm.instruments if not inst.is_drum for n in inst.notes])


def load_musicxml(path: Path) -> List[int]:
    from music21 import converter

    s = converter.parse(str(path))
    ev = []
    for el in s.flatten().notes:
        for p in getattr(el, "pitches", []):
            ev.append((float(el.offset), p.midi))
    return top_voice(ev, tol=1e-6)


def load_ascii_tab(path: Path) -> List[int]:
    text = Path(path).read_text(encoding="utf-8").splitlines()
    from audio2sheet.tab import TUNINGS

    header = next((l for l in text if l.startswith("Tuning:")), "")
    tun = next((t for t in TUNINGS.values() if t.name in header), None)
    if tun is None:
        raise ValueError(f"unknown tuning in {path}: {header!r}")
    opens = tun.strings  # string 1 first
    capo = int(m.group(1)) if (m := re.search(r"[Cc]apo\D*(\d+)", "\n".join(text[:4]))) else 0
    seq: List[int] = []
    i = 0
    while i < len(text):
        if re.match(r"^1\S*\|", text[i]):
            block = text[i:i + len(opens)]
            rows = [r.split("|", 1)[1] if "|" in r else "" for r in block]
            width = max(len(r) for r in rows)
            for col in range(width):
                ev = []
                for s, r in enumerate(rows):
                    if col < len(r) and r[col].isdigit() and (col == 0 or not r[col - 1].isdigit()):
                        ev.append(opens[s] + capo + int(re.match(r"\d+", r[col:]).group()))
                if ev:
                    seq.append(max(ev))
            i += len(opens)
        else:
            i += 1
    return seq


def load_transcription(path: Path) -> List[int]:
    suf = Path(path).suffix.lower()
    if suf in (".mid", ".midi"):
        return load_midi(path)
    if suf in (".musicxml", ".xml", ".mxl"):
        return load_musicxml(path)
    return load_ascii_tab(path)


# ------------------------------------------------------------------ alignment
MATCH, OCTAVE, SUB, GAP = 3, 1, -2, -2


def align(ref: List[int], opt: List[bool], hyp: List[int]):
    """Smith-Waterman: best local match of the whole-ish reference inside hyp.
    Returns list of ops (kind, ref_idx|None, hyp_idx|None) and hyp span."""
    n, m = len(ref), len(hyp)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    P = [[None] * (m + 1) for _ in range(n + 1)]

    def sub(i, j):
        a, b = ref[i], hyp[j]
        return MATCH if a == b else OCTAVE if a % 12 == b % 12 else SUB

    best = (0, 0, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cands = [
                (H[i - 1][j - 1] + sub(i - 1, j - 1), "diag"),
                (H[i - 1][j] + (0 if opt[i - 1] else GAP), "up"),     # ref note missing in hyp
                (H[i][j - 1] + GAP, "left"),                          # extra note in hyp
                (0, None),
            ]
            H[i][j], P[i][j] = max(cands, key=lambda c: c[0])
            if H[i][j] > best[0]:
                best = (H[i][j], i, j)
    ops = []
    _, i, j = best
    while i > 0 and j > 0 and P[i][j]:
        d = P[i][j]
        if d == "diag":
            a, b = ref[i - 1], hyp[j - 1]
            kind = "ok" if a == b else "octave" if a % 12 == b % 12 else "wrong"
            ops.append((kind, i - 1, j - 1)); i -= 1; j -= 1
        elif d == "up":
            ops.append(("missing", i - 1, None)); i -= 1
        else:
            ops.append(("extra", None, j - 1)); j -= 1
    ops.reverse()
    # reference notes before/after the aligned region count as missing
    first = next((r for _, r, _ in ops if r is not None), n)
    last = max((r for _, r, _ in ops if r is not None), default=-1)
    head = [("missing", r, None) for r in range(0, first)]
    tail = [("missing", r, None) for r in range(last + 1, n)]
    return head + ops + tail


def is_auto(ref_path: Path) -> bool:
    return json.loads(Path(ref_path).read_text(encoding="utf-8")).get("transpose") == "auto"


def align_auto(ref: List[int], opt: List[bool], hyp: List[int], auto: bool):
    """Align; with auto, also try every shift from -7 to +5 semitones (tuning / key / capo unknown) and
    keep the one with the most correct notes. Returns (ops, shift, shifted_ref)."""
    best = None
    for t in (range(-7, 6) if auto else [0]):
        r = [p + t for p in ref]
        ops = align(r, opt, hyp)
        ok = sum(1 for k, i, _ in ops if k == "ok" and not opt[i])
        if best is None or ok > best[0]:
            best = (ok, ops, t, r)
    return best[1], best[2], best[3]


def report(ref_path: Path, hyp_path: Path, verbose: bool = True) -> dict:
    ref, opt, bars = load_reference(ref_path)
    hyp = load_transcription(hyp_path)
    ops, shift, ref = align_auto(ref, opt, hyp, is_auto(ref_path))
    if verbose and is_auto(ref_path):
        print(f"(reference shifted {shift:+d} semitones to match the recording)")
    req = [i for i in range(len(ref)) if not opt[i]]
    found = {r for k, r, _ in ops if k == "ok"}
    octave = {r for k, r, _ in ops if k == "octave"}
    wrong = [(r, h) for k, r, h in ops if k == "wrong"]
    missing = [r for k, r, _ in ops if k == "missing" and not opt[r]]
    extra = [h for k, _, h in ops if k == "extra"]
    n_req = len(req)
    hit = len([r for r in found if not opt[r]])
    res = dict(
        reference_notes=n_req, transcribed_notes=len(hyp), correct=hit,
        octave_errors=len([r for r in octave if not opt[r]]), wrong=len(wrong),
        missing=len(missing), extra=len(extra),
        graces_found=len([r for r in found if opt[r]]), graces_total=sum(opt),
        recall=round(hit / n_req, 3) if n_req else 0.0,
    )
    if verbose:
        print(f"Reference: {ref_path.name}  ({n_req} notes + {sum(opt)} grace notes)")
        print(f"Transcription: {hyp_path.name}  ({len(hyp)} top-voice notes in total)")
        print(f"Correct {hit}/{n_req} ({100 * res['recall']:.0f}%) | octave errors {res['octave_errors']} | "
              f"wrong pitch {len(wrong)} | missing {len(missing)} | extra {len(extra)} | "
              f"grace notes found {res['graces_found']}/{res['graces_total']}")
        print("\nBar by bar (reference -> transcription):")
        by_bar: dict = {}
        for k, r, h in ops:
            if r is None:
                b = by_bar_last if by_bar else 0
                by_bar.setdefault(b, []).append(f"+{midi_to_name(hyp[h])}")
                continue
            by_bar_last = bars[r]
            g = "g:" if opt[r] else ""
            want = f"{g}{midi_to_name(ref[r])}"
            if k == "ok":
                cell = want
            elif k == "missing":
                cell = f"({want} missing)"
            else:
                cell = f"{want}->{midi_to_name(hyp[h])}" + ("(8va)" if k == "octave" else "")
            by_bar.setdefault(bars[r], []).append(cell)
        for b in sorted(by_bar):
            print(f"  bar {b:>2}: " + "  ".join(by_bar[b]))
    return res


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    report(Path(sys.argv[1]), Path(sys.argv[2]))
