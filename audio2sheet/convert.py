"""Sheet music <-> tablature, without audio.

    tab -> sheet : ASCII tab (.txt: this app's own tabs, or the usual  e|---3---|  internet tabs)
                   -> MusicXML (notation staff + the tab with its original fingering), MIDI, PDF
    sheet -> tab : MusicXML (.musicxml/.mxl/.xml) or MIDI -> ASCII tab + MusicXML with a TAB staff, PDF
                   for guitar, bass or guitarra (Coimbra / Lisboa), fingering chosen by tab.assign_frets

ASCII tabs carry no exact rhythm. Note positions inside each bar are spread proportionally over the
bar (4/4 unless --beats says otherwise) and rounded to 16ths. That's exact for this app's own tabs
(3 characters per 16th) and close for tidy hand-written ones.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .notes import Note, write_midi
from .score import Event

_TAB_CHARS = set("-0123456789|~hpbrsxX/\\()<>=.^*tT ")
_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class TabRead:
    events: List[Event]
    tuning: "object"                 # tab.Tuning
    tuning_key: str                  # key in tab.TUNINGS, e.g. "guitarra-coimbra"
    capo: int = 0
    title: str = ""
    warnings: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- ASCII tab -> events

def _split_label(line: str) -> Tuple[str, str]:
    """'e|--3--|' -> ('e', '--3--|');  '1A|--' -> ('1A', '--');  '|--3' -> ('', '--3')."""
    m = re.match(r"^\s*([A-Ga-g1-9][#b]?[A-Ga-g]?[#b]?)?\s*[|:]?(.*)$", line.rstrip())
    label = (m.group(1) or "").strip()
    body = m.group(2)
    if not line.lstrip().startswith(label + "|") and not line.lstrip().startswith(label + ":") and label:
        # label wasn't followed by a bar line: treat everything as body
        label, body = "", line.strip().lstrip("|")
    return label, body


def _is_tab_line(line: str) -> bool:
    _, body = _split_label(line)
    body = body.strip()
    return len(body) >= 6 and body.count("-") >= len(body) * 0.4 and set(body) <= _TAB_CHARS


def _blocks(lines: List[str]) -> List[List[str]]:
    blocks, cur = [], []
    for ln in lines + [""]:
        if _is_tab_line(ln):
            cur.append(ln)
            continue
        if cur:
            n = len(cur)
            size = next((s for s in (6, 4, 7, 5) if n % s == 0), n)
            blocks += [cur[i:i + size] for i in range(0, n, size)]
        cur = []
    return blocks


def _label_pc(label: str) -> Optional[int]:
    m = re.search(r"([A-Ga-g])([#b]?)", label)
    if not m:
        return None
    pc = _NOTE_PC[m.group(1).upper()] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)
    return pc % 12


def detect_tuning(text: str, labels: Sequence[str], n_strings: int) -> str:
    from .tab import TUNINGS

    header = next((l for l in text.splitlines() if l.startswith("Tuning:")), "")
    for k, t in TUNINGS.items():
        if t.name in header:
            return k
    pcs = [_label_pc(l) for l in labels]
    if all(p is not None for p in pcs):
        for k, t in TUNINGS.items():
            if len(t.strings) == n_strings and [o % 12 for o in t.strings] == pcs:
                return k
    if n_strings == 4:
        return "bass"
    if n_strings == 6 and re.search(r"guitarra|coimbra|portugu", text, re.I):
        return "guitarra-lisboa" if re.search(r"lisboa", text, re.I) else "guitarra-coimbra"
    return "guitar"


def parse_ascii_tab(text: str, tuning: Optional[str] = None, beats_per_bar: float = 4.0,
                    grid: int = 4) -> TabRead:
    """Parse an ASCII tab. tuning: a key of tab.TUNINGS (or 'guitarra' / 'coimbra' / 'lisboa'); None = detect."""
    from .tab import TUNINGS, get_tuning

    lines = text.splitlines()
    blocks = _blocks(lines)
    if not blocks:
        raise ValueError("no tab staves found (expected lines like  e|---0---3---|)")
    n_str = len(blocks[0])
    labels = [_split_label(l)[0] for l in blocks[0]]
    key = _tuning_key(tuning) if tuning else detect_tuning(text, labels, n_str)
    inst, _, variant = key.partition("-")
    tun = get_tuning(inst, variant or None)
    warnings = []
    if len(tun.strings) != n_str:
        warnings.append(f"tab has {n_str} strings but {tun.name} has {len(tun.strings)}; extra strings ignored")
    capo_m = re.search(r"capo\D{0,3}(\d+)", "\n".join(lines[:8]), re.I)
    capo = int(capo_m.group(1)) if capo_m else 0
    title = next((l.strip() for l in lines if l.strip() and not l.startswith("Tuning:")
                  and not _is_tab_line(l)), "")

    # bars: (string bodies, start, end) for every bar of every staff block
    all_bars = []
    for block in blocks:
        bodies = [_split_label(l)[1].rstrip() for l in block]
        ref = max(bodies, key=len)
        bars = [i for i, c in enumerate(ref) if c == "|"]
        edges = [-1] + bars + ([len(ref)] if not bars or bars[-1] < len(ref) - 1 else [])
        all_bars += [(bodies, a + 1, b) for a, b in zip(edges, edges[1:]) if b - a > 2]
    # This app's own tabs: exactly 3 characters per grid step -> exact rhythm. Other tabs: positions are
    # spread over the bar, after removing the usual leading dash(es) of padding.
    exact = all(b - a == 3 * grid * beats_per_bar for _, a, b in all_bars)
    firsts = [min(m.start() for body in bodies[:len(tun.strings)] for m in re.finditer(r"\d", body[a:b]))
              for bodies, a, b in all_bars if any(re.search(r"\d", body[a:b]) for body in bodies)]
    margin = 0 if exact else min(firsts, default=0)

    events: List[Event] = []
    bar_no = 0
    for bodies, a, b in all_bars:
        width = b - a
        cols: Dict[int, Dict[int, Tuple[int, bool]]] = {}
        for s, body in enumerate(bodies[:len(tun.strings)]):
            for m in re.finditer(r"\d+", body[a:b]):
                num = m.group()
                if len(num) > 2:          # '1012' etc: two frets squeezed together
                    num = num[:2] if int(num[:2]) <= 24 else num[0]
                fret = int(num)
                if fret > 30:
                    continue
                trem = body[a + m.end():a + m.end() + 1] == "~"
                cols.setdefault(m.start(), {})[s] = (fret, trem)
        for pos in sorted(cols):
            rel = pos / 3 / grid if exact else beats_per_bar * max(0, pos - margin) / width
            onset = bar_no * beats_per_bar + min(beats_per_bar - 1.0 / grid, round(rel * grid) / grid)
            pitches, trem = {}, False
            for s, (fret, tr) in cols[pos].items():
                p = tun.strings[s] + capo + fret
                pitches[p] = (s + 1, fret)
                trem |= tr
            if events and abs(events[-1].onset - onset) < 1e-6:     # two columns rounded together
                for p, sf in zip(events[-1].pitches, events[-1].tab):
                    pitches.setdefault(p, sf)
                events.pop()
            ps = sorted(pitches)
            events.append(Event(onset, 1.0 / grid, ps, tremolo=trem, tab=[pitches[p] for p in ps]))
        bar_no += 1
    for a, b in zip(events, events[1:]):
        a.dur = max(1.0 / grid, min(beats_per_bar, b.onset - a.onset))
    if events:
        events[-1].dur = max(1.0 / grid, min(1.0, (int(events[-1].onset // beats_per_bar) + 1) * beats_per_bar
                                             - events[-1].onset))
    return TabRead(events, tun, key, capo, title, warnings)


def _tuning_key(t: str) -> str:
    from .tab import TUNINGS

    t = t.lower()
    if t in TUNINGS:
        return t
    if t in ("coimbra", "lisboa"):
        return f"guitarra-{t}"
    if t == "guitarra":
        return "guitarra-coimbra"
    raise ValueError(f"unknown tuning '{t}'. Options: {', '.join(TUNINGS)}, coimbra, lisboa")


def read_tab(path: Union[str, Path], tuning: Optional[str] = None, beats_per_bar: float = 4.0) -> TabRead:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    tr = parse_ascii_tab(text, tuning, beats_per_bar)
    tr.title = tr.title or Path(path).stem
    return tr


# --------------------------------------------------------------------------- sheet -> notes

@dataclass
class SheetRead:
    notes: List[Note]                # in seconds at `bpm`
    bpm: float
    key: "object" = None             # music21 Key from the file's key signature, if any
    title: str = ""


def read_sheet(path: Union[str, Path], part: Optional[int] = None) -> SheetRead:
    """MusicXML/MXL or MIDI -> notes. part: index of the part to use (default: every non-tab part)."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".mid", ".midi"):
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(str(path))
        tempi = pm.get_tempo_changes()[1]
        insts = [i for i in pm.instruments if not i.is_drum]
        if part is not None:
            insts = [insts[part]]
        notes = [Note(n.start, n.end, n.pitch, n.velocity) for i in insts for n in i.notes]
        return SheetRead(sorted(notes, key=lambda n: (n.start, n.pitch)),
                         float(tempi[0]) if len(tempi) else 120.0, None, path.stem)
    if suf not in (".musicxml", ".mxl", ".xml"):
        raise ValueError(f"unsupported sheet file '{path.name}' (use .musicxml, .mxl, .xml, .mid)")
    from music21 import clef, converter, key as m21key, tempo

    sc = converter.parse(str(path))
    parts = [p for p in sc.parts if not any(isinstance(c, clef.TabClef) for c in p.recurse().getElementsByClass(clef.Clef))]
    if not parts:
        raise ValueError("the score only has tab staves: convert it with tab -> sheet instead")
    if part is not None:
        if not 0 <= part < len(parts):
            raise ValueError(f"part {part} doesn't exist (the score has {len(parts)} non-tab parts)")
        parts = [parts[part]]
    mm = next(iter(sc.recurse().getElementsByClass(tempo.MetronomeMark)), None)
    bpm = float(mm.getQuarterBPM()) if mm and mm.getQuarterBPM() else 80.0
    ks = next(iter(sc.recurse().getElementsByClass(m21key.KeySignature)), None)
    k = ks if isinstance(ks, m21key.Key) else (ks.asKey() if ks is not None else None)
    sec = 60.0 / bpm
    notes = []
    for p in parts:
        for el in p.stripTies().flatten().notes:
            ql = float(el.quarterLength)
            if ql <= 0:                        # grace notes: no time of their own
                continue
            on = float(el.getOffsetInHierarchy(p)) if hasattr(el, "getOffsetInHierarchy") else float(el.offset)
            for pt in el.pitches:
                notes.append(Note(on * sec, (on + ql) * sec, int(round(pt.ps)), 80))
    title = (sc.metadata.bestTitle if sc.metadata and sc.metadata.bestTitle else "") or path.stem
    return SheetRead(sorted(notes, key=lambda n: (n.start, n.pitch)), bpm, k, title)


# --------------------------------------------------------------------------- conversions

def _events_to_notes(events: List[Event], bpm: float) -> List[Note]:
    sec = 60.0 / bpm
    return [Note(ev.onset * sec, (ev.onset + ev.dur) * sec, p, 80, tremolo=ev.tremolo)
            for ev in events for p in ev.pitches]


def tab_to_sheet(tab_path: Union[str, Path], out: Union[str, Path], tuning: Optional[str] = None,
                 bpm: float = 80.0, key: Optional[str] = None, beats_per_bar: float = 4.0,
                 keep_tab: bool = True, pdf: bool = True, name: Optional[str] = None, log=print) -> Dict[str, Path]:
    """ASCII tab -> MusicXML (notation + original tab), MIDI and PDF."""
    from . import score as sc_mod
    from .tab import add_tuning_to_musicxml, tab_part

    tr = read_tab(tab_path, tuning, beats_per_bar)
    for w in tr.warnings:
        log(f"[convert] {w}")
    if not tr.events:
        raise ValueError("the tab has no notes")
    log(f"[convert] {len(tr.events)} tab events, {tr.tuning.name}" + (f", capo {tr.capo}" if tr.capo else ""))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = name or Path(tab_path).stem
    notes = _events_to_notes(tr.events, bpm)
    key_obj = sc_mod.parse_key(key) if key else None
    score, k = sc_mod.build_score(notes, bpm, key_obj=key_obj, title=tr.title, grid=4,
                                  single_staff=tr.tuning_key.startswith("guitarra"), log=log)
    if keep_tab:
        score.insert(0, tab_part(tr.events, tr.tuning, k, name=f"{tr.tuning.name.split(' (')[0]} tab").makeNotation())
    res = {"musicxml": sc_mod.write_musicxml(score, out / f"{name}.musicxml"),
           "midi": write_midi(notes, out / f"{name}.mid", bpm=bpm)}
    if keep_tab:
        add_tuning_to_musicxml(res["musicxml"], tr.tuning, tr.capo)
    if pdf:
        p = sc_mod.export_pdf(res["musicxml"], out / f"{name}.pdf", log=log)
        if p:
            res["pdf"] = p
    return res


def sheet_to_tab(sheet_path: Union[str, Path], out: Union[str, Path], instrument: str = "guitarra",
                 tuning: Optional[str] = None, capo: int = 0, max_fret: Optional[int] = None,
                 melody_only: bool = False, part: Optional[int] = None, transpose: int = 0,
                 pdf: bool = True, name: Optional[str] = None, log=print) -> Dict[str, Path]:
    """MusicXML/MIDI -> ASCII tab + MusicXML (notation + TAB staff) + PDF."""
    from . import score as sc_mod
    from . import tab as tab_mod
    from .notes import skyline, transpose_notes

    sh = read_sheet(sheet_path, part)
    notes = sh.notes
    if not notes:
        raise ValueError("no notes found in the score")
    if melody_only:
        notes = skyline(notes)
    if transpose:
        notes = transpose_notes(notes, transpose)
    key_obj = sh.key.transpose(transpose) if (sh.key is not None and transpose) else sh.key
    log(f"[convert] {len(notes)} notes at {sh.bpm:g} BPM from {Path(sheet_path).name}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = name or Path(sheet_path).stem
    to_beats = sc_mod.seconds_to_beats(sh.bpm)
    tun = tab_mod.get_tuning(instrument, tuning, max_fret)
    events = tab_mod.assign_frets(sc_mod.quantize_events(notes, to_beats, 4), tun, capo, log=log)
    title = sh.title or name
    res = {"tab": tab_mod.write_ascii(out / f"{name}_tab.txt",
                                      tab_mod.ascii_tab(events, tun, capo, div=4, title=title))}
    score, k = sc_mod.build_score(notes, sh.bpm, key_obj=key_obj, title=title, grid=4, to_beats=to_beats,
                                  single_staff=melody_only, log=log)
    label = f"Guitarra ({tuning or 'coimbra'})" if instrument == "guitarra" else instrument.capitalize()
    score.insert(0, tab_mod.tab_part(events, tun, k, name=f"{label} tab").makeNotation())
    res["musicxml"] = sc_mod.write_musicxml(score, out / f"{name}_tab.musicxml")
    tab_mod.add_tuning_to_musicxml(res["musicxml"], tun, capo)
    if pdf:
        p = sc_mod.export_pdf(res["musicxml"], out / f"{name}_tab.pdf", log=log)
        if p:
            res["pdf"] = p
    return res
