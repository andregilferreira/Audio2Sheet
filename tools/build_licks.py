"""Train the lick model (audio2sheet/data/licks.json) and the fingering model (data/fingering.json) from
tabs of real pieces (fingering: tab PDFs only).

Sources (all optional):
  tabs/Pautas/*.pdf           tab PDFs whose fret numbers are text (MuseScore / Guitar Pro exports)
  tabs/licks/**/*.txt         ASCII tabs
  tabs/licks/**/*.musicxml|mxl|xml|mid   scores
Only the melody (highest note at each moment) is used. Put new tabs in tabs/licks/ and rerun:

    python tools/build_licks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE_NAME = ".pdf_melodies.json"       # PDF parsing is slow: cache per file (keyed by size + mtime)


def _pdf_tabs(pautas: Path) -> List[Tuple[str, list]]:
    """[(pdf name, columns)] with columns = [[(string, fret, small), ...], ...], cached."""
    cache_path = pautas / CACHE_NAME
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        cache = {}
    out, changed = [], False
    for pdf in sorted(pautas.glob("*.pdf")):
        st = pdf.stat()
        stamp = f"{st.st_size}:{int(st.st_mtime)}"
        if cache.get(pdf.name, {}).get("stamp") != stamp or "columns" not in cache[pdf.name]:
            from tools.pdf_tab import columns
            try:
                cols = columns(pdf)
            except Exception as e:  # unreadable PDF: skip, keep going
                print(f"  skip {pdf.name}: {e}")
                cols = []
            cache[pdf.name] = {"stamp": stamp, "columns": cols}
            changed = True
        if cache[pdf.name]["columns"]:
            out.append((pdf.name, [[tuple(n) for n in c] for c in cache[pdf.name]["columns"]]))
    if changed:
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return out


def _pdf_melodies(pautas: Path) -> List[Tuple[str, List[int]]]:
    from tools.pdf_tab import LISBOA

    out = []
    for name, cols in _pdf_tabs(pautas):
        mel = []
        for col in cols:
            p, small = max((LISBOA[s - 1] + f, small) for s, f, small in col)
            if not (small or p < 62):           # same rule as pdf_tab.melody: skip grace / bass-only
                mel.append(p)
        if mel:
            out.append((name, mel))
    return out


def fingering_corpus(tabs_dir: Path = ROOT / "tabs"):
    """[(pdf name, columns of (string, fret))] without grace notes, for fingering.build."""
    if not (tabs_dir / "Pautas").exists():
        return []
    out = []
    for name, cols in _pdf_tabs(tabs_dir / "Pautas"):
        cols = [[(s, f) for s, f, small in c if not small] for c in cols]
        out.append((name, [c for c in cols if c]))
    return out


def _top_voice(pitched_onsets) -> List[int]:
    best = {}
    for on, p in pitched_onsets:
        k = round(on, 3)
        best[k] = max(best.get(k, -1), p)
    return [best[k] for k in sorted(best)]


def _file_melody(path: Path) -> List[int]:
    from audio2sheet.convert import read_sheet, read_tab

    if path.suffix.lower() == ".txt":
        tr = read_tab(path)
        return [max(ev.pitches) for ev in tr.events]
    sh = read_sheet(path)
    return _top_voice((n.start, n.pitch) for n in sh.notes)


def corpus(tabs_dir: Path = ROOT / "tabs") -> List[Tuple[str, List[int]]]:
    """[(source name, melody pitches)] from every readable tab."""
    out = []
    if (tabs_dir / "Pautas").exists():
        out += _pdf_melodies(tabs_dir / "Pautas")
    lick_dir = tabs_dir / "licks"
    if lick_dir.exists():
        for f in sorted(lick_dir.rglob("*")):
            if f.suffix.lower() not in (".txt", ".musicxml", ".mxl", ".xml", ".mid", ".midi"):
                continue
            try:
                mel = _file_melody(f)
            except Exception as e:
                print(f"  skip {f.name}: {e}")
                continue
            if len(mel) >= 8:
                out.append((f.name, mel))
    return out


def main():
    from audio2sheet import fingering, licks

    corp = corpus()
    if not corp:
        sys.exit("no readable tabs found in tabs/Pautas or tabs/licks")
    m = licks.build(corp)
    path = m.save()
    fcorp = fingering_corpus()
    if fcorp:
        fpath = fingering.build(fcorp).save()
        print(f"Fingering model: {sum(len(c) for _, c in fcorp)} tab columns from {len(fcorp)} PDFs -> {fpath}")
    for name, p in corp:
        print(f"  {len(p):5d} notes  {name}")
    print(f"\nLick model: {len(corp)} tabs, {m.size} melodic steps -> {path}")
    print("Most common 3-step licks (semitones):")
    for g, c in m.common_licks(3, 8):
        print(f"  {'  '.join(f'{x:+d}' for x in g):20s} x{c}")


if __name__ == "__main__":
    main()
