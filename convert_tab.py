"""Sheet music <-> tab, no audio involved.

    python convert_tab.py song_tab.txt                              # tab -> sheet (tuning detected)
    python convert_tab.py song_tab.txt --tuning lisboa --bpm 70
    python convert_tab.py song.musicxml --tab guitarra --tuning coimbra   # sheet -> tab
    python convert_tab.py song.mid --tab guitar --capo 2 --melody-only

The direction comes from the file type: .txt = tab, .musicxml/.mxl/.xml/.mid = sheet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import audio2sheet  # noqa: F401
from audio2sheet.convert import sheet_to_tab, tab_to_sheet

SHEET = {".musicxml", ".mxl", ".xml", ".mid", ".midi"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("input", type=Path, help=".txt tab, or .musicxml/.mxl/.xml/.mid score")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--name", help="base name of the output files")
    p.add_argument("--no-pdf", action="store_true")
    t = p.add_argument_group("tab -> sheet")
    t.add_argument("--bpm", type=float, default=80, help="tempo written in the score (default 80)")
    t.add_argument("--beats", type=float, default=4, help="beats per bar in the tab (default 4)")
    t.add_argument("--key", help='force the key, e.g. "D minor"')
    t.add_argument("--no-tab-staff", action="store_true", help="notation only, without the original tab")
    s = p.add_argument_group("sheet -> tab")
    s.add_argument("--tab", default="guitarra", choices=["guitar", "bass", "guitarra"])
    s.add_argument("--tuning", help="coimbra|lisboa for guitarra; for tab -> sheet also guitar|bass "
                                    "(default: read from the tab)")
    s.add_argument("--capo", type=int, default=0)
    s.add_argument("--max-fret", type=int)
    s.add_argument("--melody-only", action="store_true", help="keep only the top note at each moment")
    s.add_argument("--part", type=int, help="use only this part of the score (0 = first)")
    s.add_argument("--transpose", type=int, default=0, metavar="N")
    a = p.parse_args(argv)

    if not a.input.exists():
        print(f"error: {a.input} not found", file=sys.stderr)
        return 1
    try:
        if a.input.suffix.lower() in SHEET:
            res = sheet_to_tab(a.input, a.out, a.tab, a.tuning, a.capo, a.max_fret, a.melody_only, a.part,
                               a.transpose, pdf=not a.no_pdf, name=a.name)
        else:
            res = tab_to_sheet(a.input, a.out, a.tuning, a.bpm, a.key, a.beats, not a.no_tab_staff,
                               pdf=not a.no_pdf, name=a.name)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for kind, path in res.items():
        print(f"  {kind:9s} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
