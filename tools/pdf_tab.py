"""Read the guitarra melody out of a tab PDF whose fret numbers are real text (MuseScore/Guitar Pro exports).

Finds 6-line tab staves from the vector staff lines, assigns each fret number to its string, groups
simultaneous numbers by x position and keeps the highest pitch (the melody). Pitches are written in
Lisbon tuning (B A E B A D); tools/eval_tab.py searches the transposition, so the tuning only has to
have the right intervals. Smaller numbers (grace notes) are marked optional.

    python tools/pdf_tab.py "tabs/Pautas/X.pdf" [--notes 80] [--out tabs/reference/x.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

LISBOA = [71, 69, 64, 59, 57, 50]  # string 1..6
NAMES = "C C# D D# E F F# G G# A A# B".split()


def hlines(page):
    ys = []
    for obj in page.get_objects(max_depth=20):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        l, b, r, t = obj.get_bounds() if hasattr(obj, "get_bounds") else obj.get_pos()
        if r - l > 60 and t - b < 1.6:
            ys.append(((b + t) / 2, l, r))
    return ys


def raster_lines(page, scale: float = 3.0):
    """Staff lines from the rendered page: pixel rows that are dark over >45% of the width.
    Returns (y_pdf, x0_pdf, x1_pdf), PDF coordinates (origin bottom-left)."""
    import numpy as np

    im = np.asarray(page.render(scale=scale).to_pil().convert("L")) < 128
    H, W = im.shape
    frac = im.mean(axis=1)
    rows, y = [], 0
    while y < H:
        if frac[y] > 0.45:
            y0 = y
            while y < H and frac[y] > 0.45:
                y += 1
            band = im[y0:y].any(axis=0)
            xs = np.flatnonzero(band)
            rows.append(((H - (y0 + y - 1) / 2) / scale, xs[0] / scale, xs[-1] / scale))
        y += 1
    return rows


def tab_staves(page):
    """Groups of 6 equally spaced horizontal lines -> list of (ys top->bottom, x0, x1)."""
    rows = sorted(raster_lines(page), key=lambda v: -v[0])
    staves, i = [], 0
    while i + 5 < len(rows):
        grp = rows[i:i + 6]
        gaps = [grp[k][0] - grp[k + 1][0] for k in range(5)]
        if min(gaps) > 3 and max(gaps) - min(gaps) < 0.6 and \
                (i + 6 >= len(rows) or rows[i + 5][0] - rows[i + 6][0] > max(gaps) * 1.5):
            staves.append(([g[0] for g in grp], min(g[1] for g in grp), max(g[2] for g in grp)))
            i += 6
        else:
            i += 1
    return staves


def digits(page):
    tp = page.get_textpage()
    out = []
    for i in range(tp.count_chars()):
        c = tp.get_text_range(i, 1)
        if c.isdigit():
            l, b, r, t = tp.get_charbox(i)
            out.append([c, (l + r) / 2, (b + t) / 2, t - b, l, r])
    # merge multi-digit frets (adjacent on the same line)
    out.sort(key=lambda d: (round(d[2]), d[4]))
    merged = []
    for d in out:
        if merged and abs(merged[-1][2] - d[2]) < 0.8 and 0 <= d[4] - merged[-1][5] < 1.2:
            m = merged[-1]
            merged[-1] = [m[0] + d[0], (m[4] + d[5]) / 2, m[2], m[3], m[4], d[5]]
        else:
            merged.append(d)
    return merged


def columns(pdf: Path, max_cols: int = 10 ** 9):
    """Every group of simultaneous fret numbers, in reading order: [[(string 1-6, fret, small), ...], ...]."""
    doc = pdfium.PdfDocument(str(pdf))
    out = []
    for page in doc:
        staves = tab_staves(page)
        if not staves:
            continue
        ds = digits(page)
        heights = [d[3] for d in ds] or [1]
        normal = statistics.median(heights)
        for ys, x0, x1 in sorted(staves, key=lambda s: -s[0][0]):
            sp = (ys[0] - ys[5]) / 5
            ev = []
            for txt, x, y, h, *_ in ds:
                if not (x0 - 2 <= x <= x1 + 2 and ys[5] - sp / 2 < y < ys[0] + sp / 2):
                    continue
                s = min(range(6), key=lambda k: abs(ys[k] - y))
                if abs(ys[s] - y) > sp * 0.4 or int(txt) > 24:
                    continue
                ev.append((x, s + 1, int(txt), h < normal * 0.8))
            ev.sort()
            cols = []
            for x, s, f, small in ev:
                if cols and x - cols[-1][0] < 2.5:
                    cols[-1][1].append((s, f, small))
                else:
                    cols.append([x, [(s, f, small)]])
            out += [c for _, c in cols]
            if len(out) >= max_cols:
                return out[:max_cols]
    return out


def melody(pdf: Path, max_notes: int = 80):
    notes = []  # (opt, pitch)
    for col in columns(pdf, max_notes):
        p, small = max((LISBOA[s - 1] + f, small) for s, f, small in col)
        notes.append((small or p < 62, p))  # grace notes and bass-only moments are optional
    return notes[:max_notes]


def name(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("--notes", type=int, default=80); ap.add_argument("--out")
    a = ap.parse_args()
    notes = melody(Path(a.pdf), a.notes)
    seq = [("g:" if s else "") + name(p) for s, p in notes]
    print(f"{len(seq)} notes: " + " ".join(seq))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(
            title=Path(a.pdf).stem, source=f"{a.pdf} (auto-extracted, first {len(seq)} melody notes)",
            transpose="auto", notes="Written pitch in Lisbon tuning; eval searches the transposition.",
            bars=[seq]), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
