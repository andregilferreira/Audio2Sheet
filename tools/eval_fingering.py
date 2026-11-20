"""Leave-one-out check of the fret assignment against the strings/frets written in the tab PDFs.

For each PDF: take its notes (pitches only), let tab.assign_frets choose strings/frets, and count how often
it matches the published tab. The fingering model is trained on the OTHER PDFs.

    python tools/eval_fingering.py [--weights 0,0.5,1,2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio2sheet import fingering as fg  # noqa: E402
from audio2sheet.score import Event  # noqa: E402
from audio2sheet.tab import assign_frets, get_tuning  # noqa: E402
from tools.build_licks import fingering_corpus  # noqa: E402


def score(cols, model, w, tun, melody_only):
    opens = tun.strings
    evs, refs = [], []
    for k, col in enumerate(cols):
        if melody_only:
            col = [min(col, key=lambda sf: opens[sf[0] - 1] * -1 - sf[1])]   # highest pitch
        evs.append(Event(float(k), 1.0, sorted(opens[s - 1] + f for s, f in col)))
        refs.append({opens[s - 1] + f: (s, f) for s, f in col})
    assign_frets(evs, tun, log=lambda *_: None, fingering=model, w_string=w)
    ok = tot = 0
    for ev, ref in zip(evs, refs):
        for p, sf in zip(ev.pitches, ev.tab or []):
            if p in ref:
                tot += 1
                ok += sf == ref[p]
    return ok, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="0,0.5,1,2")
    ap.add_argument("--chords", action="store_true", help="score whole columns, not only the melody note")
    a = ap.parse_args()
    tun = get_tuning("guitarra", "coimbra")
    corp = fingering_corpus()
    ws = [float(x) for x in a.weights.split(",")]
    print(f"{'tab':40s}" + "".join(f"{'w=' + str(w):>10s}" for w in ws))
    tot_ok = [0] * len(ws)
    tot_n = 0
    for name, cols in corp:
        model = fg.build([c for c in corp if c[0] != name])
        res = [score(cols, model if w else None, w, tun, not a.chords) for w in ws]
        tot_n += res[0][1]
        for i, (ok, n) in enumerate(res):
            tot_ok[i] += ok
        print(f"{name[:40]:40s}" + "".join(f"{ok / max(1, n):10.2f}" for ok, n in res))
    print(f"{'ALL (notes weighted)':40s}" + "".join(f"{ok / max(1, tot_n):10.2f}" for ok in tot_ok))


if __name__ == "__main__":
    main()
