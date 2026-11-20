"""Leave-one-out evaluation of the guitarra melody extraction against tabs/reference.

For every reference song with cached basic-pitch outputs (tools/prepare_songs.py), compare:
  split  - the old method: keep the top voice above a fixed split pitch (E4)
  track  - guitarra.track_melody without the lick model
  licks  - track_melody + lick model trained on every tab EXCEPT this song's (no peeking)

    python tools/eval_melody.py            # table of F / recall / precision per song
    python tools/eval_melody.py --tune     # small grid search of TrackParams (leave-one-out)
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio2sheet import guitarra as gt, licks  # noqa: E402
from tools.build_licks import corpus  # noqa: E402
from tools.eval_tab import EVAL_DIR, align_auto, is_auto, load_reference  # noqa: E402
from tools.tune_fado import notes_from, score  # noqa: E402

SKIP = {"songs", "balada89_intro"}      # balada89_intro duplicates balada_de_despedida_de_89


def load_songs(src: str = "guitar+other"):
    songs = []
    for ref_path in sorted((ROOT / "tabs/reference").glob("*.json")):
        work = EVAL_DIR / ref_path.stem / "tune"
        bp = work / f"bp_stem_{src}.pkl" if src != "mix" else next(iter(sorted(work.glob(f"bp_{ref_path.stem}*.pkl"))), work / "none")
        if ref_path.stem in SKIP or not bp.exists():
            continue
        ref, opt, _ = load_reference(ref_path)
        pdf = Path(json.loads(ref_path.read_text(encoding="utf-8"))["source"].split(" (")[0].split(",")[0]).name
        notes = notes_from(pickle.loads(bp.read_bytes()), 0.5, 0.3, 128)
        songs.append(dict(name=ref_path.stem, ref=ref, opt=opt, auto=is_auto(ref_path), pdf=pdf, notes=notes))
    return songs


def melody(notes, method: str, model=None, params=None, tremolo=True):
    ns = gt.merge_octave_duplicates(notes)
    if method == "split":
        ns = gt.split_voice(ns, gt.note_to_midi("E4"))
    elif method.startswith("fill"):            # "fill:1.0" / "fill+licks:1.0": split + tracker in the holes
        kind, gap = method.split(":")
        tracked = gt.track_melody(ns, model if "licks" in kind else None, params)
        ns = gt.fill_gaps(gt.split_voice(ns, gt.note_to_midi("E4")), tracked, float(gap))
    else:
        ns = gt.track_melody(ns, model if method == "licks" else None, params)
    ns = gt.fix_octave_jumps(ns)
    return gt.merge_tremolo(ns, 8.0) if tremolo else ns


def loo_models(songs, corp):
    return {s["name"]: licks.build([(n, p) for n, p in corp if n != s["pdf"]]) for s in songs}


def fix_shifts(songs):
    """The transposition between tab and recording is a property of the song: find it once."""
    for s in songs:
        best = None
        for method in ("split", "track"):
            seq = [n.pitch for n in melody(s["notes"], method)]
            ops, shift, r = align_auto(s["ref"], s["opt"], seq, s["auto"])
            ok = sum(1 for k, i, _ in ops if k == "ok")
            if best is None or ok > best[0]:
                best = (ok, r)
        s["ref_t"] = best[1]


def evaluate(songs, models, method, params=None):
    rows = []
    for s in songs:
        seq = [n.pitch for n in melody(s["notes"], method, models.get(s["name"]), params)]
        rows.append((s["name"], *score(s["ref_t"], s["opt"], seq)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--src", default="guitar+other")
    ap.add_argument("--methods", default="split,track,licks,fill+licks:1.0",
                    help="comma list: split, track, licks, fill:<gap s>, fill+licks:<gap s>")
    a = ap.parse_args()
    songs = load_songs(a.src)
    if not songs:
        sys.exit(f"no cached songs in {EVAL_DIR}: run tools/prepare_songs.py first")
    corp = corpus(ROOT / "tabs")
    models = loo_models(songs, corp)
    fix_shifts(songs)
    print(f"{len(songs)} songs, lick corpus {len(corp)} tabs / {sum(len(p) for _, p in corp)} notes\n")

    if not a.tune:
        methods = a.methods.split(",")
        table = {m: evaluate(songs, models, m) for m in methods}
        print(f"{'song':32s}" + "".join(f"{m[:18]:>20s}" for m in table))
        for i, s in enumerate(songs):
            print(f"{s['name'][:32]:32s}" + "".join(f"   F={r[i][1]:.2f} R={r[i][2]:.2f}" for r in table.values()))
        print(f"{'MEAN':32s}" + "".join(f"   F={sum(x[1] for x in r) / len(r):.2f} R={sum(x[2] for x in r) / len(r):.2f}"
                                       for r in table.values()))
        return

    # coordinate descent over the main weights (a full grid would take hours)
    space = dict(below=[None, 4, 7, 10, 13], w_low=[0.05, 0.15, 0.3, 0.6], w_dur=[0.0, 0.25, 0.5],
                 w_vel=[0.0, 1.0, 2.0], w_top=[0.3, 0.6, 1.0, 1.5], bias=[0.25, 0.5, 1.0, 1.5],
                 w_lick=[0.0, 0.25, 0.5, 1.0], w_leap=[0.1, 0.25, 0.5])
    cur = gt.TrackParams()
    mean = lambda rows: sum(r[1] for r in rows) / len(rows)
    best_rows = evaluate(songs, models, "licks", cur)
    best = mean(best_rows)
    print(f"start F={best:.3f}", flush=True)
    for rnd in range(2):
        improved = False
        for k, vals in space.items():
            for v in vals:
                if getattr(cur, k) == v:
                    continue
                cand = replace(cur, **{k: v})
                rows = evaluate(songs, models, "licks", cand)
                if mean(rows) > best + 1e-4:
                    best, best_rows, cur, improved = mean(rows), rows, cand, True
                    print(f"  {k}={v}: F={best:.3f}", flush=True)
        if not improved:
            break
    print(f"\nbest F={best:.3f}  " + "  ".join(f"{r[0][:12]}={r[1]:.2f}" for r in best_rows))
    print({k: getattr(cur, k) for k in space})


if __name__ == "__main__":
    main()
