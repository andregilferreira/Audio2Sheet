"""Grid-search transcription settings against a reference melody (see tools/eval_tab.py).

    python tools/tune_fado.py REF.json AUDIO.wav [--start S --end S] [--work DIR]

Caches Demucs stems and basic-pitch model outputs in --work, so reruns only redo the cheap parts.
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audio2sheet import audio, guitarra as gt  # noqa: E402
from audio2sheet.notes import Note, sort_notes  # noqa: E402
from tools.eval_tab import EVAL_DIR, align, load_reference  # noqa: E402

FPS = 22050 / 256  # basic-pitch frames per second


def stems(mix: Path, work: Path) -> dict:
    out = {"mix": mix}
    want = [work / f"stem_{s}.wav" for s in ("guitar", "other", "piano", "vocals", "bass", "drums")]
    if not all(p.exists() for p in want):
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model = get_model("htdemucs_6s"); model.eval()
        y, sr = audio.load(mix, sr=model.samplerate, mono=False)
        y = np.stack([y, y]) if y.ndim == 1 else y
        wav = torch.tensor(y[:2], dtype=torch.float32)
        ref = wav.mean(0); mean, std = ref.mean(), ref.std() + 1e-8
        with torch.no_grad():
            src = apply_model(model, ((wav - mean) / std)[None], device="cpu", split=True, overlap=0.25,
                              progress=False)[0] * std + mean
        for name, s in zip(model.sources, src):
            audio.save(work / f"stem_{name}.wav", s.cpu().numpy(), model.samplerate)
    for s in ("guitar", "other"):
        out[s] = work / f"stem_{s}.wav"
    g, sr = audio.load(out["guitar"], sr=None, mono=False)
    o, _ = audio.load(out["other"], sr=None, mono=False)
    out["guitar+other"] = audio.save(work / "stem_guitar+other.wav", g + o, sr)
    return out


def model_output(wav: Path, work: Path) -> dict:
    cache = work / f"bp_{wav.stem}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import Model, run_inference

    out = run_inference(str(wav), Model(build_icassp_2022_model_path(FilenameSuffix.onnx)))
    cache.write_bytes(pickle.dumps(out))
    return out


def notes_from(out: dict, onset: float, frame: float, min_ms: float) -> list:
    from basic_pitch.note_creation import model_output_to_notes

    _, ev = model_output_to_notes(out, onset, frame, min_note_len=max(1, int(round(min_ms / 1000 * FPS))),
                                  include_pitch_bends=False)
    return sort_notes(Note(float(s), float(e), int(p), int(round(80 + 47 * min(1.0, float(a))))) for s, e, p, a, *_ in ev if e - s >= min_ms / 1000 * 0.9)


def melody(notes, split, bridge, window, tremolo):
    notes = gt.merge_octave_duplicates(notes)
    notes = gt.split_voice(notes, gt.note_to_midi(split), window=window, bridge=bridge) if split else \
        gt.split_voice(notes, 0, window=window)
    notes = gt.fix_octave_jumps(notes)
    if tremolo:
        notes = gt.merge_tremolo(notes, 8.0)
    return notes


def score(ref, opt, seq):
    ops = align(ref, opt, seq)
    req = sum(1 for o in opt if not o)
    ok = sum(1 for k, r, _ in ops if k == "ok" and not opt[r])
    wrong = sum(1 for k, r, _ in ops if k in ("wrong", "octave") and not opt[r])
    extra = sum(1 for k, *_ in ops if k == "extra")
    # F-like score: recall, penalise extra/wrong inside the aligned region
    prec = ok / max(1, ok + wrong + extra)
    rec = ok / req
    return 2 * prec * rec / max(1e-9, prec + rec), rec, prec


CURRENT = dict(src="guitar+other", onset=0.5, frame=0.3, min_ms=128, split="E4")


def main_all():
    """Score a grid of settings on every song that has both a reference and cached model outputs."""
    from tools.eval_tab import align_auto, is_auto

    root = Path(__file__).resolve().parent.parent
    songs = []
    for ref_path in sorted((root / "tabs/reference").glob("*.json")):
        work = EVAL_DIR / ref_path.stem / "tune"
        if ref_path.stem in ("songs", "balada89_intro") or not (work / "bp_stem_guitar+other.pkl").exists():
            continue
        ref, opt, _ = load_reference(ref_path)
        outs = {k: pickle.loads((work / f"bp_{v}.pkl").read_bytes())
                for k, v in (("mix", ref_path.stem), ("guitar", "stem_guitar"), ("other", "stem_other"),
                             ("guitar+other", "stem_guitar+other")) if (work / f"bp_{v}.pkl").exists()}
        # fix the transposition once per song, using the current settings
        seq = [n.pitch for n in melody(notes_from(outs["guitar+other"], 0.5, 0.3, 128), "E4", 0.15, 0.05, True)]
        _, shift, _ = align_auto(ref, opt, seq, is_auto(ref_path))
        songs.append((ref_path.stem, [p + shift for p in ref], opt, outs))
        print(f"{ref_path.stem}: shift {shift:+d}, {sum(not o for o in opt)} melody notes", flush=True)

    grid = dict(src=["guitar", "guitar+other", "mix"], onset=[0.4, 0.5, 0.6], frame=[0.3],
                min_ms=[70, 128], split=["E4", "D4", "C4"])
    results = []
    for v in itertools.product(*grid.values()):
        p = dict(zip(grid, v))
        per = []
        for name, ref, opt, outs in songs:
            if p["src"] not in outs:
                continue
            mel = melody(notes_from(outs[p["src"]], p["onset"], p["frame"], p["min_ms"]), p["split"], 0.15, 0.05, True)
            per.append((name, *score(ref, opt, [n.pitch for n in mel])))
        f = sum(x[1] for x in per) / len(per)
        results.append((f, p, per))
    results.sort(key=lambda x: -x[0])
    cur = next(r for r in results if r[1] == CURRENT)

    def show(tag, r):
        f, p, per = r
        print(f"{tag} mean F={f:.3f}  {p}")
        print("     " + "  ".join(f"{n[:14]}={F:.2f}/{rec:.2f}" for n, F, rec, _ in per))

    show("CURRENT", cur)
    for i, r in enumerate(results[:8]):
        show(f"#{i + 1:<6}", r)
    for key in grid:
        print(f"best mean F by {key}: " + ", ".join(
            f"{val}={max(r[0] for r in results if r[1][key] == val):.3f}" for val in grid[key]))


def main():
    if "--all" in sys.argv:
        return main_all()
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("audio")
    ap.add_argument("--start", type=float); ap.add_argument("--end", type=float)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    work = Path(a.work or Path(a.audio).with_suffix("")).resolve(); work.mkdir(parents=True, exist_ok=True)
    mix = Path(a.audio)
    if a.start is not None or a.end is not None:
        y, sr = audio.load(mix, sr=None, mono=False, start=a.start, end=a.end)
        mix = audio.save(work / "section.wav", y, sr)
    ref, opt, _ = load_reference(Path(a.ref))
    inputs = stems(mix, work)
    outs = {k: model_output(v, work) for k, v in inputs.items()}

    grid = dict(src=list(outs), onset=[0.3, 0.4, 0.5, 0.6], frame=[0.2, 0.3], min_ms=[40, 70, 128],
                split=["E4", "D4", "C#4", "B3"], bridge=[0.15, 0.3], window=[0.05], tremolo=[True, False])
    rows = []
    cache = {}
    for v in itertools.product(*grid.values()):
        p = dict(zip(grid, v))
        key = (p["src"], p["onset"], p["frame"], p["min_ms"])
        if key not in cache:
            cache[key] = notes_from(outs[p["src"]], p["onset"], p["frame"], p["min_ms"])
        mel = melody(cache[key], p["split"], p["bridge"], p["window"], p["tremolo"])
        f, r, pr = score(ref, opt, [n.pitch for n in mel])
        rows.append((f, r, pr, p))
    rows.sort(key=lambda x: -x[0])
    base = next(x for x in rows if x[3] == dict(src="guitar", onset=0.5, frame=0.3, min_ms=128, split="E4",
                                               bridge=0.15, window=0.05, tremolo=True))
    print(f"current profile: F={base[0]:.3f} recall={base[1]:.3f} precision={base[2]:.3f}")
    for f, r, pr, p in rows[:15]:
        print(f"F={f:.3f} recall={r:.3f} precision={pr:.3f}  {p}")
    by_src = {}
    for f, r, pr, p in rows:
        by_src.setdefault(p["src"], (f, r, pr, p))
    print("\nbest per input:")
    for s, (f, r, pr, p) in by_src.items():
        print(f"  {s:13s} F={f:.3f} recall={r:.3f}  {p}")


if __name__ == "__main__":
    main()
