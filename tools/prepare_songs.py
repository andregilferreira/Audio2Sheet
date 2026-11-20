"""Download each recording in tabs/reference/songs.json and cache Demucs stems + basic-pitch outputs
under EVAL_DIR/<slug>/tune (%LOCALAPPDATA%\Audio2Sheet\eval, outside OneDrive), so tools/tune_fado.py runs fast afterwards.

    python tools/prepare_songs.py [--only SUBSTRING]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio2sheet.fetch import download_wav  # noqa: E402
from tools.eval_tab import EVAL_DIR  # noqa: E402
from tools.tune_fado import model_output, stems  # noqa: E402


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", Path(name).stem).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--max-seconds", type=float, default=150,
                    help="only the start of each recording (the references cover the opening); 0 = all")
    a = ap.parse_args()
    songs = {k: v for k, v in json.loads((ROOT / "tabs/reference/songs.json").read_text(encoding="utf-8")).items()
             if not k.startswith("_") and any(o.strip().lower() in k.lower() for o in a.only.split(","))}
    for pdf, url in songs.items():
        s = slug(pdf)
        work = EVAL_DIR / s / "tune"
        work.mkdir(parents=True, exist_ok=True)
        try:
            wav = work.parent / f"{s}.wav"
            if not wav.exists():
                tmp = download_wav(url, work.parent, name=s, log=lambda *_: None)
                if Path(tmp) != wav:
                    Path(tmp).replace(wav)
            src = wav
            if a.max_seconds:
                from audio2sheet import audio
                src = work.parent / f"{s}_head.wav"
                if not src.exists():
                    y, sr = audio.load(wav, sr=None, mono=False, end=a.max_seconds)
                    audio.save(src, y, sr)
            inputs = stems(src, work)
            for k, v in inputs.items():
                model_output(v, work)
            print(f"OK   {s}", flush=True)
        except Exception as e:  # keep going with the other songs
            print(f"FAIL {s}: {e}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
