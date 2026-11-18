from pathlib import Path

import pytest

import audio2sheet  # noqa: F401
from audio2sheet.options import Options
from audio2sheet.pipeline import run

from make_melody import MELODY, BPM, write

EXPECTED = [n.replace("4", "") for n in MELODY]


def _pitch_names(xml: Path):
    from music21 import converter

    s = converter.parse(str(xml))
    names = []
    for el in s.recurse().notes:
        if el.tie is not None and el.tie.type in ("stop", "continue"):
            continue  # continuation of a note tied across a barline
        p = max(el.pitches, key=lambda p: p.ps) if el.isChord else el.pitch
        names.append(p.name)
    return names, s.analyze("key")


@pytest.fixture(scope="module")
def melody_wav(tmp_path_factory):
    return write(tmp_path_factory.mktemp("audio") / "melody.wav")


@pytest.mark.parametrize("mono", [True, False], ids=["pyin", "basic-pitch"])
def test_melody_roundtrip(melody_wav, tmp_path, mono):
    res = run(Options(input=melody_wav, out=tmp_path, mono=mono, bpm=BPM, pdf=False), log=lambda *_: None)
    assert res["midi"].exists() and res["musicxml"].exists()
    names, k = _pitch_names(res["musicxml"])
    assert names == EXPECTED, names
    assert k.tonic.name == "C" and k.mode == "major"


def test_tempo_estimate(melody_wav):
    from audio2sheet.score import estimate_tempo

    assert abs(estimate_tempo(melody_wav) - BPM) <= 12
