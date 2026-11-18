import time

import pytest

import audio2sheet  # noqa: F401
from audio2sheet import progress
from audio2sheet.options import Options
from audio2sheet.pipeline import _plan, run

from make_melody import write


@pytest.fixture(autouse=True)
def isolated_timings(tmp_path, monkeypatch):
    monkeypatch.setattr(progress, "TIMINGS", tmp_path / "timings.json")


def test_tracker_fraction_eta_and_steps():
    seen = []
    t = progress.Tracker(["a", "separate", "b"], 60, callback=seen.append, tick=0)
    t.start()
    t.step("a", "doing a")
    t.note("a done")
    t.step("separate", "sep")
    t.update(0.5, "chunk 2 of 4")
    mid = seen[-1]
    assert 0 < mid.fraction < 1 and mid.eta is not None and mid.step == "separate"
    assert mid.message == "chunk 2 of 4"
    t.step("b")
    t.finish(ok=True)
    last = seen[-1]
    assert last.finished and last.fraction == 1.0 and last.eta == 0
    assert [d[0] for d in last.done] == [progress.LABELS.get("a", "a"), progress.LABELS["separate"], "b"]
    assert last.done[0][1] == "a done"
    assert progress.TIMINGS.exists()       # learned speed factors saved


def test_fraction_never_goes_backwards_within_a_run():
    seen = []
    t = progress.Tracker(["download", "transcribe", "score"], 30, callback=seen.append, tick=0)
    t.start()
    for k in ("download", "transcribe", "score"):
        t.step(k)
        time.sleep(0.01)
    t.finish(ok=False)
    fr = [s.fraction for s in seen]
    assert all(b >= a - 1e-9 for a, b in zip(fr, fr[1:]))


def test_fmt_time():
    assert progress.fmt_time(None) == "?"
    assert progress.fmt_time(42) == "42s"
    assert progress.fmt_time(125) == "2:05"


def test_plan_follows_options():
    assert _plan(Options(input="x.wav", pdf=False)) == ["transcribe", "tempo", "score"]
    p = _plan(Options(url="u", start=10, end=40, stem="guitar+other", split_pitch="E4", tab="guitarra",
                      pdf=False, compare=True))
    assert p == ["download", "section", "separate", "transcribe", "cleanup", "tempo", "score", "tab",
                 "render", "compare"]


def test_pipeline_reports_progress(tmp_path):
    wav = write(tmp_path / "m.wav")
    seen = []
    run(Options(input=wav, out=tmp_path / "out", mono=True, bpm=120, pdf=False), log=lambda *_: None,
        progress=seen.append)
    assert seen[-1].finished and seen[-1].fraction == 1.0
    labels = [d[0] for d in seen[-1].done]
    assert labels == [progress.LABELS[k] for k in ("transcribe", "tempo", "score")]
    assert any("notes found" in d[1] for d in seen[-1].done)
    assert all(s.message for s in seen if not s.finished)
