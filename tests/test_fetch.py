import pytest

from audio2sheet import fetch
from audio2sheet.fetch import FetchError, SearchResult, choose, format_results


class FakeYDL:
    def __init__(self, info=None, exc=None):
        self.info, self.exc = info, exc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, *a, **k):
        if self.exc:
            raise self.exc
        return self.info


ENTRIES = [
    {"title": "Song A", "channel": "Chan 1", "duration": 215, "url": "https://youtu.be/a"},
    {"title": "Song B", "uploader": "Chan 2", "duration": 61.0, "id": "b"},
]


def test_search_parses_and_formats(monkeypatch):
    monkeypatch.setattr(fetch, "_ydl", lambda opts: FakeYDL({"entries": ENTRIES}))
    res = fetch.search("x")
    assert [r.title for r in res] == ["Song A", "Song B"]
    assert res[1].channel == "Chan 2" and res[1].duration_str == "1:01"
    text = format_results(res)
    assert "1. Song A  |  Chan 1  |  3:35" in text


def test_no_results(monkeypatch):
    monkeypatch.setattr(fetch, "_ydl", lambda opts: FakeYDL({"entries": []}))
    with pytest.raises(FetchError, match="no YouTube results"):
        fetch.search("nothing")


def test_outdated_hint(monkeypatch):
    monkeypatch.setattr(fetch, "_ydl", lambda opts: FakeYDL(exc=Exception("ERROR: Unable to extract nsig function")))
    with pytest.raises(FetchError, match="pip install -U yt-dlp"):
        fetch.search("x")


def test_choose():
    rs = [SearchResult(str(i), "c", 1, f"u{i}") for i in range(5)]
    assert choose(rs, auto=True) is rs[0]
    assert choose(rs, ask=lambda _: "") is rs[0]
    assert choose(rs, ask=lambda _: "3") is rs[2]
    answers = iter(["9", "x", "5"])
    assert choose(rs, ask=lambda _: next(answers)) is rs[4]


def test_section_validation(tmp_path):
    from audio2sheet.options import Options
    from audio2sheet.pipeline import run

    with pytest.raises(ValueError, match="--end"):
        run(Options(input=tmp_path / "x.wav", start=10, end=5))
