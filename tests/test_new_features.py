"""Lick model + melody tracker, sheet <-> tab conversion, artist top tracks (network mocked)."""
from pathlib import Path

import pytest

from audio2sheet.notes import Note

quiet = lambda *_: None


# ---------------------------------------------------------------- lick model
def test_lick_model_learns_patterns():
    from audio2sheet import licks

    m = licks.build([("a", [62, 63, 62, 63, 62, 63, 62, 60, 58, 57])] * 3)
    # a trill (+1 -1 +1 ...) is far more likely than a random leap after the same context
    assert m.prob((1, -1), 1) > 5 * m.prob((1, -1), 7)
    assert abs(sum(m.prob((1, -1), i) for i in range(-12, 13)) - 1.0) < 1e-6
    m2 = licks.LickModel.from_json(m.to_json())
    assert m2.prob((1, -1), 1) == pytest.approx(m.prob((1, -1), 1))


def test_track_melody_keeps_low_melody_drops_viola():
    """Melody dipping to A3 (below the old E4 split) must stay; quiet low viola chords must go."""
    from audio2sheet.guitarra import split_voice, track_melody

    mel = [67, 65, 63, 62, 60, 58, 57, 58, 60, 62]          # G4 down to A3 and back up
    notes = []
    for i, p in enumerate(mel):
        t = i * 0.4
        notes.append(Note(t, t + 0.35, p, 120))
        notes += [Note(t + 0.2, t + 0.38, 43, 85), Note(t + 0.2, t + 0.38, 50, 85)]   # viola off-beat (G2, D3)
    got = [n.pitch for n in track_melody(notes)]
    assert got == mel
    old = [n.pitch for n in split_voice(notes, 64)]
    assert len(old) < len(mel)                                # the old fixed split lost the low part


# ---------------------------------------------------------------- tab -> sheet
INTERNET_TAB = """Some song - intro
Capo 2

e|-----0-----3---|-0-------------|
B|---1---1-------|-------3---1---|
G|-0-------------|---------------|
D|---------------|---------------|
A|-3-------------|---------------|
E|---------------|---------------|
"""


def test_parse_internet_tab():
    from audio2sheet.convert import parse_ascii_tab

    tr = parse_ascii_tab(INTERNET_TAB)
    assert tr.tuning_key == "guitar" and tr.capo == 2 and tr.title == "Some song - intro"
    first = tr.events[0]
    assert first.onset == 0 and first.pitches == [48 + 2, 55 + 2]   # C3 + G3 (A string 3, G string open) + capo
    assert [e.onset for e in tr.events[:4]] == [0.0, 0.5, 1.0, 1.5]
    assert tr.events[5].onset == 4.0                                 # second bar starts at beat 4


def test_tab_sheet_tab_roundtrip(tmp_path):
    from audio2sheet.convert import read_tab, sheet_to_tab, tab_to_sheet
    from audio2sheet.score import Event
    from audio2sheet.tab import ascii_tab, assign_frets, get_tuning

    tun = get_tuning("guitarra", "coimbra")
    evs = [Event(i * 0.5, 0.5, [p]) for i, p in enumerate([69, 71, 72, 74, 76, 74, 72, 71, 69, 67, 65, 64])]
    evs.append(Event(6.0, 2.0, [57, 64, 69]))
    src = tmp_path / "t.txt"
    src.write_text(ascii_tab(assign_frets(evs, tun, log=quiet), tun, title="Test"), encoding="utf-8")

    res = tab_to_sheet(src, tmp_path / "a", pdf=False, log=quiet)
    assert res["musicxml"].exists() and res["midi"].exists()
    back = sheet_to_tab(res["musicxml"], tmp_path / "b", "guitarra", "coimbra", pdf=False, log=quiet)
    tr = read_tab(back["tab"])
    assert tr.tuning_key == "guitarra-coimbra"
    assert [(e.onset, e.pitches) for e in tr.events] == [(e.onset, e.pitches) for e in evs]


def test_sheet_to_tab_from_midi(tmp_path):
    from audio2sheet.convert import read_tab, sheet_to_tab
    from audio2sheet.notes import write_midi

    notes = [Note(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate([40, 45, 50, 55, 59, 64])]   # open strings
    mid = write_midi(notes, tmp_path / "s.mid", bpm=120)
    res = sheet_to_tab(mid, tmp_path / "o", "guitar", pdf=False, log=quiet)
    tr = read_tab(res["tab"])
    assert [e.pitches[0] for e in tr.events] == [40, 45, 50, 55, 59, 64]
    assert all(f == 0 for e in tr.events for _, f in e.tab)


# ---------------------------------------------------------------- artist top tracks
def test_artist_top_tracks_deezer(monkeypatch):
    from audio2sheet import artists

    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    pages = {
        "search/artist": {"data": [{"id": 7, "name": "Carlos Paredes Tribute", "nb_fan": 900},
                                   {"id": 1, "name": "Carlos Paredes", "nb_fan": 5000}]},
        "artist/1/top": {"data": [
            {"title": "Danca", "rank": 90, "duration": 146, "album": {"title": "A"}},
            {"title": "Cancao Verdes Anos", "rank": 250, "duration": 184, "album": {"title": "B"}},
            {"title": "Cancao Verdes Anos (Remastered)", "rank": 40, "duration": 184, "album": {"title": "C"}},
        ] + [{"title": f"T{i}", "rank": i, "duration": 100, "album": {"title": "X"}} for i in range(20)]},
    }
    monkeypatch.setattr(artists, "_get", lambda url, **kw: next(v for k, v in pages.items() if url.endswith(k)))
    name, tracks = artists.top_tracks("carlos paredes")
    assert name == "Carlos Paredes"
    assert len(tracks) == 10
    assert [t.title for t in tracks[:2]] == ["Cancao Verdes Anos", "Danca"]     # by popularity, remaster deduped
    assert tracks[0].query == "Carlos Paredes - Cancao Verdes Anos"


def test_fill_gaps_only_fills_long_holes():
    from audio2sheet.guitarra import fill_gaps

    base = [Note(0, 0.4, 69), Note(0.5, 0.9, 71), Note(4.0, 4.4, 72)]          # hole from 0.9 s to 4.0 s
    extra = [Note(0.5, 0.9, 59), Note(1.5, 1.9, 60), Note(2.5, 2.9, 62), Note(4.0, 4.4, 60)]
    got = [(n.start, n.pitch) for n in fill_gaps(base, extra, min_gap=1.0)]
    assert got == [(0, 69), (0.5, 71), (1.5, 60), (2.5, 62), (4.0, 72)]
    assert len(fill_gaps(base, extra, min_gap=5.0)) == 3                          # no hole that long


def test_profile_uses_fill_and_explicit_split_keeps_it():
    import transcribe

    p = transcribe.build_parser()
    o = transcribe.options_from_args(p.parse_args(["x.wav", "--profile", "fado-coimbra"]))
    assert (o.melody, o.split_pitch, o.licks) == ("fill", "E4", True)
    o = transcribe.options_from_args(p.parse_args(["x.wav", "--profile", "fado-coimbra", "--split-pitch", "D4",
                                                   "--no-licks"]))
    assert (o.melody, o.split_pitch, o.licks) == ("fill", "D4", False)
    o = transcribe.options_from_args(p.parse_args(["x.wav", "--split-pitch", "D4"]))
    assert (o.melody, o.split_pitch) == (None, "D4")          # no profile: plain split, as before


def test_fingering_model_prefers_tab_strings():
    """D5-C5-Bb4 in Coimbra tuning: plain assignment uses the 1st course (5-3-1); real tabs (Verdes Anos)
    play it on the 2nd course (7-5-3). The learned prior must follow the tabs."""
    from audio2sheet import fingering as fg
    from audio2sheet.score import Event
    from audio2sheet.tab import assign_frets, get_tuning

    tun = get_tuning("guitarra", "coimbra")
    m = fg.build([("t", [[(2, 7)], [(2, 5)], [(2, 3)], [(2, 2)], [(1, 0)], [(2, 0)]] * 5)])
    evs = lambda: [Event(i * 0.5, 0.5, [p]) for i, p in enumerate([74, 72, 70, 74])]
    plain = assign_frets(evs(), tun, log=quiet, fingering=None)
    learned = assign_frets(evs(), tun, log=quiet, fingering=m)
    assert plain[0].tab == [(1, 5)]
    assert [e.tab[0] for e in learned] == [(2, 7), (2, 5), (2, 3), (2, 7)]
    assert fg.fits(tun.strings) and not fg.fits(get_tuning("guitar").strings)
    assert fg.FingeringModel.from_json(m.to_json()).counts == m.counts
