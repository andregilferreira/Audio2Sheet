import numpy as np
import pytest
import soundfile as sf

from audio2sheet.notes import Note
from audio2sheet.score import Event, parse_key, seconds_to_beats

quiet = lambda *_: None


# ---------------------------------------------------------------- tab
def _ev(pitches, onset=0.0):
    return Event(onset, 1.0, list(pitches))


def test_tab_frets_are_valid_and_prefer_open():
    from audio2sheet.tab import TUNINGS, assign_frets

    tun = TUNINGS["guitar"]
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    evs = assign_frets([_ev([p], i) for i, p in enumerate(scale)], tun, log=quiet)
    for ev in evs:
        (s, f), = ev.tab
        assert tun.strings[s - 1] + f == ev.pitches[0]
    positions = [f for ev in evs for _, f in ev.tab if f > 0]
    assert max(positions) - min(positions) <= 3        # whole scale fits one 4-fret hand position


def test_tab_low_e_and_capo():
    from audio2sheet.tab import TUNINGS, assign_frets

    tun = TUNINGS["guitar"]
    assert assign_frets([_ev([40])], tun, log=quiet)[0].tab == [(6, 0)]
    assert assign_frets([_ev([42])], tun, capo=2, log=quiet)[0].tab == [(6, 0)]   # F#2 = open with capo 2


def test_tab_chord_span_and_ascii():
    from audio2sheet.tab import TUNINGS, ascii_tab, assign_frets

    tun = TUNINGS["guitar"]
    evs = assign_frets([_ev([48, 52, 55, 60, 64])], tun, log=quiet)     # open C major chord
    frets = [f for _, f in evs[0].tab if f > 0]
    assert len(evs[0].tab) == 5 and max(frets) - min(frets) <= 3
    txt = ascii_tab(evs, tun)
    assert txt.count("|") >= 12 and "e |" in txt or "e|" in txt


def test_tab_bass_out_of_range_shifted():
    from audio2sheet.tab import TUNINGS, assign_frets

    ev = assign_frets([_ev([20])], TUNINGS["bass"], log=quiet)[0]
    assert ev.pitches == [32] and ev.tab


# ---------------------------------------------------------------- transpose / key
def test_alto_sax_written_pitch():
    from audio2sheet.score import build_score
    from audio2sheet.transpose import to_written

    sc, _ = build_score([Note(0, 0.5, 60)], 120, key_obj=parse_key("C"), single_staff=True, log=quiet)
    w = to_written(sc, "alto-sax", log=quiet)
    assert [n.pitch.nameWithOctave for n in w.recurse().notes] == ["A4"]
    assert w.recurse().getElementsByClass("KeySignature").first().sharps == 3   # C concert -> A major


@pytest.mark.parametrize("text,tonic,mode", [("E minor", "E", "minor"), ("Bb", "B-", "major"),
                                             ("F#m", "F#", "minor"), ("eb major", "E-", "major")])
def test_parse_key(text, tonic, mode):
    k = parse_key(text)
    assert (k.tonic.name, k.mode) == (tonic, mode)


# ---------------------------------------------------------------- simplify
def test_simplify():
    from audio2sheet.simplify import simplify

    to_b = seconds_to_beats(120)   # 16th = 0.125 s
    notes = [Note(0.0, 0.5, 60), Note(0.5, 0.56, 62),          # short blip dropped
             Note(1.0, 1.4, 64), Note(1.45, 2.0, 64)]          # repeat with tiny gap merged
    out = simplify(notes, to_b, log=quiet)
    assert [(n.pitch, n.start, n.end) for n in out] == [(60, 0.0, 0.5), (64, 1.0, 2.0)]


# ---------------------------------------------------------------- render / compare
def test_render_and_compare(tmp_path):
    from audio2sheet.notes import write_midi
    from audio2sheet.render import SR, compare_wav, render_midi

    midi = write_midi([Note(0, 0.5, 69), Note(0.5, 1.0, 72)], tmp_path / "x.mid")
    orig = tmp_path / "orig.wav"
    sf.write(str(orig), np.zeros(SR * 3, dtype=np.float32), SR)
    r = render_midi(midi, tmp_path / "r.wav", log=quiet)
    c = compare_wav(orig, r, tmp_path / "c.wav")
    data, sr = sf.read(str(c))
    assert sr == SR and data.shape[1] == 2 and len(data) == SR * 3
    assert np.abs(data[:, 0]).max() == 0 and np.abs(data[:, 1]).max() > 0.5


# ---------------------------------------------------------------- lyrics
LRC = "[00:01.00] Hello there\n[00:03.00] Wonderful day\n"


def test_lyrics_alignment(monkeypatch):
    from audio2sheet import lyrics

    monkeypatch.setattr(lyrics, "fetch", lambda q, d=None: lyrics.parse_lrc(LRC))
    melody = [Note(1.0 + 0.4 * i, 1.3 + 0.4 * i, 60 + i) for i in range(4)] + \
             [Note(3.0 + 0.4 * i, 3.3 + 0.4 * i, 65) for i in range(4)]
    assert lyrics.add_lyrics(melody, "A - B", log=quiet)
    texts = [n.lyric[0] if n.lyric else None for n in melody]
    # line 1 "Hel-lo there" -> 3 syllables over notes 0-3; line 2 "Won-der-ful day" -> 4 syllables over notes 4-7
    assert texts[:4] == ["Hel", "lo", None, "there"] or texts[:4] == ["Hel", None, "lo", "there"]
    assert texts[4:] == ["Won", "der", "ful", "day"]
    assert melody[0].lyric[1] == "begin" and melody[1].lyric[1] in ("end", "begin")


def test_lyrics_failure_is_graceful(monkeypatch):
    from audio2sheet import lyrics

    def boom(*a, **k):
        raise ConnectionError("offline")
    monkeypatch.setattr(lyrics, "fetch", boom)
    melody = [Note(0, 1, 60)]
    assert lyrics.add_lyrics(melody, "x", log=quiet) is False and melody[0].lyric is None


def test_split_artist_title():
    from audio2sheet.lyrics import split_artist_title

    assert split_artist_title("Adele - Hello (Official Video)") == ("Adele", "Hello")


# ---------------------------------------------------------------- end-to-end with all notation options
def test_full_options(tmp_path):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from make_melody import write
    from music21 import converter

    from audio2sheet.options import Options
    from audio2sheet.pipeline import run

    wav = write(tmp_path / "m.wav")
    opts = Options(input=wav, out=tmp_path / "o", mono=True, bpm=120, key="C major", chords=True, lead_sheet=True,
                   tab="guitar", capo=0, render=True, compare=True, pdf=False)
    res = run(opts, log=quiet)
    for k in ("midi", "musicxml", "tab", "render", "compare"):
        assert res[k].exists(), k
    xml = res["musicxml"].read_text(encoding="utf-8")
    assert "<harmony" in xml and "<staff-tuning" in xml and "<fret>" in xml
    s = converter.parse(str(res["musicxml"]))
    assert len(s.parts) == 2
    assert "e |" in res["tab"].read_text() or "e|" in res["tab"].read_text()


def test_parts_padded_to_same_length(tmp_path):
    """MuseScore rejects a score whose parts have different measure counts ("Incomplete measure")."""
    import re

    from music21 import note, stream

    from audio2sheet.score import write_musicxml

    sc = stream.Score()
    for bars in (3, 2):
        p = stream.Part()
        for _ in range(bars):
            p.append(note.Note("C4", quarterLength=4))
        sc.insert(0, p)
    sc = sc.makeNotation()
    xml = write_musicxml(sc, tmp_path / "pad.musicxml").read_text(encoding="utf-8")
    parts = re.findall(r"<part id=.*?</part>", xml, re.S)
    assert [len(re.findall(r"<measure ", p)) for p in parts] == [3, 3]
    assert xml.count("light-heavy") == 2      # one final barline per part, at the end


def test_spelling_in_minor_keys():
    """No stray natural signs; the leading tone stays sharp in a flat minor key (C#, not Db, in D minor)."""
    from audio2sheet.score import build_score

    melody = [65, 65, 64, 62, 61, 62, 70, 69]          # F F E D C# D Bb A
    notes = [Note(start=i * 0.5, end=i * 0.5 + 0.45, pitch=p) for i, p in enumerate(melody)]
    sc, _ = build_score(notes, 120, key_obj=parse_key("D minor"), log=lambda *a: None)
    shown = [(n.pitch.name, bool(n.pitch.accidental and n.pitch.accidental.displayStatus))
             for n in sc.recurse().notes]
    assert ("C#", True) in shown
    assert not any(name in ("F", "E", "D", "A") and disp for name, disp in shown)
