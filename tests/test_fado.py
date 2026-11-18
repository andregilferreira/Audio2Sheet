import numpy as np
import pytest

from audio2sheet.notes import Note

quiet = lambda *_: None

SPOTIFY_PAGE = """<!DOCTYPE html><html><head>
<title>Balada da Despedida - song and lyrics by Fernando Machado Soares | Spotify</title>
<meta property="og:title" content="Balada da Despedida"/>
<meta property="og:description" content="Fernando Machado Soares · Fados de Coimbra · Song · 1994"/>
</head><body></body></html>"""

OG_ONLY_PAGE = """<html><head><title>Spotify</title>
<meta property="og:title" content="Samaritana"/>
<meta property="og:description" content="Augusto Camacho Vieira &amp; Friends · Coimbra · Song · 2001"/>
</head></html>"""


# ---------------------------------------------------------------- spotify
def test_spotify_track_id():
    from audio2sheet.spotify import track_id

    assert track_id("https://open.spotify.com/intl-pt/track/4uLU6hMCjMI75M1A2tKUQC?si=abc") == "4uLU6hMCjMI75M1A2tKUQC"
    assert track_id("spotify:track:4uLU6hMCjMI75M1A2tKUQC") == "4uLU6hMCjMI75M1A2tKUQC"
    assert track_id("Balada da Despedida") is None


def test_spotify_page_parsing():
    from audio2sheet.spotify import parse_track_page

    assert parse_track_page(SPOTIFY_PAGE) == ("Fernando Machado Soares", "Balada da Despedida")
    assert parse_track_page(OG_ONLY_PAGE) == ("Augusto Camacho Vieira & Friends", "Samaritana")


def test_spotify_plain_name_needs_no_network():
    from audio2sheet.spotify import resolve

    assert resolve("Fado Hilário", log=quiet) == "Fado Hilário"


# ---------------------------------------------------------------- guitarra note processing
def test_note_to_midi():
    from audio2sheet.guitarra import note_to_midi

    assert [note_to_midi(x) for x in ("E4", "C4", "F#3", "Bb4", 64, "64")] == [64, 60, 54, 70, 64, 64]


def test_split_voice_drops_viola():
    from audio2sheet.guitarra import split_voice

    notes = []
    for i, p in enumerate([69, 71, 72, 74]):                # melody A4 B4 C5 D5
        t = i * 0.5
        notes += [Note(t, t + 0.45, p), Note(t, t + 0.9, 48), Note(t + 0.01, t + 0.9, 55)]   # viola chord
    notes.append(Note(2.5, 3.0, 45))                           # lone bass note: dropped
    mel = split_voice(notes, 64)
    assert [n.pitch for n in mel] == [69, 71, 72, 74]


def test_split_voice_keeps_short_dip_in_a_run():
    from audio2sheet.guitarra import split_voice

    run = [66, 64, 62, 64, 66]                                 # F#4 E4 D4 E4 F#4, D4 below E4
    mel = split_voice([Note(i * 0.12, i * 0.12 + 0.1, p) for i, p in enumerate(run)], 64)
    assert [n.pitch for n in mel] == run


def test_octave_duplicates_and_jumps():
    from audio2sheet.guitarra import fix_octave_jumps, merge_octave_duplicates

    notes = [Note(0.0, 0.4, 69), Note(0.5, 0.9, 71), Note(0.5, 0.9, 59),   # B3 ghost of B4 (octave course)
             Note(1.0, 1.4, 72)]
    merged = merge_octave_duplicates(notes)
    assert [n.pitch for n in merged] == [69, 71, 72]
    jumped = [Note(0, .4, 69), Note(.5, .9, 59), Note(1, 1.4, 72)]           # isolated octave drop
    assert [n.pitch for n in fix_octave_jumps(jumped)] == [69, 71, 72]


def test_tremolo_merge_and_musicxml(tmp_path):
    from audio2sheet.guitarra import merge_tremolo
    from audio2sheet.score import build_score, parse_key, write_musicxml

    trem = [Note(i * 0.08, i * 0.08 + 0.07, 76) for i in range(10)]          # 12.5 notes/s on E5
    notes = trem + [Note(1.0, 1.5, 74)]
    out = merge_tremolo(notes, rate=8)
    assert len(out) == 2 and out[0].tremolo and out[0].start == 0 and abs(out[0].end - 0.79) < 1e-6
    assert not out[1].tremolo
    sc, _ = build_score(out, 60, key_obj=parse_key("A minor"), single_staff=True, log=quiet)
    xml = write_musicxml(sc, tmp_path / "t.musicxml").read_text(encoding="utf-8")
    assert "<tremolo" in xml


def test_slow_repeats_are_not_tremolo():
    from audio2sheet.guitarra import merge_tremolo

    out = merge_tremolo([Note(i * 0.3, i * 0.3 + 0.25, 76) for i in range(6)], rate=8)
    assert len(out) == 6 and not any(n.tremolo for n in out)


# ---------------------------------------------------------------- rubato tempo map
def test_tempo_map_accelerando():
    from audio2sheet.tempo_map import build

    ioi = np.linspace(0.75, 0.45, 24)                 # 80 -> 133 BPM accelerando
    beats = np.concatenate([[0.0], np.cumsum(ioi)])
    to_beats, bpm, marks = build(beats)
    # notes exactly on beats and half-way between beats land on the grid despite the tempo change
    for i in range(len(beats) - 1):
        assert abs(to_beats(beats[i]) - i) < 1e-6
        assert abs(to_beats((beats[i] + beats[i + 1]) / 2) - (i + 0.5)) < 1e-6
    assert len(marks) >= 3 and marks[0][1] < marks[-1][1]


def test_tempo_map_on_click_track(tmp_path):
    import soundfile as sf

    from audio2sheet.tempo_map import beat_times, build

    sr = 22050
    ioi = np.linspace(0.6, 0.45, 32)
    times = np.concatenate([[0.5], 0.5 + np.cumsum(ioi)])
    y = np.zeros(int(sr * (times[-1] + 1)))
    click = np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * sr)) / sr) * np.hanning(int(0.03 * sr))
    for t in times:
        i = int(t * sr)
        y[i:i + len(click)] += click
    sf.write(str(tmp_path / "c.wav"), y.astype(np.float32), sr)
    beats = beat_times(tmp_path / "c.wav", log=quiet)
    to_beats, bpm, _ = build(beats)
    pos = np.array([to_beats(t) for t in times[4:-4]])
    assert np.abs(pos - np.round(pos)).max() < 0.2          # clicks quantize to whole beats
    assert np.all(np.diff(np.round(pos)) == 1)               # one beat per click, nothing skipped


# ---------------------------------------------------------------- guitarra tab
def test_guitarra_coimbra_fingering():
    from audio2sheet.score import Event
    from audio2sheet.tab import ascii_tab, assign_frets, get_tuning

    tun = get_tuning("guitarra", "coimbra")
    assert tun.strings == [69, 67, 62, 57, 55, 48]
    assert get_tuning("guitarra", "lisboa").strings == [71, 69, 64, 59, 57, 50]
    scale = [57, 59, 60, 62, 64, 65, 67, 69]                  # A minor scale A3..A4
    evs = assign_frets([Event(i, 1.0, [p]) for i, p in enumerate(scale)], tun, log=quiet)
    for ev in evs:
        (s, f), = ev.tab
        assert tun.strings[s - 1] + f == ev.pitches[0]
    fretted = [f for ev in evs for _, f in ev.tab if f > 0]
    assert max(fretted) - min(fretted) <= 3                   # one hand position, no shifts
    assert sum(f == 0 for ev in evs for _, f in ev.tab) >= 3  # uses open courses (A3, D4, G4, A4)
    txt = ascii_tab(evs, tun)
    assert "1A|" in txt and "6C|" in txt and "Coimbra" in txt


# ---------------------------------------------------------------- profile
def test_profile_and_explicit_override():
    import transcribe

    p = transcribe.build_parser()
    o = transcribe.options_from_args(p.parse_args(["x.wav", "--profile", "fado-coimbra"]))
    assert (o.stem, o.split_pitch, o.octave_fix, o.tremolo, o.rubato, o.tab, o.tuning) == \
        ("guitar+other", "E4", True, True, True, "guitarra", "coimbra")
    o = transcribe.options_from_args(p.parse_args(["x.wav", "--profile", "fado-coimbra", "--split-pitch", "D4",
                                                   "--tuning", "lisboa", "--no-tremolo"]))
    assert (o.split_pitch, o.tuning, o.tremolo, o.rubato) == ("D4", "lisboa", False, True)


def test_combined_stem_names():
    from audio2sheet.separate import model_for_stem, stem_parts

    assert stem_parts("guitar+other") == ["guitar", "other"]
    assert model_for_stem("guitar+other") == "htdemucs_6s"
    assert model_for_stem("vocals") == "htdemucs"
