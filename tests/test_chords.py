import numpy as np
import soundfile as sf

from audio2sheet.chords import detect_chords, transpose_label


def synth_progression(path, chords, sec=2.0, sr=22050):
    t = np.arange(int(sec * sr)) / sr
    env = np.minimum(1, np.minimum(t / 0.02, (sec - t) / 0.1))
    out = []
    for midi_notes in chords:
        w = sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in midi_notes)
        out.append(0.15 * w * env)
    sf.write(str(path), np.concatenate(out).astype(np.float32), sr)
    return path


def test_I_IV_V_I(tmp_path):
    prog = [(48, 60, 64, 67), (41, 60, 65, 69), (43, 59, 62, 67), (48, 60, 64, 67)]  # C F G C
    wav = synth_progression(tmp_path / "prog.wav", prog)
    segs = detect_chords(wav, log=lambda *_: None)
    assert [s.label for s in segs] == ["C", "F", "G", "C"]
    assert abs(segs[1].start - 2.0) < 0.6 and abs(segs[2].start - 4.0) < 0.6


def test_minor_chords(tmp_path):
    prog = [(45, 57, 60, 64), (50, 57, 62, 65)]   # Am Dm
    wav = synth_progression(tmp_path / "min.wav", prog)
    assert [s.label for s in detect_chords(wav, log=lambda *_: None)] == ["Am", "Dm"]


def test_transpose_label():
    assert transpose_label("C", 2) == "D"
    assert transpose_label("Bbm7", 2) == "Cm7"
    assert transpose_label("F#", -1) == "F"
