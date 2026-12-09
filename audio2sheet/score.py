"""Notes (seconds) -> music21 Score: tempo, key, grid quantization, clefs, chords, lyrics, MusicXML/PDF."""
from __future__ import annotations

import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .notes import Note

MIDDLE_C = 60


# --------------------------------------------------------------------------- tempo / key

def estimate_tempo(wav_path: Path) -> float:
    import librosa

    from . import audio

    y, sr = audio.load(wav_path, sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0]) or 120.0
    while bpm < 60:
        bpm *= 2
    while bpm > 180:
        bpm /= 2
    return round(bpm)


def seconds_to_beats(bpm: float) -> Callable[[float], float]:
    return lambda t: t * bpm / 60.0


def parse_key(text: str):
    """'E minor', 'Bb major', 'F#m', 'c' -> music21 Key."""
    from music21 import key

    t = text.strip().replace("-", " ")
    parts = t.split()
    tonic, mode = parts[0], (parts[1].lower() if len(parts) > 1 else "")
    if not mode and len(tonic) > 1 and tonic.endswith("m") and tonic[:-1].lower() in _TONICS:
        tonic, mode = tonic[:-1], "minor"
    if tonic.lower() not in _TONICS:
        raise ValueError(f"unknown key '{text}' (examples: 'E minor', 'Bb major', 'F#m')")
    tonic = tonic[0].upper() + tonic[1:].replace("b", "-")
    return key.Key(tonic, "minor" if mode.startswith("min") or mode == "m" else "major")


_TONICS = {r + a for r in "abcdefg" for a in ("", "#", "b")}


def analyze_key(notes: List[Note]):
    from music21 import note as m21note, stream

    tmp = stream.Stream()
    for n in notes:
        x = m21note.Note(n.pitch)
        x.quarterLength = float(np.clip(n.duration * 2, 0.25, 4))   # weight by length
        tmp.append(x)
    return tmp.analyze("key")


# --------------------------------------------------------------------------- quantization

@dataclass
class Event:
    onset: float                        # quarter lengths
    dur: float
    pitches: List[int]
    lyric: Optional[Tuple[str, str]] = None
    tremolo: bool = False
    tab: List[Tuple[int, int]] = field(default_factory=list)   # (string, fret) per pitch, filled by tab.py


def _quant(x: float, div: int) -> float:
    return round(x * div) / div


def quantize_events(notes: Sequence[Note], to_beats, div: int) -> List[Event]:
    """Group notes by quantized onset; one voice per staff, so each event ends at the next onset."""
    groups = defaultdict(dict)
    meta = {}
    for n in notes:
        on = _quant(to_beats(n.start), div)
        dur = max(1.0 / div, _quant(to_beats(n.end), div) - on)
        groups[on][n.pitch] = max(dur, groups[on].get(n.pitch, 0))
        m = meta.setdefault(on, {"lyric": None, "lyric_pitch": -1, "tremolo": False})
        if n.lyric and n.pitch > m["lyric_pitch"]:
            m["lyric"], m["lyric_pitch"] = n.lyric, n.pitch
        m["tremolo"] |= n.tremolo
    onsets = sorted(groups)
    events = []
    for i, on in enumerate(onsets):
        dur = max(groups[on].values())
        if i + 1 < len(onsets):
            dur = min(dur, onsets[i + 1] - on)
        events.append(Event(on, max(1.0 / div, dur), sorted(groups[on]),
                            meta[on]["lyric"], meta[on]["tremolo"]))
    return events


def _spell(p, k):
    if p.accidental is not None and p.accidental.name == "natural":
        p.accidental = None   # music21 sets an explicit natural on MIDI pitches; it would print as ♮ signs
        return
    leading_tone = k.mode == "minor" and p.pitchClass == (k.tonic.pitchClass - 1) % 12
    if k.sharps < 0 and p.accidental is not None and p.accidental.alter > 0 and not leading_tone:
        p.getEnharmonic(inPlace=True)   # flat keys: Bb, not A#; but C# stays C# in D minor


def events_to_part(events: List[Event], clef_obj, k, tab: bool = False):
    from music21 import articulations, chord, expressions, note, stream
    from music21.note import Lyric

    part = stream.Part()
    part.insert(0, clef_obj)
    for ev in events:
        el = note.Note(ev.pitches[0]) if len(ev.pitches) == 1 else chord.Chord(ev.pitches)
        el.quarterLength = ev.dur
        for p in el.pitches:
            _spell(p, k)
        if ev.lyric and not tab:
            el.lyrics.append(Lyric(text=ev.lyric[0], syllabic=ev.lyric[1]))
        if ev.tremolo:
            tr = expressions.Tremolo()
            tr.numberOfMarks = 3
            el.expressions.append(tr)
        if tab and ev.tab:
            notes = [el] if len(ev.pitches) == 1 else list(el.notes)
            by_pitch = dict(zip(ev.pitches, ev.tab))
            for nn in notes:
                sf = by_pitch.get(int(round(nn.pitch.ps)))
                if sf:
                    nn.articulations += [articulations.StringIndication(sf[0]), articulations.FretIndication(sf[1])]
        part.insert(ev.onset, el)
    part.makeRests(fillGaps=True, inPlace=True)
    return part


# --------------------------------------------------------------------------- score

@dataclass
class ChordSeg:
    start: float      # seconds
    end: float
    label: str        # e.g. "C", "F#m", "Bb7", "Am7"


def chord_label_to_m21(label: str) -> str:
    root = label[0] + ("#" if label[1:2] == "#" else "-" if label[1:2] == "b" else "")
    return root + label[1 + (len(root) > 1):]


def build_score(notes: List[Note], bpm: float, key_obj=None, title: str = "Transcription",
                grid: int = 4, to_beats: Optional[Callable[[float], float]] = None,
                chords: Optional[List[ChordSeg]] = None, single_staff: bool = False,
                tempo_marks: Optional[List[Tuple[float, float]]] = None, log=print):
    """grid = subdivisions per quarter (4 = 16ths, 2 = 8ths). tempo_marks: [(beat, bpm)] for rubato."""
    from music21 import clef, harmony, key, layout, metadata, meter, stream, tempo

    if not notes:
        raise ValueError("No notes were transcribed")
    to_beats = to_beats or seconds_to_beats(bpm)
    k = key_obj or analyze_key(notes)
    log(f"[score] key: {k.tonic.name} {k.mode}, tempo: {bpm:g} BPM")

    pitches = np.array([n.pitch for n in notes])
    low_frac = float((pitches < MIDDLE_C).mean())
    grand = (not single_staff) and pitches.max() >= 64 and pitches.min() <= 52 and 0.15 <= low_frac <= 0.85
    if grand:
        groups = [([n for n in notes if n.pitch >= MIDDLE_C], clef.TrebleClef()),
                  ([n for n in notes if n.pitch < MIDDLE_C], clef.BassClef())]
    else:
        groups = [(notes, clef.TrebleClef() if np.median(pitches) >= 57 else clef.BassClef())]

    sc = stream.Score()
    for i, (ns, c) in enumerate(groups):
        part = events_to_part(quantize_events(ns, to_beats, grid), c, k)
        part.insert(0, key.KeySignature(k.sharps))
        part.insert(0, meter.TimeSignature("4/4"))
        if i == 0:
            for beat, b in (tempo_marks or [(0.0, bpm)]):
                part.insert(_quant(beat, 1), tempo.MetronomeMark(number=round(b)))
            for seg in chords or []:
                cs = harmony.ChordSymbol(chord_label_to_m21(seg.label))
                cs.writeAsChord = False
                part.insert(max(0.0, _quant(to_beats(seg.start), 2)), cs)
        sc.insert(0, part)
    if grand:
        sc.insert(0, layout.StaffGroup(list(sc.parts), symbol="brace"))
    sc = sc.makeNotation()
    # Without a composer, music21 writes "Music21" in the composer slot of the printed score.
    sc.insert(0, metadata.Metadata(title=title, composer="Transcribed with Audio2Sheet"))
    return sc, k


def pad_parts(sc):
    """Give every part the same number of measures, padding with full-bar rests.

    A tab part can end a bar earlier than the notation parts (e.g. when the last note is tied over a
    barline), and MuseScore refuses a score whose parts have different lengths ("Incomplete measure").
    """
    from music21 import bar, meter, note, stream

    parts = list(sc.parts)
    counts = [len(p.getElementsByClass(stream.Measure)) for p in parts]
    if len(parts) < 2 or len(set(counts)) == 1:
        return sc
    target = max(counts)
    for p, n in zip(parts, counts):
        measures = p.getElementsByClass(stream.Measure)
        if n == 0 or n == target:
            continue
        last = measures[-1]
        ts = last.getContextByClass(meter.TimeSignature)
        length = ts.barDuration.quarterLength if ts else 4.0
        last.rightBarline = None
        for i in range(1, target - n + 1):
            m = stream.Measure(number=last.number + i)
            m.append(note.Rest(quarterLength=length))
            p.append(m)
        m.rightBarline = bar.Barline("final")
    return sc


def write_musicxml(sc, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pad_parts(sc)
    sc.write("musicxml", fp=str(path))
    return path


# --------------------------------------------------------------------------- PDF

def find_musescore() -> Optional[str]:
    for exe in ("mscore", "musescore", "mscore4", "MuseScore4", "MuseScore3", "mscore3"):
        p = shutil.which(exe)
        if p:
            return p
    for p in (r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
              r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe",
              "/Applications/MuseScore 4.app/Contents/MacOS/mscore"):
        if Path(p).exists():
            return p
    return None


def export_pdf(musicxml: Path, pdf: Path, log=print) -> Optional[Path]:
    exe = find_musescore()
    if not exe:
        log("[pdf] MuseScore not found - skipping PDF (install MuseScore 4 to enable)")
        return None
    r = subprocess.run([exe, "-o", str(pdf), str(musicxml)], capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not pdf.exists():
        log(f"[pdf] MuseScore failed: {r.stderr.strip()[:300]}")
        return None
    return pdf
