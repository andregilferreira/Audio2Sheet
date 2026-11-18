"""Transposing instruments: concert pitch -> written pitch."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

# name -> (written interval above concert, music21 instrument factory name, display name)
INSTRUMENTS: Dict[str, Tuple[str, str, str]] = {
    "trumpet": ("M2", "Trumpet", "Trumpet in Bb"),
    "clarinet": ("M2", "Clarinet", "Clarinet in Bb"),
    "soprano-sax": ("M2", "SopranoSaxophone", "Soprano Sax in Bb"),
    "alto-sax": ("M6", "AltoSaxophone", "Alto Sax in Eb"),
    "tenor-sax": ("M9", "TenorSaxophone", "Tenor Sax in Bb"),
    "bari-sax": ("M13", "BaritoneSaxophone", "Baritone Sax in Eb"),
    "horn": ("P5", "Horn", "Horn in F"),
    "flute": ("P1", "Flute", "Flute"),
    "violin": ("P1", "Violin", "Violin"),
}


def to_written(score, instrument_name: str, log=print):
    """Transpose the (single melody) score into the instrument's written key; set instrument and treble clef."""
    from music21 import clef, instrument

    if instrument_name not in INSTRUMENTS:
        raise ValueError(f"unknown instrument '{instrument_name}'. Options: {', '.join(INSTRUMENTS)}")
    interval, cls, display = INSTRUMENTS[instrument_name]
    written = score.transpose(interval) if interval != "P1" else score
    for part in written.parts:
        inst: instrument.Instrument = getattr(instrument, cls)()
        inst.partName = display
        part.partName = display
        for old in part.recurse().getElementsByClass(instrument.Instrument):
            old.activeSite.remove(old)
        part.insert(0, inst)
        for c in list(part.recurse().getElementsByClass(clef.Clef)):
            c.activeSite.replace(c, clef.TrebleClef())
    log(f"[transpose] written for {display} ({interval} above concert)")
    return written
