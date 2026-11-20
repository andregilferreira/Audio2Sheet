"""All pipeline settings in one place, shared by the CLI and the web UI."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Options:
    # input
    input: Optional[Path] = None
    out: Path = Path("output")
    name: Optional[str] = None          # base name for output files
    url: Optional[str] = None           # YouTube URL to download instead of a local file
    title: Optional[str] = None         # human title (e.g. from search) for metadata/lyrics
    keep_audio: bool = False            # keep the downloaded wav in --out
    start: Optional[float] = None       # seconds: transcribe only a section
    end: Optional[float] = None

    # separation / transcription
    stem: str = "none"                  # vocals|bass|other|drums|none
    mono: bool = False
    mono_engine: str = "pyin"           # pyin|crepe

    # notation
    bpm: Optional[float] = None         # force tempo instead of estimating
    key: Optional[str] = None           # force key of the recording, e.g. "E minor"
    chords: bool = False                # chord symbols above the staff
    lead_sheet: bool = False            # melody + chords only
    simplify: bool = False              # drop <16ths, merge repeats, 8th grid
    transpose: int = 0                  # semitones (concert pitch)
    instrument: Optional[str] = None    # transposing instrument for the written part
    tab: Optional[str] = None           # guitar|bass
    capo: int = 0

    # verification
    render: bool = False                # MIDI -> wav
    compare: bool = False               # stereo wav: original left, transcription right
    soundfont: Optional[Path] = None

    # lyrics (experimental, needs stem=vocals)
    lyrics: bool = False
    lyrics_query: Optional[str] = None  # "Artist - Title" (default: search query / video title)
    lyrics_lang: str = "en_US"          # pyphen hyphenation language, e.g. pt_PT

    # Portuguese guitar / fado
    melody: Optional[str] = None        # split: top voice above split_pitch | track: melody tracker (+ licks)
                                        # fill: split, plus the tracker where split left holes (melody went low)
    fill_gap: float = 1.5               # seconds: holes in the split melody at least this long get filled
    licks: bool = True                  # with melody="track": use the lick model learned from tabs
    split_pitch: Optional[str] = None   # keep the top voice above this pitch, e.g. "E4" (drops viola)
    octave_fix: bool = False            # merge octave doubles from paired courses, fix octave jumps
    tremolo: bool = False               # fast repeats -> sustained note + tremolo mark
    tremolo_rate: float = 8.0           # notes/second that count as tremolo
    rubato: bool = False                # variable tempo map from beat tracking (ignored with bpm)
    tuning: Optional[str] = None        # tab tuning variant, e.g. coimbra|lisboa for --tab guitarra
    max_fret: Optional[int] = None

    pdf: bool = True

    # filled in by the pipeline (key, bpm, ...)
    extra: dict = field(default_factory=dict)


PROFILES = {
    "fado-coimbra": dict(stem="guitar+other", melody="fill", split_pitch="E4", octave_fix=True, tremolo=True, rubato=True,
                         tab="guitarra", tuning="coimbra", lyrics_lang="pt_PT"),
}


def apply_profile(opts: Options, profile: str, explicit: set) -> Options:
    """Fill the preset's values, except for options the user set explicitly."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'. Options: {', '.join(PROFILES)}")
    for k, v in PROFILES[profile].items():
        if k not in explicit:
            setattr(opts, k, v)
    return opts
