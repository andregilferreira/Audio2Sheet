"""Audio -> sheet music.

    python transcribe.py song.mp3 --stem vocals --out output/
    python transcribe.py --search "Artist - Song title" --stem vocals --out output/
    python transcribe.py --spotify https://open.spotify.com/track/... --profile fado-coimbra
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import audio2sheet  # noqa: F401  (silences TF logging before heavy imports)
from audio2sheet.options import PROFILES, Options, apply_profile

INSTRUMENTS = ["trumpet", "clarinet", "soprano-sax", "alto-sax", "tenor-sax", "bari-sax", "horn", "flute", "violin"]
BOOL = argparse.BooleanOptionalAction


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert audio (a file, a YouTube search or a Spotify link) "
                                            "into MIDI, MusicXML and PDF sheet music.")
    src = p.add_argument_group("input (give a file, --search, --spotify or --artist)")
    src.add_argument("input", nargs="?", type=Path, help="audio file (mp3/wav/flac/ogg)")
    src.add_argument("--search", metavar="QUERY", help='search YouTube, e.g. "Artist - Song title"')
    src.add_argument("--spotify", metavar="URL|NAME", help="Spotify track link (or name): used only for "
                     "artist + title; the audio is downloaded from YouTube")
    src.add_argument("--artist", metavar="NAME", help="list the artist's 10 most-listened-to songs, pick one "
                     "(audio from YouTube)")
    src.add_argument("--auto", action="store_true", help="take the first search result without asking")
    src.add_argument("--keep-audio", action="store_true", help="keep the downloaded wav in --out")
    src.add_argument("--start", type=float, help="section start in seconds")
    src.add_argument("--end", type=float, help="section end in seconds")

    p.add_argument("--profile", choices=sorted(PROFILES), help="preset; explicit flags override its values. "
                   "fado-coimbra = --stem guitar+other --melody fill --split-pitch E4 --octave-fix --tremolo --rubato "
                   "--tab guitarra --tuning coimbra")

    tr = p.add_argument_group("transcription")
    tr.add_argument("--stem", choices=["vocals", "bass", "other", "drums", "guitar", "piano", "guitar+other", "none"],
                    help="isolate a stem with Demucs first (guitar/piano use htdemucs_6s). Default: none")
    tr.add_argument("--mono", action="store_true", help="single-melody input: use pyin/CREPE instead of basic-pitch")
    tr.add_argument("--mono-engine", default="pyin", choices=["pyin", "crepe"])

    no = p.add_argument_group("notation")
    no.add_argument("--bpm", type=float, help="force a fixed tempo (also disables --rubato)")
    no.add_argument("--key", help='force the key of the recording, e.g. "E minor", "Bb", "F#m"')
    no.add_argument("--chords", action="store_true", help="detect chords and write chord symbols")
    no.add_argument("--lead-sheet", action="store_true", help="melody + chord symbols only")
    no.add_argument("--simplify", action="store_true", help="drop notes < 16th, merge repeats, 8th-note grid")
    no.add_argument("--transpose", type=int, default=0, metavar="N", help="transpose by N semitones")
    no.add_argument("--instrument", choices=INSTRUMENTS, help="write the part in this instrument's written key")
    no.add_argument("--tab", choices=["guitar", "bass", "guitarra"], help="add a tab staff + ASCII tab file")
    no.add_argument("--tuning", choices=["coimbra", "lisboa"], help="tuning for --tab guitarra (default coimbra)")
    no.add_argument("--capo", type=int, default=0, metavar="N", help="capo fret for --tab")
    no.add_argument("--max-fret", type=int, help="highest usable fret for --tab")

    gp = p.add_argument_group("Portuguese guitar / fado")
    gp.add_argument("--split-pitch", metavar="NOTE", help="keep only the top voice at/above this pitch "
                    "(e.g. E4) - separates guitarra from viola")
    gp.add_argument("--melody", choices=["split", "fill", "track"], help="split: top voice above --split-pitch; "
                    "fill: split, plus the melody tracker where the melody goes below it (profile default); "
                    "track: melody tracker only, no split")
    gp.add_argument("--fill-gap", type=float, default=1.5, help="with --melody fill: fill holes at least this many "
                    "seconds long (default 1.5)")
    gp.add_argument("--licks", action=BOOL, help="use the lick model learned from tabs (with --melody track; on by default)")
    gp.add_argument("--octave-fix", action=BOOL, help="merge octave doubles (paired courses), fix octave jumps")
    gp.add_argument("--tremolo", action=BOOL, help="fast repeated notes -> one note with a tremolo mark")
    gp.add_argument("--tremolo-rate", type=float, default=8.0, help="repeats per second that count as tremolo")
    gp.add_argument("--rubato", action=BOOL, help="variable tempo map from beat tracking (instead of fixed BPM)")

    ve = p.add_argument_group("verification")
    ve.add_argument("--render", action="store_true", help="render the transcription to <name>_render.wav")
    ve.add_argument("--compare", action="store_true", help="stereo <name>_compare.wav: L = original, R = transcription")
    ve.add_argument("--soundfont", type=Path, help="soundfont (.sf2) for FluidSynth")

    ly = p.add_argument_group("lyrics (experimental)")
    ly.add_argument("--lyrics", action="store_true", help="fetch lyrics and align them (needs --stem vocals)")
    ly.add_argument("--lyrics-query", help='"Artist - Title" for the lyrics lookup (default: search/title)')
    ly.add_argument("--lyrics-lang", help="hyphenation language, e.g. pt_PT, es_ES (default en_US)")

    p.add_argument("--out", type=Path, default=Path("output"), help="output folder (default: output/)")
    p.add_argument("--name", help="base name for output files")
    p.add_argument("--no-pdf", action="store_true", help="skip the MuseScore PDF export")
    return p


def options_from_args(a: argparse.Namespace) -> Options:
    opts = Options(input=a.input, out=a.out, name=a.name, stem=a.stem or "none", mono=a.mono,
                   mono_engine=a.mono_engine, keep_audio=a.keep_audio, start=a.start, end=a.end,
                   bpm=a.bpm, key=a.key, chords=a.chords, lead_sheet=a.lead_sheet, simplify=a.simplify,
                   transpose=a.transpose, instrument=a.instrument, tab=a.tab, capo=a.capo,
                   tuning=a.tuning, max_fret=a.max_fret,
                   melody=a.melody, fill_gap=a.fill_gap,
                   licks=a.licks is not False,
                   split_pitch=a.split_pitch, octave_fix=bool(a.octave_fix), tremolo=bool(a.tremolo),
                   tremolo_rate=a.tremolo_rate, rubato=bool(a.rubato),
                   render=a.render, compare=a.compare, soundfont=a.soundfont,
                   lyrics=a.lyrics, lyrics_query=a.lyrics_query, lyrics_lang=a.lyrics_lang or "en_US",
                   pdf=not a.no_pdf)
    if a.profile:
        explicit = {k for k in PROFILES[a.profile] if getattr(a, k, None) is not None}
        apply_profile(opts, a.profile, explicit)
    if opts.tuning and opts.tab != "guitarra":
        raise SystemExit("error: --tuning only applies to --tab guitarra")
    return opts


def resolve_search(opts: Options, query: str, auto: bool) -> None:
    from audio2sheet.fetch import choose, format_results, search

    print(f'Searching YouTube for "{query}" ...')
    results = search(query)
    print(format_results(results))
    pick = choose(results, auto=auto)
    print(f"-> {pick.title}  ({pick.duration_str})")
    opts.url, opts.title = pick.url, pick.title
    opts.lyrics_query = opts.lyrics_query or query


def pick_artist_track(name: str, auto: bool) -> str:
    from audio2sheet.artists import top_tracks
    from audio2sheet.fetch import choose

    artist, tracks = top_tracks(name)
    print(f"Most listened-to songs by {artist} ({tracks[0].source if tracks else '-'}):")
    for i, t in enumerate(tracks, 1):
        d = int(t.duration or 0)
        print(f"  {i:2d}. {t.title}  |  {t.album}  |  {d // 60}:{d % 60:02d}")
    if not tracks:
        raise RuntimeError(f"no tracks found for {artist}")
    t = choose(tracks, auto=auto)
    print(f"-> {t.query}")
    return t.query


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if sum(map(bool, (a.input, a.search, a.spotify, a.artist))) != 1:
        parser.error("give exactly one of: an input audio file, --search, --spotify or --artist")
    opts = options_from_args(a)
    from audio2sheet.pipeline import run

    try:
        query = a.search
        if a.spotify:
            from audio2sheet.spotify import resolve
            query = resolve(a.spotify)
        if a.artist:
            query = pick_artist_track(a.artist, a.auto)
        if query:
            resolve_search(opts, query, a.auto)
        results = run(opts)
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130
    except Exception as e:  # clean one-line errors for the CLI
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"\nKey: {opts.extra.get('key')}  Tempo: {opts.extra.get('bpm'):g} BPM")
    for kind, path in results.items():
        print(f"  {kind:9s} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
