"""Orchestrates the steps. Each optional step is guarded by its option and imported lazily."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

from . import audio
from . import score as sc_mod
from .notes import skyline, transpose_notes, write_midi
from .options import Options


def _validate(opts: Options):
    if opts.start is not None and opts.start < 0:
        raise ValueError("--start must be >= 0")
    if opts.end is not None and opts.end <= (opts.start or 0):
        raise ValueError("--end must be greater than --start")
    if opts.capo and not opts.tab:
        raise ValueError("--capo needs --tab")
    if not 0 <= opts.capo <= 12:
        raise ValueError("--capo must be between 0 and 12")


def run(opts: Options, log=print) -> Dict[str, Path]:
    _validate(opts)
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)

    if opts.url:
        from .fetch import download_wav, safe_name
        name = opts.name or safe_name(opts.title or "download")
    elif opts.input:
        src = Path(opts.input)
        if not src.exists():
            raise FileNotFoundError(src)
        name = opts.name or src.stem
    else:
        raise ValueError("No input audio given")

    work = out / f".work_{name}"
    work.mkdir(exist_ok=True)
    results: Dict[str, Path] = {}

    try:
        # ---- audio in
        downloaded = None
        if opts.url:
            downloaded = src = download_wav(opts.url, work, name=name, log=log)
        mix = src
        if opts.start is not None or opts.end is not None:
            y, sr = audio.load(src, sr=None, mono=False, start=opts.start, end=opts.end)
            mix = audio.save(work / f"{name}_section.wav", y, sr)
            log(f"[audio] section {opts.start or 0:g}s - {opts.end if opts.end is not None else 'end'}")
        if downloaded and opts.keep_audio:
            results["audio"] = Path(shutil.copy2(mix, out / f"{name}.wav"))

        wav = mix
        if opts.stem and opts.stem != "none":
            from .separate import separate
            wav = separate(mix, opts.stem, work, log=log)

        # ---- notes
        from .transcribe_notes import transcribe_mono, transcribe_poly
        notes = transcribe_mono(wav, opts.mono_engine, log=log) if opts.mono else transcribe_poly(wav, log=log)
        log(f"[transcribe] {len(notes)} notes")
        if not notes:
            raise ValueError("no notes detected (try another --stem, --mono, or a different section)")

        # ---- Portuguese guitar clean-up (concert pitch, before transposition)
        if opts.octave_fix or opts.split_pitch or opts.tremolo:
            from . import guitarra as gt
            if opts.octave_fix:
                n0 = len(notes)
                notes = gt.merge_octave_duplicates(notes)
                log(f"[guitarra] merged {n0 - len(notes)} octave doubles")
            if opts.split_pitch:
                thr = gt.note_to_midi(opts.split_pitch)
                notes = gt.split_voice(notes, thr)
                log(f"[guitarra] melody above {opts.split_pitch}: {len(notes)} notes (viola dropped)")
            if opts.octave_fix:
                notes = gt.fix_octave_jumps(notes)
            if opts.tremolo:
                notes = gt.merge_tremolo(notes, opts.tremolo_rate)
                log(f"[guitarra] {sum(n.tremolo for n in notes)} tremolo passages")
            if not notes:
                raise ValueError("no melody notes left (try a lower --split-pitch)")

        if opts.transpose:
            notes = transpose_notes(notes, opts.transpose)
            log(f"[transpose] {opts.transpose:+d} semitones")

        tempo_marks, beats = None, None
        if opts.rubato and not opts.bpm:
            from . import tempo_map
            beats = tempo_map.beat_times(mix, log=log)
            to_beats, bpm, tempo_marks = tempo_map.build(beats)
            log(f"[tempo] rubato map: {len(beats)} beats, {len(tempo_marks)} tempo marks")
        else:
            bpm = float(opts.bpm or sc_mod.estimate_tempo(mix))
            to_beats = sc_mod.seconds_to_beats(bpm)
        key_obj = None
        if opts.key:
            key_obj = sc_mod.parse_key(opts.key)
            if opts.transpose:
                key_obj = key_obj.transpose(opts.transpose)

        melody_only = opts.lead_sheet or bool(opts.instrument)
        if melody_only:
            notes = skyline(notes)
            log(f"[melody] {'lead sheet' if opts.lead_sheet else 'single instrument'}: kept top line ({len(notes)} notes)")
        grid = 4
        if opts.simplify:
            from .simplify import simplify
            notes = simplify(notes, to_beats, log=log)
            grid = 2

        if opts.lyrics:
            if opts.stem != "vocals":
                log("[lyrics] skipped: lyrics need --stem vocals")
            else:
                from .lyrics import add_lyrics
                melody = skyline(notes)
                query = opts.lyrics_query or opts.title or name.replace("_", " ")
                if add_lyrics(melody, query, opts.lyrics_lang, offset=opts.start or 0.0, log=log):
                    by_key = {(m.start, m.pitch): m.lyric for m in melody if m.lyric}
                    for n in notes:
                        n.lyric = by_key.get((n.start, n.pitch), n.lyric)

        chords = None
        if opts.chords or opts.lead_sheet:
            from .chords import detect_chords, transpose_label
            chords = detect_chords(mix, beat_times=beats, log=log)
            if opts.transpose:
                for c in chords:
                    c.label = transpose_label(c.label, opts.transpose)

        # ---- notation
        score, k = sc_mod.build_score(notes, bpm, key_obj=key_obj, title=opts.title or name, grid=grid,
                                      to_beats=to_beats, chords=chords, tempo_marks=tempo_marks,
                                      single_staff=melody_only or bool(opts.split_pitch), log=log)
        if opts.instrument:
            from .transpose import to_written
            score = to_written(score, opts.instrument, log=log)

        tun = None
        if opts.tab:
            from . import tab as tab_mod
            tun = tab_mod.get_tuning(opts.tab, opts.tuning, opts.max_fret)
            events = tab_mod.assign_frets(sc_mod.quantize_events(notes, to_beats, grid), tun, opts.capo, log=log)
            txt = tab_mod.ascii_tab(events, tun, opts.capo, div=grid, title=opts.title or name)
            results["tab"] = tab_mod.write_ascii(out / f"{name}_tab.txt", txt)
            label = f"Guitarra ({opts.tuning or 'coimbra'})" if opts.tab == "guitarra" else opts.tab.capitalize()
            score.insert(0, tab_mod.tab_part(events, tun, k, name=f"{label} tab").makeNotation())

        results["midi"] = write_midi(notes, out / f"{name}.mid", bpm=bpm)
        results["musicxml"] = sc_mod.write_musicxml(score, out / f"{name}.musicxml")
        if tun:
            from .tab import add_tuning_to_musicxml
            add_tuning_to_musicxml(results["musicxml"], tun, opts.capo)

        if opts.pdf:
            pdf = sc_mod.export_pdf(results["musicxml"], out / f"{name}.pdf", log=log)
            if pdf:
                results["pdf"] = pdf

        # ---- verification audio
        if opts.render or opts.compare:
            from .render import compare_wav, render_midi
            results["render"] = render_midi(results["midi"], out / f"{name}_render.wav", opts.soundfont, log=log)
            if opts.compare:
                results["compare"] = compare_wav(mix, results["render"], out / f"{name}_compare.wav")
        if opts.extra.get("want_original"):
            results["original"] = Path(shutil.copy2(mix, out / f"{name}_original.wav"))

        opts.extra.update({"key": f"{k.tonic.name} {k.mode}", "bpm": bpm,
                           "chords": [c.label for c in chords] if chords else []})
    finally:
        shutil.rmtree(work, ignore_errors=True)   # also deletes the downloaded audio
    return results
