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


def _mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def _plan(opts: Options) -> list:
    """Steps this run will go through, in order (for the progress bar)."""
    steps = []
    if opts.url:
        steps.append("download")
    if opts.start is not None or opts.end is not None:
        steps.append("section")
    if opts.stem and opts.stem != "none":
        steps.append("separate")
    steps.append("transcribe")
    if opts.octave_fix or opts.split_pitch or opts.tremolo or opts.melody:
        steps.append("cleanup")
    steps.append("tempo")
    if opts.lyrics and opts.stem == "vocals":
        steps.append("lyrics")
    if opts.chords or opts.lead_sheet:
        steps.append("chords")
    steps.append("score")
    if opts.tab:
        steps.append("tab")
    if opts.pdf and sc_mod.find_musescore():
        steps.append("pdf")
    if opts.render or opts.compare:
        steps.append("render")
    if opts.compare:
        steps.append("compare")
    return steps


def _audio_seconds_guess(opts: Options):
    """-> (seconds that will be processed, seconds of the whole recording)."""
    full = float(opts.extra.get("duration") or 0)
    if opts.input and not full:
        try:
            import soundfile as sf
            full = sf.info(str(opts.input)).duration
        except Exception:
            pass
    full = full or 180.0
    end = opts.end if opts.end is not None else full
    return max(1.0, end - (opts.start or 0)), full


def run(opts: Options, log=print, progress=None) -> Dict[str, Path]:
    """progress: optional callback(audio2sheet.progress.State), called on every step and once a second."""
    from .progress import Tracker

    _validate(opts)
    secs, full = _audio_seconds_guess(opts)
    tr = Tracker(_plan(opts), secs, callback=progress, full_seconds=full,
                 heavy_separation=opts.stem in ("guitar", "piano") or "+" in (opts.stem or ""))
    tr.start()
    ok = False
    try:
        results = _run(opts, log, tr)
        ok = True
        return results
    finally:
        tr.finish(ok)


def _run(opts: Options, log, tr) -> Dict[str, Path]:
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
            tr.step("download", f"Downloading \"{opts.title or name}\" from YouTube and converting it to wav ...")
            downloaded = src = download_wav(opts.url, work, name=name, log=log)
        mix = src
        if opts.start is not None or opts.end is not None:
            a, b = opts.start or 0, opts.end
            tr.step("section", f"Cutting the section {_mmss(a)} - {_mmss(b) if b is not None else 'end'} ...")
            y, sr = audio.load(src, sr=None, mono=False, start=opts.start, end=opts.end)
            mix = audio.save(work / f"{name}_section.wav", y, sr)
            log(f"[audio] section {opts.start or 0:g}s - {opts.end if opts.end is not None else 'end'}")
        try:
            import soundfile as sf
            tr.set_audio_seconds(sf.info(str(mix)).duration)   # real length: better estimates from here on
        except Exception:
            pass
        if downloaded and opts.keep_audio:
            results["audio"] = Path(shutil.copy2(mix, out / f"{name}.wav"))

        wav = mix
        if opts.stem and opts.stem != "none":
            from .separate import separate
            tr.step("separate", f"Loading the separation model to isolate the {opts.stem.replace('+', ' + ')} "
                                f"from the rest of the recording ...")
            wav = separate(mix, opts.stem, work, log=log, tracker=tr)
            tr.note(f"{opts.stem.replace('+', ' + ')} isolated")

        # ---- notes
        from .transcribe_notes import transcribe_mono, transcribe_poly
        if opts.mono:
            tr.step("transcribe", f"Tracking the pitch of the melody, moment by moment ({opts.mono_engine}) ...")
        else:
            tr.step("transcribe", "Listening for every note that sounds (basic-pitch neural network) ...")
        notes = transcribe_mono(wav, opts.mono_engine, log=log) if opts.mono else transcribe_poly(wav, log=log)
        log(f"[transcribe] {len(notes)} notes")
        tr.note(f"{len(notes)} notes found")
        if not notes:
            raise ValueError("no notes detected (try another --stem, --mono, or a different section)")

        # ---- Portuguese guitar clean-up (concert pitch, before transposition)
        if opts.octave_fix or opts.split_pitch or opts.tremolo or opts.melody:
            from . import guitarra as gt

            mode = opts.melody or ("split" if opts.split_pitch else None)
            split = opts.split_pitch or "E4"
            tr.step("cleanup", "Cleaning up: merging octave doubles from the paired strings"
                               + {"split": f", keeping the melody above {split}",
                                  "fill": f", keeping the melody above {split} and following it where it goes lower",
                                  "track": ", following the guitarra melody"}.get(mode, "")
                               + (", spotting tremolo" if opts.tremolo else "") + " ...")
            if opts.octave_fix:
                n0 = len(notes)
                notes = gt.merge_octave_duplicates(notes)
                log(f"[guitarra] merged {n0 - len(notes)} octave doubles")
            if mode in ("track", "fill"):
                from . import licks
                model = licks.load() if opts.licks else None
                tracked = gt.track_melody(notes, model)
                lm = f" + lick model ({len(model.songs)} tabs)" if model else ""
                if mode == "track":
                    notes = tracked
                    log(f"[guitarra] melody tracker{lm}: {len(notes)} notes (accompaniment dropped)")
                else:
                    base = gt.split_voice(notes, gt.note_to_midi(split))
                    notes = gt.fill_gaps(base, tracked, opts.fill_gap)
                    log(f"[guitarra] melody above {split}: {len(base)} notes, +{len(notes) - len(base)} from the "
                        f"melody tracker{lm} where the melody went lower")
            elif mode == "split":
                notes = gt.split_voice(notes, gt.note_to_midi(split))
                log(f"[guitarra] melody above {split}: {len(notes)} notes (viola dropped)")
            if opts.octave_fix:
                notes = gt.fix_octave_jumps(notes)
            if opts.tremolo:
                notes = gt.merge_tremolo(notes, opts.tremolo_rate)
                log(f"[guitarra] {sum(n.tremolo for n in notes)} tremolo passages")
            if not notes:
                raise ValueError("no melody notes left (try a lower --split-pitch)")
            tr.note(f"{len(notes)} melody notes kept")

        if opts.transpose:
            notes = transpose_notes(notes, opts.transpose)
            log(f"[transpose] {opts.transpose:+d} semitones")

        tempo_marks, beats = None, None
        if opts.rubato and not opts.bpm:
            from . import tempo_map
            tr.step("tempo", "Finding the beats and following how the tempo speeds up and slows down (rubato) ...")
            beats = tempo_map.beat_times(mix, log=log)
            to_beats, bpm, tempo_marks = tempo_map.build(beats)
            log(f"[tempo] rubato map: {len(beats)} beats, {len(tempo_marks)} tempo marks")
            tr.note(f"about {bpm:g} BPM, {len(tempo_marks)} tempo changes")
        else:
            tr.step("tempo", "Using the given tempo ..." if opts.bpm else "Estimating the tempo from the beats ...")
            bpm = float(opts.bpm or sc_mod.estimate_tempo(mix))
            to_beats = sc_mod.seconds_to_beats(bpm)
            tr.note(f"{bpm:g} BPM")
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
                tr.step("lyrics", "Looking up the lyrics online (LRCLIB) and fitting the syllables to the notes ...")
                melody = skyline(notes)
                query = opts.lyrics_query or opts.title or name.replace("_", " ")
                if add_lyrics(melody, query, opts.lyrics_lang, offset=opts.start or 0.0, log=log):
                    by_key = {(m.start, m.pitch): m.lyric for m in melody if m.lyric}
                    for n in notes:
                        n.lyric = by_key.get((n.start, n.pitch), n.lyric)

        chords = None
        if opts.chords or opts.lead_sheet:
            from .chords import detect_chords, transpose_label
            tr.step("chords", "Recognising the chords beat by beat ...")
            chords = detect_chords(mix, beat_times=beats, log=log)
            tr.note(f"{len(chords)} chord changes")
            if opts.transpose:
                for c in chords:
                    c.label = transpose_label(c.label, opts.transpose)

        # ---- notation
        tr.step("score", "Writing the score: finding the key, placing notes on a 16th-note grid, choosing clefs ...")
        score, k = sc_mod.build_score(notes, bpm, key_obj=key_obj, title=opts.title or name, grid=grid,
                                      to_beats=to_beats, chords=chords, tempo_marks=tempo_marks,
                                      single_staff=melody_only or bool(opts.split_pitch) or bool(opts.melody),
                                      log=log)
        if opts.instrument:
            from .transpose import to_written
            score = to_written(score, opts.instrument, log=log)

        tr.note(f"{k.tonic.name} {k.mode}")
        tun = None
        if opts.tab:
            from . import tab as tab_mod
            tr.step("tab", f"Choosing strings and frets for the {opts.tab} tab with the fewest hand shifts ...")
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
            if "pdf" in tr.steps:
                tr.step("pdf", "Engraving the sheet music as PDF with MuseScore ...")
            pdf = sc_mod.export_pdf(results["musicxml"], out / f"{name}.pdf", log=log)
            if pdf:
                results["pdf"] = pdf

        # ---- verification audio
        if opts.render or opts.compare:
            from .render import compare_wav, render_midi
            tr.step("render", "Playing the transcription back as audio so you can check it by ear ...")
            results["render"] = render_midi(results["midi"], out / f"{name}_render.wav", opts.soundfont, log=log)
            if opts.compare:
                tr.step("compare", "Putting the original (left) and the transcription (right) side by side ...")
                results["compare"] = compare_wav(mix, results["render"], out / f"{name}_compare.wav")
        if opts.extra.get("want_original"):
            results["original"] = Path(shutil.copy2(mix, out / f"{name}_original.wav"))

        opts.extra.update({"key": f"{k.tonic.name} {k.mode}", "bpm": bpm,
                           "chords": [c.label for c in chords] if chords else []})
    finally:
        shutil.rmtree(work, ignore_errors=True)   # also deletes the downloaded audio
    return results
