"""Audio2Sheet web UI.   Run:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import tempfile
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import streamlit as st

import audio2sheet  # noqa: F401
from audio2sheet.options import Options

st.set_page_config(page_title="Audio2Sheet", page_icon="🎼", layout="wide")

INSTRUMENTS = ["(concert pitch)", "trumpet", "clarinet", "soprano-sax", "alto-sax", "tenor-sax", "bari-sax",
               "horn", "flute", "violin"]
MIME = {".pdf": "application/pdf", ".musicxml": "application/vnd.recordare.musicxml+xml",
        ".mid": "audio/midi", ".txt": "text/plain", ".wav": "audio/wav"}
UPLOAD_DIR = Path(tempfile.gettempdir()) / "audio2sheet_uploads"


# --------------------------------------------------------------------------- cached work

@st.cache_data(show_spinner=False, ttl=3600)
def cached_search(query: str):
    from audio2sheet.fetch import search
    return [asdict(r) for r in search(query)]


@st.cache_resource
def result_cache() -> "OrderedDict":
    """Finished runs, keyed by input + options (last 20). Not st.cache_data: the run draws live
    progress on the page, which cached functions would replay."""
    return OrderedDict()


def run_with_progress(opts_items: tuple, duration: float):
    """Runs the pipeline with a live status box; returns ({kind: (filename, bytes)}, info, log lines)."""
    cache = result_cache()
    if opts_items in cache:
        cache.move_to_end(opts_items)
        st.success("Same song, section and options as an earlier run - showing that result.")
        return cache[opts_items]

    from audio2sheet.pipeline import run
    from audio2sheet.progress import fmt_time

    box = st.status("Starting ...", expanded=True)
    with box:
        bar = st.progress(0, text="Preparing ...")
        now = st.empty()
        steps = st.empty()

    def show(s):
        pct = int(round(100 * s.fraction))
        if s.finished:
            bar.progress(100, text=f"100% - finished in {fmt_time(s.elapsed)}")
            now.empty()
        else:
            left = "estimating time left ..." if s.elapsed < 3 else f"about {fmt_time(s.eta)} left"
            bar.progress(pct, text=f"{pct}% - {left} - {fmt_time(s.elapsed)} elapsed")
            now.markdown(f"**{s.label}**  \n{s.message}" if s.label else s.message)
            box.update(label=f"{s.label or 'Starting'} ... {pct}%")
        steps.markdown("\n".join(f"- ✓ {label}" + (f" - {summary}" if summary else "") + f" ({fmt_time(secs)})"
                                 for label, summary, secs in s.done))

    opts = Options(**dict(opts_items))
    opts.extra = {"want_original": True, "duration": duration}
    logs = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            opts.out = Path(tmp)
            results = run(opts, log=logs.append, progress=show)
            files = {k: (p.name, p.read_bytes()) for k, p in results.items()}
    except Exception:
        box.update(label="Failed", state="error", expanded=True)
        raise
    box.update(label="Done", state="complete", expanded=False)
    info = {k: v for k, v in opts.extra.items() if k not in ("want_original", "duration")}
    cache[opts_items] = (files, info, logs)
    while len(cache) > 20:
        cache.popitem(last=False)
    return cache[opts_items]


def audio_duration(path: Path) -> float:
    import librosa
    return float(librosa.get_duration(path=str(path)))


# --------------------------------------------------------------------------- input

st.title("Audio2Sheet")
st.caption("Song → MIDI, MusicXML, PDF, chords and tabs")

src_tab, up_tab = st.tabs(["Search (YouTube or Spotify link)", "Upload a file"])
source = None   # dict(url=..., title=..., duration=...) or dict(input=..., title=..., duration=...)

with src_tab:
    c1, c2 = st.columns([5, 1])
    query = c1.text_input("Song", placeholder="Artist - Song title, or a Spotify track link",
                          label_visibility="collapsed")
    st.caption("Spotify links are only used to read the artist and title. The audio comes from YouTube.")
    if c2.button("Search", use_container_width=True) and query.strip():
        try:
            with st.spinner("Searching ..."):
                from audio2sheet.spotify import resolve
                q = resolve(query.strip(), log=lambda *_: None)
                st.session_state.results = cached_search(q)
                st.session_state.query = q
        except Exception as e:
            st.error(str(e))
            st.session_state.results = []
    results = st.session_state.get("results") or []
    if results:
        def fmt(i):
            r = results[i]
            d = int(r["duration"] or 0)
            return f'{r["title"]}  ·  {r["channel"]}  ·  {d // 60}:{d % 60:02d}'
        pick = st.radio("Results", range(len(results)), format_func=fmt)
        r = results[pick]
        source = dict(url=r["url"], title=r["title"], duration=r["duration"] or 600,
                      lyrics_query=st.session_state.get("query"))

with up_tab:
    up = st.file_uploader("Audio file", type=["mp3", "wav", "flac", "ogg", "m4a"])
    if up is not None:
        UPLOAD_DIR.mkdir(exist_ok=True)
        data = up.getvalue()
        path = UPLOAD_DIR / f"{hashlib.md5(data).hexdigest()[:10]}_{up.name}"
        if not path.exists():
            path.write_bytes(data)
        source = dict(input=str(path), title=Path(up.name).stem, duration=audio_duration(path))

# --------------------------------------------------------------------------- options

STEMS = ["none", "vocals", "bass", "other", "drums", "guitar", "piano", "guitar+other"]
TABS = ["none", "guitar", "bass", "guitarra"]

with st.sidebar:
    st.header("Options")
    profile = st.selectbox("Profile", ["(none)", "fado-coimbra"],
                           help="fado-coimbra: guitar+other stems, guitarra melody above E4, octave fix, tremolo, "
                                "rubato tempo, guitarra tab in Coimbra tuning")
    fado = profile == "fado-coimbra"
    stem = st.selectbox("Isolate stem (Demucs)", STEMS, index=STEMS.index("guitar+other") if fado else 0)
    mono = st.toggle("Single melody (pyin)", help="Use a monophonic pitch tracker instead of basic-pitch")

    st.subheader("Notation")
    chords = st.toggle("Chord symbols")
    lead_sheet = st.toggle("Lead sheet (melody + chords)")
    simplify = st.toggle("Simplify (8th-note grid)")
    transpose = st.number_input("Transpose (semitones)", -12, 12, 0)
    instrument = st.selectbox("Write for instrument", INSTRUMENTS)
    tab = st.selectbox("Tablature", TABS, index=TABS.index("guitarra") if fado else 0)
    tuning = st.selectbox("Guitarra tuning", ["coimbra", "lisboa"], disabled=(tab != "guitarra"))
    capo = st.number_input("Capo", 0, 12, 0, disabled=(tab == "none"))

    st.subheader("Portuguese guitar")
    split_on = st.toggle("Keep guitarra melody only", value=fado, help="Drops viola chords and bass below the split pitch")
    split_pitch = st.text_input("Split pitch", "E4", disabled=not split_on)
    octave_fix = st.toggle("Octave correction (paired courses)", value=fado)
    tremolo = st.toggle("Tremolo detection", value=fado)
    rubato = st.toggle("Rubato (variable tempo map)", value=fado)

    st.subheader("Overrides")
    bpm = st.number_input("Tempo (BPM, 0 = detect)", 0, 300, 0, help="A fixed tempo also turns rubato off")
    key = st.text_input("Key (empty = detect)", placeholder="e.g. E minor")

    st.subheader("Extras")
    compare = st.toggle("Side-by-side comparison wav", value=True)
    lyrics = st.toggle("Lyrics (experimental, vocals stem)", disabled=(stem != "vocals"))
    lyrics_lang = st.text_input("Lyrics language", "pt_PT" if fado else "en_US", disabled=not lyrics)

# --------------------------------------------------------------------------- run

if source is None:
    st.info("Search for a song or upload a file to start.")
    st.stop()

dur = max(1.0, float(source["duration"]))
start, end = st.slider("Section (seconds)", 0.0, dur, (0.0, min(dur, 60.0)), step=0.5,
                       help="Shorter sections are much faster to process")

if st.button("Transcribe", type="primary"):
    opts = dict(
        url=source.get("url"), input=source.get("input"), title=source["title"],
        start=start if start > 0 else None, end=end if end < dur else None,
        stem=stem, mono=mono, chords=chords, lead_sheet=lead_sheet, simplify=simplify,
        transpose=int(transpose), instrument=None if instrument.startswith("(") else instrument,
        tab=None if tab == "none" else tab, capo=int(capo) if tab != "none" else 0,
        tuning=tuning if tab == "guitarra" else None,
        split_pitch=split_pitch.strip() if split_on and split_pitch.strip() else None,
        octave_fix=octave_fix, tremolo=tremolo, rubato=rubato,
        bpm=float(bpm) or None, key=key.strip() or None,
        render=True, compare=compare,
        lyrics=lyrics and stem == "vocals", lyrics_query=source.get("lyrics_query") or source["title"],
        lyrics_lang=lyrics_lang,
    )
    try:
        st.session_state.output = run_with_progress(tuple(sorted(opts.items())), float(source["duration"]))
    except Exception as e:
        st.error(f"Failed: {e}")
        st.session_state.output = None

out = st.session_state.get("output")
if out:
    files, info, logs = out
    m1, m2, m3 = st.columns(3)
    m1.metric("Key", info.get("key", "?"))
    m2.metric("Tempo", f'{info.get("bpm", 0):g} BPM')
    m3.metric("Chord changes", len(info.get("chords") or []))
    if info.get("chords"):
        st.caption("Chords: " + " · ".join(info["chords"][:40]))

    st.subheader("Listen")
    a1, a2 = st.columns(2)
    if "original" in files:
        a1.write("Original")
        a1.audio(files["original"][1], format="audio/wav")
    if "render" in files:
        a2.write("Transcription")
        a2.audio(files["render"][1], format="audio/wav")
    if "compare" in files:
        st.write("Side by side (left = original, right = transcription)")
        st.audio(files["compare"][1], format="audio/wav")

    st.subheader("Download")
    order = ["pdf", "musicxml", "midi", "tab", "compare"]
    cols = st.columns(len(order))
    for col, kind in zip(cols, order):
        if kind in files:
            fname, data = files[kind]
            col.download_button(kind.upper() if kind != "musicxml" else "MusicXML", data, file_name=fname,
                                mime=MIME.get(Path(fname).suffix, "application/octet-stream"),
                                use_container_width=True)
    if "pdf" not in files:
        st.caption("No PDF: install MuseScore 4 to enable PDF export.")
    if "tab" in files:
        st.code(files["tab"][1].decode("utf-8"), language=None)
    with st.expander("Log"):
        st.text("\n".join(logs))
