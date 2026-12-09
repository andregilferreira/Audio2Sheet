# Audio2Sheet

[![Tests](https://github.com/andregilferreira/Audio2Sheet/actions/workflows/tests.yml/badge.svg)](https://github.com/andregilferreira/Audio2Sheet/actions/workflows/tests.yml)

**Turn any recording into sheet music and guitar tabs.** Give it an audio file, a YouTube search or a Spotify link. It isolates the instrument, transcribes the notes and exports **MIDI, MusicXML and PDF**, with chord symbols and tablature.

![Audio2Sheet web app](docs/screenshots/app.png)

## Demo: from recording to score
Input: the first 16 seconds of [*Romance Anónimo*, played on classical guitar by Jim Greeninger](https://commons.wikimedia.org/wiki/File:Romance_An%C3%B3nimo_(Jeux_interdits).ogg) (public domain, CC0).

```
python transcribe.py romance.ogg --start 0 --end 16 --tab guitar --chords
```

Output (first 6 bars of the PDF), with chord symbols, a piano grand staff and guitar tab:

![Score and tab generated from the recording](docs/screenshots/demo-score.png)

This is the raw output, not corrected by hand. A fingerpicked piece where every note rings into the next is hard for automatic transcription, so expect some wrong notes and rhythms.

## Highlights
- **Full pipeline:** stem separation (Demucs) → note transcription (basic-pitch, or pyin/CREPE for single melodies) → tempo, key and quantisation (music21) → export.
- **Chord recognition:** beat-synced chroma features, chord templates and Viterbi smoothing.
- **Tab fingering by dynamic programming:** picks string and fret so the hand moves as little as possible.
- **Portuguese guitar mode (Coimbra fado):** follows the melody through the accompaniment with a beam search, and learns fingering from published tabs. Fingering matches the published tab **87%** of the time, up from 53% with the rule-based method (leave-one-out evaluation).
- **Web app (Streamlit)** with live progress, A/B listening against the original, and downloads.
- **Tested:** pytest suite with synthesised audio, no network needed.

## Tech
Python 3.11 · PyTorch / Demucs · basic-pitch (ONNX) · librosa · music21 · Streamlit · yt-dlp · pytest

## What I learned
- **Hard problems are often not where they look.** When a fado piece came out "completely wrong", most of the notes were actually right: the real fault was which string and fret the tab put them on. Measuring before fixing pointed me at the right problem.
- **Data beat my hand-written rules.** Learning string and fret choices from published tabs raised the match with the real tab from 53% to 87%, where tuning the rule by hand had stalled.
- **Honest evaluation matters.** I test each song with a model that never saw that song (leave-one-out). Done that way, several melody-tracking ideas that looked better turned out to score the same (about 0.58), and the README says so.

---

## Install

Needs **Python 3.11** (basic-pitch and Demucs don't support 3.13+ yet). With [uv](https://docs.astral.sh/uv/):

The environment is ~3 GB (PyTorch, TensorFlow), so it lives **outside OneDrive** in `%USERPROFILE%\.venvs\audio2sheet`. Inside a synced folder it would fill the cloud storage. Use `--link-mode copy`, because uv's default hard links clash with OneDrive.

```powershell
$V = "$env:USERPROFILE\.venvs\audio2sheet"
uv venv --python 3.11 $V
uv pip install --python $V --link-mode copy -r requirements.txt
uv pip install --python $V --link-mode copy --no-deps basic-pitch==0.4.0
& "$V\Scripts\activate"
```

Then start the app with **`run_app.bat`** (double-click), or `streamlit run app.py` in the activated environment.

Why `--no-deps`: on Python 3.11, basic-pitch declares TensorFlow 2.15 as required. That clashes with Streamlit's protobuf version, and basic-pitch doesn't need it because it runs on its bundled ONNX model. `requirements.txt` lists its real dependencies instead.

Optional:
- **MuseScore 4** (https://musescore.org) for PDF export. It is found automatically on PATH (`mscore`/`musescore`) or in `C:\Program Files\MuseScore 4`.
- **CREPE** for `--mono --mono-engine crepe`. Its old setup script needs `pkg_resources`, so build it with an older setuptools:
  `"setuptools<81" | Out-File -Encoding ascii bc.txt; uv pip install --python $V --link-mode copy --build-constraint bc.txt crepe tensorflow-cpu`.
  This only adds packages (protobuf/numpy/Streamlit are untouched). basic-pitch is pinned to its ONNX model, so TensorFlow being present doesn't affect it.

The first `--stem` run downloads the Demucs model (~80 MB).

## Usage

```powershell
python transcribe.py song.mp3 --stem vocals --out output/
python transcribe.py flute.wav --mono                 # single melody, librosa pyin
python transcribe.py flute.wav --mono --mono-engine crepe
python transcribe.py song.wav --bpm 96                # force the tempo
```

| Flag | Meaning |
|---|---|
| `--stem vocals\|bass\|other\|drums\|none` | isolate one stem with Demucs first (default `none`) |
| `--mono` | single-melody input: pitch tracking (pyin/CREPE) instead of basic-pitch |
| `--mono-engine pyin\|crepe` | pitch tracker for `--mono` (default `pyin`) |
| `--bpm N` | force the tempo instead of estimating it |
| `--out DIR` | output folder (default `output/`) |
| `--name NAME` | base name of the output files |
| `--no-pdf` | skip the MuseScore PDF |

### From a song name (YouTube)

```powershell
python transcribe.py --search "Artist - Song title" --stem vocals --out output/
python transcribe.py --search "Beethoven Fur Elise" --auto --start 30 --end 50   # just one section
```

The tool shows the top 5 YouTube results (title, channel, duration) and asks you to pick one (Enter = 1). It downloads the audio only, converts it to wav with ffmpeg, runs the pipeline, and deletes the audio afterwards.

| Flag | Meaning |
|---|---|
| `--search "QUERY"` | search YouTube instead of using a local file |
| `--auto` | take the first result without asking |
| `--keep-audio` | keep the downloaded wav (or the section) in `--out` |
| `--start S` / `--end S` | transcribe only this section, in seconds (also works for local files) |

### From an artist (top 10)

```powershell
python transcribe.py --artist "Carlos Paredes" --profile fado-coimbra --start 0 --end 45
```

Lists the artist's 10 most-listened-to songs, you pick one, then the YouTube search runs as usual (`--auto` takes the most popular). The ranking comes from Deezer's free public API (no key). With working `SPOTIFY_CLIENT_ID`/`SPOTIFY_CLIENT_SECRET` it uses Spotify's top tracks instead, and falls back to Deezer if Spotify fails. In the web app this is the **Artist: top 10** tab.

ffmpeg: a system `ffmpeg` on PATH is used if present. Otherwise the bundled one from `imageio-ffmpeg` is used, so nothing extra needs installing.

Troubleshooting: if downloads start failing with "Unable to extract", "signature" or 403 errors, YouTube changed something. Update yt-dlp with `pip install -U yt-dlp`, and the tool will suggest that too.

Outputs: `NAME.mid`, `NAME.musicxml`, `NAME.pdf` (when MuseScore is available).

Notes on notation:
- The tempo is estimated with librosa beat tracking and folded into 60–180 BPM. Notes are quantized to a 16th-note grid in 4/4.
- The key comes from music21's key analysis. Flats are used for flat keys.
- Clef: treble or bass based on the melody's range. Music that spans both registers gets a grand staff (split at middle C).

## More features

All features are optional and can be combined.

```powershell
# chord symbols above the staff / lead sheet (top melody line + chords only)
python transcribe.py song.mp3 --chords
python transcribe.py song.mp3 --lead-sheet --simplify

# tablature: extra TAB staff in the MusicXML + NAME_tab.txt (ASCII)
python transcribe.py riff.wav --tab guitar --capo 2
python transcribe.py --search "Artist - Song" --stem bass --tab bass

# transposition
python transcribe.py song.mp3 --transpose -2                       # concert pitch, 2 semitones down
python transcribe.py --search "Artist - Song" --stem vocals --instrument alto-sax   # written for Eb alto sax

# easier reading
python transcribe.py song.mp3 --simplify

# check by ear: NAME_render.wav, and NAME_compare.wav (left = original, right = transcription)
python transcribe.py song.mp3 --compare

# fix wrong detection
python transcribe.py song.mp3 --bpm 68 --key "F# minor"

# lyrics (experimental)
python transcribe.py --search "Adele - Someone Like You" --stem vocals --mono --lyrics --start 60 --end 90
```

| Flag | What it does |
|---|---|
| `--chords` | Chord recognition (beat-synced chroma + maj/min/7/m7 templates + Viterbi smoothing) → chord symbols |
| `--lead-sheet` | Keeps only the highest note at each moment (one staff) and adds chord symbols |
| `--tab guitar\|bass`, `--capo N` | Fingering by dynamic programming: minimises hand-position shifts and keeps each chord within 4 frets. Notes out of range are moved by octaves |
| `--transpose N` | Shifts notes, chord symbols and a forced `--key` by N semitones |
| `--instrument NAME` | Writes the melody in that instrument's written key: trumpet, clarinet, soprano-sax (+M2), alto-sax (+M6), tenor-sax (+M9), bari-sax (+M13), horn (+P5), flute, violin. Implies a single melody line |
| `--simplify` | Drops notes shorter than a 16th, merges repeated notes, uses an 8th-note grid |
| `--render` / `--compare` | Renders the MIDI to wav / also makes the side-by-side stereo file |
| `--soundfont FILE.sf2` | Soundfont for FluidSynth |
| `--bpm N`, `--key "E minor"` | Override detection. `--key` is the key of the recording, shifted by `--transpose` |
| `--lyrics` | Needs `--stem vocals`. Fetches lyrics from [LRCLIB](https://lrclib.net) and spreads syllables over the melody notes (line timestamps when available). Never fails the run |
| `--lyrics-query "Artist - Title"`, `--lyrics-lang pt_PT` | Lyrics lookup text / hyphenation language |

### What each feature needs

| Feature | Needs | Without it |
|---|---|---|
| PDF | MuseScore 4 | PDF skipped. MusicXML opens in MuseScore, Finale, Sibelius, Dorico |
| `--render`/`--compare` | FluidSynth + a `.sf2` soundfont, for realistic sound | A built-in additive synth is used, which is plain but fine for checking notes |
| `--search` | Internet. ffmpeg is bundled | – |
| `--lyrics` | Internet (LRCLIB, free, no key) | Lyrics skipped with a message |
| `--mono-engine crepe` | `pip install crepe` (TensorFlow) | Use `pyin` (default) |

FluidSynth on Windows (not on winget): download `fluidsynth-*-win10-x64-cpp11.zip` from https://github.com/FluidSynth/fluidsynth/releases and unzip it so the exe is at `%USERPROFILE%\.audio2sheet\fluidsynth\bin\fluidsynth.exe` (also found on PATH or in `C:\Program Files\FluidSynth\bin`). Then put a free General MIDI soundfont, e.g. [GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS), in `%USERPROFILE%\.audio2sheet\soundfonts\`, or pass `--soundfont`, or set `A2S_SOUNDFONT`. The compare file is cut to the original's length, so FluidSynth's release tail is dropped.

MuseScore: `winget install --id Musescore.Musescore -e`.

## Portuguese guitar (Coimbra fado)

```powershell
python transcribe.py --spotify https://open.spotify.com/track/<id> --profile fado-coimbra --start 20 --end 50
python transcribe.py --spotify "Balada da Despedida" --profile fado-coimbra --tuning lisboa --split-pitch D4
python transcribe.py fado.wav --stem guitar+other --split-pitch E4 --octave-fix --tremolo --rubato --tab guitarra
```

| Flag | What it does |
|---|---|
| `--spotify URL\|NAME` | Uses Spotify only for the artist and title, then searches YouTube for the audio. Audio is never downloaded from Spotify. With `SPOTIFY_CLIENT_ID`/`SPOTIFY_CLIENT_SECRET` set it uses the Web API, otherwise it reads the public track page. |
| `--stem guitar+other` | Demucs `htdemucs_6s` guitar + other stems summed. The model splits the guitarra between the two; the guitar stem alone lost most of the melody (29% vs 75% of the notes on the Balada 88/89 intro). `--stem guitar` still works |
| `--melody fill` | Default of the profile. Keeps the top voice above `--split-pitch`, and where that leaves a hole of `--fill-gap` seconds or more (1.5 by default), the melody tracker fills it. This is for pieces whose melody drops below the split, like Paredes' Verdes Anos, which otherwise came out with long stretches missing |
| `--melody track` | Melody tracker only: follows the guitarra line through the viola accompaniment with a beam search (loudness, register relative to the surrounding melody, leap size, licks). No split at all |
| `--licks` / `--no-licks` | With `--melody fill`/`track`: the tracker also prefers phrases from the lick model (below). On by default |
| `--split-pitch E4` | Keeps the top voice at or above this pitch and drops viola chords and bass. Short dips below it inside a run are kept. Alone it's `--melody split`; with the profile it sets the split used by `fill` |
| `--octave-fix` | Merges simultaneous octave doubles from the paired courses and folds isolated octave jumps back |
| `--tremolo`, `--tremolo-rate 8` | Fast same-pitch repeats (more than 8 per second) become one sustained note with a tremolo mark (`~` in the ASCII tab) |
| `--rubato` | Variable tempo map from beat tracking, with tempo marks where the tempo changes more than 8%. Uses madmom if installed, otherwise librosa. `--bpm` turns it off |
| `--tab guitarra --tuning coimbra\|lisboa` | 6-course tab. Coimbra A4 G4 D4 A3 G3 C3, Lisboa B4 A4 E4 B3 A3 D3 (1st→6th course). The fingering minimises hand shifts. `--max-fret` defaults to 17 |
| `--profile fado-coimbra` | Turns all of the above on (Coimbra tuning, `--melody fill` with split at E4, lick model, lyrics language pt_PT). Explicit flags override the preset, e.g. `--no-tremolo` |

The Streamlit app has the same options, plus a **Profile** dropdown, and accepts a Spotify link in the search box.

### Lick model (learning from tabs)

Coimbra pieces reuse the same phrases: runs, turns, trills, cadences. `tools/build_licks.py` reads every tab it can and counts which melodic moves follow each other (interval n-grams, so the key and tuning don't matter). The result, `audio2sheet/data/licks.json`, steers the melody tracker towards phrases that really occur in this repertoire.

Measured leave-one-out on the 8 reference songs (`tools/eval_melody.py`, mean F-score of the melody notes): old split, tracker only, and split + tracker in the holes all score about 0.58. Results per song move by a few points either way. With only 9 readable tabs the lick model doesn't measurably help yet. More tabs should help it.

### Fingering model (which string, which fret)

The same note can be played on 2–3 courses. `tools/build_licks.py` also counts which string/fret the tab PDFs use for each note and saves it in `audio2sheet/data/fingering.json`. The tab writer uses it automatically for guitarra tunings (Coimbra and Lisboa share the same intervals, so one model serves both). Measured leave-one-out on the 9 tab PDFs (`tools/eval_fingering.py`), the share of melody notes on the same string and fret as the published tab:

| | All tabs | Verdes Anos |
|---|---|---|
| Hand-position rule only | 53% | 52% |
| With the fingering model | 87% | 96% |

For example, the opening of Verdes Anos is now 7-5-3 on the 2nd course, as Paredes plays it, instead of 5-3-1 on the 1st.

The tab PDFs and reference transcriptions used to build and evaluate these models are not included in this repository (they are copyrighted scores). The trained models (`licks.json`, `fingering.json`) are.

To teach it more, put tabs in `tabs/licks/` (ASCII `.txt`, `.musicxml`/`.mxl`, `.mid`) or tab PDFs in `tabs/Pautas/`, then run:

```powershell
python tools/build_licks.py          # rebuild audio2sheet/data/licks.json and fingering.json
python tools/eval_melody.py          # check: old split vs tracker vs tracker + licks, leave-one-out
python tools/eval_fingering.py       # check: string/fret choice vs the published tabs, leave-one-out
```

PDFs only work when their fret numbers are real text (MuseScore / Guitar Pro exports). Scanned or outlined PDFs are skipped. Don't put the app's own transcriptions in `tabs/licks/`, or it will learn its own mistakes. The evaluation always trains without the song it scores.

## Sheet music ↔ tab

```powershell
python convert_tab.py my_tab.txt                                  # tab -> sheet music (tuning read from the tab)
python convert_tab.py my_tab.txt --tuning lisboa --bpm 70 --beats 3
python convert_tab.py score.musicxml --tab guitarra --tuning coimbra   # sheet music -> tab
python convert_tab.py score.mid --tab guitar --capo 2 --melody-only
```

- **Tab → sheet**: reads ASCII tabs, both this app's (exact rhythm) and the usual internet ones (`e|---3---|`). Rhythm in those is estimated from note spacing inside each bar, rounded to 16ths. Writes MusicXML (notation plus the original tab with its fingering), MIDI and PDF. Tuning is detected from the header or the string names (`e B G D A E` = guitar, 4 strings = bass), or set with `--tuning guitar|bass|coimbra|lisboa`.
- **Sheet → tab**: reads MusicXML (`.musicxml`, `.mxl`, `.xml`, e.g. exported from MuseScore) or MIDI and writes an ASCII tab and MusicXML with a TAB staff, for guitar, bass or guitarra. The fingering is the same one the transcriber uses, with the fewest hand shifts. `--part N` picks one part of the score and `--transpose N` shifts it first.

In the web app: sidebar **Mode → Convert sheet ↔ tab**. You can also paste a tab there. PDF and image scores aren't read (that needs optical music recognition); export them to MusicXML first.

## Web UI

```powershell
streamlit run app.py
```

Search box → pick a result (or upload a file) → choose a section with the slider → set options in the sidebar → **Transcribe**. While it runs, a status box shows the current step in plain words (e.g. "Separating the guitar + other stem: chunk 3 of 7"), the % done, the time left and the finished steps with their durations. Instrument separation reports real progress; the other steps are estimated from the audio length. Measured step times are saved in `~\.audio2sheet\timings.json`, so the estimates adapt to your PC. You can play the original against the transcription (plus the side-by-side mix) and download PDF / MusicXML / MIDI / tab. Results are cached per song + section + options, so changing back to earlier settings is instant.

## Tests

```powershell
python -m pytest tests
```

The core test generates a sine-wave melody (C D E F G A G E C, 120 BPM) and checks that both the pyin and basic-pitch paths reproduce exactly those notes in C major. Other tests cover:
- chords: synthesized C–F–G–C and Am–Dm
- tab fingering: scale in one position, capo, chord span, range folding
- alto-sax transposition
- simplify
- the stereo compare file
- lyrics alignment, with LRCLIB stubbed
- YouTube search parsing and error hints, with yt-dlp mocked
- a full run with all notation options

The tests need no network.
