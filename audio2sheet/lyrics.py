"""(Experimental) Fetch lyrics from LRCLIB and align syllables to melody notes.

Synced lyrics (line timestamps) give each line a time window; the line's syllables are
spread over the melody notes that start inside that window. Without timestamps the
lines are spread evenly over the whole melody (rough). Any failure -> no lyrics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .notes import Note

LRCLIB = "https://lrclib.net/api/search"
UA = {"User-Agent": "audio2sheet/0.1 (lyrics alignment)"}


@dataclass
class LyricLine:
    time: Optional[float]     # seconds from song start (None if unsynced)
    text: str


def split_artist_title(text: str) -> Tuple[str, str]:
    text = re.sub(r"\((official|lyric|audio|video|live|hd)[^)]*\)|\[[^\]]*\]", "", text, flags=re.I).strip()
    for sep in (" - ", " – ", " — ", ": "):
        if sep in text:
            a, t = text.split(sep, 1)
            return a.strip(), t.strip()
    return "", text.strip()


def fetch(query: str, duration: Optional[float] = None, timeout: float = 10) -> List[LyricLine]:
    import requests

    artist, title = split_artist_title(query)
    params = {"track_name": title, "artist_name": artist} if artist else {"q": title}
    r = requests.get(LRCLIB, params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    hits = r.json() or []
    if not hits and artist:
        r = requests.get(LRCLIB, params={"q": f"{artist} {title}"}, headers=UA, timeout=timeout)
        r.raise_for_status()
        hits = r.json() or []
    if not hits:
        raise LookupError(f'no lyrics found for "{query}"')
    hits.sort(key=lambda h: (not h.get("syncedLyrics"),
                             abs((h.get("duration") or 0) - duration) if duration else 0))
    best = hits[0]
    if best.get("syncedLyrics"):
        return parse_lrc(best["syncedLyrics"])
    plain = best.get("plainLyrics") or ""
    lines = [LyricLine(None, l.strip()) for l in plain.splitlines() if l.strip()]
    if not lines:
        raise LookupError("lyrics entry is empty (instrumental?)")
    return lines


def parse_lrc(text: str) -> List[LyricLine]:
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*\[(\d+):(\d+(?:\.\d+)?)\](.*)", line)
        if m:
            words = m.group(3).strip()
            if words:
                out.append(LyricLine(int(m.group(1)) * 60 + float(m.group(2)), words))
    return out


def syllabify(line: str, lang: str = "en_US") -> List[Tuple[str, str]]:
    """'hello world' -> [('hel','begin'), ('lo','end'), ('world','single')]"""
    try:
        import pyphen
        dic = pyphen.Pyphen(lang=lang)
    except Exception:
        dic = None
    out = []
    for word in re.findall(r"[\w'’]+[,.!?;:]*", line, flags=re.UNICODE):
        parts = dic.inserted(word).split("-") if dic else [word]
        parts = [p for p in parts if p]
        if len(parts) == 1:
            out.append((parts[0], "single"))
        else:
            out += [(p, "begin" if i == 0 else "end" if i == len(parts) - 1 else "middle") for i, p in enumerate(parts)]
    return out


def _spread(notes: List[Note], sylls: List[Tuple[str, str]]) -> None:
    if not notes or not sylls:
        return
    if len(sylls) > len(notes):            # more syllables than notes: squeeze the rest into the last note
        head, tail = sylls[: len(notes) - 1], sylls[len(notes) - 1:]
        sylls = head + [("".join(s for s, _ in tail), tail[-1][1] if tail[0][1] in ("begin", "single") else "end")]
    for j, syl in enumerate(sylls):
        i = round(j * len(notes) / len(sylls))     # evenly spread; leftover notes become melismas
        notes[min(i, len(notes) - 1)].lyric = syl


def align(melody: List[Note], lines: List[LyricLine], lang: str = "en_US", offset: float = 0.0) -> int:
    """Attach lyric syllables to melody notes in place. offset = section start (s). Returns #syllables placed."""
    melody = sorted(melody, key=lambda n: n.start)
    if not melody:
        return 0
    if all(l.time is not None for l in lines):
        times = [l.time - offset for l in lines]
        end = melody[-1].end + 1
        windows = list(zip(times, times[1:] + [end]))
    else:
        t0, t1 = melody[0].start, melody[-1].end
        step = (t1 - t0) / len(lines)
        windows = [(t0 + i * step, t0 + (i + 1) * step) for i in range(len(lines))]
    placed = 0
    for (w0, w1), line in zip(windows, lines):
        ns = [n for n in melody if w0 - 0.15 <= n.start < w1 - 0.15]
        sylls = syllabify(line.text, lang)
        _spread(ns, sylls)
        placed += min(len(ns), len(sylls)) if ns else 0
    return placed


def add_lyrics(melody: List[Note], query: str, lang: str = "en_US", offset: float = 0.0,
               duration: Optional[float] = None, log=print) -> bool:
    try:
        lines = fetch(query, duration)
        n = align(melody, lines, lang, offset)
        if n == 0:
            raise LookupError("no lyric lines fall inside the transcribed section")
        synced = all(l.time is not None for l in lines)
        log(f"[lyrics] placed {n} syllables ({'synced' if synced else 'unsynced, rough'} lyrics from LRCLIB)")
        return True
    except Exception as e:
        log(f"[lyrics] skipped: {e}")
        return False
