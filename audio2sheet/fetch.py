"""Find a song on YouTube with yt-dlp and download its audio as wav."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional


class FetchError(RuntimeError):
    pass


@dataclass
class SearchResult:
    title: str
    channel: str
    duration: Optional[float]
    url: str

    @property
    def duration_str(self) -> str:
        if not self.duration:
            return "?:??"
        m, s = divmod(int(self.duration), 60)
        return f"{m}:{s:02d}"


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise FetchError("ffmpeg not found: pip install imageio-ffmpeg (or install ffmpeg and add it to PATH)")


def _ydl(opts: dict):
    try:
        import yt_dlp
    except ImportError:
        raise FetchError("yt-dlp is not installed: pip install yt-dlp")
    base = {"quiet": True, "no_warnings": True, "noprogress": True}
    base.update(opts)
    return yt_dlp.YoutubeDL(base)


def _explain(e: Exception) -> FetchError:
    msg = str(e)
    low = msg.lower()
    if any(s in low for s in ("getaddrinfo", "timed out", "connection", "unable to download webpage", "network")):
        return FetchError(f"network problem talking to YouTube: {msg.splitlines()[0]}")
    if any(s in low for s in ("unable to extract", "signature", "nsig", "http error 403", "sign in",
                              "requested format is not available", "player response")):
        return FetchError("YouTube download failed - yt-dlp may be outdated. Update it with:\n"
                          "    pip install -U yt-dlp\n"
                          f"(details: {msg.splitlines()[0]})")
    return FetchError(f"yt-dlp error: {msg.splitlines()[0]}")


def search(query: str, n: int = 5) -> List[SearchResult]:
    try:
        with _ydl({"extract_flat": True}) as ydl:
            info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    except FetchError:
        raise
    except Exception as e:
        raise _explain(e)
    out = []
    for ent in (info or {}).get("entries") or []:
        if not ent:
            continue
        url = ent.get("webpage_url") or ent.get("url") or f"https://www.youtube.com/watch?v={ent.get('id')}"
        out.append(SearchResult(title=ent.get("title") or "?", channel=ent.get("channel") or ent.get("uploader") or "?",
                                duration=ent.get("duration"), url=url))
    if not out:
        raise FetchError(f'no YouTube results for "{query}"')
    return out


def format_results(results: List[SearchResult]) -> str:
    return "\n".join(f"  {i}. {r.title}  |  {r.channel}  |  {r.duration_str}" for i, r in enumerate(results, 1))


def choose(results: List[SearchResult], auto: bool = False,
           ask: Callable[[str], str] = input) -> SearchResult:
    if auto or len(results) == 1:
        return results[0]
    while True:
        ans = ask(f"Pick [1-{len(results)}] (Enter = 1): ").strip()
        if not ans:
            return results[0]
        if ans.isdigit() and 1 <= int(ans) <= len(results):
            return results[int(ans) - 1]
        print("  invalid choice")


def safe_name(text: str, max_len: int = 60) -> str:
    text = re.sub(r"[^\w\s\-]", "", text, flags=re.UNICODE).strip()
    return re.sub(r"\s+", "_", text)[:max_len] or "song"


def download_wav(url: str, workdir: Path, name: str = "download", log=print) -> Path:
    """Download best audio, convert to 44.1 kHz wav with ffmpeg, delete the original download."""
    ffmpeg = find_ffmpeg()
    workdir.mkdir(parents=True, exist_ok=True)
    log("[fetch] downloading audio ...")
    try:
        with _ydl({"format": "bestaudio/best", "outtmpl": str(workdir / f"{name}.%(ext)s"),
                   "noplaylist": True}) as ydl:
            info = ydl.extract_info(url, download=True)
            raw = Path(ydl.prepare_filename(info))
    except FetchError:
        raise
    except Exception as e:
        raise _explain(e)
    if not raw.exists():
        cands = [p for p in workdir.glob(f"{name}.*") if p.suffix != ".wav"]
        if not cands:
            raise FetchError("download finished but the audio file is missing")
        raw = cands[0]

    wav = workdir / f"{name}.wav"
    log("[fetch] converting to wav (ffmpeg)")
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-vn", "-ac", "2", "-ar", "44100", str(wav)],
                       capture_output=True, text=True)
    raw.unlink(missing_ok=True)
    if r.returncode != 0 or not wav.exists():
        raise FetchError(f"ffmpeg conversion failed: {r.stderr.strip()[:300]}")
    return wav
