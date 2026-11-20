"""Artist name -> that artist's most-listened-to tracks (metadata only; audio still comes from YouTube).

Uses Spotify's top tracks when SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET are set, otherwise Deezer's free
public API (no key needed). Each track becomes a YouTube search query "Artist - Title".
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

DEEZER = "https://api.deezer.com"


@dataclass
class Track:
    title: str
    artist: str
    album: str = ""
    duration: Optional[float] = None    # seconds
    popularity: float = 0.0             # source-specific score, higher = more listened to
    source: str = ""

    @property
    def query(self) -> str:
        return f"{self.artist} - {self.title}"


class ArtistError(RuntimeError):
    pass


def _norm(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if c.isalnum())


def _pick_artist(cands: List[dict], name: str, fans_key: str) -> dict:
    """Exact (accent-insensitive) name match first, else the most followed candidate."""
    exact = [a for a in cands if _norm(a["name"]) == _norm(name)]
    return max(exact or cands, key=lambda a: a.get(fans_key) or 0)


def _get(url: str, **kw):
    import requests

    try:
        r = requests.get(url, timeout=10, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise ArtistError(f"could not reach {url.split('/')[2]}: {e}")


def deezer_top(name: str, n: int = 10) -> Tuple[str, List[Track]]:
    j = _get(f"{DEEZER}/search/artist", params={"q": name, "limit": 10})
    cands = j.get("data") or []
    if not cands:
        raise ArtistError(f'no artist called "{name}" found')
    art = _pick_artist(cands, name, "nb_fan")
    top = _get(f"{DEEZER}/artist/{art['id']}/top", params={"limit": max(n, 25)}).get("data") or []
    tracks = [Track(t["title"], art["name"], (t.get("album") or {}).get("title", ""), t.get("duration"),
                    float(t.get("rank") or 0), "Deezer") for t in top]
    return art["name"], _dedupe(sorted(tracks, key=lambda t: -t.popularity))[:n]


def spotify_top(name: str, n: int = 10, market: str = "PT") -> Tuple[str, List[Track]]:
    import requests

    try:
        tok = requests.post("https://accounts.spotify.com/api/token", data={"grant_type": "client_credentials"},
                            auth=(os.environ["SPOTIFY_CLIENT_ID"], os.environ["SPOTIFY_CLIENT_SECRET"]), timeout=10)
        tok.raise_for_status()
    except Exception as e:
        raise ArtistError(f"Spotify login failed: {e}")
    h = {"Authorization": f"Bearer {tok.json()['access_token']}"}
    cands = _get("https://api.spotify.com/v1/search", params={"q": name, "type": "artist", "limit": 10},
                 headers=h).get("artists", {}).get("items") or []
    if not cands:
        raise ArtistError(f'no artist called "{name}" found')
    for a in cands:
        a["followers_n"] = (a.get("followers") or {}).get("total", 0)
    art = _pick_artist(cands, name, "followers_n")
    top = _get(f"https://api.spotify.com/v1/artists/{art['id']}/top-tracks", params={"market": market},
               headers=h).get("tracks") or []
    tracks = [Track(t["name"], art["name"], (t.get("album") or {}).get("name", ""),
                    (t.get("duration_ms") or 0) / 1000 or None, float(t.get("popularity") or 0), "Spotify")
              for t in top]
    return art["name"], _dedupe(sorted(tracks, key=lambda t: -t.popularity))[:n]


def _dedupe(tracks: List[Track]) -> List[Track]:
    """Same song on several albums / remasters: keep the most popular one."""
    import re

    seen, out = set(), []
    for t in tracks:
        k = _norm(re.sub(r"\s*[\(\[].*?[\)\]]|\s+-\s+.*(remaster|live|ao vivo|version|versão).*$", "", t.title, flags=re.I))
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def top_tracks(name: str, n: int = 10, log=print) -> Tuple[str, List[Track]]:
    """-> (artist name as found, the artist's n most popular tracks, most popular first)."""
    if not name.strip():
        raise ArtistError("type an artist name")
    if os.environ.get("SPOTIFY_CLIENT_ID") and os.environ.get("SPOTIFY_CLIENT_SECRET"):
        try:
            return spotify_top(name, n)
        except ArtistError as e:
            log(f"[artist] Spotify failed ({e}); using Deezer")
    return deezer_top(name, n)
