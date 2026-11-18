"""Spotify link/name -> "Artist - Title" (METADATA ONLY; audio always comes from YouTube).

With SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET set, the official Web API is used.
Otherwise the public track page's <title> / og: tags are parsed.
"""
from __future__ import annotations

import html
import os
import re
from typing import Optional, Tuple

TRACK_RE = re.compile(r"(?:open\.spotify\.com/(?:intl-[a-z]{2}(?:-[a-z]{2})?/)?track/|spotify:track:)([A-Za-z0-9]{22})")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "en"}


def track_id(text: str) -> Optional[str]:
    m = TRACK_RE.search(text)
    return m.group(1) if m else None


def _meta(page: str, prop: str) -> Optional[str]:
    m = re.search(rf'<meta[^>]+(?:property|name)="{re.escape(prop)}"[^>]+content="([^"]*)"', page) or \
        re.search(rf'<meta[^>]+content="([^"]*)"[^>]+(?:property|name)="{re.escape(prop)}"', page)
    return html.unescape(m.group(1)).strip() if m else None


def parse_track_page(page: str) -> Tuple[str, str]:
    """Return (artist, title) from a Spotify track page."""
    t = re.search(r"<title>(.*?)</title>", page, re.S)
    if t:
        text = html.unescape(t.group(1)).strip()
        m = re.match(r"(.+?) - song(?: and lyrics)? by (.+?) \| Spotify", text)
        if m:
            return m.group(2).strip(), m.group(1).strip()
    title = _meta(page, "og:title")
    desc = _meta(page, "og:description") or ""
    musician = _meta(page, "music:musician_description")
    if title and musician:
        return musician, title
    if title and " · " in desc:          # "Artist · Album · Song · 2011"
        artist = desc.split(" · ")[0].strip()
        if artist and artist != title:
            return artist, title
    raise LookupError("could not read artist/title from the Spotify page")


def _api(tid: str) -> Tuple[str, str]:
    import requests

    cid, secret = os.environ["SPOTIFY_CLIENT_ID"], os.environ["SPOTIFY_CLIENT_SECRET"]
    tok = requests.post("https://accounts.spotify.com/api/token", data={"grant_type": "client_credentials"},
                        auth=(cid, secret), timeout=10)
    tok.raise_for_status()
    r = requests.get(f"https://api.spotify.com/v1/tracks/{tid}",
                     headers={"Authorization": f"Bearer {tok.json()['access_token']}"}, timeout=10)
    r.raise_for_status()
    j = r.json()
    return ", ".join(a["name"] for a in j["artists"]), j["name"]


def resolve(text: str, log=print) -> str:
    """Spotify URL/URI or a plain name -> YouTube search query "Artist - Title"."""
    tid = track_id(text)
    if not tid:
        return text.strip()                     # plain name: use as-is
    if os.environ.get("SPOTIFY_CLIENT_ID") and os.environ.get("SPOTIFY_CLIENT_SECRET"):
        artist, title = _api(tid)
        log("[spotify] metadata via Web API")
    else:
        import requests

        r = requests.get(f"https://open.spotify.com/track/{tid}", headers=UA, timeout=10)
        r.raise_for_status()
        artist, title = parse_track_page(r.text)
        log("[spotify] metadata from the public track page")
    query = f"{artist} - {title}"
    log(f'[spotify] "{query}" (audio will come from YouTube)')
    return query
