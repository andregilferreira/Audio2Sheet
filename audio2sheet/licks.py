"""Lick model: which melodic moves are typical, learned from tabs of real pieces.

Coimbra fado (and Carlos Paredes) reuse the same phrases across pieces: runs, turns, cadences.
The model counts interval n-grams (sizes of consecutive melodic steps, in semitones) in a corpus
of tabs. Intervals don't depend on the key or the tuning, so a phrase learned in D minor
also helps in G minor.

The melody tracker (guitarra.track_melody) uses it as a prior: between two transcription candidates
that sound equally likely, it prefers the one that continues a known lick.

Train / extend it with   python tools/build_licks.py   (reads tabs/Pautas/*.pdf, tabs/*.txt, tabs/*.musicxml).
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MAX_INT = 12                     # intervals are clamped to +-an octave
N_SYMBOLS = 2 * MAX_INT + 1
DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "licks.json"


def intervals(pitches: Sequence[int]) -> List[int]:
    return [max(-MAX_INT, min(MAX_INT, b - a)) for a, b in zip(pitches, pitches[1:])]


class LickModel:
    """Interval trigram model (two previous intervals -> next interval), Witten-Bell style smoothing."""

    def __init__(self, order: int = 3, k: float = 3.0):
        self.order = order            # number of intervals in the longest n-gram
        self.k = k                    # smoothing strength: higher = trust long contexts less
        self.counts: List[Counter] = [Counter() for _ in range(order)]   # counts[n-1][(i1..in)]
        self.ctx: List[Counter] = [Counter() for _ in range(order)]      # counts of the context prefix
        self.songs: List[str] = []
        self._cache: Dict[Tuple[int, ...], float] = {}

    # ------------------------------------------------------------------ training
    def add(self, pitches: Sequence[int], name: str = "") -> None:
        iv = intervals(list(pitches))
        for n in range(1, self.order + 1):
            for j in range(len(iv) - n + 1):
                g = tuple(iv[j:j + n])
                self.counts[n - 1][g] += 1
                self.ctx[n - 1][g[:-1]] += 1
        if name:
            self.songs.append(name)
        self._cache.clear()

    @property
    def size(self) -> int:
        return sum(self.counts[0].values())

    # ------------------------------------------------------------------ scoring
    def prob(self, context: Sequence[int], nxt: int) -> float:
        """P(next interval | previous intervals). context may be shorter than order-1 (start of a phrase)."""
        nxt = max(-MAX_INT, min(MAX_INT, nxt))
        context = tuple(max(-MAX_INT, min(MAX_INT, c)) for c in context)[-(self.order - 1):] if self.order > 1 else ()
        key = context + (nxt,)
        if key in self._cache:
            return self._cache[key]
        p = 1.0 / N_SYMBOLS
        for n in range(1, len(context) + 2):            # unigram, bigram, trigram ...
            ctx = context[len(context) - (n - 1):] if n > 1 else ()
            c_ctx = self.ctx[n - 1][ctx]
            if c_ctx == 0:
                break
            lam = c_ctx / (c_ctx + self.k)
            p = lam * self.counts[n - 1][ctx + (nxt,)] / c_ctx + (1 - lam) * p
        self._cache[key] = p
        return p

    def logprob(self, context: Sequence[int], nxt: int) -> float:
        return math.log(self.prob(context, nxt))

    def sequence_logprob(self, pitches: Sequence[int]) -> float:
        iv = intervals(pitches)
        return sum(self.logprob(iv[max(0, j - self.order + 1):j], iv[j]) for j in range(len(iv)))

    def common_licks(self, length: int = 3, top: int = 10) -> List[Tuple[Tuple[int, ...], int]]:
        """Most frequent interval patterns (for display / sanity checks)."""
        return self.counts[length - 1].most_common(top) if length <= self.order else []

    # ------------------------------------------------------------------ io
    def to_json(self) -> dict:
        return {"order": self.order, "k": self.k, "songs": self.songs,
                "counts": [{",".join(map(str, g)): c for g, c in cnt.items()} for cnt in self.counts]}

    @classmethod
    def from_json(cls, d: dict) -> "LickModel":
        m = cls(d["order"], d.get("k", 3.0))
        m.songs = list(d.get("songs", []))
        for n, cnt in enumerate(d["counts"]):
            for g, c in cnt.items():
                g = tuple(int(x) for x in g.split(","))
                m.counts[n][g] = c
                m.ctx[n][g[:-1]] += c
        return m

    def save(self, path: Path = DEFAULT_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False), encoding="utf-8")
        return path


def build(corpus: Iterable[Tuple[str, Sequence[int]]], order: int = 3, k: float = 3.0) -> LickModel:
    m = LickModel(order, k)
    for name, pitches in corpus:
        m.add(pitches, name)
    return m


_default: Optional[LickModel] = None


def load(path: Optional[Path] = None) -> Optional[LickModel]:
    """The bundled model (audio2sheet/data/licks.json), or None if it hasn't been built."""
    global _default
    path = Path(path) if path else DEFAULT_PATH
    if path == DEFAULT_PATH and _default is not None:
        return _default
    if not path.exists():
        return None
    m = LickModel.from_json(json.loads(path.read_text(encoding="utf-8")))
    if path == DEFAULT_PATH:
        _default = m
    return m
