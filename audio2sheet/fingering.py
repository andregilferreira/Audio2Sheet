"""Which string a guitarra player uses for each note, learned from real tabs.

The same pitch can be played on 2-3 courses. The plain fret assignment (tab.assign_frets) only minimises
hand movement, so it often picks a different string than the published tabs (e.g. D5 as fret 5 on the
1st course where Paredes plays fret 7 on the 2nd). This model counts (string, fret) in tab PDFs and turns
them into P(string | pitch). Frets are tuning-agnostic: Coimbra and Lisboa share the same intervals, so
one model serves both.

    python tools/build_licks.py    # rebuilds data/licks.json and data/fingering.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "fingering.json"
INTERVALS = [2, 5, 5, 2, 7]       # gaps between the guitarra courses (B A E B A D / A G D A G C)


class FingeringModel:
    def __init__(self, counts: Optional[Dict[Tuple[int, int], float]] = None, alpha: float = 0.5):
        self.counts: Dict[Tuple[int, int], float] = dict(counts or {})
        self.alpha = alpha

    def add(self, string: int, fret: int, w: float = 1.0) -> None:
        self.counts[(string, fret)] = self.counts.get((string, fret), 0.0) + w

    def logp(self, string: int, fret: int, opens: Sequence[int]) -> float:
        """log P(this string | the pitch), over the strings that can play that pitch."""
        pitch = opens[string - 1] + fret
        alts = [(s + 1, pitch - o) for s, o in enumerate(opens) if 0 <= pitch - o <= 24]
        tot = sum(self.counts.get(a, 0.0) + self.alpha for a in alts)
        return math.log((self.counts.get((string, fret), 0.0) + self.alpha) / tot)

    def to_json(self) -> dict:
        return {"alpha": self.alpha, "counts": [[s, f, n] for (s, f), n in sorted(self.counts.items())]}

    @classmethod
    def from_json(cls, d: dict) -> "FingeringModel":
        return cls({(s, f): n for s, f, n in d["counts"]}, d.get("alpha", 0.5))

    def save(self, path: Path = DEFAULT_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json()), encoding="utf-8")
        return path


def build(tabs: Iterable[Tuple[str, List[List[Tuple[int, int]]]]]) -> FingeringModel:
    """tabs: (name, columns) with columns = [[(string, fret), ...], ...]. Melody (top) notes count fully,
    accompaniment notes half."""
    m = FingeringModel()
    for _, cols in tabs:
        for col in cols:
            top = min(col, key=lambda sf: sf[0] * 100 - sf[1])  # highest string, then highest fret
            for s, f in col:
                m.add(s, f, 1.0 if (s, f) == top else 0.5)
    return m


def fits(strings: Sequence[int]) -> bool:
    """True for a 6-course guitarra tuning (the only instrument the model was trained on)."""
    return len(strings) == 6 and [strings[i] - strings[i + 1] for i in range(5)] == INTERVALS


_cache: dict = {}


def load(path: Path = DEFAULT_PATH) -> Optional[FingeringModel]:
    if path not in _cache:
        try:
            _cache[path] = FingeringModel.from_json(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            _cache[path] = None
    return _cache[path]
