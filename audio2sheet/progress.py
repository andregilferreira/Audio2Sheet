"""Progress tracking for a pipeline run: current step, % done and time left.

The pipeline calls tracker.step(key, message) when a step starts and tracker.update(fraction) inside long
steps that can report real progress (Demucs). Each step has an estimated duration, from the audio length
and per-step speed factors. After a run, the measured durations are folded into
~/.audio2sheet/timings.json, so estimates adapt to this PC.

Between events, a ticker thread re-reports every second, moving the bar inside the current step by
elapsed time (capped at 95% of the step) so the bar and the ETA keep moving during long steps.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

TIMINGS = Path.home() / ".audio2sheet" / "timings.json"

# (constant seconds, seconds per second of audio) on a typical CPU-only PC; refined by TIMINGS
DEFAULTS: Dict[str, tuple] = {
    "download": (4.0, 0.04),      # per second of the WHOLE song (downloaded before cutting)
    "section": (1.0, 0.015),      # per second of the whole song (it is read to cut the section)
    "separate": (8.0, 0.9),       # Demucs; htdemucs_6s is the slow one
    "transcribe": (4.0, 0.25),
    "cleanup": (0.3, 0.002),
    "tempo": (1.0, 0.06),
    "lyrics": (3.0, 0.0),
    "chords": (1.0, 0.04),
    "score": (2.0, 0.03),
    "tab": (0.5, 0.01),
    "pdf": (8.0, 0.02),
    "render": (2.0, 0.05),
    "compare": (0.5, 0.01),
}

LABELS = {
    "download": "Downloading the audio",
    "section": "Cutting the section",
    "separate": "Separating the instruments",
    "transcribe": "Listening for notes",
    "cleanup": "Cleaning up the melody",
    "tempo": "Following the tempo",
    "lyrics": "Fetching the lyrics",
    "chords": "Recognising the chords",
    "score": "Writing the score",
    "tab": "Working out the tab fingering",
    "pdf": "Engraving the PDF (MuseScore)",
    "render": "Playing back the transcription",
    "compare": "Making the side-by-side file",
}


@dataclass
class State:
    fraction: float                 # 0..1 overall
    eta: Optional[float]            # seconds left, None while unknown
    elapsed: float
    step: str                       # current step key ('' when finished)
    label: str                      # human label of the current step
    message: str                    # what exactly is happening now
    done: List[tuple] = field(default_factory=list)   # (label, summary, seconds) of finished steps
    finished: bool = False


def _load_factors() -> Dict[str, float]:
    try:
        return {k: float(v) for k, v in json.loads(TIMINGS.read_text(encoding="utf-8")).items()}
    except Exception:
        return {}


def _save_factors(f: Dict[str, float]) -> None:
    try:
        TIMINGS.parent.mkdir(parents=True, exist_ok=True)
        TIMINGS.write_text(json.dumps(f, indent=1), encoding="utf-8")
    except Exception:
        pass


class Tracker:
    def __init__(self, steps: List[str], audio_seconds: float, callback: Optional[Callable[[State], None]] = None,
                 heavy_separation: bool = True, tick: float = 1.0, full_seconds: Optional[float] = None):
        self.steps = list(steps)
        self.callback = callback
        self.factors = _load_factors()
        self.heavy = heavy_separation
        self.audio_seconds = audio_seconds
        self.full_seconds = full_seconds or audio_seconds   # whole recording (download / cutting)
        self._base: Optional[float] = None     # step fraction reached before real progress started
        self._last_fraction = 0.0
        self.t0 = time.monotonic()
        self.cur: Optional[str] = None
        self.cur_t0 = 0.0
        self.cur_frac: Optional[float] = None   # real progress inside the step, if reported
        self.message = "Getting ready ..."
        self.done: List[tuple] = []
        self.measured: Dict[str, float] = {}
        self._summary = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ticker = None
        if callback and tick:
            self._ticker = threading.Thread(target=self._tick, args=(tick,), daemon=True)
            try:   # inside Streamlit: let the ticker thread update the page of this session
                from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
                ctx = get_script_run_ctx(suppress_warning=True)
                if ctx:
                    add_script_run_ctx(self._ticker, ctx)
            except Exception:
                pass

    # ------------------------------------------------------------- estimates
    def estimate(self, key: str) -> float:
        c, per = DEFAULTS.get(key, (1.0, 0.0))
        if key == "separate" and not self.heavy:
            per *= 0.5
        secs = self.full_seconds if key in ("download", "section") else self.audio_seconds
        return (c + per * secs) * self.factors.get(key, 1.0)

    def set_audio_seconds(self, s: float) -> None:
        with self._lock:
            self.audio_seconds = max(1.0, float(s))
        self._emit()

    # ------------------------------------------------------------- events
    def start(self) -> None:
        if self._ticker and not self._ticker.is_alive():
            self._ticker.start()

    def step(self, key: str, message: str = "") -> None:
        with self._lock:
            self._close_current()
            if key not in self.steps:
                self.steps.append(key)
            self.cur, self.cur_t0, self.cur_frac, self._base = key, time.monotonic(), None, None
            self.message = message or LABELS.get(key, key) + " ..."
        self._emit()

    def update(self, fraction: Optional[float] = None, message: Optional[str] = None) -> None:
        """fraction = real progress of the current step's main work (0..1). Time already spent in the step
        before the first real report (e.g. loading a model) is kept: the real progress fills the rest."""
        with self._lock:
            if fraction is not None:
                if self._base is None:
                    self._base = min(0.6, self._time_fraction())
                f = max(0.0, min(1.0, fraction))
                self.cur_frac = self._base + (1 - self._base) * f
            if message:
                self.message = message
        self._emit()

    def _time_fraction(self) -> float:
        if not self.cur:
            return 0.0
        return min(0.95, (time.monotonic() - self.cur_t0) / max(self.estimate(self.cur), 1e-6))

    def note(self, summary: str) -> None:
        """Short result of the current step, shown in the list of finished steps."""
        with self._lock:
            self._summary = summary

    def skip(self, key: str) -> None:
        with self._lock:
            if key in self.steps and key != self.cur:
                self.steps.remove(key)
        self._emit()

    def finish(self, ok: bool = True) -> None:
        with self._lock:
            self._close_current()
            self.cur = None
        self._stop.set()
        if ok and self.callback:   # learn only from real runs with a progress display (not from tests)
            self._learn()
        self._emit(finished=True)

    # ------------------------------------------------------------- internals
    def _close_current(self) -> None:
        if self.cur is None:
            return
        secs = time.monotonic() - self.cur_t0
        self.measured[self.cur] = self.measured.get(self.cur, 0.0) + secs
        self.done.append((LABELS.get(self.cur, self.cur), self._summary, secs))
        self._summary = ""

    def _learn(self) -> None:
        f = dict(self.factors)
        for key, secs in self.measured.items():
            est = self.estimate(key) / self.factors.get(key, 1.0)
            if est > 0.3:
                ratio = max(0.1, min(10.0, secs / est))
                f[key] = round(0.6 * f.get(key, 1.0) + 0.4 * ratio, 3)   # smooth: one odd run doesn't dominate
        _save_factors(f)

    def state(self) -> State:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.t0
            finished_keys = [k for k in self.steps if k in self.measured and k != self.cur]
            done_est = sum(self.estimate(k) for k in finished_keys)
            rest = [k for k in self.steps if k not in self.measured and k != self.cur]
            total_est = done_est + sum(self.estimate(k) for k in rest)
            cur_est = cur_part = 0.0
            if self.cur:
                cur_est = self.estimate(self.cur)
                total_est += cur_est
                frac = self.cur_frac if self.cur_frac is not None else self._time_fraction()
                cur_part = cur_est * frac
            fraction = (done_est + cur_part) / total_est if total_est > 0 else 0.0
            # never show the bar going backwards (estimates can shift when a step ends early or late)
            fraction = max(self._last_fraction, min(1.0, fraction))
            self._last_fraction = fraction
            # speed of this run vs the estimates so far (needs a few seconds of evidence)
            spent_est = done_est + cur_part
            speed = (elapsed / spent_est) if spent_est > 3 else 1.0
            speed = max(0.3, min(5.0, speed))
            eta = max(0.0, (total_est - spent_est) * speed) if self.cur else 0.0
            return State(fraction=fraction, eta=eta, elapsed=elapsed, step=self.cur or "",
                         label=LABELS.get(self.cur or "", self.cur or ""), message=self.message,
                         done=list(self.done))

    def _emit(self, finished: bool = False) -> None:
        if not self.callback:
            return
        s = self.state()
        if finished:
            s.finished, s.fraction, s.eta = True, 1.0, 0.0
        try:
            self.callback(s)
        except Exception:
            pass   # a display problem must never stop the transcription

    def _tick(self, every: float) -> None:
        while not self._stop.wait(every):
            self._emit()


def fmt_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}" if s >= 60 else f"{s}s"


class DemucsProgress:
    """Context manager: makes demucs.apply report chunk progress to tracker.update()."""

    def __init__(self, tracker: Optional[Tracker], what: str):
        self.tracker, self.what = tracker, what

    def __enter__(self):
        if not self.tracker:
            return self
        import demucs.apply as da

        tracker, what = self.tracker, self.what

        class _Shim:
            @staticmethod
            def tqdm(iterable, **_kw):
                items = list(iterable)
                n = len(items)
                for i, it in enumerate(items):
                    tracker.update(i / max(1, n), f"{what}: chunk {i + 1} of {n}")
                    yield it
                tracker.update(1.0)

        self._da, self._orig = da, da.tqdm
        da.tqdm = _Shim
        return self

    def __exit__(self, *exc):
        if self.tracker:
            self._da.tqdm = self._orig
        return False
