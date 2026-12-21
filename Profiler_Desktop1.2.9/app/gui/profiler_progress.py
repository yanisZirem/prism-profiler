"""
Profiler 1.2.9 - one progress indicator for every long task.

Rules used everywhere in the app
  * a task whose length is known (files, folds, models, steps) shows a BAR that
    moves only when a unit of work has really finished, with a text saying what
    is running, the percentage and the elapsed time;
  * a task whose length is unknown shows a ring (``busy``), never a frozen page;
  * the indicator disappears when the task ends (also on error), so no bar stays
    at 40 % or 100 % under a finished result.

Progress(...) is duck-typed like st.progress(): functions that already accept a
``progress_bar`` argument can receive it unchanged (.progress(value, text), .empty()).
"""
import time
from contextlib import contextmanager

import streamlit as st


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}m {sec % 60:02d}s" if sec >= 60 else f"{sec}s"


class Progress:
    """
    with Progress("Loading spectra", steps=["Reading", "Aligning", "Matrix"]) as p:
        p.step("Reading")            # moves to the next named step
        p.update(0.5, "file 2/4")    # fraction INSIDE the current step
    or, without steps:  p.update(fraction_0_to_1, "text")
    """

    def __init__(self, label="", steps=None, weights=None, show_elapsed=True):
        self.label = label
        self.steps = list(steps) if steps else None
        n = len(self.steps) if self.steps else 0
        w = list(weights) if weights else [1.0] * n
        tot = float(sum(w)) or 1.0
        self._w = [x / tot for x in w]
        self._i = -1
        self._frac = 0.0
        self._text = ""
        self._t0 = time.time()
        self._show_elapsed = show_elapsed
        self._box = st.empty()
        self._closed = False
        self._render()

    # ── rendering ────────────────────────────────────────────────────────────
    def _render(self):
        if self._closed:
            return
        bits = []
        if self.label:
            bits.append(self.label)
        if self.steps and 0 <= self._i < len(self.steps):
            bits.append(f"step {self._i + 1}/{len(self.steps)}")
        if self._text:
            bits.append(self._text)
        bits.append(f"{int(self._frac * 100)}%")
        if self._show_elapsed:
            bits.append(_fmt(time.time() - self._t0))
        try:
            self._box.progress(min(max(self._frac, 0.0), 1.0), text=" · ".join(bits))
        except Exception:
            pass

    # ── API ──────────────────────────────────────────────────────────────────
    def update(self, fraction, text=None):
        """fraction: 0-1 of the whole task, or of the current step when steps exist."""
        try:
            f = float(fraction)
        except (TypeError, ValueError):
            return
        if f > 1.0:
            f = f / 100.0
        f = min(max(f, 0.0), 1.0)
        if self.steps and self._i >= 0:
            base = sum(self._w[:self._i])
            f = base + f * self._w[self._i]
        self._frac = max(self._frac, f) if self._frac < 1.0 else f   # never goes backwards
        if text is not None:
            self._text = str(text)
        self._render()

    def progress(self, value, text=None, **_):            # st.progress compatibility
        self.update(value, text)

    def step(self, text=None):
        """Start the next step (the previous one is counted as finished)."""
        if self.steps:
            self._i = min(self._i + 1, len(self.steps) - 1)
            self._frac = max(self._frac, sum(self._w[:self._i]))
            self._text = text if text is not None else self.steps[self._i]
        elif text is not None:
            self._text = text
        self._render()

    def empty(self):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._box.empty()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@contextmanager
def busy(label):
    """Ring for a task whose duration is unknown (a single blocking call)."""
    t0 = time.time()
    with st.spinner(label):
        yield
