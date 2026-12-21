"""
Profiler Desktop 1.2.9 - background tasks.

Streamlit re-runs (and therefore interrupts) the script every time the user
touches a widget, including the navigation. A long training started inside the
script was killed as soon as the user switched tab. Here the heavy call runs in a
worker thread that belongs to the user's session (stored in st.session_state, so
nothing is shared between users) and the tab only displays its progress.

Rules for the worker function
  * no st.* call (there is no script context in the thread);
  * progress is reported through the `progress_bar` argument it receives (a small
    object with the same .progress(fraction, text=None) method as st.progress);
  * warnings are appended to the `warnings_out` list it receives.
"""
import threading
import time
import traceback

import streamlit as st

_STORE = "_pf_bg_tasks"


class _Proxy:
    """Duck-typed st.progress() usable from a worker thread."""

    def __init__(self, task):
        self._task = task

    def progress(self, value, text=None, **_):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if v > 1.0:                       # st.progress also accepts 0-100
            v = v / 100.0
        self._task.fraction = min(max(v, 0.0), 1.0)
        if text:
            self._task.message = str(text)

    def empty(self):
        pass


class Task:
    def __init__(self, key, label):
        self.key = key
        self.label = label
        self.fraction = 0.0
        self.message = ""
        self.result = None
        self.error = None
        self.trace = ""
        self.warnings = []
        self.done = False
        self.collected = False
        self.started = time.time()
        self.finished = None


def _tasks():
    return st.session_state.setdefault(_STORE, {})


def get(key):
    return _tasks().get(key)


def is_running(key):
    t = get(key)
    return t is not None and not t.done


def start(key, fn, *args, label="", progress_kwarg="progress_bar", warnings_kwarg=None, **kwargs):
    """Run fn(*args, **kwargs) in a background thread (one task per key)."""
    old = get(key)
    if old is not None and not old.done:
        return old
    task = Task(key, label or key)
    if progress_kwarg:
        kwargs[progress_kwarg] = _Proxy(task)
    if warnings_kwarg:
        kwargs[warnings_kwarg] = task.warnings

    def _run():
        try:
            task.result = fn(*args, **kwargs)
        except BaseException as exc:      # noqa: BLE001 - shown to the user
            task.error = exc
            task.trace = traceback.format_exc()
        finally:
            task.finished = time.time()
            task.done = True

    _tasks()[key] = task
    threading.Thread(target=_run, name=f"profiler-{key}", daemon=True).start()
    return task


def monitor(key, on_done, label=None):
    """
    Call this in the tab, every run. While the task runs it shows a live progress
    bar (refreshed every second without re-running the rest of the page); when it
    has finished it calls on_done(result, warnings) once, or shows the error.
    """
    task = get(key)
    if task is None:
        return
    if not task.done:
        @st.fragment(run_every=1.0)
        def _live():
            t = get(key)
            if t is None:
                return
            if t.done:
                st.rerun()
            elapsed = int(time.time() - t.started)
            st.progress(t.fraction, text=f"{t.message or label or t.label} · {int(t.fraction * 100)}%")
            st.caption(f"{label or t.label} - running in the background ({elapsed // 60}m {elapsed % 60:02d}s). "
                       "You can change tab: it keeps going.")
        _live()
        return
    if task.collected:
        return
    task.collected = True
    if task.error is not None:
        st.error(f"{task.label} failed: {task.error}")
        with st.expander("Show full traceback"):
            st.code(task.trace, language="python")
        return
    on_done(task.result, list(task.warnings))
