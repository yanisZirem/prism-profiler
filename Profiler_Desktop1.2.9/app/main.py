"""
Software Name: Profiler – Desktop Edition
Module: main.py  (entry point)
Author: Yanis Zirem
Email : yanis.zirem@univ-lille.fr
Last Updated: 14/12/2026
Version: 1.2.9

Usage:
    Direct  →  python app/main.py
    Via bat  →  run_profiler.bat   (recommended on Windows)

Behaviour:
    Each launch opens a NEW independent session on a free port (8501, 8502, …).
    Multiple instances can run simultaneously without interfering with each other.

License: IDDN.FR.001.300044.000.S6.C7.2025.0009.3123010
© 2025 PRISM U1192 Laboratory – INSERM / CHU de Lille / Université de Lille
"""

import os
import sys
import time
import socket
import subprocess
import webbrowser
import urllib.request
import urllib.error
from pathlib import Path

# ── Silence TensorFlow / CUDA warnings BEFORE spawning the Streamlit process ─
# These env-vars are inherited by the child process, so TF never prints the
# "Could not load dynamic library 'cudart64_110.dll'" family of warnings
# on machines without a CUDA-capable GPU.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")        # 0=DEBUG 1=INFO 2=WARNING 3=ERROR
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")       # avoids a separate oneDNN info line
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")        # tell TF there is no GPU → skip CUDA probe
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")  # suppress allocator warnings

# Keras / TF mixed-precision: force float32 so the mixed_float16 slow-GPU
# warning is never triggered on CPU-only machines.
os.environ.setdefault("TF_KERAS_DEFAULT_DTYPE", "float32")


def _configure_protobuf() -> str:
    """
    TensorFlow 2.10 crashes with protobuf >= 3.21 ("Descriptors cannot be
    created directly") unless the slow pure-Python implementation is forced.
    With protobuf <= 3.20.x (pinned in requirements.txt for v1.2.9) the fast C++
    implementation works, and every Streamlit message / Plotly figure is
    serialised much faster. So: force 'python' ONLY on legacy environments.
    """
    if os.environ.get("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"):
        return os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] + " (user-defined)"
    try:
        from importlib import metadata
        ver = metadata.version("protobuf")
        major, minor = (int(x) for x in ver.split(".")[:2])
        if (major, minor) > (3, 20):
            os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
            return f"python (legacy fallback, protobuf {ver} - run install again to get 3.20.3)"
        return f"native (protobuf {ver})"
    except Exception:
        return "default"


_PROTOBUF_MODE = _configure_protobuf()

# --- Ensure project root is on sys.path so all app.* imports resolve ---------
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# --- Resolve paths robustly (PyInstaller bundle or plain Python) --------------

def _resource_path(relative: str) -> str:
    """Return absolute path, works both in-source and PyInstaller bundle."""
    if hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).resolve().parent
    return str(base / relative)


# --- Port helpers -------------------------------------------------------------

PORT_RANGE_START = 8501
PORT_RANGE_END   = 8600   # scan up to 100 ports before giving up


def _port_in_use(port: int) -> bool:
    """
    Return True if something is already listening on *port*.
    Uses a connect() attempt — more reliable than bind() on Windows
    where TIME_WAIT sockets can give false negatives.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        try:
            s.connect(("127.0.0.1", port))
            return True   # connection succeeded -> port is occupied
        except (ConnectionRefusedError, socket.timeout, OSError):
            return False  # nothing listening -> port is free


def _find_free_port(start: int = PORT_RANGE_START,
                    end: int   = PORT_RANGE_END) -> int:
    """Return the first free TCP port in [start, end], or raise RuntimeError."""
    for port in range(start, end + 1):
        if not _port_in_use(port):
            return port
    raise RuntimeError(
        f"No free port found between {start} and {end}. "
        "Close some Profiler sessions and try again."
    )


# --- Streamlit launch ---------------------------------------------------------

GUI_ENTRYPOINT = _resource_path("gui/Profiler_Desktop_Gui.py")


def _run_streamlit(port: int) -> subprocess.Popen:
    """Spawn a Streamlit instance on *port* and return the process handle."""
    creationflags = 0
    if sys.platform.startswith("win"):
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    # Server options (headless, no file watcher, upload size, theme...) live in
    # <project>/.streamlit/config.toml; only per-launch values are passed here.
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        GUI_ENTRYPOINT,
        f"--server.port={port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]

    # cwd = project root so that .streamlit/config.toml is picked up.
    return subprocess.Popen(cmd, creationflags=creationflags,
                            env=os.environ.copy(), cwd=_PROJECT_ROOT)


def _wait_for_streamlit(url: str, proc: subprocess.Popen,
                        timeout: int = 90) -> bool:
    """
    Poll until Streamlit answers HTTP 200, then return True.
    Returns False if the process crashes or the timeout expires.
    Polls every 0.25 s (was 0.8 s) so the browser opens as soon as possible.
    """
    deadline = time.time() + timeout
    health = url.rstrip("/") + "/_stcore/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(health, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


# --- Main --------------------------------------------------------------------

if __name__ == "__main__":
    print("Starting Profiler Desktop 1.2.9 ...")
    print(f"    Protobuf       : {_PROTOBUF_MODE}")
    print(f"    GUI entrypoint : {GUI_ENTRYPOINT}")

    if not os.path.isfile(GUI_ENTRYPOINT):
        print(f"GUI file not found: {GUI_ENTRYPOINT}")
        sys.exit(1)

    # Find a genuinely free port
    try:
        port = _find_free_port()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(f"    Port           : {port}")

    # Launch Streamlit
    streamlit_proc = _run_streamlit(port)

    # Short pause so an immediate crash (stolen port...) is detected
    time.sleep(0.4)

    # Detect immediate crash (e.g. port was stolen between find and launch)
    if streamlit_proc.poll() is not None:
        print(f"Streamlit exited immediately (return code {streamlit_proc.returncode}).")
        print("Try launching again — a new free port will be selected automatically.")
        sys.exit(1)

    url = f"http://localhost:{port}"

    try:
        ready = _wait_for_streamlit(url, streamlit_proc)
        if not ready:
            print("Streamlit did not become ready within the timeout.")
            streamlit_proc.terminate()
            sys.exit(1)

        print("Profiler is ready.")
        webbrowser.open(url)
        print(f"Profiler running at {url}  (Ctrl+C to stop)")
        streamlit_proc.wait()

    except KeyboardInterrupt:
        print("\nShutdown requested by user.")
    finally:
        streamlit_proc.terminate()
        try:
            streamlit_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            streamlit_proc.kill()
        print("Profiler closed cleanly.")
