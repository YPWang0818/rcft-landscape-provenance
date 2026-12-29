"""Load the C libraries of c-src/ (built with make on first use)."""
import ctypes
import os
import subprocess

_CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "c-src")
_cache = {}


def load(name):
    """ctypes handle of c-src/build/lib<name>.so, rebuilt with `make -C c-src/<name>` when a source file of c-src/<name> is newer."""
    if name in _cache:
        return _cache[name]
    so = os.path.join(_CSRC, "build", f"lib{name}.so")
    folder = os.path.join(_CSRC, name)
    newest = max(os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith((".c", ".h", ".inc")))
    if not os.path.exists(so) or newest > os.path.getmtime(so):
        subprocess.run(["make", "-C", os.path.join(_CSRC, name)], check=True, capture_output=True, timeout=300)
    lib = ctypes.CDLL(so)
    _cache[name] = lib
    return lib


def ptr(a, ctype):
    return a.ctypes.data_as(ctypes.POINTER(ctype))
