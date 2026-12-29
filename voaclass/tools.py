"""External programs the computations call (besides the C programs of c-src/, which `make` builds).

    singular()      the Singular executable (Groebner bases for No. 298 and No. 341): $SINGULAR, else the Singular of the running
                    Python's environment (./.env of `make env`), else the one on PATH; version 4.3 or newer.
"""
import os
import re
import shutil
import subprocess
import sys

SINGULAR_MIN = (4, 3)
_HINT = ("Singular >= 4.3 is needed (Groebner bases of Nos. 298 and 341): run `make env` (environment.yml, conda-forge), "
         "install it from your system, or set SINGULAR=/path/to/Singular")


def singular():
    """The path of the Singular executable, checked once for its version; raises RuntimeError with what to do when missing."""
    global _CACHED
    if _CACHED:
        return _CACHED
    cands = [os.environ.get("SINGULAR"), os.path.join(sys.prefix, "bin", "Singular"), shutil.which("Singular")]
    for exe in cands:
        if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
            v = singular_version(exe)
            if v is None or v < SINGULAR_MIN:
                raise RuntimeError(f"{exe}: version {v} is too old. " + _HINT)
            _CACHED = exe
            return exe
    raise RuntimeError("Singular not found. " + _HINT)


def singular_version(exe):
    """(major, minor) of a Singular executable, or None."""
    for _ in range(2):                                     # once more after a failed start (a busy machine)
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
            m = re.search(r"version (\d+)\.(\d+)", r.stdout + r.stderr)
        except (OSError, subprocess.TimeoutExpired):
            m = None
        if m:
            return (int(m.group(1)), int(m.group(2)))
    return None


_CACHED = None
