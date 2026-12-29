"""
Stages of a verification and the three modes in which they run.

A stage is one computation of a section of Part III (a certificate at one prime ideal, a rank, a block of singular vectors, ...).
Its result is a record (a JSON-serializable dict).  Stages that take more than about ten minutes on a 4-core machine are
*heavy*; the others are *light* and always run.

    mode "mock"   a heavy stage returns its shipped record (data/exotic/records/<candidate>/<name>.json, the result of the full run)
                  after the stage's own consistency check of the record; everything downstream runs for real
    mode "smoke"  a heavy stage runs with its reduced parameters (one prime ideal, a lower weight, a few blocks) and the result
                  is compared with the matching part of the shipped record (a stage whose record is still to be shipped,
                  Stage(pending=...), is checked by itself instead)
    mode "full"   every stage runs with its full parameters; results are written to logs/exotic/<candidate>/<name>_<hash>.json, and a
                  stage whose result file exists (same parameters) is not run again (resumable); promote() makes such a result
                  the shipped record and stamps it with "code_commit" (code_commit(): the commit of HEAD, "+dirty" when the code
                  has uncommitted changes) unless the result carries one

    run(stage, mode)  ->  record

Work units (checkpoints of a heavy stage in full mode).  A heavy stage is a loop over natural units of work (prime ideals,
blocks, weights, classes).  Inside its computation

    unit(key, fn)            the value of fn(), cached as logs/exotic/<candidate>/<name>_<hash>/<key>.json (+ <key>.npz for numpy
                             arrays), written atomically; a rerun of the stage loads it instead of calling fn
    units(group=None)        the Units object of the running stage (u.done(key), u.load(key), u.save(key, value), u(key, fn));
                             with `group`, the directory logs/exotic/<candidate>/<group>/ shared by several stages (a computation
                             that two stages need, e.g. the spans of the coset of No. 163 through weight 14)

In mock and smoke mode, and for light stages, units are pass-through (fn() is called, nothing is written), so these modes are
unchanged.  A value may be any nesting of dicts, lists, tuples, ints, floats, strings, booleans, None, Fractions, numpy scalars and
numpy arrays; it is restored exactly (same types, same dtypes; integer arrays with entries in [0, 2^32) are stored as uint32).
Stateful loops (a span grown weight by weight) store the state they continue from, random generators included, so a resumed run
computes exactly what an uninterrupted one computes.

    plan(stage, params)  ->  the units of a heavy stage and which of them are done (python -m voaclass.exotic N --plan)
"""
import datetime
import hashlib
import json
import os
import re
import socket
import time
import zipfile
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECORDS = os.path.join(ROOT, "data", "exotic", "records")
LOGS = os.path.join(ROOT, "logs", "exotic")
MODES = ("mock", "smoke", "full")


class Stage:
    """name, candidate, heavy, compute(params) -> record, full / smoke parameters, check(record) -> raises on inconsistency,
    compare(smoke_record, full_record) -> raises when the smoke run disagrees with the shipped full record; plan(params) -> the
    work units of the full run ({"units": [{"key", "group"?, "size"?}], "exponent": cost ~ size^exponent, "note"}),
    prepare(params) -> params: the full parameters that need a computation first (e.g. the primes from the bound), and
    merge(new, old) -> record: the shipped record made from a full-run result and the record it replaces (promote; default: the
    result itself); shared: the units of the full run are independent of each other and taken through each(), so several
    processes may run the stage at the same time (they share the units; any other stage is held by one process);
    pending: a check of a smoke result by itself, for a stage whose full record is still to be shipped (a smoke run is compared
    with the shipped record once it exists, and checked by `pending` before; mock mode needs the record)."""

    def __init__(self, candidate, name, compute, full=None, smoke=None, heavy=False, check=None, compare=None, plan=None,
                 prepare=None, merge=None, shared=False, pending=None):
        self.candidate, self.name, self.compute = candidate, name, compute
        self.pending = pending
        self.shared = shared            # its units are independent (stage.each): several processes may run it at once
        self.full, self.smoke = dict(full or {}), dict(smoke or full or {})
        self.heavy, self.check, self.compare = heavy, check, compare
        self.plan, self.prepare, self.merge = plan, prepare, merge

    def key(self, params):
        return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def is_shipped(self):
        return os.path.exists(os.path.join(RECORDS, str(self.candidate), self.name + ".json"))

    def shipped(self):
        path = os.path.join(RECORDS, str(self.candidate), self.name + ".json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no shipped record {path}")
        return json.load(open(path))

    def result_path(self, params=None):
        params = self.full if params is None else params
        return os.path.join(LOGS, str(self.candidate), f"{self.name}_{self.key(params)}.json")

    def unit_dir(self, params=None):
        return self.result_path(params)[:-len(".json")]


# ------------------------------------------------------------------------------------------------ atomic files and the codec
def _fsync_replace(tmp, path):
    os.replace(tmp, path)
    try:
        fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_json(path, obj, indent=1):
    """Write obj to path atomically (temporary file, fsync, rename)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    _fsync_replace(tmp, path)


def _write_npz(path, arrays):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    _fsync_replace(tmp, path)


def _enc(x, arrays):
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            raise TypeError("object arrays cannot be checkpointed")
        name = f"a{len(arrays)}"
        out = {"__ndarray__": name, "dtype": x.dtype.str}
        if x.dtype.kind in "iu" and x.dtype.itemsize > 4 and (x.size == 0 or (int(x.min()) >= 0 and int(x.max()) < 2 ** 32)):
            x = x.astype(np.uint32)
        arrays[name] = x
        return out
    if isinstance(x, np.generic):
        return {"__npscalar__": x.dtype.str, "v": x.item()}
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, Fraction):
        return {"__fraction__": [x.numerator, x.denominator]}
    if isinstance(x, tuple):
        return {"__tuple__": [_enc(v, arrays) for v in x]}
    if isinstance(x, list):
        return [_enc(v, arrays) for v in x]
    if isinstance(x, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in x):
            return {k: _enc(v, arrays) for k, v in x.items()}
        return {"__dict__": [[_enc(k, arrays), _enc(v, arrays)] for k, v in x.items()]}
    raise TypeError(f"cannot checkpoint a value of type {type(x).__name__}")


def _dec(x, arrays):
    if isinstance(x, list):
        return [_dec(v, arrays) for v in x]
    if not isinstance(x, dict):
        return x
    if "__ndarray__" in x:
        a = arrays[x["__ndarray__"]]
        return a.astype(np.dtype(x["dtype"])) if a.dtype.str != x["dtype"] else a
    if "__npscalar__" in x:
        return np.dtype(x["__npscalar__"]).type(x["v"])
    if "__fraction__" in x:
        return Fraction(*x["__fraction__"])
    if "__tuple__" in x:
        return tuple(_dec(v, arrays) for v in x["__tuple__"])
    if "__dict__" in x:
        return {_dec(k, arrays): _dec(v, arrays) for k, v in x["__dict__"]}
    return {k: _dec(v, arrays) for k, v in x.items()}


def encode(value):
    """(JSON-able structure, {name: array}) for a value (see the module docstring); decode(structure, arrays) inverts it."""
    arrays = {}
    return _enc(value, arrays), arrays


def decode(structure, arrays):
    return _dec(structure, arrays)


# ------------------------------------------------------------------------------------------------ work units
class _Unreadable(Exception):
    pass


class Busy(Exception):
    """A work unit (or a stage) is being computed by another process; its lock file names the host and the process."""


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(lock):
    """Take the lock file (created with its content in one step: a hard link of a temporary file) or raise Busy.  A lock whose
    process, on this host, no longer runs is stale and taken over; a lock of another host is respected."""
    host, me = socket.gethostname(), os.getpid()
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    tmp = f"{lock}.{host}.{me}"
    with open(tmp, "w") as f:
        f.write(f"{host} {me} {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    try:
        for _ in range(3):
            try:
                os.link(tmp, lock)
                return lock
            except FileExistsError:
                try:
                    with open(lock) as f:
                        h, pid = f.read().split()[:2]
                    pid = int(pid)
                except (OSError, ValueError):
                    raise Busy(f"{lock}: unreadable lock") from None
                if h == host and pid == me:
                    return lock
                if h != host or _pid_alive(pid):
                    raise Busy(f"{os.path.relpath(lock, ROOT)} is held by process {pid} on {h}") from None
                try:
                    os.unlink(lock)
                except FileNotFoundError:
                    pass
        raise Busy(f"{lock}: could not be taken")
    finally:
        os.unlink(tmp)


def release(lock):
    try:
        os.unlink(lock)
    except FileNotFoundError:
        pass


def each(items, fn, wait=30, log=None):
    """[fn(item) for item in items], for a stage whose units are independent: an item whose unit is held by another process
    (Busy) is taken up again after the others, until every item is done.  Several processes started on the same stage therefore
    share its units, and each of them ends with the complete record."""
    out = [None] * len(items)
    pending = list(range(len(items)))
    while pending:
        busy, last = [], None
        for i in pending:
            try:
                out[i] = fn(items[i])
            except Busy as e:
                busy.append(i)
                last = e
        if busy and len(busy) == len(pending):
            if log:
                log(f"   waiting: {len(busy)} units are held by other processes ({last})")
            time.sleep(wait)
        pending = busy
    return out


def _safe(key):
    return re.sub(r"[^A-Za-z0-9_.,=+-]", "_", str(key))


class Units:
    """The checkpoints of one heavy stage run in full mode (directory = logs/exotic/<candidate>/<name>_<hash>); with directory
    None every operation is pass-through (mock, smoke, light stages)."""

    def __init__(self, directory=None, log=None):
        self.dir = directory
        self.log = log
        self.computed, self.reused = [], []

    @property
    def active(self):
        return self.dir is not None

    def sub(self, group):
        """The Units of a directory shared by several stages of the same candidate: logs/exotic/<candidate>/<group>."""
        if not self.active:
            return Units()
        u = Units(os.path.join(os.path.dirname(self.dir), _safe(group)), self.log)
        u.computed, u.reused = self.computed, self.reused              # one count per stage run
        return u

    def path(self, key, ext=".json"):
        return os.path.join(self.dir, _safe(key) + ext)

    def done(self, key):
        return self.active and os.path.exists(self.path(key))

    def info(self, key):
        """The metadata of a finished unit (seconds, finished), without its value."""
        with open(self.path(key)) as f:
            d = json.load(f)
        return {"seconds": d.get("seconds"), "finished": d.get("finished")}

    def keys(self):
        if not self.active or not os.path.isdir(self.dir):
            return []
        return sorted(f[:-5] for f in os.listdir(self.dir) if f.endswith(".json"))

    def load(self, key):
        try:
            with open(self.path(key)) as f:
                d = json.load(f)
            arrays = {}
            if d.get("arrays"):
                with np.load(self.path(key, ".npz"), allow_pickle=False) as z:
                    arrays = {name: z[name] for name in d["arrays"]}
            return decode(d["value"], arrays)
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as e:
            raise _Unreadable(f"{self.path(key)}: {e}") from e

    def save(self, key, value, seconds=None):
        if not self.active:
            return
        os.makedirs(self.dir, exist_ok=True)
        structure, arrays = encode(value)
        if arrays:
            _write_npz(self.path(key, ".npz"), arrays)
        write_json(self.path(key), {"key": str(key), "seconds": None if seconds is None else round(seconds, 1),
                                    "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                                    "arrays": sorted(arrays), "value": structure}, indent=None)

    def peek(self, key):
        """The JSON part of a finished unit's value (arrays as their references), without loading the arrays."""
        with open(self.path(key)) as f:
            return json.load(f)["value"]

    def _reuse(self, key):
        try:
            v = self.load(key)
            self.reused.append(key)
            return True, v
        except _Unreadable as e:
            if self.log:
                self.log(f"   unreadable checkpoint, recomputed: {e}")
            return False, None

    def __call__(self, key, fn):
        """The value of the unit: loaded when finished, else computed under the unit's lock file (<key>.lock) and stored.  Raises
        Busy when another process holds the lock: two processes never compute the same unit."""
        if not self.active:
            return fn()
        if self.done(key):
            ok, v = self._reuse(key)
            if ok:
                return v
        lock = claim(self.path(key, ".lock"))
        try:
            if self.done(key):                               # finished by another process in the meantime
                ok, v = self._reuse(key)
                if ok:
                    return v
            t0 = time.time()
            v = fn()
            self.save(key, v, time.time() - t0)
            self.computed.append(key)
            if self.log:
                self.log(f"   unit {key} [{time.time() - t0:.1f} s]")
            return v
        finally:
            release(lock)


_ACTIVE = []


def units(group=None):
    """The Units of the stage being run (pass-through outside a full-mode heavy stage); with `group` a shared directory."""
    u = _ACTIVE[-1] if _ACTIVE else Units()
    return u.sub(group) if group else u


def unit(key, fn, group=None):
    """fn(), checkpointed as the work unit `key` of the running stage (see the module docstring)."""
    return units(group)(key, fn)


def group_name(prefix, *parts):
    """A shared-directory name: the prefix and a hash of the parts (arrays by their bytes, everything else by its JSON)."""
    h = hashlib.sha256()
    for x in parts:
        if isinstance(x, np.ndarray):
            h.update(x.dtype.str.encode() + str(x.shape).encode() + np.ascontiguousarray(x).tobytes())
        else:
            h.update(json.dumps(x, sort_keys=True, default=str).encode())
    return f"{prefix}_{h.hexdigest()[:16]}"


class _Context:
    def __init__(self, u):
        self.u = u

    def __enter__(self):
        _ACTIVE.append(self.u)
        return self.u

    def __exit__(self, *exc):
        _ACTIVE.pop()
        return False


def code_commit():
    """The commit of the code that computes a record: the short hash of HEAD, with "+dirty" when voaclass/ or c-src/ has
    uncommitted changes (None outside a git checkout)."""
    import subprocess
    try:
        head = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "voaclass", "c-src"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("+dirty" if dirty else "")


def run(stage, mode="mock", log=print):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    t0 = time.time()
    if not stage.heavy:
        with _Context(Units()):
            rec = stage.compute(stage.full)
        how = "computed"
    elif mode == "mock":
        rec = stage.shipped()
        if stage.check:
            stage.check(rec)
        how = "shipped record (mock)"
    elif mode == "smoke":
        with _Context(Units()):
            rec = stage.compute(stage.smoke)
        how = "smoke run"
        if stage.pending and not stage.is_shipped():
            stage.pending(rec)
            how = "smoke run (no shipped record yet: checked by itself)"
        elif stage.compare:
            stage.compare(rec, stage.shipped())
    else:
        path = stage.result_path()
        if os.path.exists(path):
            rec, how = json.load(open(path)), "resumed"
        else:
            # one process per stage (Busy otherwise), except a stage whose units are independent (shared: stage.each)
            lock = None if stage.shared else claim(stage.unit_dir() + ".lock")
            try:
                with _Context(Units(stage.unit_dir(), log)) as u:
                    rec = stage.compute(stage.full)
                write_json(path, rec)
            finally:
                if lock:
                    release(lock)
            how = "computed (full)" + (f"; {len(u.reused)} units reused, {len(u.computed)} computed" if u.reused or u.computed else "")
    if log:
        log(f"  [{stage.candidate}] {stage.name}: {how} [{time.time() - t0:.1f} s]")
    return rec



def statement_record(stage, rec, mode):
    """The record a verify() draws the statements from.  In smoke mode stage.run has compared the reduced run of a heavy stage
    with its shipped record (stage.compare), and the reduced run does not carry the full-size values the statements assert: the
    statements then read the shipped record, as in mock mode.  Otherwise rec itself."""
    if mode == "smoke" and stage.heavy and stage.compare and stage.is_shipped():
        return stage.shipped()
    return rec

def promote(stage, params=None, force=False):
    """Make the full-mode result of a heavy stage its shipped record, stamped with the commit of the code (code_commit) unless it
    carries one: merge it with the record it replaces where the stage says so (stage.merge), check it with the stage's own check
    (unless force), keep the previous record as data/exotic/records/<candidate>/previous/<name>.json, write the result in its
    place.  Returns the path."""
    params = stage.full if params is None else params
    src = stage.result_path(params)
    if not os.path.exists(src):
        raise FileNotFoundError(f"no full-mode result {src}")
    rec = json.load(open(src))
    if isinstance(rec, dict) and not rec.get("code_commit"):
        rec["code_commit"] = code_commit()
    dst = os.path.join(RECORDS, str(stage.candidate), stage.name + ".json")
    if stage.merge and os.path.exists(dst):
        rec = stage.merge(rec, json.load(open(dst)))
    if stage.check and not force:
        stage.check(rec)
    if os.path.exists(dst):
        prev = os.path.join(RECORDS, str(stage.candidate), "previous", stage.name + ".json")
        if not os.path.exists(prev):
            write_json(prev, json.load(open(dst)))
    write_json(dst, rec)
    return dst


# ------------------------------------------------------------------------------------------------ the plan of a full run
def plan(stage, params=None):
    """The work units of a heavy stage's full run and their state: {"stage", "result", "done", "units": [{"key", "group",
    "size", "done", "seconds"}], "note", "estimate_seconds"}.  Sizes come from the stage's plan function (the shipped record or the
    parameters); the estimate extrapolates the measured seconds of the finished units with cost ~ size^exponent (None when
    nothing is finished yet)."""
    params = stage.full if params is None else params
    path = stage.result_path(params)
    base = Units(stage.unit_dir(params))
    spec = stage.plan(params) if stage.plan else {"units": [], "note": "one unit (the whole stage)"}
    rows = []
    for u in spec.get("units", []):
        U = base.sub(u["group"]) if u.get("group") else base
        d = U.done(u["key"])
        sec = None
        if d:
            try:
                sec = U.info(u["key"])["seconds"]
            except (OSError, ValueError):
                d = False
        rows.append({"key": str(u["key"]), "group": u.get("group"), "size": u.get("size"), "done": d, "seconds": sec})
    finished = os.path.exists(path)
    e = spec.get("exponent", 0)
    counted = [r for r in rows if e == 0 or r["size"] is not None]          # with an exponent, the sized units only
    fit = [r["seconds"] / max(r["size"] or 1, 1) ** e for r in counted if r["done"] and r["seconds"] is not None]
    est = None
    if fit and not finished:
        c = sum(fit) / len(fit)
        est = sum(c * max(r["size"] or 1, 1) ** e for r in counted if not r["done"])
    listed = {_safe(r["key"]) for r in rows if not r["group"]}
    extra = [k for k in base.keys() if k not in listed]
    return {"stage": stage.name, "candidate": stage.candidate, "heavy": stage.heavy, "result": path, "done": finished,
            "params": params, "units": rows, "other_finished_units": extra, "note": spec.get("note", ""),
            "size_label": spec.get("size_label"), "estimate_seconds": est}


def format_plan(p, verbose=False, show=8):
    """Text for a plan: every unit with verbose, otherwise (more than `show` units) a summary, the largest units left and the
    finished ones counted."""
    lines = []
    nd = sum(1 for r in p["units"] if r["done"])
    state = "DONE" if p["done"] else f"{nd}/{len(p['units'])} units done" if p["units"] else "not done"
    lines.append(f"[{p['candidate']}] {p['stage']}: {state}  ({os.path.relpath(p['result'], ROOT)})")
    if p["note"]:
        lines.append(f"    {p['note']}")
    lab = p.get("size_label") or "size"

    def line(r):
        sz = f"  {lab} {r['size']}" if r["size"] is not None else ""
        sec = f"  {r['seconds']} s" if r["seconds"] is not None else ""
        grp = f"  (shared: {r['group']})" if r["group"] else ""
        return f"    {'x' if r['done'] else '.'} {r['key']}{sz}{sec}{grp}"
    if p["units"] and not p["done"]:
        if verbose or len(p["units"]) <= show:
            lines += [line(r) for r in p["units"]]
        else:
            left = [r for r in p["units"] if not r["done"]]
            sized = [r["size"] for r in p["units"] if r["size"] is not None]
            if sized:
                lines.append(f"    {len(p['units'])} units, {lab} {min(sized)} .. {max(sized)} (sum {sum(sized)})")
            big = sorted(left, key=lambda r: -(r["size"] or 0))[:show]
            lines.append(f"    left: {len(left)}; the largest:")
            lines += [line(r) for r in big]
            if nd:
                lines.append(f"    finished: {nd} (--verbose lists every unit)")
    if p["other_finished_units"]:
        lines.append(f"    other finished units: {', '.join(p['other_finished_units'][:12])}"
                     + (" ..." if len(p["other_finished_units"]) > 12 else ""))
    if p["estimate_seconds"] is not None:
        lines.append(f"    remaining (extrapolated from the finished units): about {p['estimate_seconds'] / 3600:.1f} h of one process")
    return "\n".join(lines)
