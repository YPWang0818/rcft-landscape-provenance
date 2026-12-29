"""Re-verification of the stage-B records (python -m voaclass.viable --check).

  currents   every excluded vector: the stored ranges of condition (5) are verified in exact arithmetic (Farkas and dual
             vectors), then the whole enumeration and the integer-index searches run again WITHOUT any linear program; the
             vector must be excluded again.  Every candidate: the test runs again and finds a passing algebra.
  gluing     the glued constants are recomputed for every vector and partner (exact integers) and compared.
  commutant  the targets n_1(V), m(x) are recomputed for every matching, and the attainable numbers of every host are
             recomputed (exact enumeration); the verdicts must agree.
Returns 0 when every record is confirmed.
"""
import json
import multiprocessing
import os
import sys
import time

from .run import OUT, _limit


def _check_currents(rec):
    _limit()
    from . import currents, vectors
    L = vectors.load(rec["atlas_id"])
    by = {v["key"]: v for v in L["vectors"]}
    bad = []
    for r in rec["vectors"]:
        v = by[r["key"]]
        vec = currents.Vector(v["c"], v["h"], v["rows"], L["basis"])
        if not currents.check(vec, r):
            bad.append(r["key"])
    return rec["atlas_id"], bad


def _check_gluing(rec):
    _limit()
    from .run import run_gluing
    new = run_gluing((rec["atlas_id"], [v["key"] for v in rec["vectors"]]))
    a = {v["key"]: (v["excluded"], v["excluded_by"]) for v in rec["vectors"]}
    b = {v["key"]: (v["excluded"], v["excluded_by"]) for v in new["vectors"]}
    return rec["atlas_id"], [k for k in a if a[k] != b.get(k)]


def _check_commutant(rec):
    _limit()
    from .run import run_commutant
    new = run_commutant((rec["atlas_id"], [v["key"] for v in rec["vectors"]]))
    a = {v["key"]: (v["excluded"], v["excluded_by"]) for v in rec["vectors"]}
    b = {v["key"]: (v["excluded"], v["excluded_by"]) for v in new["vectors"]}
    return rec["atlas_id"], [k for k in a if a[k] != b.get(k)]


def main(jobs=3, stages=("currents", "gluing", "commutant")):
    fn = {"currents": _check_currents, "gluing": _check_gluing, "commutant": _check_commutant}
    failures = {}
    ctx = multiprocessing.get_context("spawn")
    for st in stages:
        path = os.path.join(OUT, f"{st}.json")
        with open(path) as f:
            recs = json.load(f)["data"]
        t = time.time()
        with ctx.Pool(jobs, maxtasksperchild=20) as pool:
            for aid, bad in pool.imap_unordered(fn[st], recs):
                if bad:
                    failures.setdefault(st, []).extend(bad)
        print(f"check {st}: {len(recs)} data, {len(failures.get(st, []))} failures, {time.time() - t:.0f} s", flush=True)
    if failures:
        print(json.dumps(failures, indent=1))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
