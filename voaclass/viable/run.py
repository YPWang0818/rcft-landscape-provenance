"""Stage B: the tests from the currents, gluing and the commutant test on the admissible vectors of stage A
(doc/stage-b-viable.md).

    python -m voaclass.viable [--jobs N] [--stage currents|gluing|commutant|summary|all] [ATLAS_ID ...]
    python -m voaclass.viable --check [--jobs N]        re-verify every record (certificates exactly, searches re-run)

Records: data/viable/currents.json, gluing.json, commutant.json, summary.json.  Per-datum results are cached in
logs/viable/ (resumable); --fresh ignores the cache.
"""
import argparse
import json
import multiprocessing
import os
import resource
import sys
import time
from collections import Counter

from ..stage_a import atlas

ROOT = atlas.ROOT
OUT = os.path.join(ROOT, "data", "viable")
CACHE = os.path.join(ROOT, "logs", "viable")
MEM_LIMIT = 4 << 30
TARGET_12 = ("B08-00290/0,1,2", "B09-00082/3,4", "B12-00200/3,0,0", "B12-00200/4,0,0", "B12-00200/3,0,1", "B12-00200/0,1,0", "B12-00200/1,1,0", "B12-00282/0,1", "B12-00547/1,2,0", "B12-01183/1,1,0,1", "B12-01183/2,0,0,1", "B12-01183/1,2,0,0")
TARGET_10 = (196, 199, 220, 367, 373, 393, 395, 397, 402, 489)
B10_00303 = "B10-00303/0,1,2"


def _limit():
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))
    except (ValueError, OSError):
        pass


def _usage():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime, ru.ru_maxrss / 1024


# ---------------------------------------------------------------------------------------------------------------------
# per datum
# ---------------------------------------------------------------------------------------------------------------------

def run_currents(atlas_id):
    _limit()
    from . import currents, vectors
    L = vectors.load(atlas_id)
    out = []
    for v in L["vectors"]:
        t, c0 = time.perf_counter(), _usage()[0]
        vec = currents.Vector(v["c"], v["h"], v["rows"], L["basis"])
        res = currents.test(vec, record=True)
        res.pop("passing", None)
        out.append({"key": v["key"], "number": v["number"], "stage_a": v["stage_a"], "orbit": v["orbit"],
                    "n1": v["rows"][0][1], **res,
                    "seconds": round(time.perf_counter() - t, 2), "cpu_seconds": round(_usage()[0] - c0, 2)})
    return {"atlas_id": atlas_id, "vectors": out, "peak_rss_mb": round(_usage()[1], 1)}


def run_gluing(task):
    _limit()
    from ..stage_a import partners as sp, run
    from . import partners, vectors
    from ..gluing import category
    atlas_id, keys = task
    L = vectors.load(atlas_id)
    plist = run.partner_records().get(atlas_id, [])
    mtc = premise(atlas_id)
    out = []
    for v in L["vectors"]:
        if v["key"] not in keys:
            continue
        t = time.perf_counter()
        rows = [list(r) for r in v["rows_true"]]
        res = []
        for p in plist:
            status, details = sp.glue(L["datum"], L["R"], rows, p, L["auts"])
            res.append({"partner": " x ".join(p["names"]), "partner_status": partners.status(p), "result": status,
                        "N": sorted({d["glued"][1] for d in details})})
        excl = [r for r in res if r["result"] == "not modular"]
        out.append({"key": v["key"], "number": v["number"], "partners": res, "excluded": bool(excl),
                    "excluded_by": [r["partner"] for r in excl], "premise": mtc,
                    "seconds": round(time.perf_counter() - t, 2)})
    return {"atlas_id": atlas_id, "vectors": out, "peak_rss_mb": round(_usage()[1], 1)}


def premise(atlas_id):
    """The premise of the gluing principle for the datum: "proved" when voaclass.gluing.category shows that the datum
    determines its modular category, else Hypothesis mtc."""
    from ..gluing import category
    try:
        return "proved (voaclass.gluing.category)" if category.certificate(atlas_id).get("ok") else "hypothesis mtc"
    except Exception as e:                                # the premise is then a hypothesis
        return f"hypothesis mtc ({type(e).__name__})"


def run_commutant(task):
    _limit()
    from ..stage_a import run
    from . import commutant, partners, smallhosts, vectors
    atlas_id, keys = task
    L = vectors.load(atlas_id)
    plist = [dict(p, host=24, source="stage A partner", status=partners.status(p), glue_check=True)
             for p in run.partner_records().get(atlas_id, [])]
    plist += smallhosts.partners(atlas_id)
    mtc = premise(atlas_id)
    out = []
    for v in L["vectors"]:
        if v["key"] not in keys:
            continue
        t, c0 = time.perf_counter(), _usage()[0]
        res = []
        for p in plist:
            alg, why = partners.algebra(p)
            name = " x ".join(p["names"])
            if alg is None:
                res.append({"partner": name, "eligible": False, "why": why, "host": p["host"], "source": p["source"]})
                continue
            r = commutant.test(L["datum"], L["R"], v["rows_true"], p, L["auts"], alg, host_c=p["host"],
                               glue_check=p["glue_check"])
            res.append({"partner": name, "eligible": True, "algebra": [f"{n},{k}" for n, k in alg], "host": p["host"],
                        "source": p["source"], "partner_status": p["status"], **r})
        main = [r for r in res if r["host"] == 24]                 # the test as the companion paper defines it
        extra = [r for r in res if r["host"] != 24]                # hosts of central charge 8 and 16: beyond it
        excl = [r for r in main if r.get("excluded")]
        tested = [r for r in main if r.get("eligible") and r.get("excluded") is not None]
        excl_x = [r for r in extra if r.get("excluded")]
        out.append({"key": v["key"], "number": v["number"], "premise": mtc,
                    "excluded": bool(excl),
                    "excluded_by": [f"{r['partner']} ({r['partner_status']})" for r in excl],
                    "tested": bool(tested),
                    "lattice_only": bool(tested) and not excl and any(r.get("lattice_only") for r in tested),
                    "partners": main,
                    "beyond_definition": {
                        "what": "commutant test with holomorphic hosts of central charge 8 and 16 (not part of the companion "
                                "paper's definition of viable)",
                        "excluded": bool(excl_x),
                        "excluded_by": [f"{r['partner']} (host c = {r['host']}; {r['source']}; {r['partner_status']})"
                                        for r in excl_x],
                        "tested": any(r.get("eligible") and r.get("excluded") is not None for r in extra),
                        "partners": extra},
                    "seconds": round(time.perf_counter() - t, 2), "cpu_seconds": round(_usage()[0] - c0, 2)})
    return {"atlas_id": atlas_id, "vectors": out, "peak_rss_mb": round(_usage()[1], 1)}


# ---------------------------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------------------------

def _cached(stage, tasks, fn, jobs, fresh):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{stage}.jsonl")
    done = {}
    if os.path.exists(path) and not fresh:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done[r["atlas_id"]] = r
    todo = [t for t in tasks if (t if isinstance(t, str) else t[0]) not in done]
    if todo:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(jobs, maxtasksperchild=20) as pool, open(path, "a") as f:
            for r in pool.imap_unordered(fn, todo):
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                done[r["atlas_id"]] = r
                print(stage, r["atlas_id"], len(done), "/", len(tasks), flush=True)
    ids = [t if isinstance(t, str) else t[0] for t in tasks]
    return [done[i] for i in ids]


def _write(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args(argv)
    if a.check:
        from . import check
        return check.main(a.jobs)
    from . import vectors
    ids = sorted({x for x, _ in vectors.keys()})
    if a.ids:
        ids = [i for i in ids if i in a.ids]
    t0 = time.time()
    stages = ["currents", "gluing", "commutant", "summary"] if a.stage == "all" else [a.stage]
    if "currents" in stages:
        recs = _cached("currents", ids, run_currents, a.jobs, a.fresh)
        _write("currents.json", {"description": "Stage B, the tests from the currents (voaclass.viable.currents) on every "
                                 "admissible orbit of stage A", "data": recs})
    cur = _load("currents.json")
    alive = {}
    for r in cur["data"]:
        for v in r["vectors"]:
            if v["verdict"] == "candidate":
                alive.setdefault(r["atlas_id"], set()).add(v["key"])
    if "gluing" in stages:
        tasks = [(i, sorted(alive[i])) for i in ids if i in alive]
        recs = _cached("gluing", tasks, run_gluing, a.jobs, a.fresh)
        _write("gluing.json", {"description": "Stage B, gluing with every partner of stage A (data/stage_a/partners.json.gz) "
                               "of the vectors that pass the tests from the currents", "data": recs})
    if "commutant" in stages:
        tasks = [(i, sorted(alive[i])) for i in ids if i in alive]
        recs = _cached("commutant", tasks, run_commutant, a.jobs, a.fresh)
        _write("commutant.json", {"description": "Stage B, the commutant test (voaclass.viable.commutant) with the "
                                  "eligible partners of stage A, on the vectors that pass the tests from the currents",
                                  "data": recs})
    if "summary" in stages:
        _write("summary.json", summary())
    print(f"done in {time.time() - t0:.0f} s")


def _load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def summary():
    cur, glu, com = _load("currents.json"), _load("gluing.json"), _load("commutant.json")
    vec = {v["key"]: v for r in cur["data"] for v in r["vectors"]}
    g = {v["key"]: v for r in glu["data"] for v in r["vectors"]}
    m = {v["key"]: v for r in com["data"] for v in r["vectors"]}
    cand = [k for k, v in vec.items() if v["verdict"] == "candidate"]
    glued = [k for k in cand if not g[k]["excluded"]]
    viable = [k for k in glued if not m[k]["excluded"]]
    extra = [k for k in viable if m[k]["beyond_definition"]["excluded"]]
    return {
        "description": "Stage B on the admissible vectors of stage A at 1 < c <= 8 (orbits under the automorphisms of the "
                       "datum).  'candidates', 'viable' follow the companion paper's definitions (gluing and the commutant "
                       "test with holomorphic hosts of central charge 24 only); 'beyond_definition' is the commutant test "
                       "with hosts of central charge 8 and 16, a separate extra that does not change 'viable'.",
        "orbits": len(vec), "arrangements": sum(v["orbit"] for v in vec.values()),
        "candidates": len(cand), "candidates_arrangements": sum(vec[k]["orbit"] for k in cand),
        "after_gluing": len(glued),
        "viable": len(viable),
        "viable_numbers_missing": [k for k in viable if vec[k]["number"] is None],
        "excluded_by_currents_among_608": _in_stage_a_order([k for k, v in vec.items() if v["stage_a"] == "consistent"
                                                             and v["verdict"] == "excluded"]),
        "excluded_by_gluing": [{"key": k, "number": vec[k]["number"], "partners": g[k]["excluded_by"],
                                "premise": g[k]["premise"]} for k in cand if g[k]["excluded"]],
        "excluded_by_commutant": [{"key": k, "number": vec[k]["number"], "partners": m[k]["excluded_by"],
                                   "premise": m[k]["premise"]} for k in glued if m[k]["excluded"]],
        "commutant_tested": sum(1 for k in glued if m[k]["tested"]),
        "commutant_lattice_only": [{"key": k, "number": vec[k]["number"]} for k in glued if m[k]["lattice_only"]],
        "the 12": {n: _fate(vec, g, m, n) for n in TARGET_12},
        "the 10": {n: _fate(vec, g, m, n) for n in TARGET_10},
        B10_00303: _fate_key(vec, g, m, B10_00303),
        "beyond_definition": {
            "what": "the commutant test with holomorphic hosts of central charge 8 (V_E8) and 16 (V_E8^2, V_D16+) and the "
                    "partners of voaclass.viable.smallhosts; NOT part of the companion paper's definition",
            "excluded_among_viable": [{"key": k, "number": vec[k]["number"],
                                       "partners": m[k]["beyond_definition"]["excluded_by"], "premise": m[k]["premise"]}
                                      for k in extra],
            "tested_among_viable": sum(1 for k in viable if m[k]["beyond_definition"]["tested"]),
            "viable_after_it": len(viable) - len(extra)},
        "lp_unproved": sum(v.get("lp_unproved", 0) for v in vec.values()),
        "resources": _resources(),
    }


def _stage_a_name(k):
    """The name in the candidate lists of the stage-B vector `k` ("<Atlas identifier>/<a>", a its orbit representative):
    its number, else its stage-A key (the coordinates of the stored arrangement, which can differ from `a`)."""
    from ..stage_a import run as stage_a
    aid, a = k.split("/")
    return stage_a.name(aid, [int(x) for x in a.split(",")] if a else [])


def _in_stage_a_order(keys):
    """The stage-A names of stage-B vectors (`_stage_a_name`), in the order of data/stage_a/candidates.json (the order of the
    lists of the papers)."""
    with open(os.path.join(ROOT, "data", "stage_a", "candidates.json")) as f:
        order = [c.get("key") or c["index"] for c in json.load(f)["candidates"]]
    pos = {k: i for i, k in enumerate(order)}
    names = [_stage_a_name(k) for k in keys]
    missing = [k for k in names if k not in pos]
    if missing:
        raise ValueError(f"not stage-A candidates: {missing}")
    return sorted(names, key=pos.__getitem__)


def _resources():
    """The measured resources (data/viable/resources.json, written from /usr/bin/time -v), or None."""
    path = os.path.join(OUT, "resources.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["runs"]


def _fate_key(vec, g, m, k):
    v = vec[k]
    if v["verdict"] == "excluded":
        return "currents"
    if g[k]["excluded"]:
        return "gluing (" + ", ".join(g[k]["excluded_by"]) + ")"
    if m[k]["excluded"]:
        return "commutant (" + ", ".join(m[k]["excluded_by"]) + ")"
    b = m[k]["beyond_definition"]
    if b["excluded"]:
        return "viable; beyond the definition excluded by the commutant test with " + ", ".join(b["excluded_by"])
    return "viable"


def _fate(vec, g, m, n):
    """The fate of the vector named `n` in the candidate lists (a number, or a stage-A key)."""
    if isinstance(n, int):
        k = next(k for k, v in vec.items() if v["number"] == n)
    else:
        aid = n.split("/")[0]
        k = next(k for k, v in vec.items() if k.split("/")[0] == aid and v["number"] is None and v["stage_a"] == "consistent"
                 and _stage_a_name(k) == n)
    return _fate_key(vec, g, m, k)

