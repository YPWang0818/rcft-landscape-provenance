"""Stage A, steps 2 to 5 for every datum of the window: box, selection, gluing, MLDE check, exclusion tests (doc/stage-a.md).

    python -m voaclass.stage_a.run [--jobs N] [ATLAS_ID ...]
        -> data/stage_a/selection.json     one record per datum: everything that was decided, and why
        -> data/stage_a/candidates.json    the vectors that pass: the starting point of the identification (stage B)

For one datum (process):
  1. the two fundamental matrices of data/stage_a/spaces.json, verified exactly (spaces.load);
  2. the character space, the affine multiplicities through DEPTH, the proved box (select.lp_box);
  3. the admissible integer points (select.select), their orbits under the automorphisms of the datum, and the gluing test with
     every partner of data/stage_a/partners.json.gz (partners.glue): an orbit is kept when it glues with every partner;
  4. every kept vector against its modular differential equation (mlde.check) through DEPTH; a mismatch is a failure of the
     run, not a verdict;
  5. the exclusion tests (exclude.verdict): current algebra, second moment, and the two on one current algebra (the
     weight-one structure).

A candidate of data/stage_a/candidates.json is a kept vector with the verdict "consistent", with "left": the current algebras
left by stage A (n_1 > 0).  The numbers are those of the paper (data/stage_a/numbers.json, NUMBERS: 1..596): a candidate
takes the number of its vector there; the twelve consistent vectors that the tests of stage B exclude have none and are named
by key (unnumbered()).  Any other consistent vector without a number is a failure of the run.
"""
import argparse
import functools
import gzip
import json
import multiprocessing
import os
import sys
import time
from fractions import Fraction

from . import atlas, exclude, mlde, partners, select, spaces, symmetry, weight2, xi

ROOT = atlas.ROOT
DEPTH = 30
N_CHAR = 16                       # coefficients of each character in candidates.json
PARTNERS = os.path.join(ROOT, "data", "stage_a", "partners.json.gz")
SELECTION = os.path.join(ROOT, "data", "stage_a", "selection.json")
CANDIDATES = os.path.join(ROOT, "data", "stage_a", "candidates.json")
DROPPED = os.path.join(os.path.dirname(CANDIDATES), "dropped.json")
NUMBERS = os.path.join(os.path.dirname(CANDIDATES), "numbers.json")
CACHE = os.path.join(ROOT, "logs", "stage_a", "selection.jsonl")


@functools.lru_cache(maxsize=None)
def partner_records():
    with gzip.open(PARTNERS, "rt") as f:
        return json.load(f)["partners"]


def characters(R, rows, n=N_CHAR):
    """(h, characters) per simple object in the Atlas order: h[i] the lowest weight with a non-zero coefficient, n coefficients
    from there.  rows: the rows of the reduced character vector (true lowest weights R.h), long enough."""
    row_of = {}
    for j, a in enumerate(R.reps):
        row_of[a] = j
        row_of[R.conj[a]] = j
    hs, chars = [], []
    for i in range(R.datum.rank):
        j = row_of[i]
        row = [int(x) for x in rows[j]]
        lead = next(t for t, v in enumerate(row) if v)
        hs.append(R.h[j] + lead)
        chars.append(row[lead:lead + n])
        if len(chars[-1]) < n:
            raise ValueError("the rows are too short")
    return hs, chars


def process(atlas_id, depth=DEPTH):
    t0 = time.perf_counter()
    d = atlas.window()[atlas_id]
    R = xi.Reduced(d, prec=384)
    fm, fm2 = spaces.load(atlas_id, R)
    rec = {"atlas_id": atlas_id, "c": str(d.c), "rank": d.rank, "rows": R.reps, "h": [str(x) for x in R.h]}
    try:
        sp = xi.CharacterSpace(R, fm, depth=depth + 4)
    except xi.EmptySpace:
        rec.update({"coordinates": [], "box": "empty", "points": 0, "partners": [], "vectors": [], "dropped": [],
                    "seconds": round(time.perf_counter() - t0, 2)})
        return rec
    aff = select.Affine(sp, depth)
    box = select.lp_box(sp, aff)
    rec["coordinates"] = sp.coords
    rec["box"] = box if box == "empty" else [list(b) for b in box]
    if box != "empty" and any(lo is None or hi is None for lo, hi in box):
        raise ValueError("a coordinate has no proved bound")
    sel = select.select(sp, aff, box)
    if not sel.complete:
        raise ValueError("the enumeration reached its limit")
    rec["points"] = len(sel.points)
    auts = symmetry.automorphisms(d)
    rec["automorphisms"] = len(auts)
    perms = symmetry.coordinate_permutations(sp, auts)
    plist = partner_records().get(atlas_id, [])
    rec["partners"] = [" x ".join(p["names"]) for p in plist]
    kept, dropped = [], []
    basis = None
    for a, size in select.orbits(sel.points, perms):
        rows = [[int(x) for x in r] for r in sp.rows(a, depth + 2)]
        fail = None
        for p in plist:
            status, details = partners.glue(d, R, rows, p, auts)
            if status == "untested":
                raise ValueError(f"the gluing with {' x '.join(p['names'])} could not be tested")
            if status == "not modular":
                fail = {"a": list(a), "orbit": size, "n1": rows[0][1], "partner": " x ".join(p["names"]),
                        "N": sorted({x["glued"][1] for x in details})}
                break
        if fail:
            hs, chars = characters(R, rows)
            fail["h"], fail["characters"] = [str(x) for x in hs], chars
            if basis is None:
                basis = weight2.space(R, exclude.LEVELS + 2, fm=fm2)["basis"]
                rec["weight2_dim"] = len(basis)
            ver = exclude.verdict(d, R, rows, basis)             # the tests on V_1 do not need the gluing test
            fail["verdict"] = ver["verdict"]
            fail.update({k: ver[k] for k in ("test", "reason", "left") if k in ver})
            dropped.append(fail)
            continue
        v = {"a": list(a), "orbit": size, "n1": rows[0][1]}
        m = mlde.check(rows, R.h, d.c, depth=depth)
        if m["status"] == "mismatch":
            raise ValueError(f"a = {list(a)}: the modular differential equation disagrees with the fundamental matrix ({m['why']})")
        v["mlde"] = {k: m[k] for k in ("status", "K", "n", "ell", "unknowns", "why") if k in m}
        if basis is None:
            basis = weight2.space(R, exclude.LEVELS + 2, fm=fm2)["basis"]
            rec["weight2_dim"] = len(basis)
        ver = exclude.verdict(d, R, rows, basis)
        v["verdict"] = ver["verdict"]
        v["cross_checks"] = ver["cross_checks"]
        if ver["verdict"] == "excluded":
            v["test"], v["reason"], v["certificate"] = ver["test"], ver["reason"], _compact(ver["certificate"])
        elif "left" in ver:
            v["left"] = ver["left"]
        if v["verdict"] == "consistent" or (atlas_id, tuple(a)) in numbers():
            hs, chars = characters(R, rows)
            v["h"], v["characters"] = [str(x) for x in hs], chars
        kept.append(v)
    rec.update({"vectors": kept, "dropped": dropped, "seconds": round(time.perf_counter() - t0, 2)})
    return rec


def _compact(cert, limit=40):
    out = dict(cert)
    for k in ("candidates", "ideals", "farkas"):
        if k in out and len(out[k]) > limit:
            out[k + "_total"] = len(out[k])
            out[k] = out[k][:limit]
    return out


def _one(atlas_id):
    try:
        return process(atlas_id)
    except Exception as e:                                   # a failure is a result: it is reported, never hidden
        return {"atlas_id": atlas_id, "failure": f"{type(e).__name__}: {e}"}


def canonical_arrangement(d, h, chars):
    """Among the images of a character table under the automorphisms of the datum, (sigma Z)_{sigma(i)} = Z_i, the one whose
    list of characters (in the Atlas order of the simple objects) is lexicographically smallest: (h, characters)."""
    best = None
    for s in symmetry.automorphisms(d):
        hh, cc = [None] * d.rank, [None] * d.rank
        for i in range(d.rank):
            hh[s[i]], cc[s[i]] = h[i], chars[i]
        if best is None or cc < best[1]:
            best = (hh, cc)
    return best


def _entry(d, R, r, v):
    """A vector of a record in its canonical arrangement, in the layout of the candidate list."""
    h, chars = canonical_arrangement(d, [Fraction(x) for x in v["h"]], v["characters"])
    a = [chars[R.reps[t]][0] if h[R.reps[t]] == R.h[t] else 0 for t in r["coordinates"]]
    return {"atlas_id": r["atlas_id"], "atlas_name": d.name(), "rank": d.rank, "c": r["c"], "n_1": v["n1"],
            "h": [str(x) for x in h], "conjugate": R.conj, "arrangements": v["orbit"],
            "coordinates": r["coordinates"], "a": a, "characters": chars}


@functools.lru_cache(maxsize=None)
def numbers():
    """{(atlas_id, a): number}: the frozen numbers (NUMBERS), `a` the orbit representative of selection.json."""
    with open(NUMBERS) as f:
        return {(x["atlas_id"], tuple(x["a"])): x["index"] for x in json.load(f)["numbers"]}


def numbered(atlas_id):
    """The orbit representatives `a` of the numbered vectors of a datum, in increasing order of their numbers."""
    return [list(a) for (aid, a), n in sorted(numbers().items(), key=lambda t: t[1]) if aid == atlas_id]


def unnumbered():
    """{key: why} for the vectors of stage A that have no number: the twelve that the tests of stage B exclude and five that
    the weight-one structure removes (data/candidates.json, "removed")."""
    with open(os.path.join(ROOT, "data", "candidates.json")) as f:
        return {x["key"]: x["removed"] for x in json.load(f)["removed"]}


def name(atlas_id, a):
    """The name of the vector of selection.json with orbit representative `a` on a datum: its number, else its key
    "<Atlas identifier>/<a'>" with a' the coordinates of its stored (canonical) arrangement, as in the candidate lists."""
    n = numbers().get((atlas_id, tuple(a)))
    if n is not None:
        return n
    with open(SELECTION) as f:
        r = next(x for x in json.load(f)["data"] if x["atlas_id"] == atlas_id)
    v = next(v for v in r["vectors"] if list(v["a"]) == list(a))
    d = atlas.window()[atlas_id]
    e = _entry(d, xi.Reduced(d, prec=64), r, v)
    return f"{atlas_id}/{','.join(str(x) for x in e['a'])}"


def numbered_list(recs):
    """The vectors of the records that have a number, or that are named in `unnumbered()` (with "index": null and their
    "key"), each in its canonical arrangement with its verdict and test, in the order of the papers.  A consistent vector
    that has neither raises."""
    out, named = [], unnumbered()
    for r in recs:
        d = atlas.window()[r["atlas_id"]]
        R = xi.Reduced(d, prec=64) if r["vectors"] else None
        for v in r["vectors"]:
            n = numbers().get((r["atlas_id"], tuple(v["a"])))
            e = _entry(d, R, r, v)
            key = f"{r['atlas_id']}/{','.join(str(x) for x in e['a'])}"       # the name uses the stored arrangement, as for dropped vectors
            if n is None and key not in named:
                if v["verdict"] == "consistent":
                    raise ValueError(f"{key}: a candidate without a number")
                continue
            e["index"] = n
            if n is None:
                e["key"] = key
            e["_verdict"], e["_test"], e["_left"] = v["verdict"], v.get("test"), v.get("left")
            out.append(e)
    out.sort(key=lambda x: (x["rank"], x["atlas_id"], x["n_1"], x["characters"]))
    nums = [x["index"] for x in out if x["index"] is not None]
    assert nums == sorted(nums)
    return out


def candidate_list(recs):
    """The consistent vectors with their numbers (the twelve that stage B excludes with "index": null and their key), with "left": the current algebras left by
    stage A (for n_1 > 0; null when the second moments leave some levels open).  `a` is the coordinate vector of the stored
    arrangement."""
    out = []
    for x in numbered_list(recs):
        if x["_verdict"] == "consistent":
            e = {k: v for k, v in x.items() if not k.startswith("_")}
            if x["n_1"] > 0:
                e["left"] = x["_left"]
            out.append(e)
    return out


def removed_list(recs):
    """The numbered vectors that the tests exclude, in the layout of the candidate list with their (unused) numbers and
    "removed": the test.  They are not candidates."""
    return [{**{k: v for k, v in x.items() if not k.startswith("_")}, "removed": x["_test"]}
            for x in numbered_list(recs) if x["_verdict"] != "consistent"]


def dropped_list(recs):
    """The vectors that the gluing test drops, each in its canonical arrangement, in the order of the candidate list.  They
    are not candidates and have no number; `key` = "<Atlas identifier>/<a>" names one (voaclass.data.candidate accepts it)."""
    out = []
    for r in recs:
        d = atlas.window()[r["atlas_id"]]
        R = xi.Reduced(d, prec=64) if r["dropped"] else None
        for v in r["dropped"]:
            e = _entry(d, R, r, v)
            e.update({"test": v.get("test"), "left": v.get("left")})
            e.update({"partner": v["partner"], "N": v["N"], "key": f"{r['atlas_id']}/{','.join(str(x) for x in e['a'])}"})
            out.append(e)
    out.sort(key=lambda x: (x["rank"], x["atlas_id"], x["n_1"], x["characters"]))
    assert len({x["key"] for x in out}) == len(out)
    return out


def summary(recs):
    good = [r for r in recs if not r.get("failure")]
    vec = [v for r in good for v in r["vectors"]]
    by = {}
    for v in vec:
        key = v["verdict"] if v["verdict"] == "consistent" else v["test"]
        by[key] = by.get(key, 0) + 1
    return {"data": len(recs), "failures": len(recs) - len(good),
            "data_with_admissible_point": sum(1 for r in good if r["points"]),
            "admissible_points": sum(r["points"] for r in good),
            "dropped_by_gluing": sum(len(r["dropped"]) for r in good),
            "selected_vectors": len(vec), "by_verdict": dict(sorted(by.items())),
            "candidates": by.get("consistent", 0),
            "data_with_candidate": sum(1 for r in good if any(v["verdict"] == "consistent" for v in r["vectors"])),
            "data_without_candidate": sum(1 for r in good if not any(v["verdict"] == "consistent" for v in r["vectors"])),
            "mlde": {s: sum(1 for v in vec if v["mlde"]["status"] == s) for s in ("verified", "unchecked")}}


def main(argv):
    ap = argparse.ArgumentParser(prog="python -m voaclass.stage_a.run")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fresh", action="store_true", help="ignore the records of an earlier run")
    args = ap.parse_args(argv)
    ids = args.ids or list(atlas.window())
    spaces.records()
    partner_records()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    done = {}
    if os.path.exists(CACHE) and not args.fresh:
        with open(CACHE) as f:
            for line in f:
                r = json.loads(line)
                if not r.get("failure"):
                    done[r["atlas_id"]] = r
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} data, {len(ids) - len(todo)} already done", flush=True)
    t0 = time.time()
    with open(CACHE, "w" if args.fresh else "a") as cache:
        def take(r):
            cache.write(json.dumps(r) + "\n")
            cache.flush()
            done[r["atlas_id"]] = r
            if r.get("failure"):
                print("  FAILED", r["atlas_id"], r["failure"], flush=True)
            if len(done) % 25 == 0:
                print(f"  {len(done)} done ({time.time() - t0:.0f} s)", flush=True)
        if args.jobs > 1 and todo:
            with multiprocessing.Pool(args.jobs) as pool:
                for r in pool.imap_unordered(_one, todo, chunksize=1):
                    take(r)
        else:
            for i in todo:
                take(_one(i))
    recs = [done[i] for i in ids if i in done]
    bad = [r for r in recs if r.get("failure")]
    s = summary(recs)
    print(json.dumps(s, indent=1))
    if not args.ids and not bad:
        for r in recs:
            r.pop("seconds", None)
        # every frozen number is a candidate or a removed vector, before anything is written
        cands, removed = candidate_list(recs), removed_list(recs)
        if sorted(x["index"] for x in cands if x["index"] is not None) != sorted(set(numbers().values())) or \
                {x["key"] for x in cands + removed if x["index"] is None} != set(unnumbered()):
            raise ValueError("the vectors of stage A do not account for every number and every named vector")
        with open(SELECTION, "w") as f:
            f.write('{"description": "Stage A, steps 2 to 5 (voaclass.stage_a.run): for every datum of the window the proved box of '
                    'the principal coordinates, the number of admissible integer points, the orbits dropped by the gluing test, '
                    'and for every selected vector the check against its modular differential equation and the verdict of the '
                    'exclusion tests (with its certificate).",\n "depth": %d,\n "summary": %s,\n "data": [\n' % (DEPTH, json.dumps(s)))
            f.write(",\n".join("  " + json.dumps(r) for r in recs))
            f.write("\n ]\n}\n")
        doc = {"description": "The candidate character vectors that stage A leaves (voaclass.stage_a.run): modular data of rank 2 "
                              "to 12 with positive quantum dimensions of the Anyon Atlas, central charge 1 < c <= 8; integer "
                              "character vectors with non-negative Virasoro multiplicities that glue with every known partner at "
                              "c + c~ = 24 and pass the current-algebra and second-moment tests on one current algebra (the "
                              "weight-one structure, with Friedan-Qiu-Shenker for the coset).",
               "conventions": {"characters": "characters[i][n] is the coefficient of q^(h[i] - c/24 + n) in the character of the "
                                             "i-th module, n = 0, ..., 15; h[i] is its lowest conformal weight; i = 0 is the vacuum",
                               "order": "the modules are in the order of the simple objects of the Atlas record (zero-based)",
                               "arrangements": "the size of the orbit of the vector under the automorphisms of the datum; the "
                                               "arrangement whose list of characters is lexicographically smallest is given",
                               "numbering": "the paper's numbers 1..596 (numbers.json): by rank, Atlas identifier, n_1, then "
                                            "the list of characters; the twelve vectors that the tests of stage B exclude "
                                            "have \"index\": null and a key; `removed`: the five that the weight-one "
                                            "structure excludes",
                               "left": "the current algebras left by stage A (n_1 > 0): the algebras that pass both checks; "
                                       "null when the second moments leave some levels open",
                               "a": "the principal coefficients: a[t] is the leading coefficient of reduced row coordinates[t] "
                                    "(reduced rows: vacuum, self-conjugate objects, one of each conjugate pair, in Atlas order)"},
               "n_candidates": len(cands), "removed": removed}
        with open(CANDIDATES, "w") as f:
            head = json.dumps(doc, indent=1)
            f.write(head[:-2] + ',\n "candidates": [\n')
            f.write(",\n".join("  " + json.dumps(c) for c in cands))
            f.write("\n ]\n}\n")
        drop = dropped_list(recs)
        doc = {"description": "The character vectors that the gluing test of stage A drops (step 3 of voaclass.stage_a.run): "
                              "integer vectors with non-negative Virasoro multiplicities for which the glued character with "
                              "`partner` (central charge 24 - c) is not J + N with N on Schellekens' list, for any matching of "
                              "the modules.  They are not candidates.  Layout as in candidates.json, without a number.",
               "conventions": {"key": "<Atlas identifier>/<a>: the name of the vector (voaclass.data.candidate accepts it)",
                               "test": "the test on V_1 that excludes the vector (null: none does; voaclass.exclusions.SURVIVORS)",
                               "left": "when no test does and n_1 > 0: the current algebras left",
                               "partner": "the first partner with which the vector does not glue",
                               "N": "the constant terms of the glued series over the matchings with integral weights"},
               "n_vectors": len(drop)}
        with open(DROPPED, "w") as f:
            head = json.dumps(doc, indent=1)
            f.write(head[:-2] + ',\n "vectors": [\n')
            f.write(",\n".join("  " + json.dumps(c) for c in drop))
            f.write("\n ]\n}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
