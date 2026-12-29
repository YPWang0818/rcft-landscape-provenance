"""Step 1 of stage A for every datum of the window: the fundamental matrices (doc/stage-a.md, step 1).

    python -m voaclass.stage_a.spaces [--jobs N] [ATLAS_ID ...]      -> data/stage_a/spaces.json

One record per datum: the reduced rows (Atlas indices), and two fundamental matrices found by xi.fundamental_matrix,
  * that of the characters (exponents Lambda, characteristic matrix chi, resonant entries [n, i, j, value]), with the residual
    of the S relation on the arc, the principal coordinates and the constraints C a + c0 = 0 of the character space;
  * "weight2": that of the representation (-S', exponents (h mod 1) - (c + 4)/24), which gives the weight-two forms
    (weight2.space).
The records are inputs of the later steps only as proposals: load() verifies each of them exactly (the exponents are a lift
with the bijective trace, chi satisfies the Riemann-Hilbert equations) before use.

The computation is resumable: finished records are appended to logs/stage_a/spaces.jsonl and skipped by the next run.
"""
import argparse
import functools
import json
import multiprocessing
import os
import sys
import time
from fractions import Fraction

from . import atlas, weight2, xi

OUT = os.path.join(atlas.ROOT, "data", "stage_a", "spaces.json")
CACHE = os.path.join(atlas.ROOT, "logs", "stage_a", "spaces.jsonl")
MAX_RESIDUAL = 1e-60          # of the S relation on the arc, for the exact Xi to 60 terms at 256 bits


def compute(atlas_id):
    t0 = time.perf_counter()
    try:
        d = atlas.window()[atlas_id]
        R = xi.Reduced(d)
        fm = xi.fundamental_matrix(R)
        rec = {"atlas_id": atlas_id, "c": str(d.c), "rank": d.rank, "rows": R.reps, "weights": R.w2, "h": [str(x) for x in R.h]}
        rec.update(fm.to_json())
        if fm.ok:
            rec["residual"] = xi.residual(R, fm)
            if not rec["residual"] < MAX_RESIDUAL:
                rec["failure"] = f"the S relation fails (residual {rec['residual']:.1e})"
            try:
                sp = xi.CharacterSpace(R, fm, depth=2)
                rec["coordinates"] = sp.coords
                rec["constraints"] = {"C": [[str(x) for x in r] for r in sp.C], "c0": [str(x) for x in sp.c0]}
                rec["empty"] = False
            except xi.EmptySpace:
                rec["coordinates"], rec["constraints"], rec["empty"] = [], {"C": [], "c0": []}, True
            T = weight2.Twisted(R)
            fm2 = xi.fundamental_matrix(T)
            rec["weight2"] = fm2.to_json()
            if fm2.ok:
                rec["weight2"]["residual"] = xi.residual(T, fm2)
                if not rec["weight2"]["residual"] < MAX_RESIDUAL:
                    rec["failure"] = f"weight two: the S relation fails (residual {rec['weight2']['residual']:.1e})"
            else:
                rec["failure"] = "weight two: " + fm2.failure
    except Exception as e:                                   # reported, never hidden
        rec = {"atlas_id": atlas_id, "failure": f"{type(e).__name__}: {e}"}
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return rec


@functools.lru_cache(maxsize=None)
def records():
    with open(OUT) as f:
        return {r["atlas_id"]: r for r in json.load(f)["spaces"]}


def _verified(rec, R, atlas_id, what):
    mult = xi.multiplicities(R)
    fm = xi.FundamentalMatrix.from_json(rec, mult)
    if [x - y for x, y in zip(R.Delta, fm.Lam)] != fm.s or any(x < 0 for x in fm.s) or \
            sum(fm.Lam, Fraction(0)) != xi.trace_target(mult):
        raise ValueError(f"{atlas_id}: the stored exponents ({what}) are not a lift with the bijective trace")
    if not all(xi.rh_checks(fm.Lam, fm.chi, mult).values()):
        raise ValueError(f"{atlas_id}: the stored chi ({what}) fails the Riemann-Hilbert equations")
    r = xi.residual(R, fm, N=30, prec=128, points=2)
    if not r < 1e-20:
        raise ValueError(f"{atlas_id}: the stored chi ({what}) fails the S relation (residual {r:.1e})")
    return fm


def load(atlas_id, R):
    """(fundamental matrix of the characters, that of the weight-two forms), from the stored record, each verified exactly."""
    rec = records()[atlas_id]
    if rec.get("failure"):
        raise ValueError(f"{atlas_id}: {rec['failure']}")
    if rec["rows"] != R.reps:
        raise ValueError(f"{atlas_id}: the stored rows are not the reduced rows")
    return _verified(rec, R, atlas_id, "characters"), _verified(rec["weight2"], weight2.Twisted(R), atlas_id, "weight two")


def main(argv):
    ap = argparse.ArgumentParser(prog="python -m voaclass.stage_a.spaces")
    ap.add_argument("ids", nargs="*", help="Atlas identifiers (default: the 542 data of the window)")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    ids = args.ids or list(atlas.window())          # computed here, so that forked workers inherit it
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    done = {}
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            for line in f:
                r = json.loads(line)
                if not r.get("failure"):
                    done[r["atlas_id"]] = r
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} data, {len(ids) - len(todo)} already computed", flush=True)
    t0 = time.time()
    with open(CACHE, "a") as cache:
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
                for r in pool.imap_unordered(compute, todo, chunksize=1):
                    take(r)
        else:
            for i in todo:
                take(compute(i))
    recs = [done[i] for i in ids if i in done]
    bad = [r for r in recs if r.get("failure")]
    good = [r for r in recs if not r.get("failure")]
    print(f"{len(recs)} data: {len(good)} with both fundamental matrices, {sum(r['rule'] != 'standard' for r in good)} with a "
          f"non-standard exponent, {sum(bool(r['resonant']) for r in good)} with resonant entries, "
          f"{sum(r.get('empty', False) for r in good)} empty spaces; largest residual "
          f"{max([r['residual'] for r in good] + [r['weight2']['residual'] for r in good] + [0.0]):.1e}", flush=True)
    if not args.ids and not bad:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        for r in recs:
            r.pop("seconds", None)
        with open(OUT, "w") as f:
            f.write('{"description": "The fundamental matrices of the 542 modular data of the window (rank 2..12, 1 < c <= 8), '
                    'computed by voaclass.stage_a.spaces: reduced rows (Atlas indices), exponents Lambda, characteristic matrix '
                    'chi, resonant entries [n, i, j, value], the principal coordinates and the constraints C a + c0 = 0; '
                    'weight2: the same for the representation that gives the weight-two forms.",\n "spaces": [\n')
            f.write(",\n".join("  " + json.dumps(r) for r in recs))
            f.write("\n ]\n}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
