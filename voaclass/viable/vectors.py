"""The admissible vectors of stage A at 1 < c <= 8, the input of stage B.

Every orbit of admissible integer vectors that stage A found (data/stage_a/selection.json: the 696 selected and the 38
dropped by its gluing test; 734 orbits, 971 arrangements), recomputed from the verified fundamental matrices
(voaclass.stage_a.spaces), with the exact weight-two space M_2 of stage A (voaclass.stage_a.weight2).

    load(atlas_id)  -> {"datum", "R", "basis", "auts", "vectors": [{"key", "a", "orbit", "number", "stage_a", "rows",
                        "rows_true", "h", "c"}]}
    keys()          -> [(atlas_id, a)] of the 734 orbits
key = "<Atlas id>/<a>"; rows on the grid h_r in [0, 1) (rows_true: true lowest weights R.h), LEVELS + 6 coefficients.
"""
import functools
import json
import os
from fractions import Fraction

from ..stage_a import atlas, exclude, run, spaces, symmetry, weight2, xi

DEPTH = 14
SELECTION = os.path.join(atlas.ROOT, "data", "stage_a", "selection.json")


@functools.lru_cache(maxsize=None)
def selection():
    with open(SELECTION) as f:
        return {r["atlas_id"]: r for r in json.load(f)["data"]}


def keys():
    out = []
    for aid, r in selection().items():
        for v in r.get("vectors", []) + r.get("dropped", []):
            out.append((aid, tuple(v["a"])))
    return out


def key(atlas_id, a):
    return f"{atlas_id}/{','.join(map(str, a))}"


@functools.lru_cache(maxsize=64)
def load(atlas_id):
    rec = selection()[atlas_id]
    d = atlas.window()[atlas_id]
    R = xi.Reduced(d, prec=384)
    fm, fm2 = spaces.load(atlas_id, R)
    sp = xi.CharacterSpace(R, fm, depth=DEPTH + 4)
    basis = weight2.space(R, DEPTH, fm=fm2)["basis"]
    nums = run.numbers()
    out = []
    for v in rec.get("vectors", []):
        out.append((v, "selected"))
    for v in rec.get("dropped", []):
        out.append((v, "dropped"))
    vecs = []
    for v, kind in out:
        a = tuple(v["a"])
        rows_true = [[int(x) for x in r] for r in sp.rows(list(a), DEPTH + 2)]
        h, g = exclude.grid(R, rows_true, levels=DEPTH)
        vecs.append({"key": key(atlas_id, a), "atlas_id": atlas_id, "a": list(a), "orbit": v["orbit"],
                     "number": nums.get((atlas_id, a)), "stage_a": v.get("verdict") if kind == "selected" else "dropped",
                     "rows": g, "rows_true": rows_true, "h": h, "c": d.c})
    return {"datum": d, "R": R, "basis": basis, "auts": symmetry.automorphisms(d), "vectors": vecs}
