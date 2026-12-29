"""The weight-one Lie algebra of a holomorphic VOA of central charge 24, and the certificate of the gluing test of stage A
(doc/stage-a.md, step 3).

Dong-Mason (Holomorphic vertex operator algebras of small central charges, Theorem 3 and (1.1)): for H holomorphic, C_2-cofinite,
of CFT type, c = 24, the Lie algebra H_1 is reductive and is 0, abelian of rank 24, semisimple of rank 24, or semisimple of
rank < 24; when it is semisimple, every simple ideal g_i (dual Coxeter number h_i, level k_i) has h_i / k_i = (dim H_1 - 24)/24.
With positive integer levels (Dong-Mason, integrability) this leaves, for a given dimension N, the finite list of
`algebras(N)`.  A glued character J + N of stage A with `algebras(N)` empty is therefore impossible; this replaces the use of
Schellekens' list of 30 values (a much harder theorem) in the gluing test.

    algebras(N)            -> [[(name, level, multiplicity), ...], ...]   ("0" for N = 0, "u(1)^24" for N = 24)
    dropped_certificates() -> for each vector of data/stage_a/dropped.json: its partner, every matching with integral
                              weights and its glued coefficients, the constants N and algebras(N) for each
    python -m voaclass.stage_a.holomorphic24   -> data/stage_a/gluing.json
"""
import json
import os
import sys
from fractions import Fraction

from ..moments.second import simple_algebras

SCHELLEKENS = (0, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 192, 216, 240, 264, 288, 300, 312, 336, 360, 384,
               408, 456, 552, 624, 744, 1128)


def algebras(N, max_rank=24):
    """Every semisimple Lie algebra of rank <= max_rank and dimension N whose simple ideals all have h / k = (N - 24)/24 with
    positive integer levels k, as [(name, level, multiplicity)]; [["0"]] for N = 0 and [["u(1)^24"]] for N = 24 (the abelian
    case; N = 24 is also reached by no semisimple algebra, since h / k = 0 is impossible)."""
    if N == 0:
        return [["0"]]
    if N == 24:
        return [["u(1)^24"]]
    r = Fraction(N - 24, 24)
    if r <= 0:
        return []
    ideals = []
    for name, dim, rank, h in simple_algebras(N, max_rank):
        k = Fraction(h) / r
        if k.denominator == 1 and k >= 1:
            ideals.append((name, int(k), dim, rank))
    out = []

    def rec(i, dim_left, rank_left, chosen):
        if dim_left == 0:
            out.append(list(chosen))
            return
        if i == len(ideals):
            return
        name, k, dim, rank = ideals[i]
        rec(i + 1, dim_left, rank_left, chosen)
        m = 1
        while m * dim <= dim_left and m * rank <= rank_left:
            rec(i + 1, dim_left - m * dim, rank_left - m * rank, chosen + [(name, k, m)])
            m += 1
    rec(0, N, max_rank, [])
    return out


def dropped_certificates():
    """The certificate of every dropped vector (exact; the rows are those of the vector, certified by stage_a.certified)."""
    from . import atlas, partners, run, spaces, symmetry, xi
    with open(run.DROPPED) as f:
        dropped = json.load(f)["vectors"]
    with open(run.SELECTION) as f:
        sel = {r["atlas_id"]: r for r in json.load(f)["data"]}
    out = []
    for v in dropped:
        aid = v["atlas_id"]
        d = atlas.window()[aid]
        R = xi.Reduced(d, prec=256)
        fm, _ = spaces.load(aid, R)
        sp = xi.CharacterSpace(R, fm, depth=run.DEPTH + 4)
        rec = next(x for x in sel[aid]["dropped"] if x["partner"] == v["partner"]
                   and symmetry.representative(tuple(x["a"]), _perms(sp, d)) == symmetry.representative(tuple(v["a"]), _perms(sp, d)))
        rows = [[int(x) for x in r] for r in sp.rows(rec["a"], run.DEPTH + 2)]
        p = next(p for p in run.partner_records()[aid] if " x ".join(p["names"]) == v["partner"])
        status, details = partners.glue(d, R, rows, p, symmetry.automorphisms(d))
        if status != "not modular":
            raise ValueError(f"{v['key']}: the gluing test does not drop it ({status})")
        Ns = sorted({x["glued"][1] for x in details})
        out.append({"key": v["key"], "atlas_id": aid, "a": rec["a"], "partner": v["partner"], "partner_c": str(p["c"]),
                    "matchings": [{"glued": x["glued"], "N": x["glued"][1]} for x in details],
                    "N": Ns, "algebras": {str(N): algebras(N) for N in Ns},
                    "schellekens": {str(N): N in SCHELLEKENS for N in Ns}})
        if any(algebras(N) for N in Ns):
            raise ValueError(f"{v['key']}: a glued N admits an algebra of Dong-Mason's theorem")
    return out


def _perms(sp, d):
    from . import symmetry
    return symmetry.coordinate_permutations(sp, symmetry.automorphisms(d))


def main(argv):
    from . import atlas
    controls = {N: len(algebras(N)) for N in SCHELLEKENS}
    if not all(controls.values()):
        raise SystemExit(f"a value of Schellekens' list has no algebra: {controls}")
    certs = dropped_certificates()
    path = os.path.join(atlas.ROOT, "data", "stage_a", "gluing.json")
    doc = {"description": "The certificate of the gluing test of stage A (voaclass.stage_a.holomorphic24): for each of the 38 "
                          "dropped vectors, the partner, every matching of the modules with integral weight sums and its "
                          "glued coefficients (levels -1, 0, 1, ... of J + N), the constants N, and the semisimple Lie "
                          "algebras of rank <= 24 allowed by Dong-Mason's theorem for a holomorphic VOA of central charge 24 "
                          "with dim V_1 = N (none for every N here).",
           "controls": {"schellekens_values_with_an_algebra": sum(1 for x in controls.values() if x),
                        "algebras_per_value": {str(k): v for k, v in controls.items()}},
           "n_vectors": len(certs), "values_of_N": sorted({N for c in certs for N in c["N"]}), "vectors": certs}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"{len(certs)} dropped vectors; values of N {doc['values_of_N']}; every N excluded by Dong-Mason's condition")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
