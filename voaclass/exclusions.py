"""The 22 exclusions (Part I of the paper; doc/verification.md).

A candidate is excluded when no VOA has its characters.  Every argument starts from the current algebras left by stage A
(data/stage_a/candidates.json, "left"): stage A has shown that the weight-one Lie algebra of such a VOA V, with its levels, is on
that list, and none of its tests is repeated here.  It remains to refute every algebra on the list:

  lattice rank       (197)  rank V_1 = c.  Then V is a lattice VOA (Dong-Mason, Rational vertex operator algebras and the effective
                     central charge, Theorem 3; for unitary V the effective central charge is c), all of whose simple modules
                     are simple currents; the datum has an object that is not invertible.
  branching          (201, 589)  the two lowest graded pieces of one module are not a sum of pieces of integrable modules.
  fourth moment      (399, 401-403)  an ideal of every algebra left has no admissible pair of series Tr H_0^2, Tr H_0^4 (H the
                     coroot of a long root); voaclass.moments.fourth, exact search, complete by voaclass.moments.certified.
  residue            (167, 200, 222, 379, 406-409, 415, 460, 586, 587)  every algebra left contains an affine subalgebra U whose
                     multiplicity spaces in V would have characters that do not exist; voaclass.residue.certified.
  fourth moment and residue  (372, 414)  the fourth moments refute some of the algebras, the residue test the others.
  global dimension   (503)  V_1 = u(1)^2 and the commutant of its lattice has c = 6/7; the determinant of the lattice would not be
                     an integer; voaclass.moments.dimension.

Everything is exact or in ball arithmetic.  No hypothesis is used.

Four further vectors pass the tests of stage A on V_1 and are not candidates, because they are excluded here, by `verify(key)`
(SURVIVORS; they are among the vectors of data/stage_a/dropped.json, which do not glue with a known partner either): two by
branching, one by the residue test, and B10-00303/0,1,2, with V_1 = 0, by the dimension of the weight-one space of the
holomorphic algebra glued from it (voaclass.gluing24.evenspin).

    left(index)      -> [([(name, level)], rank of the centre)]: the current algebras left by stage A
    verify(index)    -> {"candidate", "argument", "excluded", "details", "seconds"}
"""
import functools
import json
import math
import os
import time
from fractions import Fraction as F

from . import affine, data

RESIDUE = {"B08-00290/0,1,2": [("B5,1",)], 199: [("A2,1",), ("B2,1",)], 220: [("A1,1", "A1,1")], 373: [("A4,1",), ("B3,1",)],
           397: [("C3,1",)], "B12-00200/3,0,1": [("C3,1",)], "B12-00200/0,1,0": [("C3,1",)], "B12-00200/1,1,0": [("C3,1",)], "B12-00282/0,1": [("B3,1",), ("A3,1",)],
           "B12-00547/1,2,0": [("A1,1", "A1,1")], "B12-01183/1,1,0,1": [("D5,1",)], "B12-01183/2,0,0,1": [("D5,1",)]}
FOURTH = (393, 395, "B12-00200/3,0,0", "B12-00200/4,0,0")
FOURTH_RESIDUE = {367: [("A3,1",), ("A1,2", "G2,1"), ("A2,1", "B2,1"), ("A2,1", "A2,1"), ("A1,2", "B2,1")],
                  402: [("A1,1", "A1,1"), ("A3,2",), ("G2,2",)]}
ARGUMENTS = {196: "lattice rank", "B09-00082/3,4": "branching", "B12-01183/1,2,0,0": "branching", 489: "global dimension",
             **{n: "fourth moment" for n in FOURTH}, **{n: "residue" for n in RESIDUE},
             **{n: "fourth moment and residue" for n in FOURTH_RESIDUE}}
SURVIVORS = {"B12-00519/1,1,0": "branching", "B12-00583/2,2,0": "branching", "B12-00579/1,1,1": "residue",
             "B10-00303/0,1,2": "holomorphic extension"}
RESIDUE["B12-00579/1,1,1"] = [("G2,1",)]
LEVELS = 10


@functools.lru_cache(maxsize=1)
def _left():
    with open(os.path.join(data.ROOT, "data", "stage_a", "candidates.json")) as f:
        out = {(c["index"] if c["index"] is not None else c["key"]): c.get("left") for c in json.load(f)["candidates"]}
    return {**out, **{v["key"]: v["left"] for v in data.dropped() if v.get("test") is None and "left" in v}}


def parse(text):
    """("A1,8 + u(1)^4") -> ([("A1", 8)], 4)."""
    ideals, r = [], 0
    for part in text.split(" + "):
        if part.startswith("u(1)^"):
            r = int(part[5:])
        else:
            name, k = part.split(",")
            ideals.append((name, int(k)))
    return ideals, r


def left(index):
    """The current algebras left by stage A: [([(name, level)], r)], r the dimension of the centre."""
    out = [parse(text) for text in _left()[index] or []]
    if not out:
        raise ValueError(f"candidate {index}: stage A leaves no list of current algebras")
    return out


def show(ideals, r):
    return " + ".join([f"{n},{k}" for n, k in ideals] + ([f"u(1)^{r}"] if r else []))


def _type(name):
    """The arguments (series, rank) of voaclass.affine for "A3", "G2", ...: an exceptional algebra is its own series."""
    return (name, None) if name in ("G2", "F4", "E6", "E7", "E8") else (name[0], int(name[1:]))


def _root_data(name):
    return affine.root_data(*_type(name))


def c_sugawara(ideals):
    return sum((F(k * _root_data(n).dim, k + _root_data(n).h_dual) for n, k in ideals), F(0))


# --- lattice rank -------------------------------------------------------------------------------------------------------------

def lattice_rank(index):
    from .moments import tables
    c = data.candidate(index)
    algebras = left(index)
    full = all(sum(_root_data(n).rank for n, _ in ideals) + r == F(c["c"]) for ideals, r in algebras)
    pointed = tables.is_pointed(data.datum(c["atlas_id"]))
    return full and not pointed, {"rank_equals_c": full, "datum_pointed": pointed}


# --- branching through grade one ----------------------------------------------------------------------------------------------

def _modules(ideals):
    """[(h, d_0, d_1)] for the integrable modules of the product of the affine algebras: lowest weight and the dimensions of the
    two lowest graded pieces."""
    out = [(F(0), 1, 0)]
    for name, k in ideals:
        rd = _root_data(name)
        new = []
        for lab in affine.level_weights(rd, k):
            e0, e1 = affine.wzw_qseries(*_type(name), lab, k, 2)[:2]
            h = affine.conformal_weight(rd, lab, k)
            new += [(H + h, d0 * e0, d1 * e0 + d0 * e1) for H, d0, d1 in out]
        out = new
    return out


def _is_sum(t, coins):
    ok = [True] + [False] * t
    for c in {c for c in coins if 0 < c <= t}:
        for v in range(c, t + 1):
            ok[v] = ok[v] or ok[v - c]
    return ok[t]


def branching_refutation(cand, ideals):
    """For V_1 semisimple with these ideals: a module M_i whose two lowest pieces, of dimensions a_0 and a_1, cannot be
    sum m_lambda d_0(lambda) and sum m_lambda d_1(lambda) + sum m'_mu d_0(mu) with m, m' >= 0 integers, h_lambda <= h_i and
    h_mu <= h_i + 1 (equalities when the affine algebra has central charge c).  Returns ("lowest space", i), or
    ("combination", i, y0, y1): y0 a_0 + y1 a_1 < 0 although y0 d_0 + y1 d_1 >= 0 and y1 d_0 >= 0 for all modules allowed; or None."""
    exact = F(cand["c"]) == c_sugawara(ideals)
    mods = _modules(ideals)
    allowed = lambda H, h: H == h if exact else H <= h                                                       # noqa: E731
    for i, (h, ch) in enumerate(zip(cand["h"], cand["characters"])):
        h, a0, a1 = F(h), ch[0], ch[1]
        low = [(d0, d1) for H, d0, d1 in mods if allowed(H, h)]
        if not _is_sum(a0, [d0 for d0, _ in low]):
            return ("lowest space", i)
        next_ = [d0 for H, d0, _ in mods if allowed(H, h + 1)]
        for y0, y1 in sorted({(1, 0), (0, 1)} | {s for d0, d1 in low for s in ((d1, -d0), (-d1, d0))}):
            if y0 * a0 + y1 * a1 < 0 and all(y0 * d0 + y1 * d1 >= 0 for d0, d1 in low) and all(y1 * d0 >= 0 for d0 in next_):
                g = math.gcd(y0, y1)
                return ("combination", i, y0 // g, y1 // g)
    return None


def branching(index):
    c = data.candidate(index)
    refs = [{"algebra": show(ideals, r), "refutation": branching_refutation(c, ideals) if r == 0 else None}
            for ideals, r in left(index)]
    return all(x["refutation"] is not None for x in refs), {"algebras": refs}


# --- fourth moments ---------------------------------------------------------------------------------------------------------------

def fourth_moment(index, algebras=None):
    """({algebra: ideal refuted or None}, margins) for the algebras left (or those given): `margins` must be < 1 (voaclass.moments.certified)."""
    from .moments import certified, fourth, tables
    tab = tables.table(index)
    b2, b4 = (tables.basis(tables.forms(tab["atlas_id"], tab["c"], w), LEVELS) for w in (2, 4))
    algebras = [show(ideals, r) for ideals, r in (left(index) if algebras is None else algebras)]
    res = fourth.fourth_moment_test(b2, b4, tab["rows"], tab["h_rows"], [a.split(" + ") for a in algebras], LEVELS)
    out = {a: (r["factor"], r["stage"]) if r["status"] == "excluded" else None for a, r in zip(algebras, res)}
    levels = sorted({int(v[0].split(",")[1]) for v in out.values() if v})
    margins = {k: max(certified.margin(tab, k, LEVELS).values()) for k in levels}
    if any(not m < 1 for m in margins.values()):
        raise ArithmeticError(f"candidate {index}: the spaces of forms are not certified well enough")
    return out, {k: float(m) for k, m in margins.items()}


# --- the residue test ---------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _certificates(atlas_id, c, names):
    from .residue import certified, representation
    rep = representation.commutant_rep(atlas_id, c, names)
    eqs = certified.equation_balls(rep)
    fun = certified.functions_certificate(rep, eqs) if eqs["certified"] else None
    if fun is None or not fun["certified"]:
        raise ArithmeticError(f"{atlas_id}, {names}: the spaces of the residue test are not certified")
    return rep, eqs, fun


def residue_test(index, names):
    """Is U = the product of these affine algebras refuted as a subalgebra of V generated by ideals of V_1?  No assumption is
    made on which U-modules occur (free_integral)."""
    from .residue import certified, principal
    c = data.candidate(index)
    rep, eqs, fun = _certificates(c["atlas_id"], c["c"], tuple(names))
    t = certified.test(rep, eqs, fun, principal.candidate_rows(c, LEVELS + 2), levels=LEVELS, free_integral=True)
    return bool(t["excluded"]), {"U": " x ".join(names), "components": len(rep.comps), "equations": eqs["n_forms"],
                                 "unknowns": len(t["free_rows"]), "after_R": len(t["survivors"]),
                                 "refuted": bool(t["excluded"])}


def _contains(ideals, names):
    rest = [f"{n},{k}" for n, k in ideals]
    for u in names:
        if u not in rest:
            return False
        rest.remove(u)
    return True


def residue(index, algebras=None):
    subs = RESIDUE.get(index) or FOURTH_RESIDUE[index]
    algebras = left(index) if algebras is None else algebras
    tests = {names: residue_test(index, names) for names in subs}
    cover = {show(ideals, r): next((" x ".join(u) for u in subs if _contains(ideals, u) and tests[u][0]), None)
             for ideals, r in algebras}
    return all(cover.values()), {"algebras": cover, "tests": [d for _, d in tests.values()]}


# --- global dimension ---------------------------------------------------------------------------------------------------------------

def global_dimension(index):
    from .moments import dimension
    c = data.candidate(index)
    algebras = left(index)
    if any(ideals for ideals, _ in algebras):
        raise ValueError("the argument needs an abelian V_1")
    res = [dimension.lattice_determinants(data.datum(c["atlas_id"]), c["c"], r) for _, r in algebras]
    return all(x is not None and x["excluded"] for x in res), {"determinants": res}


def holomorphic_extension(key):
    """The datum determines its category, so V glues with D8,3 + D8,3(3 omega_8), and dim H_1 is impossible."""
    from .gluing24 import evenspin
    cat, dim = evenspin.fusion_check(data.candidate(key)["atlas_id"]), evenspin.dimension_exclusion(key)
    return cat["ok"] and dim["excluded"], {"datum_determines_category": cat["factors"], "dim_H1": dim["dim_H1"]}


def verify(index):
    t0 = time.time()
    arg = ARGUMENTS.get(index) or SURVIVORS.get(index)
    if arg is None:
        raise KeyError(f"candidate {index} is not excluded")
    if arg == "fourth moment and residue":
        four, margins = fourth_moment(index)
        rest = [(i, r) for i, r in left(index) if four[show(i, r)] is None]
        ok, details = residue(index, rest)
        details.update(fourth_moment=four, margins=margins)
    elif arg == "fourth moment":
        four, margins = fourth_moment(index)
        ok, details = all(four.values()), {"algebras": four, "margins": margins}
    else:
        ok, details = {"lattice rank": lattice_rank, "branching": branching, "residue": residue, "holomorphic extension": holomorphic_extension,
                       "global dimension": global_dimension}[arg](index)
    return {"candidate": index, "argument": arg, "excluded": bool(ok), "details": details, "seconds": round(time.time() - t0, 2)}
