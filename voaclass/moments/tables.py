"""The inputs of the tests: a candidate as rows of the vector-valued modular function, and the spaces of forms.

Convention of the rows (that of voaclass.vvmf): conjugate modules have equal characters and share a row; row r is
q^(h_r - c/24) sum_n rows[r][n] q^n with h_r in [0, 1) the spin of the object in the datum, so a module of lowest weight
h_r + s has s leading zeros and rows[r][n] is the dimension of its space of weight h_r + n.
"""
import math
from fractions import Fraction as F
from functools import lru_cache

from .. import data
from ..vvmf import api
from .series import eisenstein4, serre, times

N_LEVELS = 10            # levels used by the moment tests
N_FORMS = 12             # coefficients computed for every form


def reduced(datum):
    """(row_of, reps, h_rows): the reduced rows of a datum and their spins in [0, 1)."""
    row_of, reps = api.reduced_rows(datum)
    return row_of, reps, [F(datum["spins"][i]) % 1 for i in reps]


def rows_of(datum, weights, characters):
    """Rows from the characters of the simple objects: characters[i][n] = dimension of the space of weight weights[i] + n."""
    row_of, reps, h_rows = reduced(datum)
    conj = data.conjugation(datum)
    n = min(len(x) for x in characters)
    rows = []
    for i in reps:
        h = F(weights[i])
        if h % 1 != F(datum["spins"][i]) % 1:
            raise ValueError(f"object {i}: weight {h} against the spin {datum['spins'][i]}")
        if list(characters[conj[i]]) != list(characters[i]) or F(weights[conj[i]]) != h:
            raise ValueError(f"objects {i} and {conj[i]} are conjugate and have different characters")
        rows.append(([0] * int(h) + [int(x) for x in characters[i]])[:n])
    return rows, h_rows


@lru_cache(maxsize=None)
def table(index):
    """A candidate of data/candidates.json as {"index", "atlas_id", "c", "n1", "rows", "h_rows", "datum"}."""
    cand = data.candidate(index)
    d = data.datum(cand["atlas_id"])
    rows, h_rows = rows_of(d, cand["h"], cand["characters"])
    return {"index": index, "atlas_id": cand["atlas_id"], "c": F(cand["c"]), "n1": rows[0][1], "rows": rows,
            "h_rows": h_rows, "datum": d}


def is_pointed(datum):
    """Is every simple object invertible (a tensor a* = 1)?  Exact, from the fusion rules."""
    N = data.fusion_tensor(datum)
    conj = data.conjugation(datum)
    return all(sum(N[a][conj[a]]) == 1 for a in range(datum["rank"]))


def in_span(space, target, n_levels):
    """Is `target` (rows of exact values) a combination of the basis of `space` on the first n_levels levels?  The basis is
    reduced at level 0 (coefficient 1 at the pivot row of a vector, 0 at the other pivots), so the combination is read off
    there; exact."""
    coef = [F(target[p][0]) for p in space["pivots"]]
    for r in range(len(target)):
        for n in range(min(n_levels, len(target[r]))):
            if sum(a * B[r][n] for a, B in zip(coef, space["basis"])) != F(target[r][n]):
                return False
    return True


@lru_cache(maxsize=None)
def forms(atlas_id, c, weight, n_out=N_FORMS):
    """
    The vector-valued modular forms of weight `weight` for the representation of the datum with the exponents h_r - c/24
    (h_r in [0, 1)) of a character vector of central charge c: {"basis": [a][r][n] (Fractions), "pivots", "dim", "gap", "ok"}.
    Computed once per (datum, c, weight).

    What is exact and what is not: the space is computed numerically (voaclass.vvmf: the level-0 vectors that extend to a form
    are the null space of a Gram matrix, cut off from the other directions by `gap` orders of magnitude; the coefficients are
    recognised as rationals).  "ok" requires a gap of more than 40 orders and rational coefficients of plausible size (below
    10^20, denominators at most 10^5) on all n_out levels.  A space that is too small would make the tests too strong; one
    that is too large only weakens them.  `check_forms` tests exactly that the forms a character vector forces are in it.
    """
    c = F(c)
    sp = api.forms(atlas_id, c, weight, n_out=n_out)
    ev = sorted(sp["eigenvalues"])
    null, rest = ev[:sp["dim"]], ev[sp["dim"]:]
    lo = max(null) if null else 0.0
    hi = min(rest) if rest else float("inf")
    gap = (math.log10(hi) if 0 < hi < float("inf") else 999.0) - (math.log10(lo) if lo > 0 else -999.0)
    rational = all(x is not None for b in sp["basis"] for row in b for x in row[:n_out])
    plausible = rational and all(abs(x) < 10 ** 20 and x.denominator <= 10 ** 5 for b in sp["basis"] for row in b for x in row)
    level0 = all(isinstance(p, int) for p in sp["pivots"])
    return {"atlas_id": atlas_id, "c": c, "weight": weight, "dim": sp["dim"], "pivots": list(sp["pivots"]),
            "basis": [[[x for x in row[:n_out]] for row in b] for b in sp["basis"]], "gap": gap,
            "ok": bool(plausible and level0 and gap > 40)}


def check_forms(tab, n_levels=N_LEVELS, weights=(2,)):
    """
    Exact membership tests of the computed spaces against a character vector chi (the dict of `table`): the forms that exist
    whenever chi is a vector-valued modular function must lie in the spaces,

        weight 2:   D_0 chi = q d/dq chi
        weight 4:   E_4 chi,  D_2 D_0 chi,  and D_2 f for every f of the weight-2 basis      (D_w = q d/dq - (w/12) E_2).

    Returns {"ok", "failed": [...]}.  A space that fails is never used to exclude.
    """
    c, rows, h = tab["c"], [list(r[:n_levels]) for r in tab["rows"]], tab["h_rows"]
    exps = [x - c / 24 for x in h]
    failed = []
    w2 = forms(tab["atlas_id"], c, 2)
    d0 = serre(rows, exps, 0, n_levels)
    if not w2["ok"]:
        failed.append("weight-2 space not accepted")
    elif not in_span(w2, d0, n_levels):
        failed.append("q d/dq chi is not in the weight-2 space")
    if 4 in weights:
        w4 = forms(tab["atlas_id"], c, 4)
        if not w4["ok"]:
            failed.append("weight-4 space not accepted")
        else:
            if not in_span(w4, times(eisenstein4(n_levels), rows, n_levels), n_levels):
                failed.append("E_4 chi is not in the weight-4 space")
            if not in_span(w4, serre(d0, exps, 2, n_levels), n_levels):
                failed.append("D_2 D_0 chi is not in the weight-4 space")
            if w2["ok"]:
                for a, f in enumerate(w2["basis"]):
                    if not in_span(w4, serre([r[:n_levels] for r in f], exps, 2, n_levels), n_levels):
                        failed.append(f"D_2 of the weight-2 basis vector {a} is not in the weight-4 space")
    return {"ok": not failed, "failed": failed}


def basis(space, n_levels=N_LEVELS):
    """The basis of a space cut to n_levels levels."""
    return [[row[:n_levels] for row in b] for b in space["basis"]]
