"""Certified use of the recognised spaces of forms (voaclass.moments.tables.forms) in the moment tests.

The tests of voaclass.moments.fourth search, in exact arithmetic, the affine family T = F + (known series) with F in the span
of a rational basis that was recognised numerically.  This module proves that nothing is lost by that.

Lemma.  Let M be the true space of forms of weight w, and suppose voaclass.vvmf.certify shows that d free coefficients
determine a form of M, so that every F in M with free values f_1, ..., f_d satisfies at every cell x
|F(x) - sum_t f_t b_t(x)| <= sum_t |f_t| eps_t(x), with b_t the rational combinations of the recognised basis that have the unit
vectors as free values (the enclosure is subadditive in f).  Let T = F + K with K a known rational series, and suppose that the
values T(x) of a VOA are integers with |T(x)| <= B(x).  Put f_t = T(phi_t) - K(phi_t) and T' = sum_t f_t b_t + K.  If Delta is
a common denominator of T'(x) and sum_t |f_t| eps_t(x) < 1 / Delta, then T(x) = T'(x), because the difference is a multiple
of 1 / Delta.  So the integer tables of a VOA lie in the exact family, and an exact search of the family is complete.

For the coroot H of a long root of an ideal of level k, H_0 has integer eigenvalues, bounded on a cell of dimension d and
weight D by the spin s = spin_bound(k, D, d); so Tr H_0^2 and Tr H_0^4 are integers, at most d s^2 and d s^4, and

    weight 2:  T_2 = F_2 + (k/6) E_2 chi
    weight 4:  T_4 = F_4 + k E_2 T_2 - (k^2/12) E_2^2 chi          (T_2 already known exactly on the cells used).

    space(atlas_id, c, weight)                 -> the certificate: free cells, b_t, eps_t, the common denominator
    margin(tab, k, n_levels)                   -> {2: m_2, 4: m_4}: the largest (error x Delta) over the cells; < 1 proves the lemma
"""
from fractions import Fraction as F
from functools import lru_cache
from math import lcm

from .. import data
from ..vvmf import certify
from . import fourth, tables
from .series import e2_times


def _solve(rows, k):
    """The inverse of the k x k matrix `rows` over Q."""
    M = [list(map(F, r)) + [F(int(i == j)) for j in range(k)] for i, r in enumerate(rows)]
    for i in range(k):
        p = next(j for j in range(i, k) if M[j][i] != 0)
        M[i], M[p] = M[p], M[i]
        M[i] = [x / M[i][i] for x in M[i]]
        for j in range(k):
            if j != i and M[j][i] != 0:
                M[j] = [a - M[j][i] * b for a, b in zip(M[j], M[i])]
    return [r[k:] for r in M]


@lru_cache(maxsize=None)
def space(atlas_id, c, weight, n_levels=tables.N_LEVELS, prec=320, N=24):
    """{"free": [(row, level)], "b": {cell: [b_t]}, "eps": {cell: [eps_t] (Fractions, upper bounds)}, "denominator", "dim",
    "kappa_log10"}; raises ArithmeticError when the bound on the dimension is not the recognised dimension."""
    sp = tables.forms(atlas_id, c, weight)
    d = sp["dim"]
    datum = data.datum(atlas_id)
    row_of, reps, h_rows = tables.reduced(datum)
    exps = [h_rows[r] - F(c) / 24 for r in row_of]
    cells = [(r, n) for r in range(len(reps)) for n in range(n_levels)]
    if d == 0:
        res = certify.dimension_bound(data.modular_S(datum, prec), exps, row_of, 0, N=N, prec=prec, weight=weight)
        if not res["certified"]:
            raise ArithmeticError(f"{atlas_id}: weight {weight}: the bound 0 is not certified")
        return {"free": [], "b": {x: [] for x in cells}, "eps": {x: [] for x in cells}, "denominator": 1, "dim": 0,
                "kappa_log10": res["kappa_log10"]}
    # the free cells: level 0 of the pivot rows, where the recognised basis is the identity and its denominators are small
    res = certify.dimension_bound(data.modular_S(datum, prec), exps, row_of, d, free=[(r, 0) for r in sp["pivots"]], N=N,
                                  prec=prec, weight=weight)
    if not res["certified"]:
        raise ArithmeticError(f"{atlas_id}: weight {weight}: dim <= {d} is not certified")
    free = [tuple(x) for x in res["free"]]
    if any(n >= n_levels for _, n in free):
        raise ArithmeticError("a free coefficient lies above the levels of the test")
    inv = _solve([[B[r][n] for r, n in free] for B in sp["basis"]], d)            # sum_a inv[t][a] basis_a has unit free values
    b = {(r, n): [sum(inv[t][a] * sp["basis"][a][r][n] for a in range(d)) for t in range(d)] for r, n in cells}
    eps = {x: [] for x in cells}
    for t in range(d):
        enc = certify.enclose(res, {x: int(s == t) for s, x in enumerate(free)})
        for x in cells:
            if x in free:
                eps[x].append(F(0))
                continue
            q = b[x][t]
            diff = (enc[x] - certify._arb_q(q)).abs_upper()
            eps[x].append(F(int((diff * 2 ** 200).ceil().unique_fmpz()), 2 ** 200))
    return {"free": free, "b": b, "eps": eps, "dim": d, "denominator": lcm(*(q.denominator for v in b.values() for q in v)),
            "kappa_log10": res["kappa_log10"]}


def margin(tab, k, n_levels=tables.N_LEVELS):
    """max over the cells of (sum_t |f_t| eps_t) Delta for the tables of Tr H_0^2 and Tr H_0^4 at level k: below 1, the lemma holds.
    The bounds on f_t use every admissible value of the traces, so the margin does not depend on the ideal beyond k."""
    rows, R = [list(r[:n_levels]) for r in tab["rows"]], len(tab["rows"])
    ex = e2_times(rows, n_levels)
    ex2 = e2_times(ex, n_levels)
    e2abs = [1] + [24 * sum(j for j in range(1, n + 1) if n % j == 0) for n in range(1, n_levels)]
    s = {(r, n): fourth.spin_bound(k, F(tab["h_rows"][r]) + n, int(rows[r][n])) for r in range(R) for n in range(n_levels)}
    B2 = {x: int(rows[x[0]][x[1]]) * s[x] ** 2 for x in s}
    B4 = {x: int(rows[x[0]][x[1]]) * s[x] ** 4 for x in s}
    K2 = {x: abs(F(k, 6) * ex[x[0]][x[1]]) for x in s}
    K4 = {x: k * sum(e2abs[j] * B2[(x[0], x[1] - j)] for j in range(x[1] + 1)) + abs(F(k * k, 12) * ex2[x[0]][x[1]]) for x in s}
    out = {}
    for w, B, K, den in ((2, B2, K2, 6), (4, B4, K4, 12)):
        sp = space(tab["atlas_id"], tab["c"], w, n_levels)
        f = [B[x] + K[x] for x in sp["free"]]
        delta = sp["denominator"] * den
        out[w] = max((sum((a * e for a, e in zip(f, sp["eps"][x])), F(0)) * delta for x in s), default=F(0))
    return out
