"""The gluing test of stage A (doc/stage-a.md, step 3).

If V has the modular datum M and W realises the complex conjugate datum, with central charges c + c~ = 24, then
V (x) W extends to a holomorphic VOA of central charge 24 (the diagonal algebra is a commutative algebra object with trivial
category of local modules), whose character is

    sum_a chi_a(tau) chi~_{pi(a)}(tau) = J(tau) + N,      J = q^-1 + 196884 q + ...,

where pi matches the simple objects of M with the modules of W, the sum runs over all simple objects, and N is the dimension
of the weight-one space of a holomorphic VOA of central charge 24: one of the 30 values of Schellekens' list.  The matching pi
is known up to an automorphism of the datum, so a vector passes if SOME pi = (base map) o sigma works.

A partner record (data/stage_a/partners.json) holds: names (the factors), c (= 24 - c of the target), row_map (module m of the
partner -> Atlas index of the simple object of the target it is matched with), h (the lowest weights of its modules) and rows
(the first coefficients of its characters).

    glue(datum, R, rows, partner, auts) -> ("glue" | "not modular" | "untested", details)
        rows[j] = state counts of reduced row j of the target (levels 0..6 are used)
    j_series(n)        -> coefficients of J + 0: [1, 0, 196884, ...] (q^-1, q^0, q^1, ...)
    SCHELLEKENS_DIMS   -> the 30 values of dim V_1
"""
from fractions import Fraction

from ..gluing24 import schellekens
from . import xi

SCHELLEKENS_DIMS = tuple(sorted({schellekens.algebra_data(a)[0] for a in schellekens.SCHELLEKENS_LIST}))
GLUE_LEVELS = 7                      # levels 0..6 of the target


def j_series(n):
    """[1, 0, 196884, 21493760, ...]: the coefficients of J = j - 744 at q^-1, q^0, ..., n terms (exact, from E4^3 / Delta)."""
    N = n + 1
    E4 = [1] + [240 * xi._sigma(k, 3) for k in range(1, N + 1)]
    E6 = [1] + [-504 * xi._sigma(k, 5) for k in range(1, N + 1)]
    E4c = xi._mul(xi._mul(E4, E4, N), E4, N)
    num = [a - b for a, b in zip(E4c, xi._mul(E6, E6, N))]            # 1728 Delta = 1728 q (1 - 24 q + ...)
    eta24 = [Fraction(x, 1728) for x in num[1:]]                    # Delta / q
    inv = xi._inv(eta24, N - 1)
    j = xi._mul([Fraction(x) for x in E4c], inv, N - 1)             # q j
    out = [int(x) for x in j[:n]]
    out[1] -= 744
    return out


def glue(datum, R, rows, partner, auts, levels=GLUE_LEVELS, min_checked=2):
    """The gluing test of one vector with one partner.  Returns (status, details): details lists, for every automorphism
    whose matching has integral weight sums, the glued coefficients and the verdict."""
    r = datum.rank
    row_of = {}
    for j, a in enumerate(R.reps):
        row_of[a] = j
        row_of[R.conj[a]] = j
    ph = [Fraction(x) for x in partner["h"]]
    prow = partner["rows"]
    base = partner["row_map"]
    details, tested = [], False
    for sigma in auts:
        pi = [None] * r                                             # pi[a] = the partner module matched with a
        for m in range(r):
            pi[sigma[base[m]]] = m
        ks, ok = [], True
        for a in range(r):
            k = R.h[row_of[a]] + ph[pi[a]]
            if k.denominator != 1:
                ok = False
                break
            ks.append(int(k))
        if not ok:
            continue
        n_max = min(ks[a] + min(min(levels, len(rows[row_of[a]])), len(prow[pi[a]])) - 1 for a in range(r))
        if n_max < 0:
            continue
        g = [0] * (n_max + 1)
        for a in range(r):
            x, y, ka = rows[row_of[a]][:levels], prow[pi[a]], ks[a]
            for n, xv in enumerate(x):
                if not xv or n + ka > n_max:
                    continue
                for m, yv in enumerate(y):
                    if n + m + ka > n_max:
                        break
                    g[n + m + ka] += xv * yv
        if len(g) < 2 + min_checked:
            continue
        tested = True
        J = j_series(len(g))
        good = g[0] == 1 and all(g[i] == J[i] for i in range(2, len(g))) and g[1] in SCHELLEKENS_DIMS
        details.append({"automorphism": list(sigma), "glued": [int(x) for x in g], "ok": good})
        if good:
            return "glue", details
    return ("not modular" if tested else "untested"), details
