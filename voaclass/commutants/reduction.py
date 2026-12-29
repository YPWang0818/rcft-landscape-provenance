"""Branching under an affine Lie algebra without expanding its denominator: folding into the fundamental alcove.

Let ch(q, x) = sum_t c_t q^(g_t) x^(mu_t) be the character of a vertex operator algebra module refined by the Cartan
subalgebra of an affine subalgebra g^ of level k (weights in Dynkin labels), so that ch = sum_lambda B_lambda(q)
ch L(lambda).  With the Weyl-Kac denominator D,

    B_lambda[n] = coefficient of q^n x^lambda in ch(q, x) D(q, x),        lambda integrable of level k

(`voaclass.gluing.branching`).  By Macdonald's identity D = sum over the affine Weyl group W^ = W |x hM (h the dual
Coxeter number, M the lattice of the long-root-normalized coroots) of

    eps(w) x^(w(rho + h gamma) - rho) q^((|rho + h gamma|^2 - |rho|^2) / 2h),

and W^ acts simply transitively on the alcoves of level h, of which rho is the only integral interior point of the
fundamental one.  Hence the coefficient of x^lambda in x^mu D is eps(xi) q^((|xi|^2 - |rho|^2) / 2h) for
xi = lambda + rho - mu, where eps(xi) is the sign of the element of W^ that carries rho to xi, and 0 when xi is not in
the orbit of rho.  eps(xi) is found by reflecting xi into the closed fundamental alcove

    { x : (x, alpha_i^vee) >= 0 for the simple roots, (x, theta) <= h }

(a fundamental domain of W^): the number of reflections gives the sign, and xi is in the orbit of rho exactly when it
lands on rho.  No denominator is expanded, so the cost is (number of terms of ch) x (number of integrable weights) and
does not depend on the order of the Weyl group; this is what makes F4, B4, C5 at level one cheap.

The same folding at the level k + h gives the Weyl-Kac numerators of level k, and with them the branching of a
tensor product under a diagonal subalgebra without forming the product (`diagonal_reduce`).

`reduce(theta, cols, series, n, level, N)` has the signature and the result of `voaclass.gluing.branching.divide`
(the two are compared in the tests) and uses the expanded denominator for rank <= 2, where it is short.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import lcm

import numpy as np

from .. import affine
from ..gluing import branching as br
from ..gluing import series as sr


@lru_cache(maxsize=None)
def _alcove_data(series, n):
    """(Cartan matrix A, comarks, Dynkin labels of the highest root, dual Coxeter number, the integer matrix Q and
    the integer d with (omega_i, omega_j) = Q_ij / d) of the simple Lie algebra (series, n)."""
    rd = affine.root_data(series, n)
    r = rd.rank
    A = np.array(br.cartan_matrix(rd), dtype=np.int64)
    theta = max(rd.pos_roots, key=sum)
    theta_labels = np.array([sum(theta[i] * A[i][j] for i in range(r)) for j in range(r)], dtype=np.int64)
    Qf = [[rd.inner(rd.fund_weights[i], rd.fund_weights[j]) for j in range(r)] for i in range(r)]
    d = 1
    for row in Qf:
        for x in row:
            d = lcm(d, F(x).denominator)
    Q = np.array([[int(x * d) for x in row] for row in Qf], dtype=np.int64)
    return A, np.array(rd.comarks, dtype=np.int64), theta_labels, rd.h_dual, Q, d


def alcove_fold(xi, series, n, m, scale=1):
    """Reflect the rows xi (weights in Dynkin labels, in units of 1/scale) into the closed fundamental alcove of
    level m, {x : (x, alpha_i^vee) >= 0, (x, theta) <= m}, by the affine Weyl group W |x mM.  Returns (sign, x):
    sign = +-1 according to the parity of the number of reflections, and 0 for the rows that land on a wall of the
    alcove or are not integral weights; x = the points reached."""
    A, comarks, theta_labels, _, _, _ = _alcove_data(series, n)
    x = np.array(xi, dtype=np.int64).reshape(-1, len(A)).copy()
    sign = np.ones(len(x), dtype=np.int64)
    top = m * scale
    while True:
        moved = False
        for i in range(len(A)):
            neg = np.flatnonzero(x[:, i] < 0)
            if len(neg):
                x[neg] -= x[neg, i:i + 1] * A[i][None, :]
                sign[neg] = -sign[neg]
                moved = True
        lev = x @ comarks
        high = np.flatnonzero(lev > top)
        if len(high):
            x[high] -= (lev[high] - top)[:, None] * theta_labels[None, :]
            sign[high] = -sign[high]
            moved = True
        if not moved:
            break
    sign[np.any(x <= 0, axis=1) | np.any(x % scale != 0, axis=1) | (x @ comarks >= top)] = 0
    return sign, x


def alcove_sign(xi, series, n, scale=1):
    """For the rows xi (weights in Dynkin labels, in units of 1/scale) the sign eps(xi) of the element of the affine
    Weyl group of level h = h^vee that carries rho to xi, and 0 for the rows that are not in the orbit of rho
    (module docstring).  Returns an int64 array."""
    h = _alcove_data(series, n)[3]
    return alcove_fold(xi, series, n, h, scale)[0]


def _norms(x, Q):
    return np.einsum("pi,ij,pj->p", x, Q, x)


def fold(theta, cols, series, n, level, N):
    """theta * D_g restricted to the integrable weights of level `level` in the weight columns `cols`, by folding
    (module docstring); terms above q^N are dropped.  Same result as `voaclass.gluing.branching.divide`."""
    rd = affine.root_data(series, n)
    A, comarks, theta_labels, h, Q, d = _alcove_data(series, n)
    cols = list(cols)
    ws, unit = theta.wscale, theta.unit
    if len(theta) == 0:
        return sr.Sparse([], np.zeros((0, theta.R)), [], unit, ws)
    mu = theta.w[:, cols]
    rho_norm = int(np.ones(len(A), dtype=np.int64) @ Q @ np.ones(len(A), dtype=np.int64))        # d |rho|^2
    den = 2 * h * d * ws * ws
    pieces = []
    for lam in affine.level_weights(rd, level):
        xi = (np.array(lam, dtype=np.int64) + 1)[None, :] * ws - mu
        sign = alcove_sign(xi, series, n, ws)
        idx = np.flatnonzero(sign)
        if not len(idx):
            continue
        num = _norms(xi[idx], Q) - rho_norm * ws * ws                          # d ws^2 (|xi|^2 - |rho|^2)
        if np.any((num * unit) % den):
            raise ArithmeticError("a term of the denominator at a fractional grade")
        g = theta.g[idx] + (num * unit) // den
        keep = g <= N * unit
        idx, g = idx[keep], g[keep]
        w = theta.w[idx].copy()
        w[:, cols] = np.array(lam, dtype=np.int64)[None, :] * ws
        pieces.append(sr.Sparse(g, w, theta.c[idx] * sign[idx], unit, ws))
    if not pieces:
        return sr.Sparse([], np.zeros((0, theta.R)), [], unit, ws)
    return sr.add(*pieces)


def diagonal_reduce(a, b, cols, series, n, level_a, level, N):
    """The branching of a product of two modules under a diagonal subalgebra, without forming the product.

    Let M_a and M_b be modules of two commuting vertex operator algebras containing g^ at the levels level_a and
    level - level_a, with characters ch_a and ch_b refined by the Cartan subalgebra of g (and possibly further
    variables), and let `a` = ch_a D restricted to the integrable weights of level level_a (as returned by `reduce`:
    the columns `cols` hold the labels mu) and `b` = ch_b (the columns `cols` hold the weights).  Returns
    ch_a ch_b D restricted to the integrable weights of level `level`, through q^N.

    Since M_a is an integrable module of level level_a, ch_a D = sum_mu a_mu Num_mu with the Weyl-Kac numerators
    Num_mu = sum over w in W, gamma in M of eps(w) x^(w(mu + rho + m gamma) - rho) q^((|mu + rho + m gamma|^2 -
    |mu + rho|^2) / 2m), m = level_a + h.  The coefficient of x^lambda in x^nu Num_mu is therefore the sign of the
    element of W |x mM that carries mu + rho to xi = lambda + rho - nu, at the grade (|xi|^2 - |mu + rho|^2) / 2m:
    every term of b is folded into the alcove of level m, where it lands on mu + rho for exactly one mu (or on a
    wall).  Only the terms of `a` with that label are then multiplied in."""
    rd = affine.root_data(series, n)
    _, _, _, h, Q, d = _alcove_data(series, n)
    cols = list(cols)
    unit = lcm(a.unit, b.unit)
    a, b = a.with_unit(unit), b.with_unit(unit)
    ws = b.wscale
    empty = sr.Sparse([], np.zeros((0, b.R)), [], unit, ws)
    if len(a) == 0 or len(b) == 0:
        return empty
    m = level_a + h
    den = 2 * m * d * ws * ws
    # the terms of a by label, with the label columns cleared
    key_a = [tuple(r) for r in (a.w[:, cols] // ws).tolist()]
    by_label = {}
    for t, kk in enumerate(key_a):
        by_label.setdefault(kk, []).append(t)
    a0 = a.w.copy()
    a0[:, cols] = 0
    nu = b.w[:, cols]
    pieces = []
    for lam in affine.level_weights(rd, level):
        xi = (np.array(lam, dtype=np.int64) + 1)[None, :] * ws - nu
        sign, x = alcove_fold(xi, series, n, m, ws)
        idx = np.flatnonzero(sign)
        if not len(idx):
            continue
        num = _norms(xi[idx], Q) - _norms(x[idx], Q)                           # d ws^2 (|xi|^2 - |mu + rho|^2)
        if np.any((num * unit) % den):
            raise ArithmeticError("a term of a numerator at a fractional grade")
        g = b.g[idx] + (num * unit) // den
        mus = x[idx] // ws - 1
        wb = b.w[idx].copy()
        wb[:, cols] = np.array(lam, dtype=np.int64)[None, :] * ws
        cb = b.c[idx] * sign[idx]
        order = np.lexsort(mus.T[::-1])
        mus, g, wb, cb = mus[order], g[order], wb[order], cb[order]
        starts = np.flatnonzero(np.concatenate(([True], np.any(mus[1:] != mus[:-1], axis=1))))
        ends = list(starts[1:]) + [len(mus)]
        for s0, e0 in zip(starts, ends):
            ta = by_label.get(tuple(int(v) for v in mus[s0]))
            if not ta:
                continue
            left = sr.Sparse(a.g[ta], a0[ta], a.c[ta], unit, ws)
            right = sr.Sparse(g[s0:e0], wb[s0:e0], cb[s0:e0], unit, ws)
            keep = right.g <= N * unit
            if not keep.any():
                continue
            right = sr.Sparse(right.g[keep], right.w[keep], right.c[keep], unit, ws).merged()
            pieces.append(sr.multiply(right, left.g, left.w, left.c, N * unit))
    return sr.add(*pieces) if pieces else empty


def reduce(theta, cols, series, n, level, N):
    """theta * D_g restricted to the integrable weights of level `level` of the factor g = (series, n) whose Dynkin
    labels are the weight columns `cols`; the other columns are untouched, terms above q^N are dropped.  The
    expanded denominator is used for rank <= 2 and the folding of this module otherwise."""
    if affine.root_data(series, n).rank <= 2:
        return br.divide(theta, cols, series, n, level, N)
    return fold(theta, cols, series, n, level, N)
