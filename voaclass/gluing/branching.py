"""Branching of a refined character under an affine Lie algebra: the Weyl-Kac denominator and the read-off.

Let a vertex operator algebra H contain the affine algebra g^ at level k, with a Cartan subalgebra acting on H with
the refined character ch(q, x) (x = fugacities of the simple coroots of g).  As a g^-module H = sum_lambda L(lambda) (x)
B_lambda over the integrable highest weights lambda of level k.  The affine Weyl-Kac denominator

    D(q, x) = prod_{alpha > 0} (1 - x^{-alpha}) prod_{n >= 1} [ (1 - q^n)^rank prod_{alpha} (1 - q^n x^alpha) ]

turns the character of L(lambda) into the alternating sum over the affine Weyl group of the monomials of weight
w(lambda + rho^) - rho^, of which only w = 1 is an integrable weight.  Hence

    B_lambda[n] = coefficient of q^n x^lambda in ch(q, x) D(q, x)            (lambda integrable),

the number of g^-highest-weight vectors of weight lambda and L_0 = n.  D is expanded by Macdonald's identity, the
product ch * D is formed only at the integrable weights, and everything is exact integer arithmetic.
"""
import itertools
from fractions import Fraction as F
from functools import lru_cache

import numpy as np

from .. import affine
from . import series as sr


def cartan_matrix(rd):
    """A[i][j] = <alpha_i, alpha_j^vee>: the j-th Dynkin label of the simple root alpha_i."""
    r = rd.rank
    A = [[2 * rd.gram[i][j] / rd.gram[j][j] for j in range(r)] for i in range(r)]
    assert all(x.denominator == 1 for row in A for x in row)
    return [[int(x) for x in row] for row in A]


def signed_weyl_orbit(A, lam):
    """{weight: sign} over the Weyl group orbit of a regular weight (Dynkin labels; A the Cartan matrix), or {} when
    the weight lies on a wall."""
    r = len(lam)
    lam = tuple(int(x) for x in lam)
    if any(x == 0 for x in lam):
        return {}
    seen = {lam: 1}
    frontier = [lam]
    while frontier:
        nxt = []
        for mu in frontier:
            for i in range(r):
                if mu[i] == 0:
                    return {}
                nu = tuple(mu[j] - mu[i] * A[i][j] for j in range(r))
                if nu not in seen:
                    seen[nu] = -seen[mu]
                    nxt.append(nu)
        frontier = nxt
    return seen


@lru_cache(maxsize=None)
def macdonald_denominator(series, n, N):
    """The affine Weyl-Kac denominator D(q, x) of the simple Lie algebra (series, n) through q^N, as a tuple of
    (grade, weight in Dynkin labels, coefficient).  Macdonald's identity:

        D = sum_{w in W, gamma in M} eps(w) x^{w(rho + h gamma) - rho} q^{h |gamma|^2 / 2 + (rho, gamma)},

    h the dual Coxeter number, M the lattice spanned by the 2 alpha_i / (alpha_i, alpha_i) (long roots of norm 2);
    the terms with rho + h gamma on a wall cancel.  (Compared with the product itself in the tests.)"""
    rd = affine.root_data(series, n)
    r = rd.rank
    A = cartan_matrix(rd)
    g = rd.gram
    h = rd.h_dual
    scale = [F(2) / g[i][i] for i in range(r)]
    Gm = [[scale[i] * scale[j] * g[i][j] for j in range(r)] for i in range(r)]            # Gram matrix of M
    lin = [scale[i] * sum(rd.rho[j] * g[j][i] for j in range(r)) for i in range(r)]       # (rho, generator i)
    # h/2 c^T Gm c + lin.c <= N: a box from the completed square, then the exact test
    Gf = np.array([[float(x) for x in row] for row in Gm])
    c0 = np.linalg.solve(Gf, np.array([float(x) for x in lin])) / h
    R2 = 2 * (N + h / 2 * c0 @ Gf @ c0) / h + 1e-9
    Gi = np.linalg.inv(Gf)
    rad = [int(np.floor(np.sqrt(R2 * Gi[i, i]) + abs(c0[i]))) + 1 for i in range(r)]
    out = {}
    for c in itertools.product(*[range(-rad[i], rad[i] + 1) for i in range(r)]):
        grade = F(h) * sum(c[i] * Gm[i][j] * c[j] for i in range(r) for j in range(r)) / 2 \
            + sum(lin[i] * c[i] for i in range(r))
        if grade > N:
            continue
        assert grade.denominator == 1 and grade >= 0
        lam = tuple(1 + h * sum(c[i] * scale[i] * A[i][j] for i in range(r)) for j in range(r))
        assert all(F(x).denominator == 1 for x in lam)
        for mu, e in signed_weyl_orbit(A, lam).items():
            key = (int(grade), tuple(x - 1 for x in mu))
            out[key] = out.get(key, 0) + e
    return tuple(sorted((gr, nu, c) for (gr, nu), c in out.items() if c))


def denominator_by_product(series, n, N):
    """The same series from the product formula (slow; the independent check of `macdonald_denominator`)."""
    rd = affine.root_data(series, n)
    r = rd.rank
    A = cartan_matrix(rd)
    pos = [tuple(sum(a[i] * A[i][j] for i in range(r)) for j in range(r)) for a in rd.pos_roots]
    D = {(0, (0,) * r): 1}

    def times(D, k, mu):
        out = dict(D)
        for (gr, w), c in D.items():
            if gr + k <= N:
                key = (gr + k, tuple(a + b for a, b in zip(w, mu)))
                out[key] = out.get(key, 0) - c
        return {key: v for key, v in out.items() if v}
    for mu in pos:
        D = times(D, 0, tuple(-x for x in mu))
    for k in range(1, N + 1):
        for _ in range(r):
            D = times(D, k, (0,) * r)
        for mu in pos:
            D = times(D, k, mu)
            D = times(D, k, tuple(-x for x in mu))
    return tuple(sorted((gr, nu, c) for (gr, nu), c in D.items() if c))


def divide(theta, cols, series, n, level, N):
    """theta * D_g restricted to the integrable weights of level `level` in the weight columns `cols` (the Dynkin
    labels of the factor g = (series, n)); the other columns are untouched.  Terms above q^N are dropped."""
    rd = affine.root_data(series, n)
    cols = list(cols)
    comarks = np.array(rd.comarks, dtype=np.int64)
    ws, unit = theta.wscale, theta.unit
    pieces = []
    den = macdonald_denominator(series, n, int(N))
    if len(theta) and float(np.abs(theta.c).max()) * max(abs(c) for _, _, c in den) * len(den) > 2.0 ** 62:
        raise OverflowError("coefficients leave the 64-bit range")
    for gr, nu, coef in den:
        g = theta.g + gr * unit
        keep = g <= N * unit
        w = theta.w[keep][:, cols] + np.array(nu, dtype=np.int64) * ws
        ok = np.all(w >= 0, axis=1) & np.all(w % ws == 0, axis=1) & ((w @ comarks) <= level * ws)
        if not ok.any():
            continue
        idx = np.flatnonzero(keep)[ok]
        wn = theta.w[idx].copy()
        wn[:, cols] = w[ok]
        pieces.append(sr.Sparse(g[idx], wn, theta.c[idx] * coef, unit, ws))
    if not pieces:
        return sr.Sparse([], np.zeros((0, theta.R)), [], unit, ws)
    return sr.add(*pieces)


def read(theta, N, phi_power):
    """{weight row (tuple of integers): [coefficients of q^0 .. q^N]} of theta / phi(q)^phi_power, phi = prod (1 - q^n).
    The grades of theta must be integers and its weights integral."""
    if len(theta) == 0:
        return {}
    if np.any(theta.g % theta.unit) or np.any(theta.w % theta.wscale):
        raise ArithmeticError("fractional grade or weight in a complete branching")
    P = sr.inverse_phi_power(phi_power, N)
    g = theta.g // theta.unit
    w = theta.w // theta.wscale
    order = np.lexsort(tuple(w[:, j] for j in reversed(range(w.shape[1]))) + ()) if w.shape[1] else np.arange(len(g))
    w, g, c = w[order], g[order], theta.c[order]
    if w.shape[1]:
        starts = np.flatnonzero(np.concatenate(([True], np.any(w[1:] != w[:-1], axis=1))))
    else:
        starts = np.array([0])
    ends = list(starts[1:]) + [len(g)]
    out = {}
    for s, e in zip(starts, ends):
        T = [0] * (N + 1)
        for gg, cc in zip(g[s:e].tolist(), c[s:e].tolist()):
            if gg <= N:
                T[gg] += cc
        B = [sum(T[j] * P[i - j] for j in range(i + 1) if T[j]) for i in range(N + 1)]
        if any(B):
            out[tuple(int(x) for x in w[s])] = B
    return out
