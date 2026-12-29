"""
Level-k WZW characters of any simple Lie algebra as exact lattice sums
(Kac-Peterson form of the Weyl-Kac formula).

With the invariant form normalized so that long roots have (alpha, alpha) = 2,
the character of the integrable highest weight lambda of g_hat at level k is

    chi_lambda(tau) = N_lambda(tau) / ( prod_{alpha>0} (rho, alpha) * eta(tau)^{dim g} ),

    N_lambda(tau) = sum_{gamma in Q^vee} prod_{alpha>0} (lambda+rho+m*gamma, alpha)
                                          * q^{|lambda+rho+m*gamma|^2 / (2m)},

with m = k + h^vee and Q^vee the coroot lattice.  This is the z -> 0 limit of
the Weyl-Kac formula: the Weyl-antisymmetrized theta functions vanish at
z = 0 to order |Phi_+| and their leading coefficients are the products over
positive roots (exactly as in the Weyl dimension formula), so no sum over the
Weyl group is needed.  The denominator is the Macdonald identity value of the
same sum at lambda = 0, k = 0 (checked in the tests).  For A_1 the formula
reduces to the familiar theta-function quotient.

Everything up to the q-sum is exact: the root data are built from explicit
simple roots with rational coordinates, the lattice points are enumerated
with a Fincke-Pohst search and their contributions are integers, so the
q-series coefficients of chi_lambda come out as exact integers to any depth.
Numerical evaluation at tau then sums that q-series with mpmath.

Public entry points
    root_data(series, n)                 exact root/weight data (cached)
    level_weights(rd, k)                 integrable weights at level k
    conformal_weight(rd, lam, k), central_charge(rd, k), weyl_dimension(rd, lam)
    wzw_qseries(series, n, dynkin, k, n_terms)
                                         exact integer coefficients a_0..a_{n_terms}
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product as _iproduct

import numpy as np
import sympy as sym


# ---------------------------------------------------------------------------
# Simple roots (Bourbaki numbering) in rational Euclidean coordinates
# ---------------------------------------------------------------------------

def _e(i, d):
    v = [Fraction(0)] * d
    v[i] = Fraction(1)
    return v


def _simple_roots(series: str, n):
    """
    Simple roots (Bourbaki numbering) as lists of Fractions in Euclidean
    coordinates; the second element of the pair is unused (the invariant form
    is normalized in root_data so that long roots have norm 2).
    """
    s = series.upper()
    if s == "A":
        d = n + 1
        return [[a - b for a, b in zip(_e(i, d), _e(i + 1, d))] for i in range(n)], Fraction(1)
    if s == "B":
        roots = [[a - b for a, b in zip(_e(i, n), _e(i + 1, n))] for i in range(n - 1)]
        roots.append(_e(n - 1, n))
        return roots, Fraction(1)
    if s == "C":
        roots = [[a - b for a, b in zip(_e(i, n), _e(i + 1, n))] for i in range(n - 1)]
        roots.append([2 * x for x in _e(n - 1, n)])
        return roots, Fraction(1, 2)
    if s == "D":
        roots = [[a - b for a, b in zip(_e(i, n), _e(i + 1, n))] for i in range(n - 1)]
        roots.append([a + b for a, b in zip(_e(n - 2, n), _e(n - 1, n))])
        return roots, Fraction(1)
    if s == "G2":
        return ([[Fraction(1), Fraction(-1), Fraction(0)],
                 [Fraction(-2), Fraction(1), Fraction(1)]], Fraction(1, 3))
    if s == "F4":
        h = Fraction(1, 2)
        return ([[0, 1, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1], [h, -h, -h, -h]],
                Fraction(1))
    if s in ("E6", "E7", "E8"):
        h = Fraction(1, 2)
        e8 = [[h, -h, -h, -h, -h, -h, -h, h],
              [1, 1, 0, 0, 0, 0, 0, 0],
              [-1, 1, 0, 0, 0, 0, 0, 0],
              [0, -1, 1, 0, 0, 0, 0, 0],
              [0, 0, -1, 1, 0, 0, 0, 0],
              [0, 0, 0, -1, 1, 0, 0, 0],
              [0, 0, 0, 0, -1, 1, 0, 0],
              [0, 0, 0, 0, 0, -1, 1, 0]]
        rank = int(s[1])
        return [[Fraction(x) for x in r] for r in e8[:rank]], Fraction(1)
    raise ValueError(f"unknown series {series!r}")


# ---------------------------------------------------------------------------
# Root data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RootData:
    """Exact root and weight data of a simple Lie algebra (root-basis coordinates)."""
    name: str
    rank: int
    gram: tuple            # (alpha_i, alpha_j) as Fractions, rank x rank
    pos_roots: tuple       # positive roots as integer coefficient tuples
    fund_weights: tuple    # omega_i in the simple-root basis (Fractions)
    rho: tuple             # rho in the simple-root basis (Fractions)
    comarks: tuple         # a_i^vee = (omega_i, theta)
    dim: int               # dim g
    h_dual: int            # dual Coxeter number

    def inner(self, x, y):
        """(x, y) for x, y in root-basis coordinates."""
        g = self.gram
        return sum(x[i] * g[i][j] * y[j] for i in range(self.rank) for j in range(self.rank)
                   if x[i] != 0 and y[j] != 0)

    def weight(self, dynkin):
        """Weight with Dynkin labels `dynkin`, in root-basis coordinates."""
        return tuple(sum(Fraction(dynkin[i]) * self.fund_weights[i][j] for i in range(self.rank))
                     for j in range(self.rank))


@lru_cache(maxsize=None)
def root_data(series: str, n=None) -> RootData:
    roots, _ = _simple_roots(series, n)
    r = len(roots)
    gram = [[sum(a * b for a, b in zip(roots[i], roots[j])) for j in range(r)]
            for i in range(r)]

    # Root system in the coefficient basis: s_j(beta) = beta - <beta, alpha_j^vee> alpha_j
    # (reflections do not depend on the overall normalization of the form)
    def reflect(beta, j):
        pairing = 2 * sum(beta[i] * gram[i][j] for i in range(r)) / gram[j][j]
        out = list(beta)
        out[j] = out[j] - pairing
        return tuple(out)

    simple = [tuple(Fraction(int(i == j)) for j in range(r)) for i in range(r)]
    roots_set = set(simple)
    frontier = list(simple)
    while frontier:
        nxt = []
        for beta in frontier:
            for j in range(r):
                g = reflect(beta, j)
                if g not in roots_set:
                    roots_set.add(g)
                    nxt.append(g)
        frontier = nxt
    pos = sorted((tuple(int(c) for c in beta) for beta in roots_set
                  if all(c >= 0 for c in beta)), key=lambda b: (sum(b), b))
    assert 2 * len(pos) == len(roots_set)

    # Normalize the form so that the long roots have norm 2 (B_1 has no long
    # simple root, so the maximum is taken over the whole root system).
    def raw_norm(beta):
        return sum(beta[i] * gram[i][j] * beta[j] for i in range(r) for j in range(r))
    max_norm = max(raw_norm(beta) for beta in pos)
    gram = [[gram[i][j] * 2 / max_norm for j in range(r)] for i in range(r)]

    # Fundamental weights: omega_i = sum_k c_ik alpha_k with <omega_i, alpha_j^vee> = delta_ij
    N = sym.Matrix(r, r, lambda k, j: sym.Rational(2 * gram[k][j] / gram[j][j]))
    C = N.inv()
    fund = tuple(tuple(Fraction(int(C[i, k].p), int(C[i, k].q)) for k in range(r)) for i in range(r))
    rho = tuple(sum(fund[i][k] for i in range(r)) for k in range(r))

    theta = max(pos, key=sum)
    rd = RootData(name=f"{series.upper()}{'' if n is None else n}", rank=r,
                  gram=tuple(tuple(row) for row in gram), pos_roots=tuple(pos),
                  fund_weights=fund, rho=rho, comarks=(), dim=r + 2 * len(pos), h_dual=0)
    assert rd.inner(theta, theta) == 2, "highest root must be long"
    comarks = tuple(rd.inner(fund[i], theta) for i in range(r))
    assert all(a.denominator == 1 for a in comarks)
    rho_sq = rd.inner(rho, rho)
    h_dual = 12 * rho_sq / rd.dim
    assert h_dual.denominator == 1, "Freudenthal-de Vries failed"
    return RootData(name=rd.name, rank=r, gram=rd.gram, pos_roots=rd.pos_roots,
                    fund_weights=fund, rho=rho, comarks=tuple(int(a) for a in comarks),
                    dim=rd.dim, h_dual=int(h_dual))


def level_weights(rd: RootData, k: int) -> list:
    """Dominant weights (as Dynkin-label tuples) with (lambda, theta) <= k."""
    ranges = [range(k // a + 1) for a in rd.comarks]
    return [lab for lab in _iproduct(*ranges) if sum(l * a for l, a in zip(lab, rd.comarks)) <= k]


def central_charge(rd: RootData, k: int) -> Fraction:
    return Fraction(k * rd.dim, k + rd.h_dual)


def conformal_weight(rd: RootData, dynkin, k: int) -> Fraction:
    lam = rd.weight(dynkin)
    lam_rho = tuple(a + b for a, b in zip(lam, rd.rho))
    return (rd.inner(lam_rho, lam_rho) - rd.inner(rd.rho, rd.rho)) / (2 * (k + rd.h_dual))


def weyl_dimension(rd: RootData, dynkin) -> int:
    lam = rd.weight(dynkin)
    lam_rho = tuple(a + b for a, b in zip(lam, rd.rho))
    num = Fraction(1)
    den = Fraction(1)
    for alpha in rd.pos_roots:
        num *= rd.inner(lam_rho, alpha)
        den *= rd.inner(rd.rho, alpha)
    d = num / den
    assert d.denominator == 1
    return int(d)


# ---------------------------------------------------------------------------
# Lattice enumeration (Fincke-Pohst)
# ---------------------------------------------------------------------------

def _lattice_points(G: np.ndarray, v: np.ndarray, R2: float) -> list:
    """All integer n with (n+v)^T G (n+v) <= R2 (G positive definite, floats)."""
    r = len(v)
    L = np.linalg.cholesky(G)          # G = L L^T;  y_i = sum_{j>=i} L[j,i] (n_j + v_j)
    eps = 1e-9
    pts = []
    n = [0] * r

    def rec(i, budget):
        s = sum(L[j, i] * (n[j] + v[j]) for j in range(i + 1, r))
        lim = math.sqrt(max(budget, 0.0))
        lo = math.ceil((-lim - s) / L[i, i] - v[i] - eps)
        hi = math.floor((lim - s) / L[i, i] - v[i] + eps)
        for ni in range(lo, hi + 1):
            n[i] = ni
            y = L[i, i] * (ni + v[i]) + s
            b2 = budget - y * y
            if b2 < -eps:
                continue
            if i == 0:
                pts.append(tuple(n))
            else:
                rec(i - 1, b2)

    rec(r - 1, R2 * (1 + 1e-9) + eps)
    return pts


# ---------------------------------------------------------------------------
# Exact q-series
# ---------------------------------------------------------------------------

def _inv_eta_power_series(d: int, N: int) -> list:
    """Coefficients of prod_{n>=1} (1 - q^n)^{-d} up to q^N (integers)."""
    c = [0] * (N + 1)
    c[0] = 1
    for n in range(1, N + 1):
        for _ in range(d):
            for k in range(n, N + 1):     # divide by (1 - q^n): c_k += c_{k-n}
                c[k] += c[k - n]
    return c


@lru_cache(maxsize=None)
def _numerator_series(series: str, n, dynkin: tuple, k: int, n_terms: int):
    """
    Exact shell sums of the Kac-Peterson numerator, normalized by prod (rho, alpha):

        N_lambda(tau) / prod(rho, alpha) = q^{E_0} sum_{j=0}^{n_terms} N_j q^j,

    E_0 = |lambda+rho|^2 / (2m).  Returns (E_0, [N_0, ..., N_{n_terms}]) with
    Fractions (N_0 = dim lambda).
    """
    rd = root_data(series, n)
    r = rd.rank
    m = k + rd.h_dual
    lam_rho = tuple(a + b for a, b in zip(rd.weight(dynkin), rd.rho))
    E0 = rd.inner(lam_rho, lam_rho) / (2 * m)

    # coroot lattice: gamma = sum n_i alpha_i^vee, alpha_i^vee = (2 / G_ii) alpha_i
    cor = [2 / rd.gram[i][i] for i in range(r)]
    Gv = np.array([[float(cor[i] * cor[j] * rd.gram[i][j]) for j in range(r)] for i in range(r)])
    v = np.array([float(lam_rho[i] / (m * cor[i])) for i in range(r)])
    R2 = 2 * float(E0 + n_terms) / m
    pts = _lattice_points(Gv, v, R2)

    # integer arithmetic: x = lambda + rho + m gamma = X / D
    D = 1
    for i in range(r):
        D = math.lcm(D, lam_rho[i].denominator, (m * cor[i]).denominator)
    Lg = 1
    for i in range(r):
        for j in range(r):
            Lg = math.lcm(Lg, rd.gram[i][j].denominator)
    Gs = np.array([[int(rd.gram[i][j] * Lg) for j in range(r)] for i in range(r)], dtype=object)
    galpha = np.array([[int(sum(Gs[i][j] * alpha[j] for j in range(r))) for alpha in rd.pos_roots]
                       for i in range(r)], dtype=object)              # r x |Phi+|
    X = np.array([[int(D * (lam_rho[i] + m * cor[i] * nn[i])) for i in range(r)] for nn in pts],
                 dtype=object)                                        # npts x r
    dots = X.dot(galpha)                                              # npts x |Phi+|  (x, alpha) * D * Lg
    norms = np.einsum("pi,ij,pj->p", X, Gs, X)                       # |x|^2 * D^2 * Lg
    den_rho = Fraction(1)
    for alpha in rd.pos_roots:
        den_rho *= rd.inner(rd.rho, alpha)
    scale = Fraction(1, (D * Lg) ** len(rd.pos_roots)) / den_rho

    N = [Fraction(0)] * (n_terms + 1)
    for p in range(len(pts)):
        E = Fraction(int(norms[p]), 2 * m * D * D * Lg)
        j = E - E0
        assert j.denominator == 1 and j >= 0, "lattice exponent is not an integer offset"
        j = int(j)
        if j > n_terms:
            continue
        prod = 1
        for val in dots[p]:
            prod *= int(val)
        N[j] += prod * scale
    return E0, N


_EXCEPTIONAL = ("G2", "F4", "E6", "E7", "E8")


def _series_and_rank(rd: RootData):
    """(series, n) as root_data() takes them: ('A', 2) for A2, ('G2', None) for G2.

    The exceptional names carry their rank as part of the series name, so the
    trailing digits must not be stripped from them.
    """
    if rd.name in _EXCEPTIONAL:
        return rd.name, None
    series = rd.name.rstrip("0123456789")
    return series, int(rd.name[len(series):])


def wzw_qseries(rd_or_series, n, dynkin, k: int, n_terms: int) -> list:
    """
    Exact integer q-series coefficients a_0 .. a_{n_terms} of

        chi_lambda(tau) = q^{h - c/24} sum_n a_n q^n.
    """
    if isinstance(rd_or_series, RootData):
        series, n_rd = _series_and_rank(rd_or_series)
        if n is None:
            n = n_rd
        elif n_rd is not None and int(n) != n_rd:
            raise ValueError(f"n = {n} does not match the root data {rd_or_series.name}")
    else:
        series = rd_or_series
    rd = root_data(series, n)
    E0, N = _numerator_series(series, n, tuple(dynkin), k, n_terms)
    c = _inv_eta_power_series(rd.dim, n_terms)
    out = []
    for nn in range(n_terms + 1):
        a = sum(N[j] * c[nn - j] for j in range(nn + 1))
        assert a.denominator == 1, f"non-integer character coefficient {a} at n={nn}"
        out.append(int(a))
    return out
