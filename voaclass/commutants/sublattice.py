"""Splitting a lattice along the Cartan subalgebra of one factor.

Let Lambda be a lattice (a host lattice, or the lattice D_m of a block of fermions), t a shift, and U the span of the
simple coroots of one simple factor X of the embedded algebra.  With

    L2 = Lambda n U,        L1 = Lambda n U^perp,

L1 + L2 has finite index in Lambda and Lambda + t is a finite union of cosets (L1 + a_c) + (L2 + b_c), so

    theta_{Lambda + t}(q, x, y) = sum_c theta_{L1 + a_c}(q, x) theta_{L2 + b_c}(q, y)

when the fugacities y of X vanish on L1 and all other fugacities x vanish on L2 (the coroots of different simple
factors are orthogonal).  The second factor is multiplied by the Weyl-Kac denominator of X and restricted to the
integrable weights before the product is formed (`reduction.reduce`): what remains of it is a handful of
(grade, label) pairs.  This keeps the series small when X has rank >= 4 (F4, B4, C5 here), where the refined theta
series of the whole lattice would have millions of terms.  The sublattices have rank <= 6 and their vectors are
enumerated (Fincke-Pohst), exactly.

Coordinates: vectors are integer arrays of twice the orthonormal coordinates ("doubled coordinates", as in
`voaclass.gluing`), so (u, v) = u . v / 4.
"""
from fractions import Fraction as F
from math import lcm

import numpy as np

from .. import affine
from ..gluing import series as sr
from . import reduction


def integer_kernel(M):
    """A basis (rows) of the saturated lattice {c in Z^m : c M = 0} for an integer m x r matrix M: the rows of the
    Hermite normal form of [M | 1] whose M-part vanishes (the transformation is unimodular)."""
    from flint import fmpz_mat
    M = np.asarray(M, dtype=np.int64)
    m, r = M.shape
    aug = fmpz_mat(m, r + m, [int(M[i, j]) if j < r else int(j - r == i) for i in range(m) for j in range(r + m)])
    Hn = aug.hnf()
    rows = [[int(Hn[i, r + j]) for j in range(m)] for i in range(m) if all(int(Hn[i, j]) == 0 for j in range(r))]
    return np.array(rows, dtype=np.int64).reshape(len(rows), m)


def lll(B):
    """An LLL-reduced basis (rows) of the lattice spanned by the rows of the integer matrix B."""
    from flint import fmpz_mat
    B = np.asarray(B, dtype=np.int64)
    if len(B) == 0:
        return B
    L = fmpz_mat(B.shape[0], B.shape[1], [int(x) for x in B.ravel()]).lll()
    return np.array([[int(L[i, j]) for j in range(B.shape[1])] for i in range(B.shape[0])], dtype=np.int64)


def _inverse(G):
    """The inverse of a square matrix of Fractions (Gauss-Jordan)."""
    k = len(G)
    A = [list(row) + [F(int(i == j)) for j in range(k)] for i, row in enumerate(G)]
    for i in range(k):
        p = next(r for r in range(i, k) if A[r][i] != 0)
        A[i], A[p] = A[p], A[i]
        piv = A[i][i]
        A[i] = [x / piv for x in A[i]]
        for r in range(k):
            if r != i and A[r][i] != 0:
                f = A[r][i]
                A[r] = [x - f * y for x, y in zip(A[r], A[i])]
    return [row[k:] for row in A]


def coset_vectors(G, shift, bound):
    """Every v in Z^k + shift with v^T G v <= bound, for a positive definite matrix G of Fractions: returns
    (V, den) with V the integer array of the vectors den * v and den the common denominator of the shift.
    Fincke-Pohst enumeration, coordinate by coordinate, with floating-point ranges that are slightly widened; the
    bound is then tested exactly in integers, so the result is exact as long as no vector is lost to rounding (the
    margin is 10^-6 on norms of size <= 100)."""
    k = len(G)
    den = 1
    for s in shift:
        den = lcm(den, F(s).denominator)
    if k == 0:
        return np.zeros((1, 0), dtype=np.int64), den
    Gf = np.array([[float(x) for x in row] for row in G])
    R = np.linalg.cholesky(Gf).T                       # G = R^T R, R upper triangular; |R v|^2 = v^T G v
    sh = np.array([float(F(s)) for s in shift])
    part = np.zeros((1, 0))
    rem = np.array([float(bound) + 1e-6])
    for i in range(k - 1, -1, -1):
        # coordinate i given the coordinates i+1..k-1 (columns of `part`): |R_ii (v_i + c)|^2 <= rem
        c = part @ R[i, i + 1:] / R[i, i] if part.shape[1] else np.zeros(len(part))
        rad = np.sqrt(np.maximum(rem, 0.0)) / R[i, i]
        lo = np.ceil(-rad - c - sh[i] - 1e-9).astype(np.int64)
        hi = np.floor(rad - c - sh[i] + 1e-9).astype(np.int64)
        cnt = np.maximum(hi - lo + 1, 0)
        idx = np.repeat(np.arange(len(part)), cnt)
        vi = (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)) + lo[idx] + sh[i]
        rem = rem[idx] - (R[i, i] * (vi + c[idx])) ** 2
        part = np.concatenate([vi[:, None], part[idx]], axis=1)
    V = np.rint(part * den).astype(np.int64)
    Gd = _scaled(G)
    nrm = np.einsum("pi,ij,pj->p", V, Gd[0], V)
    keep = nrm * F(bound).denominator <= F(bound).numerator * Gd[1] * den * den
    return V[keep], den


def _scaled(G):
    """(integer matrix, d) with G = matrix / d."""
    d = 1
    for row in G:
        for x in row:
            d = lcm(d, F(x).denominator)
    return np.array([[int(F(x) * d) for x in row] for row in G], dtype=np.int64).reshape(len(G), len(G)), d


def coset_theta(G, shift, forms, N, unit):
    """sum over v in Z^k + shift, v^T G v / 2 <= N, of q^(v^T G v / 2) x^(forms v): a `Sparse` with grade unit
    1/unit and weights in units of 1/4.  G, shift, forms: Fractions (forms is R x k)."""
    R = len(forms)
    k = len(G)
    V, den = coset_vectors(G, shift, 2 * N)
    Gi, dG = _scaled(G)
    nrm = np.einsum("pi,ij,pj->p", V, Gi, V)                       # v^T G v * dG * den^2
    q = 2 * dG * den * den
    if np.any((nrm * unit) % q):
        raise ArithmeticError("grade unit too coarse for this lattice coset")
    dF = 1
    for row in forms:
        for x in row:
            dF = lcm(dF, F(x).denominator)
    Fi = np.array([[int(F(x) * dF) for x in row] for row in forms], dtype=np.int64).reshape(R, k)
    w = V @ Fi.T * 4
    if np.any(w % (dF * den)):
        raise ArithmeticError("weight unit too coarse for this lattice coset")
    return sr.add(sr.Sparse((nrm * unit) // q, w // (dF * den), np.ones(len(V), dtype=np.int64), unit, 4))


class Split:
    """Lambda > L1 + L2 for the lattice Lambda with basis `basis` (rows, doubled coordinates) and the subspace U
    spanned by the rows of HX: reduced bases of L2 = Lambda n U and L1 = Lambda n U^perp, their Gram matrices, and
    the cosets of L1 + L2 in a translate of Lambda."""


    def __init__(self, basis, HX, saturate=True):
        self.basis = np.asarray(basis, dtype=np.int64)
        HX = np.asarray(HX, dtype=np.int64)
        self.L1 = lll(integer_kernel(self.basis @ HX.T) @ self.basis)
        # saturate = False: L2 is the lattice spanned by the rows of HX themselves (a sublattice of Lambda n U)
        self.L2 = lll(integer_kernel(self.basis @ self.L1.T) @ self.basis) if saturate else HX
        if len(self.L1) + len(self.L2) != len(self.basis) or len(self.L2) != np.linalg.matrix_rank(HX):
            raise ArithmeticError("the factor does not span a sublattice of the expected rank")
        self.G1 = [[F(int(a @ b), 4) for b in self.L1] for a in self.L1]
        self.G2 = [[F(int(a @ b), 4) for b in self.L2] for a in self.L2]
        self._i1, self._i2 = _inverse(self.G1), _inverse(self.G2)

    def coordinates(self, v):
        """(a, b): the coordinates of the orthogonal projections of v on the spans of L1 and L2 in their bases."""
        p1 = [F(int(r @ v), 4) for r in self.L1]
        p2 = [F(int(r @ v), 4) for r in self.L2]
        a = tuple(sum(self._i1[i][j] * p1[j] for j in range(len(p1))) for i in range(len(p1)))
        b = tuple(sum(self._i2[i][j] * p2[j] for j in range(len(p2))) for i in range(len(p2)))
        return a, b

    def classes(self, shift):
        """The cosets of L1 + L2 in Lambda + shift: a list of (a, b) with coordinates reduced modulo 1."""
        def key(v):
            """the class of v modulo L1 + L2"""
            a, b = self.coordinates(v)
            return tuple(x % 1 for x in a), tuple(x % 1 for x in b)
        start = np.asarray(shift, dtype=np.int64)
        seen = {key(start): start}
        frontier = [start]
        while frontier:
            nxt = []
            for v in frontier:
                for g in self.basis:
                    u = v + g
                    kk = key(u)
                    if kk not in seen:
                        seen[kk] = u
                        nxt.append(u)
            frontier = nxt
        return sorted(seen)


def split_series(basis, shifts, H, xcols, factor, N):
    """The refined theta series of the cosets Lambda + t (t in `shifts`), multiplied by the Weyl-Kac denominator of
    the factor X = (series, n, level) and restricted to its integrable weights, through q^N (module docstring).

    basis: rows spanning Lambda (doubled coordinates); H: the R x d matrix of all fugacity vectors (doubled
    coordinates), of which the rows xcols are the simple coroots of X and the others must be orthogonal to them.
    Returns one `Sparse` per shift, with R weight columns (the columns xcols hold the Dynkin labels of X), all with
    the same grade unit."""
    H = np.asarray(H, dtype=np.int64)
    xcols = list(xcols)
    HX = H[xcols]
    HO = H.copy()
    HO[xcols] = 0
    if np.any(HO @ HX.T):
        raise ArithmeticError("a fugacity vector is not orthogonal to the factor that is split off")
    sp = Split(basis, HX)
    series, n, level = factor
    f1 = [[F(int(h @ b), 4) for b in sp.L1] for h in HO]
    f2 = [[F(int(h @ b), 4) for b in sp.L2] for h in (H - HO)]
    cls = [sp.classes(t) for t in shifts]

    def half_norm(G, a):
        """a^T G a / 2"""
        return sum(a[i] * G[i][j] * a[j] for i in range(len(a)) for j in range(len(a))) / 2
    unit = 8
    for cl in cls:
        for a, b in cl:
            # v^T G v / 2 for v in Z^k + a: a^T G a / 2 + (integers and half-integers of the lattice pairing)
            unit = lcm(unit, (2 * half_norm(sp.G1, a)).denominator * 2, (2 * half_norm(sp.G2, b)).denominator * 2)
    t1, t2 = {}, {}
    out = []
    for cl in cls:
        parts = []
        for a, b in cl:
            if b not in t2:
                th = coset_theta(sp.G2, b, f2, N, unit)
                t2[b] = reduction.reduce(th, xcols, series, n, level, N)
            if not len(t2[b]):
                continue
            if a not in t1:
                t1[a] = coset_theta(sp.G1, a, f1, N, unit)
            parts.append(sr.product(t1[a], t2[b], N * unit))
        out.append(sr.add(*parts) if parts else sr.Sparse([], np.zeros((0, len(H))), [], unit, 4))
    return out


def frenkel_kac_series(basis, H, xcols, series, n, N):
    """The refined theta series of Lambda with a simply-laced factor X at level one replaced by its modules.

    The simple coroots of X (the rows xcols of H) are then roots x_1..x_r of Lambda spanning a root lattice Q, and
    V_{Q + mu} is the level-one module of the affine algebra of X whose highest weight l is in the class mu of
    P / Q (Frenkel-Kac, Invent. Math. 62 (1980); Segal, Commun. Math. Phys. 80 (1981): the lattice vertex operator
    algebra V_Q is the affine one at level one, and its irreducible modules are the V_{Q + mu}, mu in Q^* / Q).
    With L1 = Lambda n Q^perp, Lambda is the union of the cosets (L1 + a_c) + (Q + mu_c), so

        theta_Lambda / phi^rank(Lambda)  =  sum_c  ch L_X(l_c)  theta_{L1 + a_c}(q, x) / phi^rank(L1).

    Returns (Sparse, rank of X): the series sum_c q^{h(l_c)} [l_c in the columns xcols] theta_{L1 + a_c}(q, x)
    through q^N, which is still to be divided by phi^(rank Lambda - rank X)."""
    H = np.asarray(H, dtype=np.int64)
    xcols = list(xcols)
    HX = H[xcols]
    HO = H.copy()
    HO[xcols] = 0
    if np.any(HO @ HX.T):
        raise ArithmeticError("a fugacity vector is not orthogonal to the level-one factor")
    rd = affine.root_data(series, n)
    r = rd.rank
    C = (HX @ HX.T) // 4
    if C.tolist() != [[int(2 * rd.gram[i][j] / rd.gram[j][j]) for j in range(r)] for i in range(r)] \
            or any(rd.gram[i][i] != 2 for i in range(r)):
        raise ValueError("not the simple roots of a simply-laced factor at level one")
    sp = Split(basis, HX, saturate=False)
    Ci = _inverse([[F(int(x)) for x in row] for row in C])
    label_of = {}
    for l in affine.level_weights(rd, 1):
        label_of[tuple(sum(l[j] * Ci[j][i] for j in range(r)) % 1 for i in range(r))] = tuple(l)
    hX = {l: affine.conformal_weight(rd, l, 1) for l in label_of.values()}
    f1 = [[F(int(h @ b), 4) for b in sp.L1] for h in HO]
    cls = sp.classes(np.zeros(H.shape[1], dtype=np.int64))
    unit = 8
    for hv in hX.values():
        unit = lcm(unit, hv.denominator)
    for a, _ in cls:
        q2 = sum(a[i] * sp.G1[i][j] * a[j] for i in range(len(a)) for j in range(len(a)))
        unit = lcm(unit, q2.denominator * 2)
    parts = []
    for a, b in cls:
        l = label_of[b]
        if hX[l] > N:
            continue
        th = coset_theta(sp.G1, a, f1, N - hX[l], unit).shifted(int(hX[l] * unit))
        w = th.w.copy()
        w[:, xcols] = np.array(l, dtype=np.int64) * th.wscale
        parts.append(sr.Sparse(th.g, w, th.c, unit, th.wscale))
    return sr.add(*parts), r
