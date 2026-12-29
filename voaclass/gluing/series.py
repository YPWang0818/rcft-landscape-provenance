"""Exact truncated multivariate series for lattice vertex operator algebras refined by a torus.

A coordinate lattice L (Z^n, D_n, D_n^+ = E_8 or D_16^+, and their cosets) with vectors h_1, ..., h_R in L (x) Q has the
refined theta series

    theta_L(q, x) = sum_{v in L} q^{(v, v)/2} x_1^{(h_1, v)} ... x_R^{(h_R, v)}.

Because L is a union of cosets of Z^n cut out by a parity condition, theta_L is a sum of products of one-variable sums,
one factor per coordinate (the i-th factor is sum_m (+-1) q^{m^2/2} x^{m h_.,i}); no lattice vector is ever enumerated,
and the size of every intermediate result is the number of distinct pairs (grade, weight), not the number of vectors.

A `Sparse` object is such a series: integer arrays g (grade, in units of 1/unit), w (one row of R integers per term,
in units of 1/wscale) and c (the coefficients).  All arithmetic is exact in 64-bit integers; every merge checks, by a
bound computed in floating point with a wide margin, that no sum can leave the 64-bit range (OverflowError otherwise).
"""
from fractions import Fraction

import numpy as np

_LIMIT = float(2 ** 62)


class Sparse:
    """sum_t c[t] q^(g[t] / unit) x^(w[t] / wscale): a truncated Laurent series in R weight variables."""

    __slots__ = ("g", "w", "c", "unit", "wscale")

    def __init__(self, g, w, c, unit=8, wscale=4):
        self.g = np.asarray(g, dtype=np.int64)
        w = np.asarray(w, dtype=np.int64)
        self.w = w if w.ndim == 2 else w.reshape(len(self.g), -1)
        self.c = np.asarray(c, dtype=np.int64)
        self.unit = unit
        self.wscale = wscale

    @classmethod
    def one(cls, R, unit=8, wscale=4):
        """The constant series 1 in R weight variables."""
        return cls([0], np.zeros((1, R), dtype=np.int64), [1], unit, wscale)

    @property
    def R(self):
        """The number of weight variables."""
        return self.w.shape[1]

    def __len__(self):
        return len(self.g)

    def merged(self):
        """The same series with one term per (grade, weight) and no zero coefficient."""
        return _merge(self.g, self.w, self.c, self.unit, self.wscale)

    def scaled(self, k):
        """The series times the integer k."""
        return Sparse(self.g, self.w, self.c * k, self.unit, self.wscale)

    def halved(self):
        """The series divided by two (every coefficient must be even)."""
        if np.any(self.c & 1):
            raise ArithmeticError("odd coefficient in a parity projection")
        return Sparse(self.g, self.w, self.c // 2, self.unit, self.wscale)

    def with_unit(self, unit):
        """The same series with grades in units of 1/unit (a multiple of the present unit)."""
        if unit % self.unit:
            raise ValueError("grade unit")
        return Sparse(self.g * (unit // self.unit), self.w, self.c, unit, self.wscale)

    def shifted(self, dg):
        """The series times q^(dg / unit)."""
        return Sparse(self.g + dg, self.w, self.c, self.unit, self.wscale)

    def truncated(self, gmax):
        """The terms of grade <= gmax / unit."""
        keep = self.g <= gmax
        return Sparse(self.g[keep], self.w[keep], self.c[keep], self.unit, self.wscale)


def _merge(g, w, c, unit, wscale):
    if len(g) == 0:
        return Sparse(g, w, c, unit, wscale)
    if float(np.abs(c).astype(np.float64).sum()) > _LIMIT:
        raise OverflowError("coefficients leave the 64-bit range")
    cols = [g] + [w[:, j] for j in range(w.shape[1])]
    key = np.zeros(len(g), dtype=np.int64)
    radix = 1.0
    for col in cols:
        lo, hi = int(col.min()), int(col.max())
        span = hi - lo + 1
        radix *= span
        if radix > _LIMIT:
            key = None
            break
        key = key * span + (col - lo)
    if key is not None:
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.flatnonzero(np.concatenate(([True], ks[1:] != ks[:-1])))
    else:                                           # too many columns for one 64-bit key: sort the rows
        order = np.lexsort(tuple(reversed(cols)))
        rows = np.column_stack(cols)[order]
        starts = np.flatnonzero(np.concatenate(([True], np.any(rows[1:] != rows[:-1], axis=1))))
    cs = np.add.reduceat(c[order], starts)
    first = order[starts]
    keep = cs != 0
    return Sparse(g[first][keep], w[first][keep], cs[keep], unit, wscale)


def add(*terms):
    """The sum of series with the same units."""
    unit, wscale = terms[0].unit, terms[0].wscale
    assert all(t.unit == unit and t.wscale == wscale for t in terms)
    return _merge(np.concatenate([t.g for t in terms]), np.concatenate([t.w for t in terms]),
                  np.concatenate([t.c for t in terms]), unit, wscale)


def multiply(a, dg, dw, dc, gmax, chunk=4_000_000):
    """a times sum_t dc[t] q^(dg[t]/unit) x^(dw[t]/wscale), terms of grade > gmax (in units) dropped."""
    dg = np.asarray(dg, dtype=np.int64)
    dw = np.asarray(dw, dtype=np.int64).reshape(len(dg), a.R)
    dc = np.asarray(dc, dtype=np.int64)
    order = np.argsort(dg, kind="stable")
    dg, dw, dc = dg[order], dw[order], dc[order]
    if len(a) == 0 or len(dg) == 0:
        return Sparse([], np.zeros((0, a.R)), [], a.unit, a.wscale)
    if float(np.abs(a.c).astype(np.float64).max()) * float(np.abs(dc).astype(np.float64).sum()) * 4 > _LIMIT:
        raise OverflowError("coefficients leave the 64-bit range")
    pieces = []
    step = max(1, chunk // max(1, len(dg)))
    for s in range(0, len(a), step):
        g0, w0, c0 = a.g[s:s + step], a.w[s:s + step], a.c[s:s + step]
        # for each term of a, the terms of the factor that stay below the cutoff (dg is sorted)
        n_ok = np.searchsorted(dg, gmax - g0, side="right")
        tot = int(n_ok.sum())
        if tot == 0:
            continue
        ia = np.repeat(np.arange(len(g0)), n_ok)
        it = np.arange(tot) - np.repeat(np.cumsum(n_ok) - n_ok, n_ok)
        pieces.append(_merge(g0[ia] + dg[it], w0[ia] + dw[it], c0[ia] * dc[it], a.unit, a.wscale))
    if not pieces:
        return Sparse([], np.zeros((0, a.R)), [], a.unit, a.wscale)
    return pieces[0] if len(pieces) == 1 else add(*pieces)


def product(a, b, gmax):
    """a times b, terms of grade > gmax dropped (the smaller factor is the multiplier)."""
    if len(a) < len(b):
        a, b = b, a
    assert a.unit == b.unit and a.wscale == b.wscale
    return multiply(a, b.g, b.w, b.c, gmax)


# ---------------------------------------------------------------------------
# coordinate lattices
# ---------------------------------------------------------------------------

def _coordinate_terms(col, gmax, half, signed):
    """The one-variable factor of a coordinate: m runs over the even (half = False) or odd integers, the lattice
    coordinate is m/2, the grade m^2 (unit 1/8), the weight m * col (wscale 4, col = twice the coordinates of the
    h_j), the sign (-1)^(m/2) resp. (-1)^((m-1)/2) when `signed`."""
    top = int(np.floor(np.sqrt(gmax)))
    ms = [m for m in range(-top, top + 1) if (m % 2 == 1) == half]
    dg = [m * m for m in ms]
    dw = [[m * int(x) for x in col] for m in ms]
    if signed:
        dc = [(-1) ** ((m - 1) // 2 if half else m // 2) for m in ms]
    else:
        dc = [1] * len(ms)
    return dg, dw, dc


def coordinate_chain(start, H2, gmax, half, signed):
    """start times prod_i (one-variable factor of coordinate i), H2 = the R x n matrix of twice the coordinates of
    h_1..h_R.  Coordinates on which every h_j vanishes are multiplied in as one series in q alone."""
    H2 = np.asarray(H2, dtype=np.int64)
    assert H2.ndim == 2 and H2.shape[0] == start.R
    n = H2.shape[1]
    active = [i for i in range(n) if np.any(H2[:, i])]
    idle = n - len(active)
    cur = start
    # every remaining half-integer coordinate adds at least 1/8 to the grade
    remaining = n if half else 0
    for i in active:
        remaining -= 1 if half else 0
        dg, dw, dc = _coordinate_terms(H2[:, i], gmax, half, signed)
        cur = multiply(cur, dg, dw, dc, gmax - remaining)
    if idle:
        ser = np.zeros(gmax + 1, dtype=object)
        ser[0] = 1
        dg, _, dc = _coordinate_terms((), gmax, half, signed)
        for _ in range(idle):
            new = np.zeros(gmax + 1, dtype=object)
            for a, s in zip(dg, dc):
                if a <= gmax:
                    new[a:] += s * ser[:gmax + 1 - a]
            ser = new
        nz = [k for k in range(gmax + 1) if ser[k]]
        cur = multiply(cur, nz, np.zeros((len(nz), start.R)), [int(ser[k]) for k in nz], gmax)
    return cur


def theta_Dplus(H2, N, start=None, chirality=+1):
    """The refined theta series of D_n^+ = D_n u (D_n + s) through q^N, times `start`:

        D_n^+ = {x in Z^n u (Z + 1/2)^n : sum of the x_i - (the x_i mod 1) is even},

    for n divisible by 8 this is E_8 (n = 8) or D_16^+ (n = 16); chirality = -1 takes the other spinor coset
    (the half-integer vectors with sum x_i odd).  H2[j][i] = 2 (h_j)_i.  Weights are returned in units of 1/4."""
    H2 = np.asarray(H2, dtype=np.int64)
    R = H2.shape[0]
    start = Sparse.one(R) if start is None else start
    gmax = 8 * N
    parts = [coordinate_chain(start, H2, gmax, False, False), coordinate_chain(start, H2, gmax, False, True),
             coordinate_chain(start, H2, gmax, True, False),
             coordinate_chain(start, H2, gmax, True, True).scaled(chirality)]
    return add(*parts).halved()


def inverse_phi_power(p, N):
    """Coefficients of prod_{n >= 1} (1 - q^n)^(-p) through q^N (Python integers)."""
    c = [0] * (N + 1)
    c[0] = 1
    for n in range(1, N + 1):
        for _ in range(p):
            for k in range(n, N + 1):
                c[k] += c[k - n]
    return c


def box_theta(gram, shift, forms, bound, unit):
    """sum over v in Z^r + shift with v^T gram v <= bound of q^(v^T gram v / 2) x^(forms v), as a Sparse with grade
    unit 1/unit and weights in units of 1/4.  gram, shift, forms: Fractions; r small (the vectors are enumerated in a
    box and filtered exactly)."""
    r = len(gram)
    if r == 0:
        return Sparse.one(len(forms), unit=unit)
    Gf = np.array([[float(x) for x in row] for row in gram])
    Gi = np.linalg.inv(Gf)
    rad = [int(np.floor(np.sqrt(float(bound) * Gi[i, i]) + 1e-9)) + 1 for i in range(r)]
    den = 1
    for x in list(shift) + [y for row in gram for y in row] + [y for row in forms for y in row]:
        den = int(np.lcm(den, Fraction(x).denominator))
    grids = np.meshgrid(*[np.arange(-rad[i] - 1, rad[i] + 2, dtype=np.int64) for i in range(r)], indexing="ij")
    V = np.stack([gr.ravel() for gr in grids], axis=1) * den + np.array([int(Fraction(s) * den) for s in shift])
    Gd = np.array([[int(Fraction(x) * den) for x in row] for row in gram], dtype=np.int64)
    nrm = np.einsum("pi,ij,pj->p", V, Gd, V)                      # v^T G v * den^3
    keep = nrm <= int(Fraction(bound) * den ** 3)
    V, nrm = V[keep], nrm[keep]
    g = nrm * unit
    if np.any(g % (2 * den ** 3)):
        raise ArithmeticError("grade unit too coarse for this lattice coset")
    Fd = np.array([[int(Fraction(x) * den * 4) for x in row] for row in forms], dtype=np.int64).reshape(len(forms), r)
    w = V @ Fd.T
    if np.any(w % (den * den)):
        raise ArithmeticError("weight unit too coarse for this lattice coset")
    return _merge(g // (2 * den ** 3), w // (den * den), np.ones(len(V), dtype=np.int64), unit, 4)
