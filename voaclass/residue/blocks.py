"""Affine vertex operator algebras L_g(k) as building blocks: modules, weights, characters and the modular S-matrix.

    block("A3,2")           -> Block (cached): labels (Dynkin labels of the integrable weights of level k), h, c, conj
    block.S(prec)           -> the Kac-Peterson S-matrix, rows of acb balls (python-flint)
    block.series(label, n)  -> the first n coefficients of the character of the module (exact integers)
    product(names)          -> Product: the tensor product of several blocks (labels are tuples of block labels)

The S-matrix is the Kac-Peterson formula

    S_{lambda mu} = const * sum_{w in W} det(w) exp(-2 pi i (w(lambda + rho), mu + rho) / (k + h^vee)),

with the constant fixed by unitarity and S_{00} > 0.  The sum runs over the Weyl orbit of lambda + rho, which is built from
the simple reflections in exact integer arithmetic (Dynkin labels); the phases are roots of unity with exact rational
arguments, so every entry is a ball that contains the true value.
"""
import contextlib
import functools
import itertools
import re
from fractions import Fraction

from .. import affine

_EXCEPTIONAL = ("G2", "F4", "E6", "E7", "E8")


@contextlib.contextmanager
def working_precision(prec):
    """The working precision of python-flint is a global: every block of ball arithmetic sets it and restores it."""
    from flint import ctx
    old = ctx.prec
    ctx.prec = prec
    try:
        yield
    finally:
        ctx.prec = old


def parse(name):
    """"A3,2" -> ("A", 3, 2); "G2,1" -> ("G2", None, 1): (series, rank, level) as voaclass.affine takes them."""
    m = re.fullmatch(r"\s*([A-G])(\d+)\s*,\s*(\d+)\s*", name)
    if not m:
        raise ValueError(f"not an affine algebra: {name!r} (expected e.g. 'A3,2')")
    letter, rank, level = m.group(1), int(m.group(2)), int(m.group(3))
    if letter + str(rank) in _EXCEPTIONAL:
        return letter + str(rank), None, level
    if letter not in "ABCD":
        raise ValueError(f"unknown simple Lie algebra {letter}{rank}")
    return letter, rank, level


class Block:
    """The affine vertex operator algebra L_g(k) with its irreducible modules L(lambda), lambda an integrable highest
    weight of level k (Dynkin labels)."""

    def __init__(self, name):
        self.series_name, self.rank_arg, self.level = parse(name)
        self.name = name.replace(" ", "")
        self.rd = affine.root_data(self.series_name, self.rank_arg)
        self.labels = [tuple(lab) for lab in affine.level_weights(self.rd, self.level)]
        self.c = affine.central_charge(self.rd, self.level)
        self.h = [affine.conformal_weight(self.rd, lab, self.level) for lab in self.labels]
        self.vacuum = self.labels.index(tuple([0] * self.rd.rank))
        self._S = {}
        self._series = {}
        self._conj = None

    def __repr__(self):
        return f"Block({self.name})"

    # -- the S-matrix ------------------------------------------------------------------------------------------

    def _weyl_orbit(self, x):
        """{w(x): det(w)} for a regular dominant weight x (Dynkin labels): the orbit under the simple reflections
        s_j(y) = y - y_j alpha_j, the Dynkin labels of alpha_j being the row j of the Cartan matrix."""
        rd, r = self.rd, self.rd.rank
        cartan = [[int(2 * rd.gram[j][i] / rd.gram[i][i]) for i in range(r)] for j in range(r)]
        seen, frontier = {tuple(x): 1}, [tuple(x)]
        while frontier:
            nxt = []
            for y in frontier:
                for j in range(r):
                    if y[j] == 0:
                        continue
                    z = tuple(y[i] - y[j] * cartan[j][i] for i in range(r))
                    if z not in seen:
                        seen[z] = -seen[y]
                        nxt.append(z)
            frontier = nxt
        return seen

    def S(self, prec):
        """The Kac-Peterson S-matrix (rows of acb, in the order of self.labels) at `prec` bits; S_{00} > 0."""
        if prec in self._S:
            return self._S[prec]
        from flint import acb, arb, ctx, fmpq
        rd, r, m = self.rd, self.rd.rank, self.level + self.rd.h_dual
        Q = [[rd.inner(rd.fund_weights[i], rd.fund_weights[j]) for j in range(r)] for i in range(r)]
        shifted = [tuple(v + 1 for v in lab) for lab in self.labels]                 # lambda + rho
        n = len(self.labels)
        old = ctx.prec
        ctx.prec = prec + 32
        try:
            # the phases (w(lambda + rho), mu + rho) / m are multiples of 1 / D: count them with signs, in integers, and sum over
            # the D-th roots of unity once
            import math
            import numpy as np
            den = math.lcm(*(Fraction(x).denominator for row in Q for x in row))
            D = den * m
            Qi = np.array([[int(x * den) for x in row] for row in Q], dtype=np.int64)
            mu = np.array(shifted, dtype=np.int64).T
            roots = [acb.exp_pi_i(acb(fmpq(-2 * t, D))) for t in range(D)]
            raw = [[None] * n for _ in range(n)]
            for a in range(n):
                orbit = self._weyl_orbit(shifted[a])
                pts, sgn = np.array(list(orbit), dtype=np.int64), np.array(list(orbit.values()), dtype=np.int64)
                ph = (pts @ Qi @ mu) % D
                for b in range(n):
                    cnt = np.zeros(D, dtype=np.int64)
                    np.add.at(cnt, ph[:, b], sgn)
                    raw[a][b] = sum((int(cnt[t]) * roots[t] for t in np.nonzero(cnt)[0]), acb(0))
            norm = sum((abs(raw[a][0]) ** 2 for a in range(n)), arb(0)).sqrt()
            phase = raw[0][0] / abs(raw[0][0])
            S = [[raw[a][b] / norm / phase for b in range(n)] for a in range(n)]
        finally:
            ctx.prec = old
        self._S[prec] = S
        return S

    @property
    def conj(self):
        """The charge conjugation lambda -> lambda^* as a permutation of the labels (read off S^2, which is the
        permutation matrix of the conjugation)."""
        if self._conj is None:
            from flint import acb, ctx
            S = self.S(128)
            n = len(self.labels)
            conj = []
            old = ctx.prec
            ctx.prec = 128
            try:
                for a in range(n):
                    row = [sum((S[a][x] * S[x][b] for x in range(n)), acb(0)) for b in range(n)]
                    big = [b for b in range(n) if not abs(row[b]) < 0.5]
                    if len(big) != 1 or not abs(row[big[0]] - 1) < 1e-20:
                        raise ArithmeticError(f"{self.name}: S^2 is not a permutation matrix")
                    conj.append(big[0])
            finally:
                ctx.prec = old
            self._conj = conj
        return self._conj

    # -- characters ----------------------------------------------------------------------------------------------

    def series(self, a, n):
        """[dim L(lambda)_0, ..., dim L(lambda)_{n-1}] for the module number a: the coefficients of q^(h + m - c/24)."""
        have = self._series.get(a)
        if have is None or len(have) < n:
            have = affine.wzw_qseries(self.series_name, self.rank_arg, self.labels[a], self.level, max(n, 8))
            self._series[a] = have
        return have[:n]


@functools.lru_cache(maxsize=None)
def block(name):
    return Block(name)


class Product:
    """U = L_{g_1}(k_1) (x) ... (x) L_{g_s}(k_s).  Its modules are the tuples of modules of the factors; self.index lists
    them as tuples of positions in the label lists of the factors."""

    def __init__(self, names):
        self.names = tuple(n.replace(" ", "") for n in names)
        self.blocks = [block(n) for n in self.names]
        self.index = list(itertools.product(*[range(len(b.labels)) for b in self.blocks]))
        self.labels = [tuple(b.labels[x] for b, x in zip(self.blocks, ia)) for ia in self.index]
        self.h = [sum((b.h[x] for b, x in zip(self.blocks, ia)), Fraction(0)) for ia in self.index]
        self.c = sum((b.c for b in self.blocks), Fraction(0))
        pos = {ia: a for a, ia in enumerate(self.index)}
        self.conj = [pos[tuple(b.conj[x] for b, x in zip(self.blocks, ia))] for ia in self.index]
        self.vacuum = pos[tuple(b.vacuum for b in self.blocks)]
        self._series = {}

    @property
    def name(self):
        return " x ".join(self.names)

    def S(self, prec):
        """The S-matrix of U: the Kronecker product of the S-matrices of the factors."""
        from flint import acb
        parts = [b.S(prec) for b in self.blocks]
        out = []
        with working_precision(prec + 32):
            for ia in self.index:
                row = []
                for ib in self.index:
                    v = acb(1)
                    for p, x, y in zip(parts, ia, ib):
                        v *= p[x][y]
                    row.append(v)
                out.append(row)
        return out

    def series(self, a, n):
        """The first n coefficients of the character of the module number a (product of the factors' characters)."""
        have = self._series.get(a)
        if have is None or len(have) < n:
            s = [1] + [0] * (n - 1)
            for b, x in zip(self.blocks, self.index[a]):
                t = b.series(x, n)
                s = [sum(s[u] * t[v - u] for u in range(v + 1)) for v in range(n)]
            have = self._series[a] = s
        return have[:n]


@functools.lru_cache(maxsize=None)
def product(names):
    return Product(names)
