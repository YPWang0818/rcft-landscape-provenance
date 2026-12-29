"""
Vectors of a lattice vertex operator algebra V_L with coordinates in a multiquadratic field K (field.Field), and their products,
exactly: integers of K over a common denominator, no reduction modulo primes.

A vector is a KVec: `co` maps a key (beta, oscillators) of V_L (the key format of lvoa) to a tuple of 2^k integers (the
coordinates of the element of K, see field.py), and `den` is a positive common denominator.

    parse_key("1,0,-1,0,0|2:1,1:3") -> ((1, 0, -1, 0, 0), ((2, 1), (1, 3)))
    KVec.from_json({key string: [fraction strings]}, field)
    A = Algebra(G, field, lmax)          the exact products of V_L up to weight lmax
    A.prod(x, m, y)                      x_(m) y
    A.vacuum(x)                          the coefficient of the vacuum (a tuple of Fractions), e.g. of x_(3) y = (x, y) 1
    A.conformal()                        omega = (1/2) sum G^-1_ij alpha_i(-1) alpha_j(-1) 1
    A.weight(key)                        the conformal weight of a basis state
"""
import math
from fractions import Fraction as F

import numpy as np

from . import lvoa
from .sector import Sector


def parse_key(s):
    b, o = s.split("|")
    beta = tuple(int(x) for x in b.split(","))
    osc = tuple(tuple(int(t) for t in pair.split(":")) for pair in o.split(",")) if o else ()
    return beta, osc


def format_key(key):
    beta, osc = key
    return ",".join(map(str, beta)) + "|" + ",".join(f"{m}:{i}" for m, i in osc)


class KVec:
    def __init__(self, field, co, den=1):
        self.K = field
        g = 0
        out = {}
        for k, v in co.items():
            v = tuple(int(x) for x in v)
            if any(v):
                out[k] = v
                for x in v:
                    g = math.gcd(g, x)
        den = int(den)
        if den < 0:
            out = {k: tuple(-x for x in v) for k, v in out.items()}
            den = -den
        g = math.gcd(g, den) if out else den
        if g > 1:
            out = {k: tuple(x // g for x in v) for k, v in out.items()}
            den //= g
        self.co, self.den = out, (den if out else 1)

    @classmethod
    def from_fractions(cls, field, d):
        """d: key -> tuple of Fractions (or strings)."""
        d = {k: tuple(F(x) for x in v) for k, v in d.items()}
        den = 1
        for v in d.values():
            for x in v:
                den = math.lcm(den, x.denominator)
        return cls(field, {k: tuple(int(x * den) for x in v) for k, v in d.items()}, den)

    @classmethod
    def from_json(cls, field, d):
        return cls.from_fractions(field, {parse_key(k): v for k, v in d.items()})

    def coeff(self, key):
        v = self.co.get(key)
        return tuple(F(0) for _ in range(self.K.n)) if v is None else tuple(F(x, self.den) for x in v)

    def scale(self, r):
        """r a rational number or an element of K (tuple of Fractions)."""
        if isinstance(r, tuple):
            r = tuple(F(x) for x in r)
            d = 1
            for x in r:
                d = math.lcm(d, x.denominator)
            ri = tuple(int(x * d) for x in r)
            return KVec(self.K, {k: self.K.imul(v, ri) for k, v in self.co.items()}, self.den * d)
        r = F(r)
        return KVec(self.K, {k: tuple(x * r.numerator for x in v) for k, v in self.co.items()}, self.den * r.denominator)

    def __add__(self, o):
        den = math.lcm(self.den, o.den)
        fa, fb = den // self.den, den // o.den
        out = {k: tuple(x * fa for x in v) for k, v in self.co.items()}
        z = (0,) * self.K.n
        for k, v in o.co.items():
            w = out.get(k, z)
            out[k] = tuple(x + y * fb for x, y in zip(w, v))
        return KVec(self.K, out, den)

    def __sub__(self, o):
        return self + o.scale(-1)

    def __eq__(self, o):
        return (self - o).iszero()

    def iszero(self):
        return not self.co

    def __len__(self):
        return len(self.co)


def ksum(vectors):
    out = None
    for v in vectors:
        out = v if out is None else out + v
    return out


class Algebra:
    """Exact products of K-vectors of V_L (weights <= lmax)."""

    def __init__(self, G, field, lmax=4, maxosc=12):
        self.G = [[int(x) for x in row] for row in G]
        self.r = len(G)
        self.K = field
        self.lmax = lmax
        self.S = Sector(self.G, lmax=lmax, maxosc=maxosc)
        self.kernel = self.S.K
        self._tgt, self._keys = {}, {}

    def keys(self, n):
        if n not in self._keys:
            self._keys[n] = self.S.keys(n)
        return self._keys[n]

    def weight(self, key):
        beta, osc = key
        q = sum(beta[i] * self.G[i][j] * beta[j] for i in range(self.r) for j in range(self.r))
        return F(q, 2) + sum(m for m, _ in osc)

    def vweight(self, x):
        ws = {self.weight(k) for k in x.co}
        if len(ws) != 1:
            raise ValueError("not a vector of definite weight")
        w = ws.pop()
        if w.denominator != 1:
            raise ValueError("a weight is not integral")
        return int(w)

    def target(self, n):
        if n not in self._tgt:
            self._tgt[n] = self.kernel.target(self.keys(n))
        return self._tgt[n]

    def prod(self, x, m, y):
        """x_(m) y, exactly."""
        K = self.K
        if x.iszero() or y.iszero():
            return KVec(K, {})
        n = self.vweight(x) + self.vweight(y) - m - 1
        if n < 0:
            return KVec(K, {})
        if n > self.lmax:
            raise ValueError(f"the product has weight {n} > lmax = {self.lmax}")
        tg = self.target(n)
        ykeys = list(y.co)
        enc = self.kernel.encode(ykeys)
        Y = np.array([y.co[k] for k in ykeys], dtype=object)                       # |supp y| x 2^k
        parts = []
        D = 1
        for a, xa in x.co.items():
            rows, cols, num, den = tg.block(a, m, enc)
            if len(rows):
                parts.append((xa, rows, cols, num, den))
                D = math.lcm(D, int(np.lcm.reduce(den)))
        if not parts:
            return KVec(K, {})
        nk = K.n
        acc = [np.zeros(len(self.keys(n)), dtype=object) for _ in range(nk)]
        for xa, rows, cols, num, den in parts:
            w = num.astype(object) * (D // den.astype(object))                   # integral weights over D
            yc = Y[cols]                                                         # entries x 2^k
            for S_, a_ in enumerate(xa):
                if not a_:
                    continue
                for T_ in range(nk):
                    c = K._c[S_][T_] * a_
                    contrib = w * yc[:, T_] * c
                    np.add.at(acc[S_ ^ T_], rows, contrib)
        keys = self.keys(n)
        nz = np.nonzero(np.any(np.array([a != 0 for a in acc]), axis=0))[0]
        co = {keys[i]: tuple(int(acc[s][i]) for s in range(nk)) for i in nz}
        return KVec(K, co, D * x.den * y.den)

    def vacuum(self, x):
        """The coefficient of the vacuum in x (a vector of weight 0 or the zero vector)."""
        if x.iszero():
            return tuple(F(0) for _ in range(self.K.n))
        k0 = ((0,) * self.r, ())
        if set(x.co) != {k0}:
            raise ValueError("not a multiple of the vacuum")
        return x.coeff(k0)

    def conformal(self):
        import flint
        Gi = flint.fmpq_mat(self.r, self.r, [flint.fmpq(x) for row in self.G for x in row]).inv()
        z = (0,) * self.r
        out = {}
        for i in range(self.r):
            for j in range(self.r):
                g = F(int(Gi[i, j].p), int(Gi[i, j].q)) / 2
                if g:
                    key = (z, tuple(sorted(((1, i), (1, j)), reverse=True)))
                    out[key] = out.get(key, F(0)) + g
        return KVec.from_fractions(self.K, {k: (v,) + (F(0),) * (self.K.n - 1) for k, v in out.items()})
