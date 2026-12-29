"""Homomorphisms of a semisimple Lie algebra into so(32), for the host V_{D16+}.

A homomorphism g -> so(32) is a 32-dimensional orthogonal representation of g, and two homomorphisms are conjugate
under O(32) exactly when the representations are equivalent (for the classical groups this is elementary: an
equivalence of orthogonal representations can be chosen orthogonal; Malcev).  O(32) has two components, and only
SO(32) acts on V_{D16+} by inner automorphisms; an element of O(32) \\ SO(32) exchanges the two spinor cosets of D16.
So every embedding is given by a representation together with a choice of the spinor coset ("chirality").

An orthogonal representation is a sum of real irreducibles, quaternionic irreducibles with even multiplicity and
pairs rho + rho^* of complex ones.  The factor g_i sits in so(32) with Dynkin index (= level in V_{D16+}) half the
Dynkin index of the representation restricted to g_i, where the index of the irreducible V(lambda) is
dim V(lambda) (lambda, lambda + 2 rho) / dim g (the vector representation of so(N) has index 2).

The 32 weights of the representation come in pairs +-a_1, ..., +-a_16; in the orthonormal coordinates e_1..e_16 of the
Cartan subalgebra of so(32) the j-th simple coroot of g is the vector ((a_1)_j, ..., (a_16)_j).
"""
import itertools
import math
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache

import numpy as np

from .. import affine
from .branching import cartan_matrix


@lru_cache(maxsize=None)
def weights(series, n, hw):
    """{weight (Dynkin labels): multiplicity} of the irreducible representation of highest weight hw (Freudenthal)."""
    rd = affine.root_data(series, n)
    r = rd.rank
    A = cartan_matrix(rd)
    Q = [[rd.inner(rd.fund_weights[i], rd.fund_weights[j]) for j in range(r)] for i in range(r)]
    pos = [tuple(sum(a[i] * A[i][j] for i in range(r)) for j in range(r)) for a in rd.pos_roots]
    # integer arithmetic: the form times the lcm L of its denominators (s and den below both scale by L, m does not)
    L = math.lcm(*(x.denominator for row in Q for x in row))
    Qi = [[int(x * L) for x in row] for row in Q]

    def ip(a, b):
        nz = [j for j in range(r) if b[j]]
        return sum(a[i] * sum(Qi[i][j] * b[j] for j in nz) for i in range(r) if a[i])
    rho = (1,) * r
    hw = tuple(hw)
    top = ip(tuple(a + b for a, b in zip(hw, rho)), tuple(a + b for a, b in zip(hw, rho)))
    mult = {hw: 1}
    layer = [hw]
    while layer:
        nxt = set()
        for mu in layer:
            for i in range(r):
                nxt.add(tuple(mu[j] - A[i][j] for j in range(r)))
        new = []
        for mu in sorted(nxt):
            mr = tuple(a + b for a, b in zip(mu, rho))
            den = top - ip(mr, mr)
            if den == 0:
                continue
            s = 0
            for al in pos:
                nu = tuple(a + b for a, b in zip(mu, al))
                while nu in mult:
                    s += mult[nu] * ip(nu, al)
                    nu = tuple(a + b for a, b in zip(nu, al))
            m = F(2 * s, den)
            assert m.denominator == 1 and m >= 0
            if m:
                mult[mu] = int(m)
                new.append(mu)
        layer = new
    assert sum(mult.values()) == affine.weyl_dimension(rd, hw)
    return mult


class Irrep:
    """An irreducible representation of a simple Lie algebra: dimension, Dynkin index, dual, and the
    Frobenius-Schur indicator fs (+1 real, -1 quaternionic, 0 complex; (-1)^<hw, 2 rho^vee> when self-dual)."""

    def __init__(self, series, n, hw):
        rd = affine.root_data(series, n)
        self.series, self.n, self.hw = series, n, tuple(hw)
        self.mult = weights(series, n, self.hw)
        self.dim = sum(self.mult.values())
        lam = rd.weight(self.hw)
        lr = tuple(a + 2 * b for a, b in zip(lam, rd.rho))
        self.index = F(self.dim) * rd.inner(lam, lr) / rd.dim
        # the lowest weight: the antidominant weight of the same norm as the highest weight
        Q = [[rd.inner(rd.fund_weights[i], rd.fund_weights[j]) for j in range(rd.rank)] for i in range(rd.rank)]

        def nrm(w):
            return sum(w[i] * Q[i][j] * w[j] for i in range(rd.rank) for j in range(rd.rank))
        low = [w for w in self.mult if all(x <= 0 for x in w) and nrm(w) == nrm(self.hw)]
        assert len(low) == 1
        self.dual = tuple(-x for x in low[0])
        two_rho_check = sum(2 * rd.inner(lam, a) / rd.inner(a, a) for a in rd.pos_roots)
        assert two_rho_check.denominator == 1
        self.fs = 0 if self.dual != self.hw else (1 if int(two_rho_check) % 2 == 0 else -1)


@lru_cache(maxsize=None)
def irreps(series, n, max_dim):
    """The non-trivial irreducible representations of dimension <= max_dim (the dimension increases with every
    Dynkin label, so they are reached from the trivial one by raising one label at a time)."""
    rd = affine.root_data(series, n)
    zero = (0,) * rd.rank
    seen, frontier, out = {zero}, [zero], []
    while frontier:
        nxt = []
        for hw in frontier:
            for i in range(rd.rank):
                up = tuple(x + (j == i) for j, x in enumerate(hw))
                if up not in seen and affine.weyl_dimension(rd, up) <= max_dim:
                    seen.add(up)
                    nxt.append(up)
                    out.append(Irrep(series, n, up))
        frontier = nxt
    return tuple(sorted(out, key=lambda p: (p.dim, p.hw)))


class ProductIrrep:
    """An irreducible representation of g_1 x ... x g_m: one Irrep (or None = trivial) per factor."""

    def __init__(self, parts, targets):
        self.parts = parts
        self.dim = 1
        for p in parts:
            self.dim *= p.dim if p else 1
        self.index = [(p.index * (self.dim // p.dim)) if p else F(0) for p in parts]
        if any(p and p.fs == 0 for p in parts):
            self.fs = 0
        else:
            self.fs = 1
            for p in parts:
                self.fs *= p.fs if p else 1
        self.key = tuple(p.hw if p else None for p in parts)
        self.dual_key = tuple(p.dual if p else None for p in parts)
        self.ranks = [affine.root_data(s, n).rank for s, n, _ in targets]

    def weights(self):
        """The weights with multiplicity: tuples of the concatenated Dynkin labels of all factors."""
        per = []
        for p, r in zip(self.parts, self.ranks):
            per.append([w for w, m in p.mult.items() for _ in range(m)] if p else [(0,) * r])
        return [tuple(x for w in combo for x in w) for combo in itertools.product(*per)]


def orthogonal_representations(targets, dim=32):
    """Every orthogonal representation of dimension `dim` of g = prod g_i in which g_i has Dynkin index 2 k_i, for
    targets = [(series, n, k_i)]: a list of representations, each a list of (ProductIrrep, multiplicity, 1 or 2)
    (2: the irreducible stands for rho + rho^*) and possibly ("trivial", multiplicity)."""
    per = [[None] + list(irreps(s, n, dim)) for s, n, _ in targets]
    units, seen = [], set()
    for combo in itertools.product(*per):
        if all(c is None for c in combo):
            continue
        p = ProductIrrep(list(combo), targets)
        if p.dim > dim:
            continue
        if p.fs == 0:
            if p.dual_key in seen:
                continue
            seen.add(p.key)
            units.append((p, 2, 1))
        else:
            units.append((p, 1, 1 if p.fs > 0 else 2))
    goal = [2 * int(k) for _, _, k in targets]
    index = []
    for p, dfac, step in units:
        assert all(x.denominator == 1 for x in p.index)
        index.append([int(x) for x in p.index])
    m = len(targets)
    out = []

    def rec(j, left_dim, left_idx, acc):
        if not any(left_idx):
            out.append(acc + ([("trivial", left_dim)] if left_dim else []))
            return
        if j == len(units):
            return
        p, dfac, step = units[j]
        idx = index[j]
        r = 0
        while True:
            rd_ = left_dim - r * p.dim * dfac
            ri = [left_idx[i] - r * dfac * idx[i] for i in range(m)]
            if rd_ < 0 or min(ri) < 0:
                break
            rec(j + 1, rd_, ri, acc + ([(p, r, dfac)] if r else []))
            r += step
    rec(0, dim, goal, [])
    return out


def coroot_coordinates(rep, targets):
    """The matrix H2 (R x 16, R = total rank) of twice the orthonormal coordinates of the simple coroots of g in the
    Cartan subalgebra of so(32), for a representation from `orthogonal_representations`."""
    R = sum(affine.root_data(s, n).rank for s, n, _ in targets)
    W = []
    for item in rep:
        if item[0] == "trivial":
            W.extend([(0,) * R] * item[1])
            continue
        p, mult, dfac = item
        ws = p.weights()
        if dfac == 2:
            ws = ws + [tuple(-x for x in w) for w in ws]
        W.extend(ws * mult)
    assert len(W) == 32
    cnt = Counter(W)
    half = []
    for w in sorted(cnt):
        neg = tuple(-x for x in w)
        if cnt[neg] != cnt[w]:
            raise ArithmeticError("the weights of an orthogonal representation are not symmetric")
        if w == neg:
            assert cnt[w] % 2 == 0
            half.extend([w] * (cnt[w] // 2))
        elif w > neg:
            half.extend([w] * cnt[w])
    assert len(half) == 16
    return 2 * np.array(half, dtype=np.int64).T.reshape(R, 16)


def describe(rep):
    """A printable form of a representation: [(highest weights per factor (+ dual), multiplicity)]."""
    return [("trivial" if it[0] == "trivial" else str(it[0].key) + (" + dual" if it[2] == 2 else ""), it[1])
            for it in rep]
