"""Which modular data determine their braided category, and why (paper, Section 7, "Data that determine their category").

    certificate(atlas_id) -> {"atlas_id", "factors": [{"objects", "type", ...}], "open": [...], "ok"}

The datum is split into prime factors: two objects a, b centralize each other when theta_c = theta_a theta_b for every c in
a x b (balancing, with positive dimensions), which is exact on the spins; a fusion subcategory K with K cap K' = {1} splits off
(Mueger).  A prime factor is then matched with one of the types below; every check on fusion rules and spins is exact, and
dimensions and indicators are enclosed in balls.

  pointed      every object invertible: the quadratic form (Drinfeld-Gelaki-Nikshych-Ostrik, Joyal-Street)
  ising        rank 3, sigma x sigma = 1 + psi: the twist of sigma (Drinfeld-Gelaki-Nikshych-Ostrik, Appendix B)
  odd k        the fusion rules of PSU(2)_k, k odd   \\  the lemma of the paper (trivalent categories): the fusion category
  D k          those of the extension of A_{1,k}, 4 | k /  depends on k only and has two braidings, told apart by the twist of X
  even k       X generates a subcategory with the fusion rules of SO(3)_k, k = 2 mod 4, whose centralizer is {1, f}, f a
               fermion: the category is one of its 16 minimal modular extensions, told apart by the central charge
  C(3, 3)ad    the product with a semion has the fusion rules of Sp(6)_3: the eigenvalues of the braiding of the vector object X
               (Tuba-Wenzl)
  G2, k        the fusion rules of G_{2,k}: the eigenvalue of the braiding on V[2,0] (Martirosyan-Wenzl)
  PSU(3)_7     Kazhdan-Wenzl for the fusion category, Feng-Ming-Rowell for the braiding
"""
import functools
import itertools
from fractions import Fraction as F

from .. import data


class Datum:
    """Fusion rules N[a][b][c], spins (Fractions mod 1) and the central charge mod 8 of a modular datum, unit 0."""

    def __init__(self, N, spins, c):
        self.N, self.h, self.c, self.r = N, [F(s) % 1 for s in spins], F(c) % 8, len(spins)
        self._d = {}
        self.dual = [next(b for b in range(self.r) if N[a][b][0]) for a in range(self.r)]

    def product(self, a, b):
        return [c for c in range(self.r) if self.N[a][b][c]]

    def centralize(self, a, b):
        return all((self.h[c] - self.h[a] - self.h[b]).denominator == 1 for c in self.product(a, b))

    def generated(self, objs):
        found = {0, *objs, *(self.dual[a] for a in objs)}
        while True:
            new = {c for a in found for b in found for c in self.product(a, b)} - found
            if not new:
                return tuple(sorted(found))
            found |= new

    def centralizer(self, K):
        return tuple(b for b in range(self.r) if all(self.centralize(a, b) for a in K))

    def invertible(self):
        return [a for a in range(self.r) if self.product(a, self.dual[a]) == [0]]

    def dimensions(self, prec=192):
        """The Perron-Frobenius dimensions, in balls."""
        if prec not in self._d:
            self._d[prec] = _dims(self.N, prec)
        return self._d[prec]


@functools.lru_cache(maxsize=None)
def _record(atlas_id):
    d = data.datum(atlas_id)
    c = next(F(x["c"]) for x in data.candidates() if x["atlas_id"] == atlas_id)
    return Datum(data.fusion_tensor(d), d["spins"], c)


def _dims(N, prec):
    r = len(N)
    M = [[sum(N[a][i][j] for a in range(r)) for j in range(r)] for i in range(r)]
    v = [1.0] * r
    for _ in range(400):
        w = [sum(m * x for m, x in zip(row, v)) for row in M]
        v = [x / w[0] for x in w]
    return data.quantum_dimensions({"rank": r, "dimensions": v, "fusion": [
        (i, j, k, N[i][j][k]) for i in range(r) for j in range(i, r) for k in range(r) if N[i][j][k]]}, prec)


def _q(x):
    from flint import fmpq
    x = F(x)
    return fmpq(x.numerator, x.denominator)


def _qint(n, k):
    """[n] at q = exp(pi i/(k + 2))."""
    from flint import arb
    return arb.sin_pi_fmpq(_q(F(n, k + 2))) / arb.sin_pi_fmpq(_q(F(1, k + 2)))


def _phase(t):
    from flint import acb, arb
    return acb(arb.cos_pi_fmpq(_q(2 * t)), arb.sin_pi_fmpq(_q(2 * t)))


def restrict(D, K, c=None):
    """The datum of the fusion subcategory K (c: its central charge, computed from the Gauss sum when None)."""
    N = [[[D.N[a][b][x] for x in K] for b in K] for a in K]
    h = [D.h[a] for a in K]
    if c is None:
        c = gauss_c(N, h)
    return Datum(N, h, c)


def gauss_c(N, h):
    """The central charge mod 8: exp(2 pi i c/8) is the phase of the Gauss sum g = sum d_a^2 theta_a.  c is the fraction k/den, den =
    8 lcm(denominators of the spins), nearest to the phase; that g exp(-2 pi i c/8) is real and positive is checked in balls, and
    another fraction of this denominator is excluded by the same balls."""
    import cmath
    import math
    from flint import acb, arb
    d = _dims(N, 192)
    g = sum((acb(x * x) * _phase(t) for x, t in zip(d, h)), acb(0))
    den = 8 * math.lcm(*[x.denominator for x in h])
    k = round(cmath.phase(complex(g)) * 4 / math.pi * den)
    c = F(k, den) % 8
    z = g * _phase(-c / 8)
    if not (z.imag.contains(0) and z.real > 0 and z.imag.abs_upper() < arb("1e-20")):
        raise ArithmeticError("the central charge is not determined")
    return c


def factors(D):
    """The prime factors as lists of objects (a fusion subcategory K with K cap K' = {1}, repeatedly)."""
    subs = {D.generated([a]) for a in range(1, D.r)}
    while True:
        new = {D.generated(set(K) | set(L)) for K in subs for L in subs} - subs
        if not new:
            break
        subs |= new
    for K in sorted(subs, key=len):
        if len(K) == D.r:
            continue
        Kp = D.centralizer(K)
        if set(K) & set(Kp) == {0}:
            if len(K) * len(Kp) != D.r:
                raise ArithmeticError("a non-degenerate subcategory does not split off")
            out = []
            for L in (K, Kp):
                sub = restrict(D, L)
                out += [[L[i] for i in f] for f in factors(sub)]
            return out
    return [list(range(D.r))]


# ---------------------------------------------------------------------------
# the types of prime factors
# ---------------------------------------------------------------------------

def _ladder(D, x, steps):
    """Z_0 = 1, Z_1 = X, Z_{a+1} = X Z_a - Z_a - Z_{a-1} in the fusion ring."""
    times = lambda v: [sum(v[i] * D.N[x][i][j] for i in range(D.r)) for j in range(D.r)]          # noqa: E731
    unit = [int(i == 0) for i in range(D.r)]
    Z = [unit, times(unit)]
    while len(Z) <= steps:
        Z.append([a - b - c for a, b, c in zip(times(Z[-1]), Z[-1], Z[-2])])
    return Z, times


def _single(z):
    return z.index(1) if sorted(z) == [0] * (len(z) - 1) + [1] else None


def _trivalent(D, x, k, big=None):
    """Conditions (a) and (d) of the lemma for X = x: self-dual, X X = 1 + X + Y (Y = 0 for k = 3), dimension [3], a twist that is not
    real, indicators nu_2 = nu_3 = 1 (computed in the modular datum `big` = (D', x') that contains x)."""
    from flint import acb, arb
    sq = D.N[x][x]
    if not (sq[0] == 1 and sq[x] == 1 and sum(sq) == (2 if k == 3 else 3) and D.dual[x] == x):
        return False
    if (2 * D.h[x]).denominator == 1:
        return False
    B, y = big or (D, x)
    d = B.dimensions()
    if not d[y].overlaps(_qint(3, k)):
        return False
    total = sum((t * t for t in d), arb(0))
    for n in (2, 3):
        nu = sum((B.N[i][j][y] * d[i] * d[j] * _phase(n * (B.h[i] - B.h[j])) for i in range(B.r) for j in range(B.r)
                  if B.N[i][j][y]), acb(0)) / total
        if not (nu - 1).abs_upper() < arb("1e-20"):
            return False
    return True


def _simple_and_unpointed(D):
    return D.invertible() == [0] and all(len(D.generated([a])) == D.r for a in range(1, D.r))


def odd_level(D):
    k = 2 * D.r - 1
    if k < 3 or not _simple_and_unpointed(D):
        return None
    for x in range(1, D.r):
        if not _trivalent(D, x, k):
            continue
        Z, times = _ladder(D, x, D.r - 1)
        s = [_single(z) for z in Z]
        # f^(2a), 0 <= 2a <= k: Z_a, a <= (k-1)/2 = r - 1, all simple and different; X Z_{r-1} = Z_{r-1} + Z_{r-2} truncated: f^(k+1) = 0
        if None not in s and len(set(s)) == D.r and [a - b for a, b in zip(times(Z[-1]), Z[-1])] == Z[-2]:
            return {"type": "odd", "k": k, "X": x}
    return None


def d_type(D):
    m = D.r - 2
    k = 4 * m
    if m < 3 or not _simple_and_unpointed(D):
        return None
    for x in range(1, D.r):
        if not _trivalent(D, x, k):
            continue
        Z, times = _ladder(D, x, 2 * m)
        s = [_single(z) for z in Z[:m]]
        if None in s or len(set(s)) != m:
            continue
        rest = [i for i in range(D.r) if i not in s]
        if (Z[m] == [int(i in rest) for i in range(D.r)] and all(Z[2 * m - a] == Z[a] for a in range(m))
                and times(Z[2 * m]) == Z[2 * m - 1]):
            return {"type": "D", "k": k, "X": x}
    return None


def fermion(D):
    """The invertible object f of twist -1 with f f = 1, when 1 and f are the only invertible objects of its centralizer's centre."""
    fs = [f for f in D.invertible() if f and D.dual[f] == f and D.h[f] == F(1, 2)]
    return fs


def even_level(D):
    for x in range(1, D.r):
        K = D.generated([x])
        k = 2 * (len(K) - 1)
        if k % 4 != 2 or len(K) == D.r:
            continue
        sub = restrict(D, K, c=0)
        if not _trivalent(sub, K.index(x), k, big=(D, x)):
            continue
        Z, times = _ladder(sub, K.index(x), k // 2)
        s = [_single(z) for z in Z]
        if None in s or len(set(s)) != len(K) or times(Z[-1]) != Z[-2]:
            continue
        f = K[s[-1]]
        if f in fermion(D) and D.centralizer(K) == tuple(sorted((0, f))):
            return {"type": "even", "k": k, "X": x, "fermion": f, "c": str(D.c)}
    return None


def pointed(D):
    return {"type": "pointed"} if len(D.invertible()) == D.r else None


def ising(D):
    if D.r == 3 and len(D.invertible()) == 2:
        s = next(i for i in range(3) if i not in D.invertible())
        if D.N[s][s] == [int(i != s) for i in range(3)]:
            return {"type": "ising", "sigma": s}
    return None


def isomorphisms(N1, N2):
    """The bijections p (with p[0] = 0) that carry the fusion rules N1 to N2 (backtracking on row invariants)."""
    r = len(N1)

    def inv(N, a):
        return (sorted(sum(row) for row in N[a]), sorted(x for row in N[a] for x in row), N[a][a][a], sum(N[b][b][a] for b in range(r)))
    I1, I2 = [inv(N1, a) for a in range(r)], [inv(N2, a) for a in range(r)]

    def rec(p):
        a = len(p)
        if a == r:
            yield list(p)
            return
        for y in range(r):
            if y in p or I1[a] != I2[y] or (a == 0) != (y == 0):
                continue
            q = p + [y]
            if all(N1[i][j][l] == N2[q[i]][q[j]][q[l]] for i in range(a + 1) for j in range(a + 1) for l in range(a + 1)
                   if a in (i, j, l)):
                yield from rec(q)
    if sorted(map(repr, I1)) == sorted(map(repr, I2)):
        yield from rec([])


@functools.lru_cache(maxsize=None)
def model(key, adjoint=False):
    """(fusion rules, labels) of the affine VOA `key` (for instance "C3,2") from the Kac-Peterson matrix (the unique integers in
    the balls of Verlinde's formula); adjoint: the subring of the weights in the root lattice."""
    from . import partner
    cat = partner.block_data(key, kac_peterson=True)
    V = partner.verlinde(cat["S"])
    N = [[[int(x) for x in row] for row in V[a]] for a in range(len(V))]
    labels = [tuple(l) for l in cat["labels"]]
    zero = labels.index((0,) * len(labels[0]))
    order = [zero] + [i for i in range(len(labels)) if i != zero]
    if adjoint:                                              # sl_3: triality 0
        order = [i for i in order if (labels[i][0] + 2 * labels[i][1]) % 3 == 0]
    return [[[N[a][b][c] for c in order] for b in order] for a in order], [labels[i] for i in order]


def braiding_eigenvalues(D, x):
    """The eigenvalues of c_{X,X} on the simple summands of X x X (multiplicity-free): c^2 = theta_Y / theta_X^2 on Y, the value on
    the unit is nu_2(X) / theta_X, and sum_Y c_Y d_Y = theta_X d_X.  Returns the sign choices that satisfy the last equation, as
    lists [(Y, exponent)] with c_Y = exp(2 pi i exponent); one choice means that the datum determines c_{X,X}."""
    from flint import acb, arb
    ys = D.product(x, x)
    if any(D.N[x][x][y] != 1 for y in ys) or ys[0] != 0:
        return []
    d = D.dimensions()
    total = sum((t * t for t in d), arb(0))
    nu = sum((D.N[i][j][x] * d[i] * d[j] * _phase(2 * (D.h[i] - D.h[j])) for i in range(D.r) for j in range(D.r)
              if D.N[i][j][x]), acb(0)) / total
    sign = 0 if (nu - 1).abs_upper() < arb("1e-20") else F(1, 2) if (nu + 1).abs_upper() < arb("1e-20") else None
    if sign is None:
        return []
    out = []
    for signs in itertools.product((F(0), F(1, 2)), repeat=len(ys) - 1):
        e = [(-D.h[x] + sign) % 1] + [(D.h[y] / 2 - D.h[x] + s) % 1 for y, s in zip(ys[1:], signs)]
        t = sum((_phase(a) * d[y] for a, y in zip(e, ys)), acb(0)) - _phase(D.h[x]) * d[x]
        if t.contains(0):
            out.append(list(zip(ys, e)))
    return out


def symplectic(D, k):
    N, labels = model(f"C3,{k}")
    if len(N) != D.r:
        return None
    v = labels.index((1, 0, 0))
    for p in isomorphisms(N, D.N):
        ev = braiding_eigenvalues(D, p[v])
        if len(ev) == 1:
            return {"type": f"C(3, {k})", "X": p[v], "eigenvalues": [str(e) for _, e in ev[0]]}
    return None


def symplectic_adjoint(D):
    if 2 * D.r != len(model("C3,3")[0]):
        return None
    for h in (F(1, 4), F(3, 4)):
        r = 2 * D.r
        N = [[[D.N[a // 2][b // 2][c // 2] * ((a + b + c) % 2 == 0) for c in range(r)] for b in range(r)] for a in range(r)]
        E = Datum(N, [D.h[a // 2] + (a % 2) * h for a in range(r)], D.c + 4 * h)
        res = symplectic(E, 3)
        if res:
            return {"type": "C(3, 3)ad", "semion": str(h), "product": res}
    return None


def g2(D):
    for k in (3, 4):
        N, labels = model(f"G2,{k}")
        if len(N) != D.r:
            continue
        dims = {labels.index(l): l for l in labels}
        for p in isomorphisms(N, D.N):
            for v, lab in dims.items():
                if sorted(lab) == [0, 1] and N[v][v][v] == 1 and sum(N[v][v]) == 4:             # the 7-dimensional module
                    ev = braiding_eigenvalues(D, p[v])
                    if len(ev) == 1:
                        return {"type": f"G2, {k}", "X": p[v], "eigenvalues": [str(e) for _, e in ev[0]]}
    return None


def psu3_7(D):
    N, _ = model("A2,7", adjoint=True)
    if len(N) != D.r or next(isomorphisms(N, D.N), None) is None:
        return None
    if sorted(D.h) == sorted(-h % 1 for h in D.h):
        return None                                          # the two braidings are not told apart by the spins
    return {"type": "PSU(3)_7"}


TYPES = (pointed, ising, odd_level, d_type, even_level, symplectic_adjoint, g2,
         psu3_7)


def identify_factor(D):
    for t in TYPES:
        r = t(D)
        if r:
            return r
    return None


@functools.lru_cache(maxsize=None)
def certificate(atlas_id):
    from flint import ctx
    old, ctx.prec = ctx.prec, 192
    try:
        return _certificate(atlas_id)
    finally:
        ctx.prec = old


def _certificate(atlas_id):
    D = _record(atlas_id)
    fs = factors(D)
    out = []
    for f in fs:
        r = identify_factor(D if len(f) == D.r else restrict(D, f, c=None))
        out.append({"objects": f, **(r or {"type": None})})
    return {"atlas_id": atlas_id, "factors": out, "ok": all(f["type"] for f in out)}
