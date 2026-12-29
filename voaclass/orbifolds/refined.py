"""Characters of integrable modules of an affine Lie algebra refined by the Cartan subalgebra, exactly.

Let g be a simple Lie algebra with Cartan subalgebra t, L(lambda) the integrable highest-weight module of level k of
the affine algebra g^ and f an integral linear form on the weight lattice (weights are written in Dynkin labels,
mu = sum mu_i omega_i, and f . mu = sum f_i mu_i).  This module computes

    ch_f L(lambda)(q, y) = Tr_{L(lambda)} q^(L_0 - h_lambda) y^(f . mu)
                         = sum_{t >= 0} q^t sum_e m(t, e) y^e

with m(t, e) the number of states of grade t whose weight mu has f . mu = e.

The method.  By the Weyl-Kac character formula (Kac, Infinite dimensional Lie algebras, Theorem 10.4)

    ch L(lambda) = N_lambda / N_0,      N_lambda = sum_x eps(x) q^((|x|^2 - |lambda + rho|^2) / 2m) e^(x - rho),

where m = k + h^vee, x runs over the orbit of lambda + rho under the affine Weyl group W |x m Q^vee (the points
w(lambda + rho) + m gamma, gamma in the coroot lattice, with eps = det w), and N_0 is the same sum for lambda = 0,
k = 0 (it equals the product over the positive affine roots).  The specialization e^mu -> y^(f . mu) of N_lambda and of
N_0 vanishes when f is zero on a root.  Let Delta_l be the roots with f . alpha = 0 and W_l their Weyl group.  The orbit
is a union of free W_l-orbits, each with one point x' that is strictly dominant for Delta_l, and by Weyl's dimension
formula for the Levi subalgebra

    sum_{u in W_l} eps(u) e^(u x') / (e^(rho_l) prod_{alpha in Delta_l^+} (1 - e^(-alpha)))   ->   d_l(x') y^(f . x'),
    d_l(x') = prod_{alpha in Delta_l^+} (x', alpha^vee) / (rho_l, alpha^vee).

Dividing numerator and denominator by the Weyl denominator of Delta_l therefore gives

    ch_f L(lambda) = A_lambda / A_0,
    A_lambda(q, y) = sum_{x' dominant for Delta_l} eps(x') d_l(x') q^((|x'|^2 - |lambda + rho|^2) / 2m)
                                                                    y^(f . (x' - rho)),

a quotient of two sparse series (for f = 0 this is the Kac-Peterson formula of voaclass.affine).  The quotient is
taken in Z((z)) after the substitution q = z^B, y = z: a term q^t y^e becomes z^(t B + e).  With E a bound on |e| over
the weights of grade <= N of L(lambda) and E_0 the largest |e| in A_0 up to grade N, B > 2 E + E_0 makes the truncation
at grade N exact (the neglected terms have z-exponents above those that are read) and the result decodable
(|e| <= E < B / 2).  The bound E comes from |mu|^2 <= |lambda|^2 + 2 k t for a weight mu of grade t (Kac, Prop. 11.4).

Several forms f_1, ..., f_s (for instance all Dynkin labels: the full weight multiplicities) are packed into one by
f = sum_i c_i f_i with radices c_i that keep the pairings apart.

Everything is exact integer arithmetic (FLINT polynomials); the multiplicities are checked to be non-negative.

    lie(series, n)                                  root data in Dynkin coordinates, the Weyl group
    cartan_element(series, n, s, order)             h with (h, alpha_j) = s_j / order: ((h, omega_i))_i and |h|^2
    Encoded                                         a series in q and y as one polynomial in z
    Sparse                                          the same character for the evaluation of single coefficients
    affine_encoded(series, n, k, lam, f, N, B)      ch_f L(lambda) through q^N as an Encoded
    projected_character(series, n, k, lam, f, N)    [{e: multiplicity}] for the grades 0..N
    weight_multiplicities(series, n, k, lam, N)     [{weight (Dynkin labels): multiplicity}] for the grades 0..N
    weight_character(series, n, k, lam, N)          the same as an object with single multiplicities `mult(t, mu)`
    denominator_terms(series, n, N)                 the affine Weyl-Kac denominator (Macdonald's identity), sparse
"""
import math
from fractions import Fraction as F
from functools import lru_cache

import flint
import numpy as np

from .. import affine

_EXCEPTIONAL = ("G2", "F4", "E6", "E7", "E8")
MAX_WEYL = 60000


def parse(key):
    """'G2,3' -> ('G2', None, 3), 'A1,24' -> ('A', 1, 24): the simple Lie algebra and the level of an affine block."""
    name, k = key.replace(" ", "").split(",")
    if name in _EXCEPTIONAL:
        return name, None, int(k)
    return name[0], int(name[1:]), int(k)


class Lie:
    """Root data of a simple Lie algebra in Dynkin coordinates (a weight is the tuple of its pairings with the simple
    coroots), from the exact data of voaclass.affine (long roots of norm 2)."""

    def __init__(self, series, n):
        rd = affine.root_data(series, n)
        self.rd, self.rank, self.h_dual = rd, rd.rank, rd.h_dual
        r, g = rd.rank, rd.gram
        cart = [[2 * g[i][j] / g[j][j] for j in range(r)] for i in range(r)]
        assert all(x.denominator == 1 for row in cart for x in row)
        #: cartan[i][j] = <alpha_i, alpha_j^vee>, the j-th Dynkin label of the simple root alpha_i
        self.cartan = np.array([[int(x) for x in row] for row in cart], dtype=np.int64)
        #: the positive roots in Dynkin coordinates
        self.pos = np.array(rd.pos_roots, dtype=np.int64).reshape(-1, r) @ self.cartan
        cv = []
        for b in rd.pos_roots:
            nb = rd.inner(b, b)
            row = [b[j] * g[j][j] / nb for j in range(r)]
            assert all(x.denominator == 1 for x in row)
            cv.append([int(x) for x in row])
        #: coforms[a] . x = (x, alpha_a^vee) for the positive root alpha_a and a weight x in Dynkin coordinates
        self.coforms = np.array(cv, dtype=np.int64).reshape(-1, r)
        #: coroots[i] = alpha_i^vee = 2 alpha_i / (alpha_i, alpha_i) as a weight (the generators of m Q^vee / m)
        cor = [[2 * cart[i][j] / g[i][i] for j in range(r)] for i in range(r)]
        assert all(x.denominator == 1 for row in cor for x in row)
        self.coroots = np.array([[int(x) for x in row] for row in cor], dtype=np.int64)
        #: form[i][k] = (omega_i, omega_k) as Fractions; formI = scale * form with integer entries
        self.form = [[rd.fund_weights[i][k] * g[k][k] / 2 for k in range(r)] for i in range(r)]
        self.scale = math.lcm(*[x.denominator for row in self.form for x in row])
        self.formI = np.array([[int(x * self.scale) for x in row] for row in self.form], dtype=np.int64)
        self._weyl = None

    def norm(self, x):
        """(x, x) of a weight in Dynkin coordinates (a Fraction)."""
        return sum(F(x[i]) * self.form[i][k] * x[k] for i in range(self.rank) for k in range(self.rank))

    def coform_norm(self, f):
        """|H|^2 for the element H of the Cartan subalgebra with (H, omega_i) = f_i, i.e. H = sum f_i alpha_i^vee."""
        g, r = self.rd.gram, self.rank
        return sum(F(f[i]) * f[j] * 4 * g[i][j] / (g[i][i] * g[j][j]) for i in range(r) for j in range(r))

    def weyl_group(self):
        """(M, sign): the Weyl group as integer matrices acting on row vectors of Dynkin coordinates (x -> x @ M[w])
        and the determinants."""
        if self._weyl is None:
            r = self.rank
            gens = []
            for i in range(r):
                M = np.eye(r, dtype=np.int64)
                M[i, :] -= self.cartan[i]                     # x -> x - x_i alpha_i
                gens.append(M)
            ident = np.eye(r, dtype=np.int64)
            seen = {ident.tobytes(): (ident, 1)}
            frontier = [(ident, 1)]
            while frontier:
                nxt = []
                for M, s in frontier:
                    for g in gens:
                        X = M @ g
                        key = X.tobytes()
                        if key not in seen:
                            seen[key] = (X, -s)
                            nxt.append((X, -s))
                            if len(seen) > MAX_WEYL:
                                raise NotImplementedError("Weyl group too large for the refined characters")
                frontier = nxt
            self._weyl = (np.stack([M for M, _ in seen.values()]),
                          np.array([s for _, s in seen.values()], dtype=np.int64))
        return self._weyl


@lru_cache(maxsize=None)
def lie(series, n):
    """The root data of the simple Lie algebra (series, n) in Dynkin coordinates (cached)."""
    return Lie(series, n)


def cartan_element(series, n, s, order):
    """The element h of the Cartan subalgebra with (h, alpha_j) = s_j / order on the simple roots, i.e.
    h = sum_j (s_j / order) omega_j^vee: returns (((h, omega_i))_i, (h, h)) as Fractions."""
    L = lie(series, n)
    rd, r = L.rd, L.rank
    if len(s) != r:
        raise ValueError(f"{rd.name}: {r} labels needed for an element of the Cartan subalgebra")
    # (omega_j^vee, omega_i) is the coefficient of alpha_j in omega_i, and
    # (omega_i^vee, omega_j^vee) = 2 (omega_j^vee, omega_i) / (alpha_i, alpha_i)
    hw = tuple(sum(F(s[j], order) * rd.fund_weights[i][j] for j in range(r)) for i in range(r))
    h2 = sum(F(s[i] * s[j], order * order) * 2 * rd.fund_weights[i][j] / rd.gram[i][i]
             for i in range(r) for j in range(r))
    return hw, h2


def pairing(series, n, s1, order1, s2, order2):
    """(h_1, h_2) for (h_i, alpha_j) = s_i,j / order_i."""
    rd = lie(series, n).rd
    r = rd.rank
    return sum(F(s1[i] * s2[j], order1 * order2) * 2 * rd.fund_weights[i][j] / rd.gram[i][i]
               for i in range(r) for j in range(r))


def _isqrt_ceil(x):
    """the smallest integer >= sqrt(x) for a non-negative rational x"""
    x = F(x)
    v = math.isqrt(x.numerator // x.denominator)
    while F(v * v) < x:
        v += 1
    return v


def weight_bound(series, n, k, f, N, lam=None):
    """E with |f . mu| <= E for every weight mu of grade <= N of the level-k modules (of L(lam) when lam is given):
    |f . mu| <= |H| |mu| and |mu|^2 <= |lambda|^2 + 2 k N (Kac, Prop. 11.4)."""
    L = lie(series, n)
    labels = [tuple(lam)] if lam is not None else affine.level_weights(L.rd, k)
    top = max(L.norm(l) for l in labels)
    return _isqrt_ceil(L.coform_norm(f) * (top + 2 * k * N))


# ---------------------------------------------------------------------------
# the sparse sums A_lambda
# ---------------------------------------------------------------------------

def _orbit_points(L, lam, m, N):
    """The points x = lambda + rho + m gamma, gamma in Q^vee, with (|x|^2 - |lambda + rho|^2) / 2m <= N: (X, grade)."""
    r = L.rank
    lr = np.array([int(a) + 1 for a in lam], dtype=np.int64)
    S = L.scale
    E0 = int(lr @ L.formI @ lr)
    bound = E0 + 2 * m * N * S
    Cv = L.coroots
    # x = m (c + v) Cv with v = lr Cv^-1 / m; |x|^2 = m^2 (c + v) Q (c + v)^T
    Q = (Cv @ L.formI @ Cv.T).astype(float) / S
    v = np.linalg.solve(Cv.T.astype(float), lr.astype(float)) / m
    Qi = np.linalg.inv(Q)
    R2 = bound / S / (m * m)
    rng = []
    for i in range(r):
        rad = math.sqrt(R2 * Qi[i, i]) + 1e-9
        rng.append(np.arange(math.ceil(-v[i] - rad), math.floor(-v[i] + rad) + 1, dtype=np.int64))
    Xs, gs = [], []
    rest = np.array(np.meshgrid(*rng[1:], indexing="ij"), dtype=np.int64).reshape(r - 1, -1).T \
        if r > 1 else np.zeros((1, 0), dtype=np.int64)
    for c0 in rng[0]:
        C = np.concatenate([np.full((rest.shape[0], 1), c0, dtype=np.int64), rest], axis=1)
        X = lr + m * (C @ Cv)
        nx = np.einsum("pi,ij,pj->p", X, L.formI, X)
        keep = nx <= bound
        if keep.any():
            d = nx[keep] - E0
            assert not (d % (2 * m * S)).any() and (d >= 0).all()
            Xs.append(X[keep])
            gs.append(d // (2 * m * S))
    if not Xs:
        return np.zeros((0, r), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(Xs), np.concatenate(gs)


def _orbit_terms(series, n, lam, m, f, N):
    """The terms of A_lambda through q^N: arrays (grade, e, coefficient) with e = f . (x' - rho) over the points x' of
    the orbit of lambda + rho under W |x m Q^vee that are strictly dominant for the roots killed by f, and
    coefficient = eps(x') d_l(x') (Python integers when they could leave the 64-bit range)."""
    L = lie(series, n)
    f = np.array([int(x) for x in f], dtype=np.int64)
    X0, g0 = _orbit_points(L, lam, m, N)
    W, sgn = L.weyl_group()
    a = L.pos @ f
    levi = np.flatnonzero(a == 0)
    X = np.einsum("pi,wij->pwj", X0, W)                                # all points of the orbit
    grade = np.broadcast_to(g0[:, None], X.shape[:2])
    sign = np.broadcast_to(sgn[None, :], X.shape[:2])
    if len(levi):
        pair = X @ L.coforms[levi].T                                   # (x, alpha^vee), alpha in Delta_l^+
        keep = np.all(pair > 0, axis=2)
        pair = pair[keep]
        rho_l = L.pos[levi].sum(axis=0)                                # 2 rho_l
        den = 1
        for row in L.coforms[levi]:
            v = int(row @ rho_l)
            assert v > 0 and v % 2 == 0
            den *= v // 2
        if len(pair) and len(levi) * math.log2(float(np.abs(pair).max()) + 1) < 62:
            num = np.prod(pair, axis=1)
            assert not (num % den).any()
            coef = (num // den) * sign[keep]
        else:
            coef = np.empty(len(pair), dtype=object)
            for i, (row, s) in enumerate(zip(pair.tolist(), sign[keep].tolist())):
                p = 1
                for x in row:
                    p *= x
                assert p % den == 0
                coef[i] = s * (p // den)
    else:
        keep = np.ones(X.shape[:2], dtype=bool)
        coef = sign[keep].astype(np.int64)
    e = X[keep] @ f - int(f.sum())
    return grade[keep], e, coef


def _poly(exponents, coef):
    """the FLINT polynomial sum coef_i z^exponents_i (exponents >= 0)"""
    if len(exponents) == 0:
        return flint.fmpz_poly([0])
    size = int(exponents.max()) + 1
    if coef.dtype != object and float(np.abs(coef).astype(np.float64).sum()) < 2.0 ** 62:
        dense = np.zeros(size, dtype=np.int64)
        np.add.at(dense, exponents, coef)
        return flint.fmpz_poly(dense.tolist())
    dense = [0] * size
    for k, c in zip(exponents.tolist(), coef.tolist()):
        dense[k] += int(c)
    return flint.fmpz_poly(dense)


def _inverse(p, prec):
    """1 / p mod z^prec for a polynomial with constant term 1 (Newton iteration)."""
    assert p[0] == 1
    g = flint.fmpz_poly([1])
    two = flint.fmpz_poly([2])
    k = 1
    while k < prec:
        k = min(2 * k, prec)
        g = (g * (two - (p.truncate(k) * g).truncate(k))).truncate(k)
    return g


_DENOMINATORS = {}


def _denominator(series, n, f, N, B, prec):
    """(1 / D mod z^prec, s, u) with A_0(z^B, z) = u z^(-s) D(z), D(0) = 1, and the largest |e| in A_0 up to grade N."""
    key = (series, n, tuple(f), N, B)
    got = _DENOMINATORS.get(key)
    if got is None or got[0] < prec:
        L = lie(series, n)
        g, e, c = _orbit_terms(series, n, (0,) * L.rank, L.h_dual, f, N)
        raw = g * B + e
        s = -int(raw.min())
        D = _poly(raw + s, c)
        u = int(D[0])
        if u not in (1, -1):
            raise ArithmeticError("the Weyl-Kac denominator does not start with a unit")
        if len(_DENOMINATORS) > 64:
            _DENOMINATORS.clear()
        got = (prec, _inverse(u * D.truncate(prec), prec), s, u, int(np.abs(e).max()))
        _DENOMINATORS[key] = got
    return got[1].truncate(prec), got[2], got[3], got[4]


@lru_cache(maxsize=None)
def denominator_bound(series, n, f, N):
    """The largest |e| among the terms q^t y^e, t <= N, of the specialized denominator A_0."""
    L = lie(series, n)
    _, e, _ = _orbit_terms(series, n, (0,) * L.rank, L.h_dual, tuple(f), N)
    return int(np.abs(e).max())


def min_base(series, n, k, f, N):
    """The smallest base B that `affine_encoded` accepts for the level-k modules: 2 E + E_0 + 1."""
    return 2 * weight_bound(series, n, k, f, N) + denominator_bound(series, n, tuple(f), N) + 1


# ---------------------------------------------------------------------------
# series in q and y as polynomials in z
# ---------------------------------------------------------------------------

class Encoded:
    """A series sum_{t <= N} q^t sum_{|e| <= E} c(t, e) y^e stored as the polynomial sum c(t, e) z^(t B + e + off),
    with 2 E < B and off >= E.  Products are products of polynomials as long as the bounds E add up to less than
    B / 2 (then the terms of grade > N of a product lie above the exponents kept)."""
    __slots__ = ("poly", "B", "off", "N", "E")

    def __init__(self, poly, B, off, N, E):
        if 2 * E >= B or off < E:
            raise ValueError("the base does not separate the grades")
        self.poly, self.B, self.off, self.N, self.E = poly, B, off, N, E

    @classmethod
    def from_series(cls, coefficients, B, N):
        """The series sum_t a_t q^t (no y)."""
        dense = [0] * (N * B + 1)
        for t, a in enumerate(coefficients[:N + 1]):
            dense[t * B] = int(a)
        return cls(flint.fmpz_poly(dense), B, 0, N, 0)

    def __mul__(self, other):
        if self.B != other.B or self.N != other.N:
            raise ValueError("different encodings")
        E, off = self.E + other.E, self.off + other.off
        return Encoded((self.poly * other.poly).truncate(off + self.N * self.B + E + 1), self.B, off, self.N, E)

    def shifted(self, grades):
        """q^grades times the series (terms above q^N dropped)."""
        p = self.poly.left_shift(grades * self.B).truncate(self.off + self.N * self.B + self.E + 1)
        return Encoded(p, self.B, self.off, self.N, self.E)

    def __add__(self, other):
        if self.B != other.B or self.N != other.N:
            raise ValueError("different encodings")
        off, E = max(self.off, other.off), max(self.E, other.E)
        return Encoded(self.poly.left_shift(off - self.off) + other.poly.left_shift(off - other.off),
                       self.B, off, self.N, E)

    def coefficient(self, t, e):
        """c(t, e)."""
        if not 0 <= t <= self.N or abs(e) > self.E:
            return 0
        return int(self.poly[t * self.B + e + self.off])

    def levels(self):
        """[{e: c(t, e)}] for t = 0..N."""
        co = self.poly.coeffs()
        E, B, off = self.E, self.B, self.off
        out = []
        for t in range(self.N + 1):
            lo = t * B + off - E
            out.append({e: int(c) for e, c in zip(range(-E, E + 1), co[lo:lo + 2 * E + 1]) if c})
        return out


def _quotient(series, n, k, lam, f, N, B):
    """The data of ch_f L(lambda) = A_lambda / A_0 in the variable z: (exponents, coefficients, inverse, u, off, E,
    prec, B) with  sum m(t, e) z^(t B + e + off) = u * (sum_i coefficients_i z^exponents_i) * inverse  mod z^prec."""
    L = lie(series, n)
    f = tuple(int(x) for x in f)
    lam = tuple(int(x) for x in lam)
    if len(f) != L.rank or len(lam) != L.rank:
        raise ValueError("wrong number of labels")
    E = weight_bound(series, n, k, f, N)
    E0 = denominator_bound(series, n, f, N)
    if B is None:
        B = 2 * E + E0 + 1
    if B <= 2 * E + E0:
        raise ValueError("the base is too small for an exact truncation")
    g, e, c = _orbit_terms(series, n, lam, k + L.h_dual, f, N)
    raw = g * B + e
    s0 = 0
    if any(x != 0 for x in f):
        a = L.pos @ np.array(f, dtype=np.int64)
        s0 = int(a[a > 0].sum())                       # the denominator starts at z^(-s0)
    offA = max(-int(raw.min()), s0 + E)
    prec = offA - s0 + N * B + E + 1
    inv, s, u, _ = _denominator(series, n, f, N, B, prec)
    assert s == s0
    return raw + offA, c, inv, u, offA - s, E, prec, B


def affine_encoded(series, n, k, lam, f, N, B=None, check=True):
    """ch_f L(lambda) = sum_{t <= N} q^t sum_e m(t, e) y^e for the level-k module L(lambda) of the affine algebra of
    (series, n), as an Encoded with base B (default: the smallest admissible one).  m(t, e) is the number of states of
    grade t with f . mu = e; see the module docstring for the formula (Weyl-Kac, divided by the Weyl denominator of
    the roots killed by f)."""
    ks, c, inv, u, off, E, prec, B = _quotient(series, n, k, lam, f, N, B)
    q = (_poly(ks, c).truncate(prec) * inv).truncate(prec)
    if u < 0:
        q = -q
    out = Encoded(q, B, off, N, E)
    if check:
        if min(q.coeffs()) < 0:
            raise ArithmeticError("a negative multiplicity: the Weyl-Kac sum did not cancel")
        if int(q[out.off + sum(a * b for a, b in zip(f, lam))]) < 1:
            raise ArithmeticError("the highest-weight vector is missing")
    return out


class Sparse:
    """ch_f L(lambda) through q^N for the evaluation of single coefficients: `coefficient(t, e)` is m(t, e), computed
    as the sum over the terms of A_lambda of a coefficient of 1 / A_0 (no product of polynomials)."""

    def __init__(self, series, n, k, lam, f, N, B=None):
        ks, c, self.inv, self.u, self.off, self.E, self.prec, self.B = _quotient(series, n, k, lam, f, N, B)
        terms = {}
        for x, y in zip(ks.tolist(), c.tolist()):
            terms[x] = terms.get(x, 0) + int(y)
        self.terms = sorted((x, y) for x, y in terms.items() if y)
        self.N = N

    def coefficient(self, t, e):
        if not 0 <= t <= self.N or abs(e) > self.E:
            return 0
        pos = t * self.B + e + self.off
        inv = self.inv
        tot = 0
        for x, y in self.terms:
            if x > pos:
                break
            tot += y * int(inv[pos - x])
        if tot * self.u < 0:
            raise ArithmeticError("a negative multiplicity: the Weyl-Kac sum did not cancel")
        return tot * self.u


def projected_character(series, n, k, lam, f, N):
    """[{e: multiplicity}] for the grades 0..N of the level-k module L(lambda): the number of states whose weight mu
    (Dynkin labels) has f . mu = e."""
    if not any(f):
        ser = affine.wzw_qseries(series, n, tuple(lam), k, N)
        return [{0: int(x)} if x else {} for x in ser]
    return affine_encoded(series, n, k, lam, f, N).levels()


@lru_cache(maxsize=None)
def weight_packing(series, n, k, N):
    """(f, radices, bounds): the form f = sum_i radices_i (Dynkin label i) that keeps all Dynkin labels of the weights
    of grade <= N of the level-k modules apart: |mu_i| <= bounds_i and radices_i = prod_{j > i} (2 bounds_j + 1)."""
    L = lie(series, n)
    r = L.rank
    unit = [tuple(int(i == j) for j in range(r)) for i in range(r)]
    bounds = [max(weight_bound(series, n, k, u, N), int(np.abs(L.pos[:, i]).max())) for i, u in enumerate(unit)]
    radices = [1] * r
    for i in range(r - 2, -1, -1):
        radices[i] = radices[i + 1] * (2 * bounds[i + 1] + 1)
    if radices[0] * (2 * bounds[0] + 1) > 2 ** 40:
        raise NotImplementedError("too many weights to pack into one exponent (use a projection)")
    return tuple(radices), tuple(radices), tuple(bounds)


def unpack(e, radices, bounds):
    """The Dynkin labels (mu_i) with sum radices_i mu_i = e and |mu_i| <= bounds_i."""
    mu = []
    for c, b in zip(radices, bounds):
        x = (e + b * c + (c - 1) // 2) // c - b if c > 1 else e
        # nearest multiple: e = x c + remainder with |remainder| <= (c - 1) / 2
        mu.append(x)
        e -= x * c
    assert e == 0
    return tuple(mu)


class WeightCharacter:
    """The character of a module through q^N refined by all Dynkin labels: `mult(t, mu)` is the dimension of the
    weight space mu (Dynkin labels) of grade t, `levels()` the list of {mu: dimension} for t = 0..N."""

    def __init__(self, encoded, radices, bounds):
        self.encoded, self.radices, self.bounds = encoded, radices, bounds

    def mult(self, t, mu):
        if any(abs(x) > b for x, b in zip(mu, self.bounds)):
            return 0
        return self.encoded.coefficient(t, sum(c * x for c, x in zip(self.radices, mu)))

    def levels(self):
        return [{unpack(e, self.radices, self.bounds): c for e, c in d.items()} for d in self.encoded.levels()]


def weight_character(series, n, k, lam, N, sparse=False):
    """The WeightCharacter of the level-k module L(lambda) of the affine algebra of (series, n) through q^N.  With
    sparse=True only `mult` is available, and each multiplicity is computed when asked for (faster when a small part
    of the weight spaces is needed, as for string functions)."""
    f, radices, bounds = weight_packing(series, n, k, N)
    if sparse:
        return WeightCharacter(Sparse(series, n, k, lam, f, N), radices, bounds)
    return WeightCharacter(affine_encoded(series, n, k, lam, f, N), radices, bounds)


def weight_multiplicities(series, n, k, lam, N):
    """[{mu: multiplicity}] for the grades 0..N: the dimensions of the weight spaces of the level-k module L(lambda),
    mu in Dynkin labels."""
    return weight_character(series, n, k, lam, N).levels()


@lru_cache(maxsize=None)
def denominator_terms(series, n, N):
    """The affine Weyl-Kac denominator prod_{alpha > 0} (1 - x^(-alpha)) prod_{m >= 1} [(1 - q^m)^rank
    prod_alpha (1 - q^m x^alpha)] through q^N as {weight nu (Dynkin labels): [(grade, coefficient)]}, from Macdonald's
    identity: the sum over the affine Weyl group of eps(w) x^(w rho^ - rho^)."""
    L = lie(series, n)
    X0, g0 = _orbit_points(L, (0,) * L.rank, L.h_dual, N)
    W, sgn = L.weyl_group()
    X = np.einsum("pi,wij->pwj", X0, W) - 1
    out = {}
    for p in range(X.shape[0]):
        g = int(g0[p])
        for w in range(X.shape[1]):
            out.setdefault(tuple(int(v) for v in X[p, w]), []).append((g, int(sgn[w])))
    return out
