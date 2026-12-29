"""Building blocks: strongly rational vertex operator algebras whose simple modules, conformal weights, characters and
simple currents are known in closed form.

    block(key)      the block of a key (cached):

        "A1,3", "B4,1", "G2,2", "E7,1"   the simple affine vertex operator algebra L_g(k)                  (Affine)
        "M(5,4)"                         the Virasoro minimal model L(c_{p,p'}, 0), p > p' coprime          (Minimal)
        "U1(12)"                         the lattice vertex operator algebra V_L, L = sqrt(2N) Z, key U1(2N) (U1)
        "PF16"                           the parafermion algebra K(sl_2, k) = Com(Heisenberg, L_sl2(k))     (Parafermion)
        "Potts3", "TriPotts3"            L(4/5, 0) + L(4/5, 3) and L(6/7, 0) + L(6/7, 5)                    (Potts)
        "Lattice[[2,1],[1,4]]"           the lattice vertex operator algebra V_L of an even lattice         (Lattice)

Every block has the interface

    key, c                  its name and central charge (a Fraction)
    labels()                the simple modules (hashable labels; the JSON form of a label writes tuples as lists)
    vacuum()                the label of the algebra itself
    h(label)                the lowest conformal weight (a Fraction)
    series(label, n)        [a_0, ..., a_{n-1}], the character being q^(h - c/24) sum_m a_m q^m (exact integers, a_0 > 0)
    act(J, label)           the fusion product J x label for a simple current J (ValueError if J is not one the block knows)

A character is always given relative to the lowest weight of its module.  What is computed and what is quoted is stated
per class: the characters are computed (exact lattice sums); the classification of the simple modules, rationality and the
action of the simple currents are theorems of the literature, named in the docstrings.
"""
import itertools
import json
import math
from fractions import Fraction as F
from functools import lru_cache

import flint

from .. import affine as af


# ---------------------------------------------------------------------------
# truncated power series with integer coefficients (lists of Python ints)
# ---------------------------------------------------------------------------

def mul(a, b, n):
    """The product of two power series modulo q^n (exact, through FLINT's integer polynomials)."""
    p = flint.fmpz_poly([int(x) for x in a[:n]]) * flint.fmpz_poly([int(x) for x in b[:n]])
    out = [int(x) for x in p.coeffs()[:n]]
    return out + [0] * (n - len(out))


@lru_cache(maxsize=None)
def euler(n):
    """prod_{k >= 1} (1 - q^k) modulo q^n (Euler's pentagonal number theorem)."""
    out = [0] * n
    k = 0
    while k * (3 * k - 1) // 2 < n:
        for m in {k * (3 * k - 1) // 2, k * (3 * k + 1) // 2}:
            if m < n:
                out[m] += (-1) ** k
        k += 1
    return tuple(out)


@lru_cache(maxsize=None)
def partitions(d, n):
    """prod_{k >= 1} (1 - q^k)^(-d) modulo q^n: the graded dimension of a Fock space of d free bosons."""
    c = [1] + [0] * (n - 1)
    for k in range(1, n):
        for _ in range(d):
            for m in range(k, n):
                c[m] += c[m - k]
    return tuple(c)


# ---------------------------------------------------------------------------
# the interface
# ---------------------------------------------------------------------------

class Block:
    """A vertex operator algebra with known simple modules and characters; see the module docstring for the interface."""
    key = "?"
    c = F(0)

    def __init__(self):
        self._cache = {}

    def labels(self):
        raise NotImplementedError

    def vacuum(self):
        raise NotImplementedError

    def h(self, lab):
        raise NotImplementedError

    def _series(self, lab, n):
        raise NotImplementedError

    def series(self, lab, n):
        """The first n coefficients of the character of the module `lab`, relative to q^(h - c/24)."""
        got = self._cache.get(lab)
        if got is None or len(got) < n:
            got = [int(x) for x in self._series(lab, n)]
            if len(got) != n or got[0] <= 0:
                raise ArithmeticError(f"{self.key}: bad character of {lab}: {got[:4]}")
            self._cache[lab] = got
        return got[:n]

    def act(self, J, lab):
        raise ValueError(f"{self.key}: no simple-current action is implemented")

    def canonical(self, lab):
        """The label of the module named by `lab` (blocks whose modules have several names override this)."""
        return lab


# ---------------------------------------------------------------------------
# affine vertex operator algebras
# ---------------------------------------------------------------------------

def diagram_automorphisms(family, r):
    """The automorphisms of the extended Dynkin diagram of X_r that correspond to the simple currents of L_g(k): the
    group Z(G) = P^vee / Q^vee of the simply connected group, as permutations sigma of the nodes 0..r (node i goes to
    sigma[i]; node 0 is the affine node, the others in Bourbaki's numbering).  Trivial for G2, F4, E8."""
    ident = list(range(r + 1))
    gens = []
    if family == "A":
        gens.append([(i + 1) % (r + 1) for i in range(r + 1)])
    elif family == "B":
        g = list(ident)
        g[0], g[1] = 1, 0
        gens.append(g)
    elif family == "C":
        gens.append([r - i for i in range(r + 1)])
    elif family == "D":
        v = list(ident)
        v[0], v[1], v[r - 1], v[r] = 1, 0, r, r - 1
        gens.append(v)
        s = list(ident)
        for i in range(2, r - 1):
            s[i] = r - i
        if r % 2 == 0:
            s[0], s[r], s[1], s[r - 1] = r, 0, r - 1, 1
        else:                                   # of order 4: 0 -> r -> 1 -> r-1 -> 0
            s[0], s[r], s[1], s[r - 1] = r, 1, r - 1, 0
        gens.append(s)
    elif family == "E6":
        g = list(ident)
        for a, b in ((1, 6), (6, 0), (0, 1), (3, 5), (5, 2), (2, 3)):
            g[a] = b
        gens.append(g)
    elif family == "E7":
        g = list(ident)
        for a, b in ((0, 7), (7, 0), (1, 6), (6, 1), (3, 5), (5, 3)):
            g[a] = b
        gens.append(g)
    group = {tuple(ident)}
    frontier = [tuple(ident)]
    while frontier:
        nxt = []
        for x in frontier:
            for g in gens:
                y = tuple(g[x[i]] for i in range(r + 1))
                if y not in group:
                    group.add(y)
                    nxt.append(y)
        frontier = nxt
    return [list(x) for x in sorted(group)]


_CHECKED = set()


class Affine(Block):
    """The simple affine vertex operator algebra L_g(k) of a simple Lie algebra g at a positive integral level k; key
    "X_r,k" written "A1,3", "G2,2", ...

    Quoted: L_g(k) is strongly rational and its simple modules are the L_g(k, lambda), lambda a dominant integral weight
    of level <= k (Frenkel-Zhu 1992; C_2-cofiniteness: Zhu 1996, Dong-Li-Mason 2000).  Labels are the Dynkin labels of
    lambda (Bourbaki's numbering), h = (lambda, lambda + 2 rho) / (2 (k + h^vee)), c = k dim g / (k + h^vee).  The simple
    currents are the modules L_g(k, k omega_i) for the nodes i of mark 1; fusion with one of them permutes the Dynkin
    labels extended by lambda_0 = k - (lambda, theta) by an automorphism of the extended Dynkin diagram (Fuchs 1991;
    for the vertex operator algebra: Dong-Li-Mason 1996, Li 1997).  E8 at level 2 has one more simple current, which
    this class does not know.
    Computed: the characters, by the Kac-Peterson lattice sum of voaclass.affine (exact); `_check` verifies that each
    permutation used preserves the extended Cartan matrix.
    """

    def __init__(self, series, rank, k):
        super().__init__()
        self.series_name, self.rank_arg, self.k = series, rank, int(k)
        self.rd = af.root_data(series, rank)
        self.r = self.rd.rank
        self.key = f"{self.rd.name},{self.k}"
        self.c = af.central_charge(self.rd, self.k)
        self._labels = [tuple(x) for x in af.level_weights(self.rd, self.k)]
        self._h = {lab: af.conformal_weight(self.rd, lab, self.k) for lab in self._labels}
        family = series if series in ("A", "B", "C", "D") else self.rd.name
        self._auts = diagram_automorphisms(family, self.r)
        self._check()
        vac = (0,) * self.r
        self._current = {self._apply(s, vac): s for s in self._auts}

    def _check(self):
        """Each permutation of `diagram_automorphisms` preserves the extended Cartan matrix of g (once per g)."""
        if self.rd.name in _CHECKED:
            return
        rd, r = self.rd, self.r
        theta = max(rd.pos_roots, key=sum)
        simple = [tuple(int(i == j) for j in range(r)) for i in range(r)]
        roots = [tuple(-x for x in theta)] + simple
        cartan = [[2 * rd.inner(a, b) / rd.inner(b, b) for b in roots] for a in roots]
        for sigma in self._auts:
            if any(cartan[sigma[i]][sigma[j]] != cartan[i][j] for i in range(r + 1) for j in range(r + 1)):
                raise AssertionError(f"{self.key}: {sigma} is not an automorphism of the extended Dynkin diagram")
        _CHECKED.add(self.rd.name)

    def labels(self):
        return list(self._labels)

    def vacuum(self):
        return (0,) * self.r

    def h(self, lab):
        return self._h[tuple(lab)]

    def _series(self, lab, n):
        return af.wzw_qseries(self.series_name, self.rank_arg, tuple(lab), self.k, n - 1)[:n]

    def _apply(self, sigma, lab):
        ext = [self.k - sum(a * x for a, x in zip(self.rd.comarks, lab))] + list(lab)
        new = [0] * (self.r + 1)
        for i in range(self.r + 1):
            new[sigma[i]] = ext[i]
        return tuple(new[1:])

    def currents(self):
        """The labels of the simple currents (the images of the vacuum under the diagram automorphisms)."""
        return list(self._current)

    def act(self, J, lab):
        sigma = self._current.get(tuple(J))
        if sigma is None:
            raise ValueError(f"{self.key}: {J} is not a simple current")
        return self._apply(sigma, tuple(lab))


# ---------------------------------------------------------------------------
# Virasoro minimal models
# ---------------------------------------------------------------------------

class Minimal(Block):
    """The Virasoro vertex operator algebra L(c, 0), c = 1 - 6 (p - p')^2 / (p p'), p > p' >= 2 coprime; key "M(p,p')"
    (M(4,3) is the Ising model; unitary exactly when p = p' + 1).

    Quoted: L(c, 0) is strongly rational and its simple modules are the L(c, h_{r,s}), 1 <= r <= p' - 1, 1 <= s <= p - 1,
    (r, s) ~ (p' - r, p - s), h_{r,s} = ((p r - p' s)^2 - (p - p')^2) / (4 p p') (Wang 1993); (p' - 1, 1) ~ (1, p - 1)
    is a simple current of order 2 and acts by (r, s) -> (p' - r, s) (the fusion rules of Wang 1993).
    Computed: the characters, from the Feigin-Fuchs / Rocha-Caridi formula
    chi_{r,s} = q^(-c/24) / prod(1 - q^n) * sum_k (q^{a(k)} - q^{b(k)}),
    a(k) = ((2 p p' k + p r - p' s)^2 - (p - p')^2) / (4 p p'), b(k) the same with p r + p' s.
    Labels are the pairs (r, s), stored as the smaller of the two equivalent ones.
    """

    def __init__(self, p, pp):
        super().__init__()
        if not p > pp >= 2 or math.gcd(p, pp) != 1:
            raise ValueError(f"M({p},{pp}): need p > p' >= 2 coprime")
        self.p, self.pp = p, pp
        self.key = f"M({p},{pp})"
        self.c = 1 - F(6 * (p - pp) ** 2, p * pp)
        self._labels = sorted({self.canonical((r, s)) for r in range(1, pp) for s in range(1, p)})

    def canonical(self, lab):
        r, s = lab
        if not (1 <= r < self.pp and 1 <= s < self.p):
            raise ValueError(f"{self.key}: no module {lab}")
        return min((r, s), (self.pp - r, self.p - s))

    def labels(self):
        return list(self._labels)

    def vacuum(self):
        return (1, 1)

    def h(self, lab):
        r, s = self.canonical(lab)
        p, pp = self.p, self.pp
        return F((p * r - pp * s) ** 2 - (p - pp) ** 2, 4 * p * pp)

    def _series(self, lab, n):
        r, s = self.canonical(lab)
        p, pp = self.p, self.pp
        h = self.h((r, s))
        num = [0] * n
        bound = math.isqrt(4 * p * pp * (n + 1)) // (2 * p * pp) + 2
        for k in range(-bound, bound + 1):
            for sign, x in ((1, 2 * p * pp * k + p * r - pp * s), (-1, 2 * p * pp * k + p * r + pp * s)):
                e = F(x * x - (p - pp) ** 2, 4 * p * pp) - h
                if e.denominator != 1:
                    raise ArithmeticError(f"{self.key}: non-integral exponent")
                if 0 <= e < n:
                    num[int(e)] += sign
        return mul(num, partitions(1, n), n)

    def act(self, J, lab):
        J = self.canonical(J)
        if J == (1, 1):
            return self.canonical(lab)
        if J != self.canonical((self.pp - 1, 1)):
            raise ValueError(f"{self.key}: {J} is not a simple current")
        r, s = self.canonical(lab)
        return self.canonical((self.pp - r, s))


# ---------------------------------------------------------------------------
# lattice vertex operator algebras
# ---------------------------------------------------------------------------

class U1(Block):
    """The lattice vertex operator algebra V_L of L = sqrt(2N) Z; key "U1(2N)".

    Quoted: V_L is strongly rational with simple modules V_{L + a / sqrt(2N)}, a mod 2N (Dong 1993; Dong-Li-Mason 2000
    for C_2-cofiniteness); all of them are simple currents, fusion is the addition of a (Dong-Lepowsky 1993).
    Computed: h = a^2 / 4N for the representative |a| <= N, and the character
    sum_{x = a mod 2N} q^(x^2 / 4N) / eta(q).  Labels are the integers a mod 2N.
    """

    def __init__(self, two_N):
        super().__init__()
        if two_N % 2 or two_N <= 0:
            raise ValueError("U1(2N) needs a positive even 2N")
        self.N = int(two_N) // 2
        self.key = f"U1({2 * self.N})"
        self.c = F(1)

    def canonical(self, a):
        return int(a) % (2 * self.N)

    def labels(self):
        return list(range(2 * self.N))

    def vacuum(self):
        return 0

    def _rep(self, a):
        a %= 2 * self.N
        return a if a <= self.N else a - 2 * self.N

    def h(self, a):
        return F(self._rep(a) ** 2, 4 * self.N)

    def _series(self, a, n):
        a0 = self._rep(a)
        num = [0] * n
        bound = math.isqrt(4 * self.N * (n + 1)) // (2 * self.N) + 2
        for m in range(-bound, bound + 1):
            x = a0 + 2 * self.N * m
            e = F(x * x - a0 * a0, 4 * self.N)
            if 0 <= e < n:
                num[int(e)] += 1
        return mul(num, partitions(1, n), n)

    def act(self, J, a):
        return (int(a) + int(J)) % (2 * self.N)


class Lattice(Block):
    """The lattice vertex operator algebra V_L of a positive definite even lattice L given by its Gram matrix; key
    "Lattice[[2,1],[1,4]]" (the Gram matrix in JSON form, without spaces).

    Quoted: V_L is strongly rational and its simple modules are the V_{L + x}, x in L^* / L (Dong 1993).
    Computed: the cosets of L^* / L, h = min_{v in L + x} (v, v) / 2 and the character Theta_{L + x} / eta^rank, by
    enumerating the vectors of L + x in a box that contains the ellipsoid (v, v) / 2 <= h + n (exact rational
    arithmetic; meant for small ranks).  Labels are 0, 1, ..., |L^*/L| - 1 with 0 the class of L; their order beyond
    that has no meaning, and no simple-current action is implemented.
    """

    def __init__(self, gram):
        super().__init__()
        G = [[int(x) for x in row] for row in gram]
        r = len(G)
        if any(len(row) != r for row in G) or any(G[i][j] != G[j][i] for i in range(r) for j in range(r)) \
                or any(G[i][i] % 2 or G[i][i] <= 0 for i in range(r)):
            raise ValueError("the Gram matrix of an even lattice is needed")
        self.G, self.r = G, r
        self.key = "Lattice" + json.dumps(G, separators=(",", ":"))
        self.c = F(r)
        M = flint.fmpq_mat(r, r, [x for row in G for x in row])
        if M.det() <= 0:
            raise ValueError("the lattice is not positive definite")
        Ginv = M.inv()
        self.Ginv = [[F(int(Ginv[i, j].p), int(Ginv[i, j].q)) for j in range(r)] for i in range(r)]
        d = int(M.det().p)
        # L^* = G^-1 Z^r in the coordinates of a basis of L; classes modulo Z^r
        classes = {}
        for v in itertools.product(range(d), repeat=r):
            x = tuple(sum(self.Ginv[i][j] * v[j] for j in range(r)) % 1 for i in range(r))
            classes.setdefault(x, None)
        if len(classes) != d:
            raise ArithmeticError("the discriminant group was not enumerated correctly")
        zero = (F(0),) * r
        self._classes = [zero] + sorted(x for x in classes if x != zero)
        self._shell = {}

    def labels(self):
        return list(range(len(self._classes)))

    def vacuum(self):
        return 0

    def _norms(self, a, top):
        """{(v, v) / 2: number of v in L + x_a} for (v, v) / 2 <= top."""
        x, G, r = self._classes[a], self.G, self.r
        # (v, v) >= |v_i|^2 / (G^-1)_ii for every coordinate i
        ranges = []
        for i in range(r):
            lim = math.isqrt(int(2 * top * self.Ginv[i][i]) + 1) + 1
            ranges.append(range(-lim - 1, lim + 1))
        out = {}
        for nvec in itertools.product(*ranges):
            v = [nvec[i] + x[i] for i in range(r)]
            e = sum(v[i] * G[i][j] * v[j] for i in range(r) for j in range(r)) / 2
            if e <= top:
                out[e] = out.get(e, 0) + 1
        return out

    def h(self, a):
        if a not in self._shell:
            # a coset has a vector sum t_i b_i with |t_i| <= 1/2, of norm <= (sum |b_i|)^2 / 4 <= r sum (b_i, b_i) / 4
            top = F(self.r * sum(row[i] for i, row in enumerate(self.G)), 8)
            self._shell[a] = min(self._norms(a, top))
        return self._shell[a]

    def _series(self, a, n):
        h = self.h(a)
        num = [0] * n
        for e, cnt in self._norms(a, h + n).items():
            d = e - h
            if d.denominator != 1:
                raise ArithmeticError(f"{self.key}: non-integral exponent")
            if d < n:
                num[int(d)] += cnt
        return mul(num, partitions(self.r, n), n)


# ---------------------------------------------------------------------------
# parafermions
# ---------------------------------------------------------------------------

def _theta_difference(mu, K, n):
    """Theta_{mu,K} - Theta_{-mu,K}, Theta_{mu,K} = sum_{x = mu mod 2K} q^(x^2 / 4K) y^x, as
    {q-exponent minus mu^2 / 4K: {power of y: coefficient}} for the exponents below n."""
    out = {}
    bound = math.isqrt(4 * K * (n + 4)) // (2 * K) + 2
    for m in range(-bound, bound + 1):
        for sign, mm in ((1, mu), (-1, -mu)):
            x = 2 * K * m + mm
            e = F(x * x - mu * mu, 4 * K)
            if e.denominator != 1:
                raise ArithmeticError("non-integral exponent in a theta function")
            if 0 <= e < n:
                d = out.setdefault(int(e), {})
                d[x] = d.get(x, 0) + sign
    return out


@lru_cache(maxsize=None)
def su2_refined(k, j2, n):
    """The character of the module L(k, j2) of L_sl2(k) (highest weight j2 = twice the spin) refined by the Cartan
    subalgebra, tr q^(L_0 - c/24) y^(2 J_0) = q^(h - c/24) sum_{i < n} q^i sum_x a_{i,x} y^x, as a tuple of n dicts
    {x: a_{i,x}}.

    Weyl-Kac formula: the character is (Theta_{j2+1,k+2} - Theta_{-j2-1,k+2}) / (Theta_{1,2} - Theta_{-1,2}); the
    division is carried out order by order in q (each order is a Laurent polynomial in y divisible by y - 1/y), and the
    top space is checked to be the (j2 + 1)-dimensional module of sl_2.
    """
    K = k + 2
    num = _theta_difference(j2 + 1, K, n)
    den = _theta_difference(1, 2, n)
    chi = []
    for i in range(n):
        rest = dict(num.get(i, {}))
        for j in range(1, i + 1):
            dj = den.get(j)
            if not dj:
                continue
            for x, v in chi[i - j].items():
                for z, w in dj.items():
                    rest[x + z] = rest.get(x + z, 0) - v * w
        rest = {x: v for x, v in rest.items() if v}
        c = {}
        floor = -(4 * K * (n + 4) + 4 * j2 + 8)
        while rest:                              # divide by y - 1/y from the top
            top = max(rest)
            v = rest.pop(top)
            c[top - 1] = v
            w = rest.get(top - 2, 0) + v
            if w:
                rest[top - 2] = w
            else:
                rest.pop(top - 2, None)
            if top < floor:
                raise ArithmeticError("the refined character is not a Laurent polynomial at some order")
        chi.append(c)
    if chi[0] != {m: 1 for m in range(-j2, j2 + 1, 2)}:
        raise ArithmeticError(f"L_sl2({k}), highest weight {j2}: wrong top space {chi[0]}")
    return tuple(chi)


class Parafermion(Block):
    """The parafermion vertex operator algebra K(sl_2, k), the commutant of the Heisenberg algebra of the Cartan
    subalgebra in L_sl2(k) (k >= 2), c = 2 (k - 1) / (k + 2); key "PFk".

    Quoted: K(sl_2, k) is strongly rational (C_2-cofinite: Arakawa-Lam-Yamada 2014; rational: Dong-Ren 2017) and its
    simple modules are the multiplicity spaces M^{j,m} in
        L(k, j) = sum_{m mod 2k, m = j mod 2} M^{j,m} (x) V_{sqrt(2k) Z + m / sqrt(2k)},        0 <= j <= k,
    with M^{j,m} = M^{k-j,m+k} and no other coincidence: k (k + 1) / 2 modules (Dong-Ren 2017; Ai-Dong-Jiao-Ren 2018).
    The M^{0,2l} form a group Z_k of simple currents with M^{0,2l} x M^{j,m} = M^{j,m+2l} (fusion rules: Dong-Wang
    2016).
    Computed: with the representative |m| <= j, h = j (j + 2) / (4 (k + 2)) - m^2 / 4k and the character is
    prod(1 - q^n) times the coefficient of y^m in the refined character of L(k, j) (`su2_refined`): the power y^m
    comes from the single lattice vector of charge m, whose Fock space contributes q^(m^2 / 4k) / prod(1 - q^n).
    Labels are the pairs (j, m), j = twice the spin, m mod 2k, stored as the smaller of the two equivalent ones.
    """

    def __init__(self, k):
        super().__init__()
        self.k = int(k)
        if self.k < 2:
            raise ValueError("PFk needs k >= 2")
        self.key = f"PF{self.k}"
        self.c = F(2 * (self.k - 1), self.k + 2)
        self._labels = sorted({self.canonical((j, m)) for j in range(self.k + 1) for m in range(2 * self.k)
                               if (m - j) % 2 == 0})
        self._reps = {}

    def canonical(self, lab):
        j, m = lab
        k = self.k
        if not 0 <= j <= k or (m - j) % 2:
            raise ValueError(f"{self.key}: no module {lab}")
        return min((j, m % (2 * k)), (k - j, (m + k) % (2 * k)))

    def _rep(self, lab):
        """A representative (j, m) of the module with |m| <= j, m an integer."""
        lab = self.canonical(lab)
        if lab not in self._reps:
            k = self.k
            j, m = lab
            for a, b in ((j, m), (k - j, m + k)):
                for t in (-2, -1, 0, 1, 2):
                    if abs(b + 2 * k * t) <= a:
                        self._reps[lab] = (a, b + 2 * k * t)
                        return self._reps[lab]
            raise ArithmeticError(f"{self.key}: no representative of {lab}")
        return self._reps[lab]

    def labels(self):
        return list(self._labels)

    def vacuum(self):
        return (0, 0)

    def h(self, lab):
        j, m = self._rep(lab)
        return F(j * (j + 2), 4 * (self.k + 2)) - F(m * m, 4 * self.k)

    def _series(self, lab, n):
        j, m = self._rep(lab)
        ref = su2_refined(self.k, j, n)
        return mul([ref[i].get(m, 0) for i in range(n)], euler(n), n)

    def act(self, J, lab):
        J = self.canonical(J)
        if J[0] == 0:
            shift = J[1]
        elif J[0] == self.k:
            shift = J[1] - self.k
        else:
            raise ValueError(f"{self.key}: {J} is not a simple current")
        j, m = self.canonical(lab)
        return self.canonical((j, m + shift))


# ---------------------------------------------------------------------------
# the three-state Potts algebras
# ---------------------------------------------------------------------------

class Potts(Block):
    """W = L(c, 0) + L(c, h_{p-2,1}), the extension of the minimal model M(p, p - 1) by its simple current of integral
    weight, for p = 6 (c = 4/5, weight 3: the three-state Potts model, key "Potts3") and p = 7 (c = 6/7, weight 5: the
    tricritical three-state Potts model, key "TriPotts3").

    Quoted: W is a simple-current extension, hence a strongly rational vertex operator algebra (see
    voaclass.standard.extension); its simple modules are the orbits {(r, s), (p - 1 - r, s)} of trivial monodromy and
    two modules for each fixed point (Yamauchi 2004): 6 modules for p = 6 and 9 for p = 7.  They form 2 (resp. 3)
    orbits of a group Z_3 of simple currents: the vacuum orbit consists of W and the two halves of the fixed point of
    weight 2/3 (p = 6) resp. 4/3 (p = 7).  This Z_3 structure is an input from the literature and is not derived
    here: in the coset description of the minimal model, W is the mirror of the extension of L_sl2(4) of type D_4,
    which is L_sl3(1) with its three simple currents (Dong-Lin 2015); for p = 6 the modules and fusion rules of W were
    determined directly (Kitazume-Miyamoto-Yamada 2000, Miyamoto 2001).  Its consequences enter the extensions that
    use the currents (0, 1), (0, 2) of this block.
    Computed: the characters, as sums of characters of the minimal model (the two halves of a fixed point have the
    character of the fixed point).  Labels are (a, j): a the Z_3-orbit, j in Z_3 the charge; (a, 0) is an orbit of the
    minimal model and (a, 1), (a, 2) the halves of a fixed point; the current (0, j) sends (a, i) to (a, i + j).
    """

    ORBITS = {6: [(((1, 1), (4, 1)), (1, 3)), (((2, 1), (3, 1)), (2, 3))],
              7: [(((1, 1), (5, 1)), (3, 1)), (((1, 2), (5, 2)), (3, 2)), (((1, 3), (5, 3)), (3, 3))]}

    def __init__(self, p):
        super().__init__()
        if p not in self.ORBITS:
            raise ValueError("the Potts block is defined for p = 6 and p = 7")
        self.p = p
        self.key = "Potts3" if p == 6 else "TriPotts3"
        self.min = block(f"M({p},{p - 1})")
        self.c = self.min.c
        self.orbits = self.ORBITS[p]
        J = (p - 2, 1)
        for pair, fixed in self.orbits:           # the description above, checked against the minimal model
            a, b = pair
            if self.min.act(J, a) != self.min.canonical(b) or self.min.act(J, fixed) != self.min.canonical(fixed) \
                    or (self.min.h(a) - self.min.h(b)).denominator != 1:
                raise AssertionError(f"{self.key}: wrong orbit data")

    def canonical(self, lab):
        a, j = lab
        return (int(a), int(j) % 3)

    def labels(self):
        return [(a, j) for a in range(len(self.orbits)) for j in range(3)]

    def vacuum(self):
        return (0, 0)

    def h(self, lab):
        a, j = self.canonical(lab)
        pair, fixed = self.orbits[a]
        return min(self.min.h(x) for x in pair) if j == 0 else self.min.h(fixed)

    def _series(self, lab, n):
        a, j = self.canonical(lab)
        pair, fixed = self.orbits[a]
        if j:
            return self.min.series(fixed, n)
        h0 = self.h(lab)
        out = [0] * n
        for x in pair:
            k = int(self.min.h(x) - h0)
            for i, v in enumerate(self.min.series(x, n)[:max(0, n - k)]):
                out[i + k] += v
        return out

    def act(self, J, lab):
        J = self.canonical(J)
        if J[0] != 0:
            raise ValueError(f"{self.key}: {J} is not a simple current")
        a, j = self.canonical(lab)
        return (a, (j + J[1]) % 3)


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

_BLOCKS = {}
_EXCEPTIONAL = ("G2", "F4", "E6", "E7", "E8")


def block(key):
    """The block of a key (see the module docstring), one object per key."""
    if key in _BLOCKS:
        return _BLOCKS[key]
    s = key.replace(" ", "")
    if s.startswith("M("):
        p, pp = (int(x) for x in s[2:-1].split(","))
        b = Minimal(p, pp)
    elif s.startswith("U1("):
        b = U1(int(s[3:-1]))
    elif s.startswith("PF"):
        b = Parafermion(int(s[2:]))
    elif s in ("Potts3", "TriPotts3"):
        b = Potts(6 if s == "Potts3" else 7)
    elif s.startswith("Lattice"):
        b = Lattice(json.loads(s[7:]))
    else:
        try:
            name, k = s.split(",")
            b = Affine(name, None, int(k)) if name in _EXCEPTIONAL else Affine(name[0], int(name[1:]), int(k))
        except (ValueError, IndexError):
            raise ValueError(f"unknown block {key!r}") from None
    _BLOCKS[key] = b
    return b


def label(x):
    """The label written in JSON (lists for tuples) as a hashable label."""
    return tuple(label(y) for y in x) if isinstance(x, list) else x
