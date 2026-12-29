"""Isometry groups of positive-definite even lattices of small rank, by a Weyl chamber, and the mass of a genus.

Let K be an even lattice, R its roots (vectors of norm 2), W the Weyl group of R and C a chamber.  W acts simply
transitively on the chambers, so O(K) = W x| Gamma with Gamma the stabilizer of C, and Gamma is the group of isometries that
fix the Weyl vector rho (half the sum of the positive roots).  Gamma is listed by a complete search over the images of the
basis, among the vectors with the norm and the pairing with rho of the basis vector.

    chamber(G)        -> {"roots", "positive", "simple", "two_rho", "types", "weyl_order"}
    stabilizer(G)     -> all matrices of Gamma (acting on coordinate columns)
    order(G)          -> |O(K)| = |W| |Gamma|
    twisted_reflections(G, gamma) -> generators of W^gamma = {w : w gamma = gamma w}, gamma in Gamma (Steinberg): for each
                         gamma-orbit of simple roots the longest element of its parabolic subgroup
    mass(G)           -> a ball containing the mass sum 1/|O(K')| over the classes of the genus of G, G of even rank >= 4 and
                         odd determinant (Conway-Sloane, Low-dimensional lattices IV)
    genus_is_complete(classes) -> True when no further class exists: a missing class would contribute at least
                         1/minkowski(n), the order of a finite subgroup of GL_n(Z) dividing Minkowski's number
    complements_in_e8(M) -> the classes of M'^perp, over all primitive sublattices M' of E8 isometric to the lattice with
                         Gram matrix M (rank 1 or 2): the genus of rank 8 - rk M with discriminant form -q_M
"""
import functools
import itertools
import math
from fractions import Fraction as F

import numpy as np

from . import genus as gn
from . import theta as th

E8 = [[2, -1, 0, 0, 0, 0, 0, 0], [-1, 2, -1, 0, 0, 0, 0, 0], [0, -1, 2, -1, 0, 0, 0, -1], [0, 0, -1, 2, -1, 0, 0, 0],
      [0, 0, 0, -1, 2, -1, 0, 0], [0, 0, 0, 0, -1, 2, -1, 0], [0, 0, 0, 0, 0, -1, 2, 0], [0, 0, -1, 0, 0, 0, 0, 2]]


def _key(G):
    return tuple(tuple(int(x) for x in row) for row in G)


def _component_type(n, count):
    """(name, order of the Weyl group) of the irreducible simply-laced root system of rank n with `count` roots."""
    if count == n * (n + 1):
        return f"A{n}", math.factorial(n + 1)
    if n >= 4 and count == 2 * n * (n - 1):
        return f"D{n}", 2 ** (n - 1) * math.factorial(n)
    return {(6, 72): ("E6", 51840), (7, 126): ("E7", 2903040), (8, 240): ("E8", 696729600)}[(n, count)]


def chamber(G):
    return _chamber(_key(G))


@functools.lru_cache(maxsize=None)
def _chamber(G):
    Gn = np.array(G, dtype=np.int64)
    r = len(G)
    V, n = gn.vectors([list(x) for x in G], 2)
    R = V[n == 2]
    if len(R) == 0:
        return {"roots": R, "positive": R, "simple": R, "two_rho": np.zeros(r, dtype=np.int64), "types": [], "weyl_order": 1}
    # a linear form that vanishes on no root
    base = 2 * int(np.abs(R).max()) + 1
    val = R @ np.array([base ** i for i in range(r)], dtype=object)
    P = R[np.array([v > 0 for v in val])]
    pos = {tuple(int(x) for x in a) for a in P}
    simple = [a for a in pos if not any(tuple(x - y for x, y in zip(a, b)) in pos for b in pos)]
    S = np.array(sorted(simple), dtype=np.int64)
    A = S @ Gn @ S.T
    comps, left = [], set(range(len(S)))
    while left:
        todo, comp = [left.pop()], []
        while todo:
            i = todo.pop()
            comp.append(i)
            for j in [j for j in left if A[i, j]]:
                left.discard(j)
                todo.append(j)
        comps.append(sorted(comp))
    types, order = [], 1
    pair = R @ Gn @ S.T
    for comp in comps:
        others = [j for j in range(len(S)) if j not in comp]
        count = int(sum(1 for row in pair if not row[others].any())) if others else len(R)
        name, o = _component_type(len(comp), count)
        types.append(name)
        order *= o
    if sum({"A": int(t[1:]) * (int(t[1:]) + 1), "D": 2 * int(t[1:]) * (int(t[1:]) - 1),
            "E": {6: 72, 7: 126, 8: 240}.get(int(t[1:]), 0)}[t[0]] for t in types) != len(R):
        raise ArithmeticError("the components do not account for all roots")
    two_rho = P.sum(axis=0)
    if any(int(x) != 2 for x in S @ Gn @ two_rho):
        raise ArithmeticError("(2 rho, a) != 2 for a simple root")
    return {"roots": R, "positive": P, "simple": S, "two_rho": two_rho, "types": sorted(types), "weyl_order": order}


def stabilizer(G):
    return _stabilizer(_key(G))


@functools.lru_cache(maxsize=None)
def _stabilizer(G):
    Gn = np.array(G, dtype=np.int64)
    r = len(G)
    red, U = _reduced(G)                                     # rows of U: the reduced basis in the coordinates of K
    Ui = np.array([[int(x) for x in row] for row in th.inverse(U.tolist())], dtype=np.int64)
    two_rho = chamber(G)["two_rho"]
    V, n = gn.vectors([list(x) for x in G], int(max(red[i][i] for i in range(r))))
    ht = V @ Gn @ two_rho
    want = U @ Gn @ two_rho
    pools = [V[(n == red[i][i]) & (ht == want[i])] for i in range(r)]
    order = sorted(range(r), key=lambda i: len(pools[i]))
    out = []

    def rec(t, images):
        if t == r:
            M = np.zeros((r, r), dtype=np.int64)
            for i, v in zip(order, images):
                M[i] = v
            g = (Ui @ M).T                                   # columns: images of the basis vectors of K
            if not np.array_equal(g.T @ Gn @ g, Gn):
                raise ArithmeticError("not an isometry")
            out.append(g)
            return
        i = order[t]
        ok = np.ones(len(pools[i]), dtype=bool)
        for s in range(t):
            ok &= (pools[i] @ Gn @ images[s]) == red[i][order[s]]
        for v in pools[i][ok]:
            rec(t + 1, images + [v])

    rec(0, [])
    return out


def _reduced(G):
    """(Gram matrix, U) of a reduced basis, the rows of the unimodular U in the coordinates of G."""
    red, U = th.reduce_gram([list(row) for row in G])
    return red, np.array(U, dtype=np.int64)


def order(G):
    return chamber(G)["weyl_order"] * len(stabilizer(G))


def reflection(Gn, a):
    """s_a on coordinate columns, a a root."""
    a = np.array(a, dtype=np.int64)
    return np.eye(len(a), dtype=np.int64) - np.outer(a, Gn @ a)


def twisted_reflections(G, gamma):
    Gn = np.array(G, dtype=np.int64)
    S = [tuple(int(x) for x in a) for a in chamber(G)["simple"]]
    out, seen = [], set()
    for a in S:
        if a in seen:
            continue
        b = tuple(int(x) for x in gamma @ np.array(a))
        if b not in S:
            raise ArithmeticError("gamma does not preserve the simple roots")
        seen.update((a, b))
        ab = int(np.array(a) @ Gn @ np.array(b))
        w = (reflection(Gn, a) if a == b else reflection(Gn, a) @ reflection(Gn, b) if ab == 0
             else reflection(Gn, np.array(a) + np.array(b)))
        if not np.array_equal(w @ gamma, gamma @ w):
            raise ArithmeticError("a generator does not commute with gamma")
        out.append(w)
    return out


# ---------------------------------------------------------------------------
# the mass
# ---------------------------------------------------------------------------

def _legendre(a, p):
    a %= p
    return 0 if a == 0 else 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def _jordan_odd(G, p):
    """{e: [units mod p]}: a diagonal Jordan decomposition of G over Z_p, p odd."""
    A = [[F(x) for x in row] for row in G]

    def val(x):
        if x == 0:
            return math.inf
        v, a, b = 0, x.numerator, x.denominator
        while a % p == 0:
            a //= p
            v += 1
        while b % p == 0:
            b //= p
            v -= 1
        return v
    out = {}
    while A:
        r = len(A)
        m = min(val(A[i][j]) for i in range(r) for j in range(r))
        i = next((i for i in range(r) if val(A[i][i]) == m), None)
        if i is None:                                        # e_i -> e_i + e_j: norm 2 A_ij + ..., a unit times p^m
            i, j = next((i, j) for i in range(r) for j in range(r) if i != j and val(A[i][j]) == m)
            for k in range(r):
                A[i][k] += A[j][k]
            for k in range(r):
                A[k][i] += A[k][j]
        d = A[i][i]
        u = d / F(p) ** m
        out.setdefault(m, []).append(u.numerator * pow(u.denominator, -1, p) % p)
        A = [[A[a][b] - A[a][i] * A[i][b] / d for b in range(r) if b != i] for a in range(r) if a != i]
    return out


def _species(p, n, eps):
    """The diagonal factor M_p of the orthogonal group of dimension n (eps the sign for n even)."""
    if n == 0:
        return F(1)
    s = (n + 1) // 2
    out = F(1, 2)
    for i in range(1, s):
        out /= 1 - F(1, p ** (2 * i))
    return out / (1 - F(eps, p ** s)) if n % 2 == 0 else out


def mass(G, prec=256):
    """2 pi^(-n(n+1)/4) prod_j Gamma(j/2) prod_p 2 m_p; for p not dividing 2 det the factor is the standard one, whose product
    is zeta(2) zeta(4) ... zeta(n-2) L(n/2, chi_D), D = (-1)^(n/2) det."""
    from flint import arb, ctx
    n, d = len(G), gn._det(G)
    if n % 2 or n < 4 or d % 2 == 0:
        raise ValueError("even rank at least 4 and odd determinant only")
    s = n // 2
    D = (-1) ** s * d
    if D % 4 != 1:
        raise ArithmeticError("the discriminant of an even lattice of even rank is 0 or 1 mod 4")
    # chi_D, by the Kronecker symbol; D = D0 f^2 with D0 fundamental
    f = max(k for k in range(1, d + 1) if d % (k * k) == 0)
    D0 = D // (f * f)

    def chi(p):
        if p == 2:
            return 0 if D0 % 2 == 0 else (1 if D0 % 8 in (1, 7) else -1)
        return _legendre(D0, p)
    primes = [p for p in range(2, max(d, 2) + 1) if (p == 2 or d % p == 0) and all(p % q for q in range(2, p))]
    old = ctx.prec
    ctx.prec = prec
    try:
        out = arb(2) / arb.pi() ** (arb(n * (n + 1)) / 4)
        for j in range(1, n + 1):
            out *= (arb(j) / 2).gamma()
        for i in range(1, s):
            out *= arb(2 * i).zeta()
        if D0 == 1:
            L = arb(s).zeta()
        else:
            m = abs(D0)                                      # L(s, chi) = m^-s sum_a chi(a) zeta(s, a/m)

            def chi_n(a):
                out = 1
                for q in range(2, a + 1):
                    while a % q == 0:
                        a //= q
                        out *= chi(q)
                return out
            L = sum((chi_n(a) * arb(s).zeta(arb(a) / m) for a in range(1, m + 1)), arb(0)) / arb(m) ** s
        out *= L
        for p in primes:
            std = _species(p, n - 1, 0) / (1 - F(chi(p), p ** s))       # the standard factor, removed again
            if p == 2:                                       # even unimodular over Z_2: one form of type II
                m = _species(2, n, 1 if D % 8 == 1 else -1) / 2 ** n
            else:
                J = _jordan_odd(G, p)
                m = F(1)
                half = 0
                for e, us in J.items():
                    k = len(us)
                    eps = _legendre((-1) ** (k // 2) * math.prod(us), p) if k % 2 == 0 else 0
                    m *= _species(p, k, eps)
                for e, e2 in itertools.combinations(sorted(J), 2):
                    half += (e2 - e) * len(J[e]) * len(J[e2])
                out *= arb(p) ** (arb(half) / 2)
            q = m / std
            out *= arb(q.numerator) / arb(q.denominator)
        return out
    finally:
        ctx.prec = old


def minkowski(n):
    """prod_p p^(sum_k floor(n / (p^k (p - 1)))): every finite subgroup of GL_n(Z) has order dividing it."""
    out = 1
    for p in range(2, n + 2):
        if all(p % q for q in range(2, p)):
            m = p - 1
            while m <= n:
                out *= p ** (n // m)
                m *= p
    return out


def genus_is_complete(classes, prec=256):
    from flint import arb, ctx
    total = sum(F(1, order(G)) for G in classes)
    m = mass(classes[0], prec)
    old = ctx.prec
    ctx.prec = prec
    try:
        gap = m - arb(total.numerator) / arb(total.denominator)
        if not gap.contains(0) and gap < 0:
            raise ArithmeticError(f"the classes exceed the mass: {gap}")
        return bool(gap < arb(1) / minkowski(len(classes[0])))
    finally:
        ctx.prec = old


# ---------------------------------------------------------------------------
# complements in E8
# ---------------------------------------------------------------------------

def _dominant(norm):
    """The vectors of E8 of the given norm in the chamber: sum c_i w_i, c_i >= 0 (every orbit of W(E8) = O(E8) has one)."""
    Ginv = [[int(x) for x in row] for row in th.inverse(E8)]
    out = []

    def rec(i, c):
        v = c + [0] * (8 - len(c))
        if sum(v[a] * v[b] * Ginv[a][b] for a in range(8) for b in range(8)) > norm:
            return
        if i == 8:
            if sum(c[a] * c[b] * Ginv[a][b] for a in range(8) for b in range(8)) == norm:
                out.append([sum(c[a] * Ginv[a][b] for a in range(8)) for b in range(8)])
            return
        x = 0
        while Ginv[i][i] * x * x <= norm:
            rec(i + 1, c + [x])
            x += 1
    rec(0, [])
    return out


def complements_in_e8(M):
    Gn = np.array(E8, dtype=np.int64)
    k = len(M)
    subs = [[v] for v in _dominant(M[0][0])]
    if k == 2:
        V, n = gn.vectors(E8, M[1][1])
        V = V[n == M[1][1]]
        subs = [[v, [int(x) for x in w]] for (v,) in subs for w in V[(V @ Gn @ np.array(v)) == M[0][1]]]
    want = abs(gn._det(M))
    found = gn.Classes()
    seen = {}
    for B in subs:
        Bn = np.array(B, dtype=np.int64)
        perp = np.array(th.integer_kernel([[int(x) for x in row] for row in (Gn @ Bn.T)]), dtype=np.int64)
        P = [[int(x) for x in row] for row in perp @ Gn @ perp.T]
        if gn._det(P) != want:                               # M' is not primitive
            continue
        P = th.reduce_gram(P)[0]
        if _key(P) not in seen:
            seen[_key(P)] = True
            found.add(P)
    return found.grams
