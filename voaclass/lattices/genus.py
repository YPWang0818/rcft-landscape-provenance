"""Genera of positive definite even lattices of small rank: discriminant forms, isometry, reduction, Kneser neighbours,
reflective vectors.

    quadratic_forms(n)              every non-degenerate quadratic form q: A -> Q/Z on an abelian group of order n
    forms_with_values(n, values)    those whose value multiset {q(x) : x in A} is the given one, up to isomorphism
    discriminant_values(G)          the value multiset of the discriminant form of a lattice
    isometric(G1, G2)               an isometry between two lattices (backtracking on short vectors), or None
    reduced_lattices(r, det)        every even lattice of rank r <= 4 and determinant det up to isometry (Minkowski)
    neighbours(G, p)                the Kneser p-neighbours of L (p a prime not dividing det L)
    genus_classes(G, p)             the classes reached from L by p-neighbours (one Gram matrix per isometry class)
    reflective_vectors(G)           the primitive v in L, up to sign, whose reflection preserves L

A lattice is its Gram matrix G (integer, even diagonal, positive definite) in a basis e_1, ..., e_r; vectors are integer
or rational coordinate rows in that basis.  Everything is exact: integers and Fractions; short vectors are listed by the
Fincke-Pohst enumeration of voaclass.exotic.sector (floating point with a margin, every norm checked exactly); LLL
(python-flint) only chooses bases, and its result is verified.

The genus of L (its rank and discriminant form, Nikulin) contains finitely many isometry classes.  Rank <= 4: every class
has a Minkowski-reduced Gram matrix, with |2 g_ij| <= g_ii, g_11 <= ... <= g_rr and g_11 ... g_rr <= lambda_r det
(lambda_2 = 4/3, lambda_3 = 2, lambda_4 = 4); these finitely many matrices are listed and sorted into isometry classes.
Rank 5 to 8: the p-neighbours of a lattice lie in its genus, and the classes are found by closing one lattice under
p-neighbours; that this reaches the whole genus is Hypothesis "lattices" (i) of the paper (the neighbour graph of one
prime is connected on the spinor genus, which is the genus for the determinants met here).

References: V. V. Nikulin, Math. USSR Izv. 14 (1980) 103 (discriminant forms and genera); M. Kneser, Arch. Math. 8 (1957)
241 (neighbours); J. W. S. Cassels, Rational quadratic forms (1978), Ch. 12 (Minkowski reduction); U. Fincke, M. Pohst,
Math. Comp. 44 (1985) 463; W. Plesken, B. Souvignier, J. Symb. Comp. 24 (1997) 327 (isometry by backtracking on short
vectors).
"""
import cmath
import collections
import itertools
import math
from fractions import Fraction as F

import flint
import numpy as np

from . import theta as th
from ..exotic.sector import lattice_vectors


# ---------------------------------------------------------------------------
# finite quadratic forms
# ---------------------------------------------------------------------------

def discriminant_values(G):
    """The sorted values <lambda, lambda>/2 mod 1 over the cosets lambda + L of L^*/L."""
    from .lattice import Lattice
    L = Lattice(G)
    return tuple(sorted((L.norm(c) / 2) % 1 for c in L.cosets()))


def _abelian_types(n):
    """The abelian groups of order n as lists of prime-power cyclic orders."""
    def partitions(e, top):
        if e == 0:
            yield []
            return
        for k in range(min(e, top), 0, -1):
            for rest in partitions(e - k, k):
                yield [k] + rest
    fac, m, p = {}, n, 2
    while m > 1:
        while m % p == 0:
            fac[p] = fac.get(p, 0) + 1
            m //= p
        p += 1
    out = [[]]
    for p, e in sorted(fac.items()):
        out = [g + [p ** k for k in part] for g in out for part in partitions(e, e)]
    return out


class FiniteForm:
    """A quadratic form q on A = Z_{n_1} x ... x Z_{n_k}: q(x) = sum a_i x_i^2 / (2 n_i) + sum_{i<j} b_ij x_i x_j /
    gcd(n_i, n_j) mod 1, with a_i n_i even (then q(-x) = q(x) and q(x + y) - q(x) - q(y) is bilinear)."""

    def __init__(self, orders, a, b):
        self.orders, self.a, self.b = list(orders), list(a), dict(b)
        self.elements = list(itertools.product(*[range(m) for m in self.orders]))
        self.values = {x: self.q(x) for x in self.elements}

    def q(self, x):
        o = self.orders
        v = sum(F(self.a[i] * x[i] * x[i], 2 * o[i]) for i in range(len(o)))
        v += sum(F(bb * x[i] * x[j], math.gcd(o[i], o[j])) for (i, j), bb in self.b.items())
        return v % 1

    def add(self, x, y):
        return tuple((u + v) % m for u, v, m in zip(x, y, self.orders))

    def scale(self, x, t):
        return tuple((t * u) % m for u, m in zip(x, self.orders))

    def order_of(self, x):
        return math.lcm(1, *[m // math.gcd(m, u) for u, m in zip(x, self.orders)])

    def nondegenerate(self):
        """The bilinear form b(x, y) = q(x + y) - q(x) - q(y) has trivial radical."""
        for x in self.elements:
            if any(x) and all((self.values[self.add(x, y)] - self.values[x] - self.values[y]) % 1 == 0
                              for y in self.elements):
                return False
        return True

    def value_multiset(self):
        return tuple(sorted(self.values.values()))

    def signature(self):
        """The signature mod 8 (Milgram: the Gauss sum sum_x e(q(x)) / sqrt|A| = e(sign / 8))."""
        g = sum(cmath.exp(2j * cmath.pi * float(v)) for v in self.values.values()) / math.sqrt(len(self.elements))
        return round(cmath.phase(g) * 4 / cmath.pi) % 8

    def isomorphic(self, other):
        """Is there a group isomorphism A -> A' carrying q to q'?  Brute force over the images of the generators
        (elements of A' of order dividing n_i); a map preserving a non-degenerate q is injective."""
        if len(self.elements) != len(other.elements) or self.value_multiset() != other.value_multiset():
            return False
        gens = [tuple(int(i == j) for j in range(len(self.orders))) for i in range(len(self.orders))]
        cands = [[y for y in other.elements if m % other.order_of(y) == 0 and other.values[y] == self.values[g]]
                 for g, m in zip(gens, self.orders)]

        def image(x, imgs):
            out = tuple([0] * len(other.orders))
            for t, y in zip(x, imgs):
                out = other.add(out, other.scale(y, t))
            return out

        for imgs in itertools.product(*cands):
            if all(other.values[image(x, imgs)] == self.values[x] for x in self.elements):
                return True
        return False


def quadratic_forms(n):
    """Every non-degenerate quadratic form on every abelian group of order n (all parameters, with repetitions up to
    isomorphism): [FiniteForm]."""
    out = []
    if n == 1:
        return [FiniteForm([], [], {})]
    for orders in _abelian_types(n):
        k = len(orders)
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k) if math.gcd(orders[i], orders[j]) > 1]
        diag = [[a for a in range(2 * m) if (a * m) % 2 == 0] for m in orders]
        offs = [range(math.gcd(orders[i], orders[j])) for i, j in pairs]
        for a in itertools.product(*diag):
            for b in itertools.product(*offs):
                f = FiniteForm(orders, a, dict(zip(pairs, b)))
                if f.nondegenerate():
                    out.append(f)
    return out


def forms_with_values(n, values):
    """The isomorphism classes of non-degenerate quadratic forms of order n whose value multiset is `values` (a list of
    n Fractions mod 1): one FiniteForm per class."""
    want = tuple(sorted(F(v) % 1 for v in values))
    classes = []
    for f in quadratic_forms(n):
        if f.value_multiset() == want and not any(g.isomorphic(f) for g in classes):
            classes.append(f)
    return classes


# ---------------------------------------------------------------------------
# isometry
# ---------------------------------------------------------------------------

def _det(G):
    return int(flint.fmpz_mat([[int(x) for x in row] for row in G]).det())


def vectors(G, bound):
    """(V, norms): every v in L with 0 < v G v^T <= bound (G an integer Gram matrix), as int64 arrays.  Fincke-Pohst,
    vectorized over the partial vectors (one numpy array per coordinate level, last coordinate first): the ranges come
    from the Cholesky form in floating point with a margin, and the norms are then computed exactly in integers."""
    r = len(G)
    Gi = np.array([[int(x) for x in row] for row in G], dtype=np.int64)
    R = np.linalg.cholesky(Gi.astype(float)).T                   # x G x^T = |R x|^2 (x a column)
    eps = 1e-7 * (1 + bound)
    X = np.zeros((1, 0), dtype=np.int64)                         # partial vectors: coordinates i+1 .. r-1
    rem = np.array([float(bound)])
    for i in range(r - 1, -1, -1):
        c = X @ R[i, i + 1:] if X.shape[1] else np.zeros(len(X))
        a = R[i, i]
        rad = np.sqrt(np.maximum(rem, 0) + eps)
        lo = np.ceil((-rad - c) / a - 1e-9).astype(np.int64)
        hi = np.floor((rad - c) / a + 1e-9).astype(np.int64)
        cnt = np.maximum(hi - lo + 1, 0)
        idx = np.repeat(np.arange(len(X)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        xi = lo[idx] + off
        t = a * xi + c[idx]
        nrem = rem[idx] - t * t
        keep = nrem > -eps
        X = np.concatenate([xi[keep, None], X[idx[keep]]], axis=1)
        rem = nrem[keep]
    norms = ((X @ Gi) * X).sum(axis=1)
    ok = (norms > 0) & (norms <= bound)
    return X[ok], norms[ok]


def short_vectors(G, bound):
    """[(v as an integer tuple, norm)] for every v in L with 0 < v G v^T <= bound."""
    V, n = vectors(G, bound)
    return [(tuple(int(x) for x in v), int(m)) for v, m in zip(V, n)]


def norm_counts(G, bound):
    """(count of vectors of norm 2, 4, ..., bound): a cheap isometry invariant."""
    _, n = vectors(G, bound)
    c = np.bincount(n, minlength=int(bound) + 1)
    return tuple(int(c[m]) for m in range(2, int(bound) + 1, 2))


class Budget(Exception):
    """The backtracking search exceeded its node budget (no answer; raised, never taken as 'not isometric')."""


def isometric(G1, G2, budget=2_000_000):
    """An integer matrix T with T G2 T^T = G1 (row i: the image of the i-th basis vector of L1 in the coordinates of
    L2), or None when L1 and L2 are not isometric.  Backtracking over the vectors of L2 of the norms of a reduced basis
    of L1 whose fingerprints (numbers of minimal vectors at each inner product) agree, with forward checking of the
    inner products and the variable with the fewest candidates first; equal determinants make T unimodular.  Raises
    Budget after `budget` nodes."""
    r = len(G1)
    if len(G2) != r or _det(G1) != _det(G2):
        return None
    R1, U = th.reduce_gram([[int(x) for x in row] for row in G1])          # R1 = U G1 U^T
    top = max(R1[i][i] for i in range(r))
    V, norms = vectors(G2, top)
    if len(V) == 0:
        return None
    W = V @ np.array(G2, dtype=np.int64)                                    # W[a] . V[b] = <v_a, v_b>
    R1n = np.array(R1, dtype=np.int64)
    # fingerprints (an isometry invariant of a vector): the numbers of minimal vectors with each inner product
    V1, n1 = vectors(R1, top)
    if sorted(n1.tolist()) != sorted(norms.tolist()):
        return None
    mn = int(norms.min())
    S1, S2 = V1[n1 == mn], V[norms == mn]

    def fingerprints(X, S, Gm):
        P = np.abs(X @ Gm @ S.T)
        return np.stack([(P == j).sum(axis=1) for j in range(mn + 1)], axis=1)

    fp1 = fingerprints(np.eye(r, dtype=np.int64), S1, R1n)
    fp2 = fingerprints(V, S2, np.array(G2, dtype=np.int64))
    domains = [np.nonzero((norms == R1[i][i]) & np.all(fp2 == fp1[i], axis=1))[0] for i in range(r)]
    if any(len(d) == 0 for d in domains):
        return None
    # the sign of the first chosen vector is free (-1 is an isometry of L2)
    nodes = [0]
    assign = [None] * r

    def search(doms):
        nodes[0] += 1
        if nodes[0] > budget:
            raise Budget("isometry search exceeded its budget")
        free = [i for i in range(r) if assign[i] is None]
        if not free:
            return True
        i = min(free, key=lambda j: len(doms[j]))
        cand = doms[i]
        if all(a is None for a in assign):                                   # first choice: one of each pair +-v
            keep, seen = [], set()
            for c in cand:
                t = tuple(V[c])
                if tuple(-x for x in t) in seen:
                    continue
                seen.add(t)
                keep.append(c)
            cand = np.array(keep, dtype=np.int64)
        for c in cand:
            new = list(doms)
            ok = True
            for j in free:
                if j == i:
                    continue
                d = new[j]
                d = d[(V[d] @ W[c]) == R1n[i][j]]
                d = d[d != c]
                if len(d) == 0:
                    ok = False
                    break
                new[j] = d
            if not ok:
                continue
            assign[i] = c
            if search(new):
                return True
            assign[i] = None
        return False

    if not search(domains):
        return None
    T1 = [[int(x) for x in V[assign[i]]] for i in range(r)]                 # T1 G2 T1^T = R1 = U G1 U^T
    Ui = [[int(x) for x in row] for row in th.inverse(U)]
    T = [[sum(Ui[i][k] * T1[k][j] for k in range(r)) for j in range(r)] for i in range(r)]
    M = [[sum(T[i][a] * G2[a][b] * T[j][b] for a in range(r) for b in range(r)) for j in range(r)] for i in range(r)]
    if M != [[int(x) for x in row] for row in G1]:
        raise ArithmeticError("isometry check failed")
    return T


class Classes:
    """A list of lattices up to isometry: `add(G)` returns (index, new?) after comparing G with the classes of equal
    invariant (determinant and numbers of vectors of norm <= `bound`) by `isometric`."""

    def __init__(self, bound=6):
        self.bound = bound
        self.grams, self.by_key = [], collections.defaultdict(list)

    def key(self, G):
        return (_det(G), norm_counts(G, self.bound))

    def add(self, G):
        G = th.reduce_gram([[int(x) for x in row] for row in G])[0]
        k = self.key(G)
        for i in self.by_key[k]:
            if isometric(G, self.grams[i]) is not None:
                return i, False
        self.grams.append(G)
        self.by_key[k].append(len(self.grams) - 1)
        return len(self.grams) - 1, True


# ---------------------------------------------------------------------------
# reduction (rank <= 4) and Kneser neighbours (rank >= 5)
# ---------------------------------------------------------------------------

MINKOWSKI = {1: F(1), 2: F(4, 3), 3: F(2), 4: F(4)}


def reduced_lattices(rank, det):
    """One Gram matrix per isometry class of even positive definite lattices of rank <= 4 and determinant det: all
    integer matrices with even diagonal g_11 <= ... <= g_rr, |2 g_ij| <= g_ii (i < j) and g_11 ... g_rr <= lambda_r det
    (necessary for Minkowski-reduced forms, so every class occurs), positive definite of determinant det, sorted into
    classes by `Classes`."""
    gamma = MINKOWSKI[rank]
    cls = Classes()

    def rec(diag):
        if len(diag) == rank:
            pairs = [(i, j) for i in range(rank) for j in range(i + 1, rank)]
            for offs in itertools.product(*[range(-(diag[i] // 2), diag[i] // 2 + 1) for i, j in pairs]):
                G = [[0] * rank for _ in range(rank)]
                for i in range(rank):
                    G[i][i] = diag[i]
                for (i, j), x in zip(pairs, offs):
                    G[i][j] = G[j][i] = x
                if all(th.determinant([row[:k] for row in G[:k]]) > 0 for k in range(1, rank + 1)) and _det(G) == det:
                    cls.add(G)
            return
        a = diag[-1] if diag else 2
        while True:
            prod = F(a) ** (rank - len(diag))
            for d in diag:
                prod *= d
            if prod > gamma * det:
                break
            rec(diag + [a])
            a += 2

    rec([])
    return cls.grams


def _lll_gram(rows, G):
    """The LLL-reduced Gram matrix of the lattice spanned by the rational rows (coordinates in the lattice with Gram
    matrix G; full rank, integral)."""
    r = len(G)
    den = math.lcm(1, *[F(x).denominator for row in rows for x in row])
    H = flint.fmpz_mat([[int(F(x) * den) for x in row] for row in rows]).hnf()
    B = [[int(H[i, j]) for j in range(r)] for i in range(H.nrows()) if any(int(H[i, j]) for j in range(r))]
    if len(B) != r:
        raise ArithmeticError("the generators do not span a full-rank lattice")
    gram = [[F(sum(B[a][i] * G[i][j] * B[b][j] for i in range(r) for j in range(r)), den * den) for b in range(r)]
            for a in range(r)]
    if any(x.denominator != 1 for row in gram for x in row):
        raise ArithmeticError("the generated lattice is not integral")
    return th.reduce_gram([[int(x) for x in row] for row in gram])[0]


def neighbours(G, p):
    """The Kneser p-neighbours L' = L_v + Z v/p of L (p a prime not dividing det L): one per line of L/pL spanned by a
    vector v with <v, v> = 0 mod 2p, adjusted by pL to <v, v> = 0 mod 2 p^2 (L_v = {x in L : <x, v> = 0 mod p}).  They
    are even lattices of the genus of L.  [LLL-reduced Gram matrix]."""
    r = len(G)
    if _det(G) % p == 0:
        raise ValueError("p divides the determinant")
    Gn = np.array([[int(x) for x in row] for row in G], dtype=np.int64)
    lines = []
    for lead in range(r):                                   # one representative per line: first non-zero coordinate 1
        tail = np.array(list(itertools.product(range(p), repeat=r - lead - 1)), dtype=np.int64)
        tail = tail.reshape(p ** (r - lead - 1), r - lead - 1)
        X = np.zeros((len(tail), r), dtype=np.int64)
        X[:, lead] = 1
        X[:, lead + 1:] = tail
        lines.append(X)
    X = np.concatenate(lines)
    norms = np.einsum("ij,jk,ik->i", X, Gn, X)
    X, norms = X[norms % (2 * p) == 0], norms[norms % (2 * p) == 0]
    out = []
    for v, n in zip(X, norms):
        Gv = Gn @ v
        k = int(np.nonzero(Gv % p)[0][0])                   # exists: v is not in pL^* since p does not divide det
        if n % (2 * p * p):
            # (v + p t e_k)^2 = v^2 + 2 p t (Gv)_k mod 2 p^2  (G_kk is even)
            t = (-(int(n) // (2 * p)) * pow(int(Gv[k]), -1, p)) % p
            v = v.copy()
            v[k] += p * t
            Gv = Gn @ v
            if int(v @ Gn @ v) % (2 * p * p):
                raise ArithmeticError("the adjustment of a neighbour vector failed")
        inv = pow(int(Gv[k]), -1, p)
        rows = []
        for i in range(r):
            row = [0] * r
            if i == k:
                row[k] = p
            else:
                row[i] = 1
                row[k] = (-int(Gv[i]) * inv) % p
            rows.append([F(x) for x in row])
        rows.append([F(int(x), p) for x in v])
        out.append(_lll_gram(rows, G))
    return out


def genus_classes(G, p, max_classes=200):
    """The isometry classes reached from L by repeated p-neighbours (breadth first), one reduced Gram matrix each, L
    first.  Whether these are all the classes of the genus is decided by the mass (autgroup.genus_is_complete)."""
    cls = Classes()
    cls.add(G)
    frontier = [0]
    while frontier:
        nxt = []
        for i in frontier:
            for H in neighbours(cls.grams[i], p):
                j, new = cls.add(H)
                if new:
                    nxt.append(j)
                    if len(cls.grams) > max_classes:
                        raise ArithmeticError("genus larger than max_classes")
        frontier = nxt
    return cls.grams


# ---------------------------------------------------------------------------
# reflective vectors
# ---------------------------------------------------------------------------

def reflective_vectors(G):
    """[(v, <v, v>)]: the primitive vectors v of L, one of each pair +-v, whose reflection x -> x - 2 <v, x>/<v, v> v
    maps L to itself, i.e. <v, v> divides 2 <v, x> for all x in L.  With g = gcd <v, L> we have v = g w, w in L^*,
    g | exponent of L^*/L (v primitive), and <v, v> | 2 g, so <w, w> <= 2 / g: the short vectors of L^* (Gram matrix
    G^-1 in the dual basis) are enumerated for each divisor g of the exponent."""
    r = len(G)
    Gi = th.inverse(G)
    expo = math.lcm(1, *[x.denominator for row in Gi for x in row])
    out, seen = [], set()
    for g in [d for d in range(1, expo + 1) if expo % d == 0]:
        for w, n in lattice_vectors(Gi, None, F(2, g)):
            if n == 0:
                continue
            # w in dual coordinates; v = g w in lattice coordinates: v = g w G^-1
            v = [g * sum(w[a] * Gi[a][b] for a in range(r)) for b in range(r)]
            if any(x.denominator != 1 for x in v):
                continue
            v = tuple(int(x) for x in v)
            if math.gcd(*v) != 1:
                continue
            nv = sum(v[a] * G[a][b] * v[b] for a in range(r) for b in range(r))
            Gv = [sum(G[a][b] * v[b] for b in range(r)) for a in range(r)]
            if any((2 * x) % nv for x in Gv):
                continue
            key = max(v, tuple(-x for x in v))
            if key in seen:
                continue
            seen.add(key)
            out.append((key, nv))
    return out


def reflection(G, v):
    """The matrix of the reflection in v on coordinate columns (x -> x - 2 <v, x>/<v, v> v)."""
    r = len(G)
    nv = sum(v[a] * G[a][b] * v[b] for a in range(r) for b in range(r))
    Gv = [sum(G[a][b] * v[b] for b in range(r)) for a in range(r)]
    cols = []
    for i in range(r):
        t = F(2 * Gv[i], nv)
        if t.denominator != 1:
            raise ValueError("the reflection does not preserve the lattice")
        cols.append([int(i == j) - int(t) * v[j] for j in range(r)])
    return [[cols[j][i] for j in range(r)] for i in range(r)]
