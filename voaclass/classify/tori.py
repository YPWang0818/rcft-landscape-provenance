"""The torus classes of Nos. 198, 368 and 369 (paper, Section "Classification", Lemma "flow"), enumerated and filtered.

A torus s inside a Cartan subalgebra h (rank 6) that is the full stabilizer in h of a vector x of the weight-two space is the
annihilator of the span of the weights of x, so it is fixed by a flat: a subspace spanned by weights of the weight-two space.

  "g2a4"     Nos. 368, 369: h of g2 + sl5, dim s = 2, flats of dimension 4 of the weights of U_2, U = G2,1 x A4,1, up to
             W(G2) x W(A4) x (outer automorphism of A4).
  "u1cubed"  No. 198 with V_1 = A2,1 + u(1)^3: h of a2 + a2 + g2 = the centralizer of the regular A2 of index 1 in e6 + g2,
             dim s = 3, flats of dimension 3 of the weights of the weight-two space of A2,1 x A2,1 x G2,1, up to
             W(A2)^2 x W(G2), the exchange of the two a2 and the simultaneous outer automorphism of both: these preserve the
             weights (3, 3) + (3*, 3*) of the rest of e6, so they come from automorphisms of E6.  (The regular A2 in g2 is
             impossible: by the forms of Lemma "forced" the trace of e_(1) on g2 is 4, so e_(1) would be 2/3 on the six
             vectors of g2 outside a2, but the eigenvalue 2/3 has multiplicity 3.)

Weights are integer vectors in simple roots.  A flat is handled as the set of the lines (weights up to sign and scale) that
it contains; the group acts on the lines by permutations, and the lexicographically least image is a complete invariant.
The orbits of the flats are built dimension by dimension.

The filter, for a class with torus s:
  lattice        L* = {y in s: integral eigenvalues on U_1} lies in the coroot lattice E of U_1 and has no vector of norm 2.

    classes(name)              -> [Flat] (all orbits)
    lattice(name, torus)       -> the filter
    flow_bound(name, torus, charges)  -> the bound on the eigenvalues of x_(1) from spectral flow
"""
import itertools
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

import flint
import numpy as np

A2 = [[2, -1], [-1, 2]]
A4 = [[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2]]
G2 = [[F(2, 3), -1], [-1, 2]]                               # (short, long) simple roots


def _norm(G, x):
    n = len(x)
    return sum(G[i][j] * x[i] * x[j] for i in range(n) for j in range(n))


def _roots(G):
    if G is G2:
        pos = [(1, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2)]
        return pos + [(-a, -b) for a, b in pos]
    return [x for x in itertools.product((-1, 0, 1), repeat=len(G)) if any(x) and _norm(G, x) == 2]


def _weights_two(G):
    """the non-zero weights of the weight-two space of the level-one vacuum module: the lattice vectors of norm <= 4 for
    A_n; for G2 the weights of 1 + 14 + 27 (weight two is 14 + S^2(14)/77)."""
    if G is G2:
        short = [r for r in _roots(G) if _norm(G, r) == F(2, 3)] + [(0, 0)]
        return {tuple(a + b for a, b in zip(x, y)) for x in short for y in short} | set(_roots(G)) - {(0, 0)}
    r = _roots(G)
    return {w for x in r for y in r for w in (x, tuple(a + b for a, b in zip(x, y))) if any(w) and _norm(G, w) <= 4}


def _weyl(G):
    """generators of the Weyl group as integer matrices on column vectors."""
    n, out = len(G), []
    for i in range(n):
        M = np.eye(n, dtype=int)
        for j in range(n):
            M[i, j] -= int(2 * F(G[i][j]) / G[i][i])
        out.append(M)
    return out


def _block(mats, sizes):
    n = sum(sizes)
    M, o = np.zeros((n, n), dtype=int), 0
    for m, s in zip(mats, sizes):
        M[o:o + s, o:o + s] = m
        o += s
    return M


@dataclass(frozen=True)
class Arrangement:
    name: str
    gram: tuple
    dim: int                     # dimension of the flats
    states: tuple                # (weight on h, tag) of the vectors of U_1 that commute with nothing imposed; see `_states`
    lines: object
    perms: object


@lru_cache(maxsize=None)
def arrangement(name):
    parts = [G2, A4] if name == "g2a4" else [A2, A2, G2]
    sizes = [len(p) for p in parts]
    n = sum(sizes)
    off = [sum(sizes[:i]) for i in range(len(parts))]
    gram = [[F(0)] * n for _ in range(n)]
    for p, o in zip(parts, off):
        for i in range(len(p)):
            for j in range(len(p)):
                gram[o + i][o + j] = F(p[i][j])

    def emb(*pieces):
        v = [0] * n
        for k, x in pieces:
            v[off[k]:off[k] + sizes[k]] = x
        return tuple(int(a) for a in v)

    W = set()
    for k, p in enumerate(parts):
        W |= {emb((k, w)) for w in _weights_two(p) if any(w)}
        for l in range(k):
            W |= {emb((l, x), (k, y)) for x in _roots(parts[l]) for y in _roots(p)}

    def prim(v):
        g = int(np.gcd.reduce(v))
        s = 1 if next(x for x in v if x) > 0 else -1
        return tuple(int(s * x) // g for x in v)

    lines = sorted({prim(w) for w in W})
    index = {l: i for i, l in enumerate(lines)}
    eye = [np.eye(s, dtype=int) for s in sizes]
    gens = [_block([m if j == k else eye[j] for j in range(len(parts))], sizes) for k, p in enumerate(parts) for m in _weyl(p)]
    if name == "g2a4":
        gens.append(_block([eye[0], np.eye(4, dtype=int)[::-1]], sizes))
    else:
        flip = np.eye(2, dtype=int)[::-1]
        gens.append(_block([flip, flip, eye[2]], sizes))
        s = np.eye(n, dtype=int)
        s[[0, 1, 2, 3]] = s[[2, 3, 0, 1]]
        gens.append(s)
    L = np.array(lines)
    gp = [tuple(index[prim(v)] for v in (g @ L.T).T) for g in gens]           # a KeyError: a generator moves the weights
    group, todo = {tuple(range(len(lines)))}, [tuple(range(len(lines)))]
    while todo:
        p = todo.pop()
        for g in gp:
            q = tuple(g[i] for i in p)
            if q not in group:
                group.add(q)
                todo.append(q)
    states = [(emb((k, r)), "u") for k, p in enumerate(parts) for r in _roots(p)] + [((0,) * n, "h")] * n
    if name == "u1cubed":                                   # e6 = a2 + a2 + a2 + (3, 3, 3) + (3*, 3*, 3*)
        w3 = [(F(2, 3), F(1, 3)), (F(-1, 3), F(1, 3)), (F(-1, 3), F(-2, 3))]
        for u, v in itertools.product(w3, w3):
            x = tuple(u) + tuple(v) + (F(0), F(0))
            states += [(x, "mix"), (tuple(-a for a in x), "mix")] * 3
    return Arrangement(name, tuple(map(tuple, gram)), 4 if name == "g2a4" else 3, tuple(states), L,
                       np.array(sorted(group), dtype=np.int16))


def _annihilator(A, rows):
    """a basis of {y in h: rows vanish on y}, y as a vector in simple roots through the form: integer matrix (columns)."""
    n = len(A.gram)
    M = flint.fmpq_mat(len(rows), n, [flint.fmpq(int(x)) for r in rows for x in r]) * \
        flint.fmpq_mat(n, n, [flint.fmpq(x.numerator, x.denominator) for r in A.gram for x in r])
    R, rk = M.rref()
    piv, free = [], []
    r = 0
    for j in range(n):
        if r < rk and R[r, j] == 1 and all(R[i, j] == 0 for i in range(rk) if i != r):
            piv.append(j)
            r += 1
        else:
            free.append(j)
    out = []
    for f in free:
        v = [F(0)] * n
        v[f] = F(1)
        for i, p in enumerate(piv):
            v[p] = -F(int(R[i, f].p), int(R[i, f].q))
        den = int(np.lcm.reduce([x.denominator for x in v]))
        out.append([int(x * den) for x in v])
    return rk, out


def _canonical(A, members):
    img = np.sort(A.perms[:, members], axis=1)
    for c in range(img.shape[1]):
        img = img[img[:, c] == img[:, c].min()]
        if len(img) == 1:
            break
    return tuple(int(x) for x in img[0])


@lru_cache(maxsize=None)
def classes(name):
    """the orbits of the flats of dimension A.dim: {canonical set of lines: basis of the annihilator}."""
    A = arrangement(name)
    G3 = np.array([[int(3 * x) for x in r] for r in A.gram])
    LG = A.lines @ G3
    level = {_canonical(A, np.array([i])): ([i], [i]) for i in range(len(A.lines))}                 # (basis, members)
    for k in range(2, A.dim + 1):
        new = {}
        for basis, members in level.values():
            inside, seen = set(members), set()
            for l in range(len(A.lines)):
                if l in inside or l in seen:
                    continue
                rk, ann = _annihilator(A, [A.lines[i] for i in basis + [l]])
                assert rk == k
                mem = np.flatnonzero(~(LG @ np.array(ann).T).any(axis=1))
                seen.update(int(i) for i in mem)
                new.setdefault(_canonical(A, mem), (basis + [l], [int(i) for i in mem]))
        level = new
    return {key: basis for key, (basis, _) in level.items()}


@dataclass
class Torus:
    basis: list                  # of s, columns in simple roots
    norms: list                  # norms of the charges of the states of U_1
    gram: list = None            # of L*
    lstar: list = None           # a basis of L*, in simple roots


def torus(name, basis):
    A = arrangement(name)
    _, ann = _annihilator(A, [A.lines[i] for i in basis])
    m, n = len(ann), len(A.gram)
    fm = lambda r, c, xs: flint.fmpq_mat(r, c, [flint.fmpq(F(x).numerator, F(x).denominator) for x in xs])    # noqa: E731
    G, T = fm(n, n, [x for r in A.gram for x in r]), fm(m, n, [x for r in ann for x in r])
    inv = (T * G * T.transpose()).inv()
    out = []
    for w, _ in A.states:
        c = T * G * fm(n, 1, w)
        x = (c.transpose() * inv * c)[0, 0]
        out.append(F(int(x.p), int(x.q)))
    return Torus(ann, out)


def flow_bound(name, T, charges):
    """{charge c of s (pairing with T.basis): the largest eigenvalue of x_(1) allowed on a vector of U_1 of this charge}:
    1 - beta + (y, lambda) + (y, y) / 2 >= 0 for every y in L* (paper, Lemma "flow" (e)).  T: after `lattice`."""
    A, n, m = arrangement(name), len(T.lstar[0]), len(T.basis)
    G = [[sum(x[i] * A.gram[i][j] * y[j] for i in range(n) for j in range(n)) for y in T.lstar] for x in T.lstar]
    fm = lambda R: flint.fmpq_mat([[flint.fmpq(F(x).numerator, F(x).denominator) for x in r] for r in R])      # noqa: E731
    # T.basis = P T.lstar, so the pairing with lstar is P^-1 (pairing with basis)
    L, B = fm(T.lstar), fm(T.basis)
    P = B * L.transpose() * (L * L.transpose()).inv()
    out = {}
    for c in set(charges):
        v = P.inv() * fm([[x] for x in c])
        pair = [F(int(v[i, 0].p), int(v[i, 0].q)) for i in range(m)]
        out[c] = 1 + min(sum(a * b for a, b in zip(y, pair)) + sum(y[i] * y[j] * G[i][j] for i in range(m) for j in range(m)) / 2
                         for y in itertools.product(range(-6, 7), repeat=m))
    return out


def lattice(name, T):
    """(L* inside E, no vector of norm 2, Gram matrix of L*)."""
    A = arrangement(name)
    n, m = len(A.gram), len(T.basis)
    vals = [[sum(F(w[i]) * A.gram[i][j] * t[j] for i in range(n) for j in range(n)) for t in T.basis] for w, _ in A.states]
    den = int(np.lcm.reduce([x.denominator for r in vals for x in r]))
    H = flint.fmpz_mat(len(vals), m, [int(x * den) for r in vals for x in r]).hnf()
    B = flint.fmpq_mat(m, m, [flint.fmpq(int(H[i, j]), den) for i in range(m) for j in range(m)]).inv()
    dual = [[sum(F(int(B[i, k].p), int(B[i, k].q)) * T.basis[i][j] for i in range(m)) for j in range(n)] for k in range(m)]
    T.lstar = dual
    # the coroot lattice in simple roots: Z^n for the simply-laced parts, for g2 the coroots 3 (short), 1 (long)
    g = 0 if name == "g2a4" else 4
    inside = all(x.denominator == 1 for y in dual for x in y) and all(y[g] % 3 == 0 for y in dual)
    gram = [[sum(x[i] * A.gram[i][j] * y[j] for i in range(n) for j in range(n)) for y in dual] for x in dual]
    if not inside:
        return False, None, gram
    return True, not _has_norm_two(gram), gram


def _has_norm_two(gram):
    """is there an integer vector of norm 2 (positive-definite rational Gram matrix)?  Fincke-Pohst."""
    n = len(gram)
    q = [[F(x) for x in r] for r in gram]
    for i in range(n):
        for j in range(i + 1, n):
            q[j][i], q[i][j] = q[i][j], q[i][j] / q[i][i]
        for j in range(i + 1, n):
            for k in range(j, n):
                q[j][k] -= q[j][i] * q[i][k]

    def rec(i, x, left):
        if i < 0:
            return left == 0
        c = -sum(q[i][j] * x[j] for j in range(i + 1, n))
        r = 0
        while q[i][i] * r * r <= left:
            r += 1
        for v in range(int(c) - r - 1, int(c) + r + 2):
            t = left - q[i][i] * (v - c) ** 2
            if t >= 0:
                x[i] = v
                if rec(i - 1, x, t):
                    return True
        x[i] = 0
        return False

    return rec(n - 1, [0] * n, F(2))
