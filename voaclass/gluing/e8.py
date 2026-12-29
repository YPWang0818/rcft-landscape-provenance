"""The E8 lattice and the Cartan data of homomorphisms of semisimple Lie algebras into e8.

Coordinates.  E8 = {x in Z^8 u (Z + 1/2)^8 : sum x_i even}; a vector is stored as the integer array 2x ("doubled
coordinates"), so (u, v) = (2u . 2v) / 4.  The simple roots are Bourbaki's (the numbering of `voaclass.affine`).

Cartan data.  Let phi: g -> e8 be a homomorphism of a semisimple Lie algebra g = g_1 + ... + g_m, injective on every
simple factor, with Dynkin indices k_1, ..., k_m (the invariant form of e8 restricts to k_f times the form of g_f with
long roots of norm 2).  After conjugation phi maps a Cartan subalgebra of g into the Cartan subalgebra t of e8, and the
images h_{f,i} of the simple coroots satisfy

  (C1) h_{f,i} lies in the coweight lattice of e8, which is the E8 lattice;
  (C2) (h_{f,i}, h_{f',j}) = delta_{ff'} k_f (alpha_i^vee, alpha_j^vee)_{g_f};
  (C3) the 248 weights of e8 under the h_{f,i} are the weights of a representation of g (with multiplicities);
  (C4) h_{f,i} is the neutral element of an sl2-triple of e8 (the sl2 of the simple root alpha_i of g_f).

(C1)-(C3) are elementary.  (C4) is decided for a given vector by exact linear algebra in e8 (`sl2_triple_exists`,
which rests on Kostant's description of the nilpositive elements with a given neutral element).  The 69 neutral
elements found in this way among the vectors with Dynkin labels in {0, 1, 2} are Dynkin's list of the characteristics
of the non-zero nilpotent orbits of e8 (E. B. Dynkin, Semisimple subalgebras of semisimple Lie algebras, 1952,
Table 20; the table `SL2_CHARACTERISTICS` below, kept as a cross-check).  The tuples (h_{f,i}) are defined up to the
Weyl group W(E8) (the normalizer of t), and `joint_cartan_data` lists exactly one representative of every
W(E8)-orbit of tuples with (C1)-(C4).  The list is a superset of the Cartan data of the actual homomorphisms: a
tuple with these properties need not come from a subalgebra.

The refined character of V_E8 under the image of phi, hence every branching multiplicity and the character of the
commutant, depends on phi only through the W(E8)-orbit of its Cartan datum.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache

import numpy as np

from .. import affine
from .branching import cartan_matrix, signed_weyl_orbit

_h = F(1, 2)
SIMPLE = [[_h, -_h, -_h, -_h, -_h, -_h, -_h, _h],
          [1, 1, 0, 0, 0, 0, 0, 0],
          [-1, 1, 0, 0, 0, 0, 0, 0],
          [0, -1, 1, 0, 0, 0, 0, 0],
          [0, 0, -1, 1, 0, 0, 0, 0],
          [0, 0, 0, -1, 1, 0, 0, 0],
          [0, 0, 0, 0, -1, 1, 0, 0],
          [0, 0, 0, 0, 0, -1, 1, 0]]
SIMPLE2 = np.array([[int(2 * F(x)) for x in row] for row in SIMPLE], dtype=np.int64)
CARTAN = (SIMPLE2 @ SIMPLE2.T) // 4

# The characteristics (alpha_1(h), ..., alpha_8(h)) of the 69 non-zero nilpotent orbits of e8, Bourbaki numbering
# (Dynkin 1952, Table 20; Collingwood-McGovern, Nilpotent orbits in semisimple Lie algebras, Section 8.4).
SL2_CHARACTERISTICS = [tuple(int(ch) for ch in s) for s in """
00000001 00000002 00000010 00000020 00000022 00000100 00000101 00000200 00001000 00002000 00002002 00010000
00010001 00010002 00010010 00010100 00010102 00020002 00020020 00020022 00100000 00100001 00100100 00100101
01000000 01000010 01000012 01100010 01100012 01101022 02000000 02000002 10000000 10000001 10000002 10000010
10000100 10000101 10000102 10001000 10001010 10001012 10010001 10010100 10010101 10010102 10010110 10010122
20000000 20000002 20000020 20000022 20000101 20000200 20000202 20000222 20002002 20010102 20020020 20020022
20020202 20020222 21100012 21101022 21101101 21101222 22202022 22202222 22222222
""".split()]


def from_root_coordinates(c):
    """Doubled coordinates of sum_i c_i alpha_i."""
    return np.asarray(c, dtype=np.int64) @ SIMPLE2


def to_root_coordinates(v2):
    """The integers c with v = sum_i c_i alpha_i."""
    sol = np.linalg.solve(SIMPLE2.T.astype(float), np.asarray(v2, dtype=float))
    c = np.rint(sol).astype(np.int64)
    assert np.array_equal(c @ SIMPLE2, np.asarray(v2)), "not an E8 lattice vector"
    return c


def ip(u2, v2):
    """(u, v) for doubled coordinates."""
    s = int(np.dot(np.asarray(u2, dtype=np.int64), np.asarray(v2, dtype=np.int64)))
    assert s % 4 == 0
    return s // 4


def labels(v2):
    """The Dynkin labels (alpha_i, v), i = 1..8."""
    return (SIMPLE2 @ np.asarray(v2, dtype=np.int64)) // 4


def dominant(v2, J=None):
    """The representative of the orbit of v under the parabolic subgroup W_J (all of W(E8) when J is None) with
    non-negative labels on J."""
    v = np.array(v2, dtype=np.int64)
    J = range(8) if J is None else J
    while True:
        lab = labels(v)
        neg = [i for i in J if lab[i] < 0]
        if not neg:
            return v
        v = v - lab[neg[0]] * SIMPLE2[neg[0]]


def _tuples(values, k, total):
    """All k-tuples from `values` with sum of squares `total`, as an integer array."""
    vals = np.array(values, dtype=np.int64)
    if len(vals) == 0:
        return np.zeros((0, k), dtype=np.int64)
    part = np.zeros((1, 0), dtype=np.int64)
    acc = np.zeros(1, dtype=np.int64)
    for step in range(k):
        left = k - step - 1
        minsq = int((vals * vals).min()) * left
        a = acc[:, None] + (vals * vals)[None, :]
        ok = a + minsq <= total
        if step == k - 1:
            ok &= a == total
        i, j = np.nonzero(ok)
        part = np.concatenate([part[i], vals[j][:, None]], axis=1)
        acc = a[i, j]
    return part


@lru_cache(maxsize=None)
def vectors_of_norm(n):
    """Every vector of E8 with (v, v) = n (doubled coordinates, one row each)."""
    top = int(np.floor(np.sqrt(4 * n)))
    even = _tuples([m for m in range(-top, top + 1) if m % 2 == 0], 8, 4 * n)
    odd = _tuples([m for m in range(-top, top + 1) if m % 2], 8, 4 * n)
    V = np.concatenate([even, odd])
    V = V[V.sum(axis=1) % 4 == 0]
    V.setflags(write=False)
    return V


@lru_cache(maxsize=None)
def _vector_labels(n):
    L = (vectors_of_norm(n) @ SIMPLE2.T) // 4
    L.setflags(write=False)
    return L


@lru_cache(maxsize=None)
def roots():
    """The 240 roots of E8 (doubled coordinates)."""
    return vectors_of_norm(2)


@lru_cache(maxsize=None)
def _coweights():
    """(the fundamental coweights in doubled coordinates, their Gram matrix = the inverse Cartan matrix)."""
    import sympy
    S = sympy.Matrix(8, 8, lambda i, j: sympy.Rational(int(SIMPLE2[i, j]), 2))
    Om = (S.T).inv()                                           # rows omega_i: (omega_i, alpha_j) = delta_ij
    Om2 = np.array([[int(2 * Om[i, j]) for j in range(8)] for i in range(8)], dtype=np.int64)
    return Om2, (Om2 @ Om2.T) // 4


@lru_cache(maxsize=None)
def dominant_vectors_of_norm(n):
    """The dominant vectors of E8 with (v, v) = n: one per W(E8)-orbit of vectors of that norm.  They are the
    sum_i m_i omega_i with integers m_i >= 0 and m^T C^-1 m = n (C the Cartan matrix; every entry of C^-1 is
    positive, so partial sums bound the search)."""
    Om2, Ci = _coweights()
    out = []

    def rec(i, m, acc):
        if i == 8:
            if acc == n:
                out.append(np.array(m, dtype=np.int64) @ Om2)
            return
        k = 0
        while True:
            # norm of the partial vector with m_i = k
            val = acc + k * k * int(Ci[i, i]) + 2 * k * sum(m[j] * int(Ci[i, j]) for j in range(i))
            if val > n:
                break
            rec(i + 1, m + [k], val)
            k += 1
    rec(0, [], 0)
    return tuple(out)


@lru_cache(maxsize=None)
def sl2_characteristics_by_index():
    """{Dynkin index: set of characteristics}: the index of the sl2 with neutral element h is (h, h) / 2."""
    _, Ci = _coweights()
    out = {}
    for lab in SL2_CHARACTERISTICS:
        m = np.array(lab, dtype=np.int64)
        nrm = int(m @ Ci @ m)
        assert nrm % 2 == 0
        out.setdefault(nrm // 2, set()).add(lab)
    return out


def is_sl2_characteristic(v2, method="computed"):
    """Is v conjugate under W(E8) to the neutral element of an sl2-triple of e8?  method = "table": Dynkin's list;
    "computed": the exact test `sl2_triple_exists` (the two agree; the table is then not used)."""
    d = dominant(v2)
    lab = tuple(int(x) for x in labels(d))
    if method == "table":
        return lab in sl2_characteristics_by_index().get(ip(d, d) // 2, ())
    return sl2_triple_exists(lab)


def _cocycle(a, b):
    """The bimultiplicative sign eps(alpha, beta) on the root lattice (root coordinates a, b) with
    eps(alpha_i, alpha_j) = -1 for i = j, (-1)^(alpha_i, alpha_j) for i > j and +1 for i < j; then
    eps(alpha, alpha) = (-1)^((alpha, alpha)/2) and eps(alpha, beta) eps(beta, alpha) = (-1)^(alpha, beta)."""
    e = 0
    for i in range(8):
        if a[i] % 2:
            e += b[i]
            for j in range(i):
                if b[j] % 2:
                    e += int(CARTAN[i, j])
    return -1 if e % 2 else 1


@lru_cache(maxsize=None)
def _root_table():
    R = roots()
    coords = [tuple(int(x) for x in to_root_coordinates(r)) for r in R]
    index = {tuple(int(x) for x in r): t for t, r in enumerate(R)}
    return R, coords, index


def bracket_root_vectors(a, b):
    """[e_a, e_b] in the lattice construction of e8 (Frenkel-Kac): for roots a, b (numbers in `roots()`) the pair
    (sign, c) with [e_a, e_b] = sign e_c when a + b is the root number c; ("h", sign) with [e_a, e_-a] = sign a
    (the root a as an element of the Cartan subalgebra); None when the bracket vanishes.  The Cartan subalgebra acts
    by [u, e_a] = (u, a) e_a."""
    R, coords, index = _root_table()
    s = tuple(int(x) for x in R[a] + R[b])
    if not any(s):
        return ("h", _cocycle(coords[a], coords[b]))
    c = index.get(s)
    if c is None:
        return None
    return (_cocycle(coords[a], coords[b]), c)


@lru_cache(maxsize=None)
def sl2_triple_exists(lab, seeds=(1, 2, 3, 4)):
    """Is the dominant vector h of E8 with Dynkin labels `lab` the neutral element of an sl2-triple (e, h, f) of e8?

    Let g_k be the eigenspaces of ad h and G_0 the connected group with Lie algebra g_0.  If a triple exists, then
    e lies in g_2, f in g_-2 and [g_0, e] = g_2 (representation theory of sl2), so G_0 e is open in g_2.  The set
    O = {x in g_2 : [g_0, x] = g_2} is the union of the open G_0-orbits in g_2, hence a single orbit, and G_0 fixes
    h: every x in O is then the nilpositive element of a triple with neutral element h (Kostant, Amer. J. Math. 81
    (1959); Collingwood-McGovern, Nilpotent orbits in semisimple Lie algebras, Section 4.1).  So: take e_0 in g_2
    with integer coefficients and [g_0, e_0] = g_2 (verified by an exact rank); h is the neutral element of a triple
    exactly when the linear system [e_0, f] = h has a solution f in g_-2 (verified by exact ranks).  When
    dim g_0 < dim g_2 the answer is False; if no e_0 with [g_0, e_0] = g_2 is found although dim g_0 >= dim g_2, the
    question is left open and True is returned (the lists of Cartan data can only grow by that)."""
    from flint import fmpz_mat
    import random
    R, coords, index = _root_table()
    Om2, _ = _coweights()
    h2 = np.array(lab, dtype=np.int64) @ Om2
    if not h2.any():
        return False
    deg = (R @ h2) // 4
    g2 = [t for t in range(len(R)) if deg[t] == 2]
    gm2 = [t for t in range(len(R)) if deg[t] == -2]
    g0 = [t for t in range(len(R)) if deg[t] == 0]
    if not g2 or 8 + len(g0) < len(g2):
        return False
    pos2 = {t: i for i, t in enumerate(g2)}
    pos0 = {t: 8 + i for i, t in enumerate(g0)}
    hroot = [int(x) for x in to_root_coordinates(h2)]
    for seed in seeds:
        rng = random.Random(seed)
        x = {t: rng.randint(1, 10 ** 6) for t in g2}
        # ad e_0 : g_0 -> g_2 (columns: alpha_1..alpha_8 of the Cartan subalgebra, then the root vectors of g_0)
        M1 = [[0] * (8 + len(g0)) for _ in g2]
        for t in g2:
            la = (SIMPLE2 @ R[t]) // 4
            for i in range(8):
                M1[pos2[t]][i] = -x[t] * int(la[i])                        # [e_t, alpha_i] = -(alpha_i, t) e_t
        for b in g0:
            for t in g2:
                br = bracket_root_vectors(t, b)
                if br is not None:
                    M1[pos2[br[1]]][pos0[b]] += x[t] * br[0]
        if fmpz_mat(len(g2), 8 + len(g0), [v for row in M1 for v in row]).rank() < len(g2):
            continue
        # [e_0, f] = h for f in g_-2: rows = the coordinates of g_0 (root coordinates of the Cartan part first)
        M2 = [[0] * (len(gm2) + 1) for _ in range(8 + len(g0))]
        for j, m in enumerate(gm2):
            for t in g2:
                br = bracket_root_vectors(t, m)
                if br is None:
                    continue
                if br[0] == "h":
                    for i in range(8):
                        M2[i][j] += x[t] * br[1] * coords[t][i]
                else:
                    M2[pos0[br[1]]][j] += x[t] * br[0]
        for i in range(8):
            M2[i][len(gm2)] = hroot[i]
        full = fmpz_mat(8 + len(g0), len(gm2) + 1, [v for row in M2 for v in row])
        left = fmpz_mat(8 + len(g0), len(gm2), [v for row in M2 for v in row[:-1]])
        return full.rank() == left.rank()
    return True


def character_decomposition(A, mult):
    """{highest weight: multiplicity} of the weight multiset `mult` ({Dynkin labels: multiplicity}) for the semisimple
    Lie algebra with Cartan matrix A, or None when the multiset is not the weight system of a representation.
    (Multiply by the Weyl denominator, read the dominant terms, and check that the alternating sums over the Weyl
    group of the result reproduce the product.)"""
    r = len(A)
    Dn = signed_weyl_orbit(A, (1,) * r)
    prod = Counter()
    for w, m in mult.items():
        for d, c in Dn.items():
            prod[tuple(a + b - 1 for a, b in zip(w, d))] += m * c
    dec = {w: c for w, c in prod.items() if c and all(x >= 0 for x in w)}
    if any(c < 0 for c in dec.values()):
        return None
    back = Counter()
    for lam, m in dec.items():
        for w, e in signed_weyl_orbit(A, tuple(x + 1 for x in lam)).items():
            back[tuple(x - 1 for x in w)] += e * m
    if {k: v for k, v in back.items() if v} != {k: v for k, v in prod.items() if v}:
        return None
    return dec


_DENOMINATORS = {}


def is_character(A, W):
    """Are the rows of the integer array W (Dynkin labels, with repetitions) the weights of a representation of the
    semisimple Lie algebra with Cartan matrix A?  Equivalent to `character_decomposition(...) is not None`: the
    multiset must be invariant under the simple reflections (then its product with the Weyl denominator is
    alternating, hence a combination of the alternating orbit sums of its dominant terms) and the dominant terms of
    the product must have non-negative coefficients."""
    A = np.asarray(A, dtype=np.int64)
    r = len(A)
    U, m = np.unique(W, axis=0, return_counts=True)
    for i in range(r):
        V = U - U[:, i:i + 1] * A[i][None, :]
        order = np.lexsort(V.T[::-1])
        if not (np.array_equal(V[order], U) and np.array_equal(m[order], m)):
            return False
    key = A.tobytes()
    if key not in _DENOMINATORS:
        Dn = signed_weyl_orbit(A.tolist(), (1,) * r)
        _DENOMINATORS[key] = (np.array(list(Dn), dtype=np.int64) - 1, np.array(list(Dn.values()), dtype=np.int64))
    D, S = _DENOMINATORS[key]
    rows = (U[:, None, :] + D[None, :, :]).reshape(-1, r)
    coef = (m[:, None] * S[None, :]).ravel()
    dom = np.all(rows >= 0, axis=1)
    rows, coef = rows[dom], coef[dom]
    if len(rows) == 0:
        return True
    uniq, inv = np.unique(rows, axis=0, return_inverse=True)
    tot = np.zeros(len(uniq), dtype=np.int64)
    np.add.at(tot, inv.ravel(), coef)
    return bool(np.all(tot >= 0))


def coroot_gram(series, n, index):
    """index * (alpha_i^vee, alpha_j^vee) for the simple coroots of (series, n), long roots of norm 2; None when an
    entry is not an integer."""
    rd = affine.root_data(series, n)
    r = rd.rank
    g = rd.gram
    T = [[index * F(4) * g[i][j] / (g[i][i] * g[j][j]) for j in range(r)] for i in range(r)]
    if any(x.denominator != 1 for row in T for x in row):
        return None
    return [[int(x) for x in row] for row in T]


def weyl_group_order(series, n):
    """The order of the Weyl group of (series, n) when its rank is at most 4 (10^9, standing for "large", otherwise
    and for F4)."""
    rd = affine.root_data(series, n)
    A = cartan_matrix(rd)
    if rd.rank > 4 or series in ("E6", "E7", "E8", "F4"):
        return 10 ** 9
    return len(signed_weyl_orbit(A, (1,) * rd.rank))


@lru_cache(maxsize=None)
def joint_cartan_data(targets, sl2_test="computed", character_test=True):
    """Every W(E8)-orbit of tuples (h_{f,i}) with the properties (C1)-(C4) of the module docstring, for
    targets = ((series, n, index), ...): a list of tuples, one array of shape (rank_f, 8) (doubled coordinates of
    the images of the simple coroots) per target, in the order of `targets`.  sl2_test selects how (C4) is decided:
    "computed" (`sl2_triple_exists`), "table" (Dynkin's list) or None (the condition is dropped).

    One representative per orbit: h_1 is dominant, and each further vector is dominant for the stabilizer of the
    previous ones, which is the parabolic subgroup generated by the simple reflections fixing them.  The test (C3)
    is made for the factors with a Weyl group of at most 1152 elements jointly (the others are left out of the
    test, which only enlarges the list); character_test = False drops (C3) altogether."""
    blocks = []
    for series, n, index in targets:
        T = coroot_gram(series, n, index)
        if T is None:
            return []
        blocks.append(T)
    slots = [(f, i) for f, T in enumerate(blocks) for i in range(len(T))]
    if sum(len(T) for T in blocks) > 8:
        return []
    out = []
    memo = {}

    def sl2_ok(v):
        key = v.tobytes()
        if key not in memo:
            memo[key] = is_sl2_characteristic(v, sl2_test)
        return memo[key]

    small = [f for f, (series, n, _) in enumerate(targets) if weyl_group_order(series, n) <= 1152]
    test_slots = [t for t, (f, i) in enumerate(slots) if f in small]
    A = None
    if character_test and small:
        R = len(test_slots)
        A = [[0] * R for _ in range(R)]
        for a, ta in enumerate(test_slots):
            for b, tb in enumerate(test_slots):
                (fa, ia), (fb, ib) = slots[ta], slots[tb]
                if fa == fb:
                    A[a][b] = cartan_matrix(affine.root_data(*targets[fa][:2]))[ia][ib]

    def finish(hs):
        if A is not None:
            H = np.array([hs[t] for t in test_slots], dtype=np.int64)
            W = np.concatenate([(roots() @ H.T) // 4, np.zeros((8, len(test_slots)), dtype=np.int64)])
            if not is_character(A, W):
                return
        res, o = [], 0
        for T in blocks:
            res.append(np.array(hs[o:o + len(T)], dtype=np.int64))
            o += len(T)
        out.append(tuple(res))

    def rec(k, hs, J):
        if k == len(slots):
            finish(hs)
            return
        f, i = slots[k]
        nrm = blocks[f][i][i]
        if k == 0:
            cands = list(dominant_vectors_of_norm(nrm))
        else:
            V, L = vectors_of_norm(nrm), _vector_labels(nrm)
            ok = np.ones(len(V), dtype=bool)
            for j in range(k):
                fj, ij = slots[j]
                ok &= (V @ hs[j]) == 4 * (blocks[f][i][ij] if fj == f else 0)
            if J:
                ok &= np.all(L[:, J] >= 0, axis=1)
            cands = [V[t] for t in np.flatnonzero(ok)]
        for v in cands:
            if sl2_test and not sl2_ok(v):
                continue
            lab = labels(v)
            rec(k + 1, hs + [np.array(v, dtype=np.int64)], [j for j in J if lab[j] == 0])
    rec(0, [], list(range(8)))
    return out


def canonical(vectors):
    """The representative of the W(E8)-orbit of the ordered tuple of vectors that `joint_cartan_data` would list:
    the first vector dominant, each further one dominant for the stabilizer of the previous ones.  Two tuples are
    conjugate under W(E8) exactly when their canonical forms are equal."""
    vs = [np.array(v, dtype=np.int64) for v in vectors]
    J = list(range(8))
    for k in range(len(vs)):
        while True:
            lab = labels(vs[k])
            neg = [i for i in J if lab[i] < 0]
            if not neg:
                break
            i = neg[0]
            for t in range(k, len(vs)):
                vs[t] = vs[t] - int(labels(vs[t])[i]) * SIMPLE2[i]
        lab = labels(vs[k])
        J = [i for i in J if lab[i] == 0]
    return tuple(vs)
