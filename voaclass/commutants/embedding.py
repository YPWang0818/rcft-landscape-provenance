"""Existence of a subalgebra of e8 or e8 + e8 with a given Cartan datum, decided constructively.

Let g = g_1 + ... + g_m be semisimple, with Cartan matrices A_f = (a_ij) (a_ij = <alpha_i^vee, alpha_j>), and let h_{f,i}
be vectors of the Cartan subalgebra t of e8^c (c = 1 or 2 copies, doubled coordinates of `voaclass.gluing.e8`).  If there
are elements e_{f,i}, f_{f,i} of e8^c with

  (1) [h_{f',i}, e_{f,j}] = delta_{ff'} a_ij e_{f,j},   [h_{f',i}, f_{f,j}] = -delta_{ff'} a_ij f_{f,j},
  (2) [e_{f',j}, f_{f,i}] = delta_{ff'} delta_{ij} h_{f,i},

then e_{f,i}, h_{f,i}, f_{f,i} generate a subalgebra isomorphic to g with Cartan datum (h_{f,i}).  Indeed the Serre
relations hold automatically in a finite-dimensional Lie algebra: x = (ad e_i)^(1 - a_ij) e_j (i != j, same factor) is
annihilated by every f_k by (1), (2) and the representation theory of the sl2 of (e_i, h_i, f_i), and has h_i-eigenvalue
2 - a_ij > 0; a vector of positive weight annihilated by f_i in a finite-dimensional sl2-module is zero.  For different
factors the same argument gives [e_{f,i}, e_{f',j}] = 0 = [f_{f,i}, f_{f',j}], so the factors commute.  The images of the
simple factors are non-zero, so the homomorphism from g is injective.

The search: (1) puts e_{f,j} in the span E_{f,j} of the root vectors e_t of e8^c with (h_{f',i}, t) = delta a_ij for all
(f', i), and f_{f,j} in the span F_{f,j} with the opposite eigenvalues; (2) is then imposed one simple root at a time by
exact linear algebra over Q (`chevalley_generators`).  A solution proves existence, and is checked again at the end.  A
failure for every seed is reported as None (not decided); it is not a proof of non-existence.
"""
import random
from fractions import Fraction as F

import numpy as np

from ..gluing import e8


def _cartan(series, n):
    from . import hosts
    G = hosts.coroot_gram(series, n)
    r = len(G)
    return [[2 * G[i][j] // G[j][j] for j in range(r)] for i in range(r)]


def _solve(rows, ncols):
    """Exact solution of a linear system given by rows [a_1, ..., a_ncols, b] (Fractions): (particular solution, basis of
    the kernel), or None when the system is inconsistent."""
    M = [list(r) for r in rows]
    piv, r = [], 0
    for c in range(ncols):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = 1 / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    if any(all(x == 0 for x in row[:-1]) and row[-1] != 0 for row in M):
        return None
    x0 = [F(0)] * ncols
    for i, c in enumerate(piv):
        x0[c] = M[i][-1]
    kernel = []
    for c in range(ncols):
        if c in piv:
            continue
        v = [F(0)] * ncols
        v[c] = F(1)
        for i, pc in enumerate(piv):
            v[pc] = -M[i][c]
        kernel.append(v)
    return x0, kernel


def chevalley_generators(factors, copies, seeds=(1, 2, 3)):
    """factors: [(series, n, H)] with H a rank x 8*copies integer array of doubled coordinates (n may be None for the
    exceptional series).  Returns the generators {(factor, i): (e, f)} (dicts root -> Fraction) when elements with (1),
    (2) are found (the subalgebra exists), False when a space E or F is empty (it does not), None when no seed gives a
    solution (not decided).

    The generators are found one simple root at a time, factor by factor (every order of the factors is tried): e_k at random in the subspace of
    E_k with [e_k, f_j] = 0 for the earlier f_j, then f_k in F_k with [e_j, f_k] = delta_jk h_k for j <= k (random in its
    affine solution space).  Every relation (2) is imposed at one of these steps; at the end all are checked again."""
    R = e8.roots()
    hs = []                                                   # (factor, i, vector)
    for fi, (series, n, H) in enumerate(factors):
        H = np.asarray(H, dtype=np.int64)
        for i in range(H.shape[0]):
            hs.append((fi, i, H[i]))
    eig = {}                                                  # eigenvalues of the root vectors (copy, t)
    for c in range(copies):
        block = np.array([h[8 * c:8 * c + 8] for _, _, h in hs], dtype=np.int64)
        vals = (R @ block.T) // 4
        for t in range(len(R)):
            eig[(c, t)] = tuple(int(v) for v in vals[t])
    A = [_cartan(s, n) for s, n, _ in factors]

    def target(fj, j, sign):
        return tuple(sign * A[fj][i][j] if fi == fj else 0 for fi, i, _ in hs)

    keys = [(fi, i) for fi, i, _ in hs]
    E = {(fj, j): [k for k, v in eig.items() if v == target(fj, j, 1)] for fj, j in keys}
    Fs = {(fj, j): [k for k, v in eig.items() if v == target(fj, j, -1)] for fj, j in keys}
    if any(not v for v in E.values()) or any(not v for v in Fs.values()):
        return False
    hvec = {(fi, i): h for fi, i, h in hs}

    def bracket(a, b):
        """[e_a, e_b] for root vectors a = (copy, t), b = (copy, u): a dict coordinate -> integer."""
        if a[0] != b[0]:
            return {}
        br = e8.bracket_root_vectors(a[1], b[1])
        if br is None:
            return {}
        if br[0] == "h":
            return {("h", a[0], k): br[1] * int(R[a[1]][k]) for k in range(8) if R[a[1]][k]}
        return {("e", a[0], br[1]): br[0]}

    def br(x, y):
        out = {}
        for a, u in x.items():
            for b, v in y.items():
                for coord, s in bracket(a, b).items():
                    out[coord] = out.get(coord, 0) + u * v * s
        return {k: v for k, v in out.items() if v != 0}

    def hcoords(key):
        h = hvec[key]
        return {("h", c, k): F(int(h[8 * c + k])) for c in range(copies) for k in range(8) if h[8 * c + k]}

    def system(basis_of, conditions):
        """rows for x = sum_u x_u u (u in basis_of) with [l(x)] = rhs for each (left, right_is_x, rhs)."""
        rows = {}
        for col, u in enumerate(basis_of):
            for n_c, (other, x_left, rhs) in enumerate(conditions):
                val = br({u: 1}, other) if x_left else br(other, {u: 1})
                for coord, v in val.items():
                    rows.setdefault((n_c, coord), [F(0)] * (len(basis_of) + 1))[col] += v
        for n_c, (_, _, rhs) in enumerate(conditions):
            for coord, v in rhs.items():
                rows.setdefault((n_c, coord), [F(0)] * (len(basis_of) + 1))[-1] += v
        return list(rows.values())

    import itertools
    orders = list(itertools.permutations(range(len(factors))))[:24]
    for order, seed in itertools.product(orders, seeds):
        rng = random.Random(seed)
        es, fs = {}, {}
        ok = True
        for k in sorted(keys, key=lambda k: (order.index(k[0]), k[1])):
            sol = _solve(system(E[k], [(fs[j], True, {}) for j in fs]), len(E[k]))
            if sol is None or not sol[1]:
                ok = False
                break
            w = [rng.randint(1, 1000) for _ in sol[1]]
            coef = [sum(a * v[t] for a, v in zip(w, sol[1])) for t in range(len(E[k]))]
            es[k] = {u: c for u, c in zip(E[k], coef) if c != 0}
            conds = [(es[j], False, hcoords(k) if j == k else {}) for j in es]
            sol = _solve(system(Fs[k], conds), len(Fs[k]))
            if sol is None:
                ok = False
                break
            x0, ker = sol
            w = [rng.randint(1, 1000) for _ in ker]
            coef = [x0[t] + sum(a * v[t] for a, v in zip(w, ker)) for t in range(len(Fs[k]))]
            fs[k] = {u: c for u, c in zip(Fs[k], coef) if c != 0}
        if ok and all(br(es[j], fs[k]) == (hcoords(k) if j == k else {}) for j in keys for k in keys):
            return {k: (es[k], fs[k]) for k in keys}
    return None


def _d(*x):
    return np.array(x, dtype=np.int64) * 2


# Explicit subalgebras for the Cartan data of one copy that the generic search leaves open (non-regular sl3).  Each entry:
# the types (series, rank, Dynkin index) in order, the images of the simple coroots (doubled coordinates), and the
# construction.  so(8) is the regular subalgebra of e8 on the coordinates 0-3 (or 4-7), whose vector representation has
# the weights +-e_j; so(8) + so(8) is the regular subalgebra so(16) on all coordinates.  The adjoint representation of
# sl3 is orthogonal (Killing form) and has the weights +-alpha_1, +-alpha_2, +-(alpha_1 + alpha_2), 0, 0, so that
# sl3 -> so(8) has the coroot images (alpha_1, alpha_2, alpha_1 + alpha_2, 0)(h_i).
_AD1, _AD2 = _d(2, -1, 1, 0, 0, 0, 0, 0), _d(-1, 2, 1, 0, 0, 0, 0, 0)
EXPLICIT = [
    ([("A", 2, 3)], [_AD1, _AD2], "sl3 -> so(8) by the adjoint representation"),
    ([("A", 2, 6)], [_AD1 + np.roll(_AD1, 4), _AD2 + np.roll(_AD2, 4)],
     "sl3 -> so(8) + so(8) by the adjoint representation in each"),
    ([("A", 1, 1), ("A", 1, 3), ("A", 2, 3)], [_d(0, 0, 0, 0, 1, 1, 0, 0), _d(0, 0, 0, 0, 1, -1, 2, 0), _AD1, _AD2],
     "so(4) + so(3) in the second so(8) (on 4 + 3 + 1: sl2_a, and the diagonal of sl2_b and so(3)), sl3 -> the first "
     "so(8) by the adjoint representation"),
]


def _canonical(vectors):
    return tuple(tuple(int(x) for x in v) for v in e8.canonical(vectors))


def explicit_match(types, vectors):
    """The construction of `EXPLICIT` whose Cartan datum is W(E8)-conjugate to `vectors` (the images of the simple coroots of
    factors of the given types, in order), up to the diagram automorphism of A2; None if there is none."""
    target = _canonical(vectors)
    for etypes, evecs, text in EXPLICIT:
        if list(etypes) != list(types):
            continue
        variants, pos = [list(evecs)], 0
        for s, n, _ in etypes:
            if (s, n) == ("A", 2):
                variants += [v[:pos] + [v[pos + 1], v[pos]] + v[pos + 2:] for v in variants]
            pos += n
        if any(_canonical(v) == target for v in variants):
            return text
    return None


def copy_data(spec):
    """The Cartan datum of a specification with host V_E8 or V_E8 (x) V_E8, copy by copy: [(copy, [(series, n, index, H)])]
    with H the images of the simple coroots of the factors with a non-zero component in that copy."""
    from . import subalgebra, hosts
    sub = subalgebra(spec)
    if sub["host"] not in ("E8", "E8^2"):
        return None
    out = []
    for c in range(sub["coroots"][0].shape[1] // 8):
        part = []
        for (s, n, _), cr in zip(sub["targets"], sub["coroots"]):
            H = np.asarray(cr)[:, 8 * c:8 * c + 8]
            if H.any():
                part.append((s, n, hosts.dynkin_index(s, n, H), H))
        out.append((c, part))
    return out


def subalgebra_exists(spec):
    """For a specification with host V_E8 or V_E8 (x) V_E8: the reason why a subalgebra with its Cartan datum exists,
    copy by copy ([(copy, "generators" | construction)]), or None if it is not shown (or for the other hosts, whose
    subalgebras are explicit).  It suffices to treat each copy of E8 separately: a factor with components in both copies
    is the diagonal of its two components, each an embedding of the same simple Lie algebra with the same labelling of the
    simple roots."""
    data = copy_data(spec)
    if data is None:
        return None
    out = []
    for c, part in data:
        gens = chevalley_generators([(s, n, H) for s, n, _, H in part], 1)
        if gens:
            out.append((c, "generators"))
            continue
        text = explicit_match([(s, n if n else len(H), k) for s, n, k, H in part], [h for *_, H in part for h in H])
        if text is None:
            return None
        out.append((c, text))
    return out
