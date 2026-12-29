"""The infrastructure of voaclass.exotic: lattice vectors, blocks of V_L, the product kernel (exact and modulo p), linear
algebra modulo 62-bit primes."""
from fractions import Fraction as F
from math import comb

import numpy as np
import pytest

from voaclass.exotic import lvoa, modp, sector

A1 = [[2]]
A2 = [[2, -1], [-1, 2]]
E8 = [[2, 0, -1, 0, 0, 0, 0, 0], [0, 2, 0, -1, 0, 0, 0, 0], [-1, 0, 2, -1, 0, 0, 0, 0], [0, -1, -1, 2, -1, 0, 0, 0],
      [0, 0, 0, -1, 2, -1, 0, 0], [0, 0, 0, 0, -1, 2, -1, 0], [0, 0, 0, 0, 0, -1, 2, -1], [0, 0, 0, 0, 0, 0, -1, 2]]
P = modp.primes(1)[0]


def test_lattice_vectors():
    assert len(sector.lattice_vectors(E8, None, 4)) == 1 + 240 + 2160
    assert len(sector.lattice_vectors(A2, None, 2)) == 7
    # the coset A2 + omega_1 (omega_1 = (2/3, 1/3) in the basis of simple roots): 3 vectors of norm 2/3
    v = sector.lattice_vectors(A2, [F(2, 3), F(1, 3)], F(2, 3))
    assert len(v) == 3 and all(q == F(2, 3) for _, q in v)


def test_dimensions():
    S = sector.Sector(A2, lmax=4)
    assert [S.size(n) for n in range(5)] == [1, 8, 17, 46, 98]                 # sl3 at level 1
    T = sector.Sector(A2, shift=[F(2, 3), F(1, 3)], lmax=3)
    assert T.top == F(1, 3) and [T.size(n) for n in range(4)] == [3, 9, 27, 57]
    E = sector.Sector(E8, lmax=2)
    assert [E.size(n) for n in range(3)] == [1, 248, 4124]


def _vec(rows, cols, num, den, j, keys):
    out = {}
    for r_, c_, a_, b_ in zip(rows, cols, num, den):
        if c_ == j:
            out[keys[r_]] = out.get(keys[r_], 0) + F(int(a_), int(b_))
    return {k: v for k, v in out.items() if v}


def test_sl2_currents():
    """In V_{A1}: e = e^alpha, f = e^-alpha, h = alpha(-1)1 satisfy e_(0) f = +-h, e_(1) f = +-1, h_(0) e = 2 e."""
    S = sector.Sector(A1, lmax=2)
    e, f, h, vac = ((1,), ()), ((-1,), ()), ((0,), ((1, 0),)), ((0,), ())
    tgt1 = S.K.target(S.keys(1))
    r, c, n, d = tgt1.block(e, 0, S.K.encode([f]))
    v = _vec(r, c, n, d, 0, S.keys(1))
    assert set(v) == {h} and abs(v[h]) == 1
    tgt0 = S.K.target(S.keys(0))
    r, c, n, d = tgt0.block(e, 1, S.K.encode([f]))
    v = _vec(r, c, n, d, 0, S.keys(0))
    assert set(v) == {vac} and abs(v[vac]) == 1
    r, c, n, d = tgt1.block(h, 0, S.K.encode([e]))
    assert _vec(r, c, n, d, 0, S.keys(1)) == {e: 2}


def test_commutator_formula():
    """[a_(m), b_(n)] c = sum_j binom(m, j) (a_(j) b)_(m+n-j) c in V_{A2}, exactly, for currents a, b and states c of weight 2."""
    S = sector.Sector(A2, lmax=4)
    K = S.K
    keys = {n: S.keys(n) for n in range(5)}
    tg = {n: K.target(keys[n]) for n in range(5)}
    wt = lambda k: F(sum(k[0][i] * A2[i][j] * k[0][j] for i in range(2) for j in range(2)), 2) + sum(m for m, _ in k[1])  # noqa

    def act(x, m, y):                                   # x_(m) y for vectors (dicts), x of definite weight
        out = {}
        for a, ca in x.items():
            for b, cb in y.items():
                n_t = wt(a) + wt(b) - m - 1
                if n_t < 0 or n_t > 4:
                    continue
                r, c, nu, de = tg[int(n_t)].block(a, m, K.encode([b]))
                for k, v in _vec(r, c, nu, de, 0, keys[int(n_t)]).items():
                    out[k] = out.get(k, 0) + ca * cb * v
        return {k: v for k, v in out.items() if v}

    def add(x, y, s=1):
        out = dict(x)
        for k, v in y.items():
            out[k] = out.get(k, 0) + s * v
        return {k: v for k, v in out.items() if v}
    a = {((1, 0), ()): F(1)}
    b = {((0, -1), ()): F(1), ((0, 0), ((1, 1),)): F(3)}
    for cst in keys[2][:6]:
        c = {cst: F(1)}
        for m in range(0, 3):
            for n in range(-1, 2):
                lhs = add(act(a, m, act(b, n, c)), act(b, n, act(a, m, c)), -1)
                rhs = {}
                for j in range(0, m + 1):
                    ab = act(a, j, b)
                    if ab:
                        rhs = add(rhs, {k: comb(m, j) * v for k, v in act(ab, m + n - j, c).items()})
                assert lhs == rhs, (cst, m, n)


def test_exact_matches_modular():
    S = sector.Sector(E8, lmax=3)
    Sp = sector.Sector(E8, lmax=3, modulus=P)
    a_keys = S.keys(2)[::97][:5]
    for lev in (1, 2):
        r, c, ai, nu, de = S.modes(a_keys, 1, 2, (), lev)
        r2, c2, ai2, nu2, de2 = Sp.modes(a_keys, 1, 2, (), lev)
        ex = {(x, y, z): (int(n_) * pow(int(d_), -1, P)) % P for x, y, z, n_, d_ in zip(r, c, ai, nu, de)}
        md = {(x, y, z): int(n_) for x, y, z, n_ in zip(r2, c2, ai2, nu2)}
        assert {k: v for k, v in ex.items() if v} == {k: v for k, v in md.items() if v}


def test_modp_rank_and_span():
    import flint
    rng = np.random.default_rng(1)
    A = rng.integers(0, 2**62, size=(30, 40), dtype=np.int64).astype(np.uint64) % np.uint64(P)
    A = np.vstack([A, (A[:5] * np.uint64(3)) % np.uint64(P)])                 # 5 dependent rows (3 < 2: no overflow? use object)
    A = np.array([[int(x) for x in row] for row in A], dtype=object)
    A[30:] = [[(3 * int(x)) % P for x in row] for row in A[:5]]
    M = flint.nmod_mat(A.shape[0], A.shape[1], [int(x) for x in A.ravel()], P)
    assert modp.rank(A, P) == M.rank() == 30
    sp = modp.Span(P, 40)
    sp.append(A[:20])
    assert sp.rank() == 20 and sp.contains(A[:20]) and not sp.contains(A[20:21])
    K = sp.kernel()
    prod = np.array([[sum(int(a) * int(k) for a, k in zip(row, col)) % P for col in K.T] for row in A[:20]])
    assert not prod.any() and K.shape[1] == 20


def test_modp_apply():
    rng = np.random.default_rng(2)
    nt, ns, na, L, k, nnz = 7, 5, 3, 2, 4, 20
    rows, cols, aidx = rng.integers(0, nt, nnz), rng.integers(0, ns, nnz), rng.integers(0, na, nnz)
    vals = [int(x) for x in rng.integers(0, 2**40, nnz)]
    X = [[int(x) for x in rng.integers(0, 2**40, na)] for _ in range(L)]
    W = [[int(x) for x in rng.integers(0, 2**40, ns)] for _ in range(k)]
    out = modp.apply((rows, cols, aidx, np.array(vals, dtype=np.uint64)), np.array(X, dtype=np.uint64), np.array(W, dtype=np.uint64), nt, P)
    for l in range(L):
        T = [[0] * ns for _ in range(nt)]
        for r_, c_, a_, v in zip(rows, cols, aidx, vals):
            T[r_][c_] += X[l][a_] * v
        for i in range(k):
            exp = [sum(T[r_][c_] * W[i][c_] for c_ in range(ns)) % P for r_ in range(nt)]
            assert [int(x) for x in out[l * k + i]] == exp


def test_field():
    from voaclass.exotic.field import Field
    K = Field(-1, 6)
    i, s6 = (0, 1, 0, 0), (0, 0, 1, 0)
    assert K.mul(i, i) == K.scale(K.one(), -1) and K.mul(s6, s6) == K.scale(K.one(), 6)
    assert K.mul(i, s6) == (0, 0, 0, 1)
    p = next(q for q in modp.primes(5) if K.split(q))
    ideals = K.ideals(p)
    assert len(set(ideals)) == 4
    x, y = K.elem([F(1, 3), 2, -5, F(7, 2)]), K.elem([4, F(-1, 5), 1, 0])
    for r in ideals:
        assert K.reduce(K.mul(x, y), r, p) == K.reduce(x, r, p) * K.reduce(y, r, p) % p
    assert all(abs(v.real - 1) < 1e-12 and abs(v.imag) < 1e-12 for v in K.embeddings(K.one()))


def test_apply_t_and_merging():
    """apply_t (transposed layout, merged duplicate entries) agrees with apply."""
    rng = np.random.default_rng(3)
    nt, ns, na, L, k, nnz = 9, 7, 4, 3, 5, 60
    rows, cols, aidx = rng.integers(0, nt, nnz), rng.integers(0, ns, nnz), rng.integers(0, na, nnz)
    o = np.lexsort((cols, rows))
    rows, cols, aidx = rows[o], cols[o], aidx[o]
    vals = rng.integers(0, P, nnz, dtype=np.uint64)
    X = rng.integers(0, P, size=(L, na), dtype=np.uint64)
    W = rng.integers(0, P, size=(k, ns), dtype=np.uint64)
    a = modp.apply((rows, cols, aidx, vals), X, W, nt, P)
    b = modp.apply_t((rows, cols, aidx, vals), X, np.ascontiguousarray(W.T), nt, P)
    assert np.array_equal(a, np.ascontiguousarray(b.transpose(0, 2, 1)).reshape(L * k, nt))


def test_sector_grading_modulo():
    """A grading by a finite subgroup of the torus: forms with integral pairings taken modulo 2."""
    S = sector.Sector(A2, forms=[[F(2, 3), F(1, 3)]], lmax=3, form_mod=2)
    assert all(w[0] in (0, 1) for w in S.weights(3))
    assert sum(S.size(3, w) for w in S.weights(3)) == 46
    assert S.add((F(1),), (F(1),)) == (F(0),)


def test_field_lift_and_exact_products():
    from voaclass.exotic.field import Field, lift, ratrec
    from voaclass.exotic.exact import Algebra, KVec
    K = Field(-1, 6)
    ps = [q for q in modp.primes(8) if K.split(q)][:2]
    x = (F(-38, 3), F(0), F(0), F(8))
    res = {p: [np.array([K.reduce(x, r, p)], dtype=object) for r in K.ideals(p)] for p in ps}
    assert lift(K, res)[0] == x
    assert ratrec(F(-7, 9).numerator * pow(9, -1, ps[0]) % ps[0], ps[0]) == F(-7, 9)
    A = Algebra(A2, K, lmax=2)
    om = A.conformal()
    assert A.prod(om, 1, om) == om.scale(2) and A.vacuum(A.prod(om, 3, om))[0] == 1     # c/2 = 1 for sl3 at level 1
    e = KVec(K, {((1, 0), ()): (1, 0, 0, 0)})
    assert A.prod(om, 0, e) == A.prod(e, -2, KVec(K, {((0, 0), ()): (1, 0, 0, 0)}))       # L_{-1} e = e_(-2) 1


def test_span_basis_flushes_pending_rows():
    p = 2097143
    rng = np.random.default_rng(3)
    A = rng.integers(0, p, (5, 9), dtype=np.uint64)
    sp = modp.Span(p, 9)
    sp.append(A)                                   # pending: below the chunk size, not yet flushed
    assert sp.basis.shape[0] == 5 and len(sp.pivots) == 5
    assert sp.contains(A)


def test_coset_coordinates_with_an_unreduced_basis():
    """W[n] in any basis: echelon() makes it reduced, so coordinates times W[n] give back the vectors."""
    from types import SimpleNamespace
    from voaclass.exotic import coset
    p = 2097143
    rng = np.random.default_rng(4)
    B, _ = modp.rref(rng.integers(0, p, (6, 20), dtype=np.uint64), p)
    T = np.triu(rng.integers(1, p, (6, 6), dtype=np.uint64))
    W = coset._mulmod(T, B, p)                     # the same row space, not reduced
    assert coset._echelon_pivots(W) is None
    E = SimpleNamespace(p=p, W={3: W})
    R = coset.CosetEngine.echelon(E, W)
    piv = coset._echelon_pivots(R)
    assert piv is not None and np.array_equal(R, coset._by_pivot(B))
    V = coset._mulmod(rng.integers(0, p, (4, 6), dtype=np.uint64), W, p)
    assert np.array_equal(coset._mulmod(np.ascontiguousarray(V[:, piv]), R, p), V)
    assert coset.CosetEngine.echelon(E, R) is R


def test_echelon_pairs_rows_with_their_own_pivots():
    """A Span flushed in several batches has its rows out of pivot order; reduce needs the pivots of those rows."""
    p = 2097143
    rng = np.random.default_rng(6)
    sp = modp.Span(p, 30, chunk=40)                  # several flushes
    A = rng.integers(0, p, (12, 30), dtype=np.uint64)
    A[:3, :15] = 0                                   # the first batch has its pivots late
    for i in range(0, 12, 3):
        sp.append(A[i:i + 3])
    B = sp.basis
    assert not (np.diff(sp.pivots) > 0).all()        # the order of discovery, not of the pivots
    B2, piv = modp.echelon(B, p)
    assert B2 is B and np.array_equal(piv, sp.pivots)
    from voaclass.exotic.coset import _mulmod
    V = _mulmod(rng.integers(0, p, (5, B.shape[0]), dtype=np.uint64), B, p)
    assert not np.any(modp.reduce(V, *modp.echelon(B, p), p))
    assert np.any(modp.reduce(V, B, modp.rref(B, p)[1], p))      # the old pairing leaves span vectors uncleared
    C, pc = modp.echelon(A, p)                       # not reduced: rref
    assert C.shape[0] == 12 and not np.any(modp.reduce(A, C, pc, p))


def test_mulmod_float_and_kernel_agree():
    """coset._mulmod: the float64 route (p < 2^21, also beyond 2048 columns, in row blocks, unreduced input) and the reduction
    kernel (larger p) both give the exact product."""
    from voaclass.exotic.coset import _mulmod
    rng = np.random.default_rng(7)
    for p, shapes in ((2097143, [(5, 3, 4), (7, 2500, 6), (9, 300, 1), (1, 2049, 3)]), (4611686018427387847, [(5, 30, 4)]),
                      (1000003, [(6, 4100, 5)])):
        for k, r, n in shapes:
            A = rng.integers(0, p, (k, r), dtype=np.uint64)
            B = rng.integers(0, p, (r, n), dtype=np.uint64)
            exact = np.array([[sum(int(a) * int(b) for a, b in zip(A[i], B[:, j])) % p for j in range(n)] for i in range(k)],
                             dtype=np.uint64)
            assert np.array_equal(_mulmod(A, B, p), exact)
            assert np.array_equal(_mulmod(A, B, p, rows=2), exact)
            if p < 2 ** 21:
                assert np.array_equal(_mulmod(A + np.uint64(p), B + np.uint64(3 * p), p), exact)      # unreduced input
    assert _mulmod(np.zeros((3, 0), dtype=np.uint64), np.zeros((0, 4), dtype=np.uint64), 2097143).shape == (3, 4)
