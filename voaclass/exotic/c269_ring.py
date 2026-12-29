"""
No. 269: the C_2-algebra of U through the commutant C (Section "The lattice part and C_2-cofiniteness") and the Zhu quotients
Q_gamma of the rationality step (Section "Rationality", (a)-(f)), modulo the prime p0 = 2097091 of the paper (ideal sqrt5 -> 375455,
sqrt-3 -> 178091).  Everything happens inside the lattice vertex algebra V_K, K = Lambda_C, and its modules V_{K + mu}.

    R = Ring(nmax)                 C_n (n <= nmax) as reduced echelon bases over V_K,n: the raising words of C_[2], C_[3] and the
                                   four vectors of C_[4] (equal to C_n for n <= 8 by Proposition (ii)); modes of any rows of V_K
    glue_classes()                 the 24 classes a != 0 of Lambda / (Lambda_A + K) = Z_5^2: y (K-coordinates mod 1), z (Lambda_A),
                                   the minimal norms nu_K, nu_A, a minimal vector of K + y, and h_a = w - nu_A/2 for the lowest weight
                                   w <= 3 at which U has a vector of a minimal torus weight of the class (U_2 = W_2 exactly; U_3 = W_3
                                   modulo one prime ideal of K)
    bring(R, classes, L, samples)  the modules C psi_a (psi_a: the line of C-singular vectors of weight h_a in V_{K + mu_a}; raising
                                   words of C_[2..6] to the level L above it), the products c_(m) c' (m <= -1 - nu_A), C_2(C), and the
                                   bounds dim B_n <= dim C_n - rank (C_2(C) + products)_n
    zhu(R, ...)                    the quotients Q_gamma = C_{<=N} / (O(C) + relations of the charged Zhu products), the eigenvalues of
                                   [omega_C], the tops of the known modules, and the level-one relations (extensions of the vacuum)

Ranks modulo p0 are lower bounds; the quotient dimensions are upper bounds (Lemma "reduction modulo a prime").
"""
import functools
import itertools
import json
import time
from fractions import Fraction as F
from math import comb, factorial

import numpy as np
import scipy.sparse as sps

from . import modp
from .sector import Sector, lattice_vectors, oscillator_monomials

P = 2097091
IDEAL = (375455, 178091)


def md(x, p=P):
    x = F(x)
    return (x.numerator % p) * pow(x.denominator % p, -1, p) % p


def mulmod(A, B, p=P):
    """A B modulo p for int64 arrays with entries in [0, p), p < 2^21 (chunks of the inner dimension)."""
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    step = 1 << 20
    for s in range(0, A.shape[1], step):
        out = (out + (A[:, s:s + step] @ B[s:s + step]) % p) % p
    return out


def rref(M, p=P):
    B, piv = modp.rref(np.asarray(M, dtype=np.int64) % p, p)
    return B.astype(np.int64), [int(x) for x in piv]


class Span:
    """modp.Span with int64 rows."""

    def __init__(self, n, base=None):
        self.sp = modp.Span(P, n, base=None if base is None or len(base) == 0 else np.asarray(base, dtype=np.int64) % P)

    def append(self, M):
        M = np.asarray(M)
        if M.size:
            self.sp.append(M.astype(np.int64) % P)

    def rank(self):
        return self.sp.rank()

    @property
    def basis(self):
        self.sp.flush()
        return self.sp.basis.astype(np.int64)

    def contains(self, M):
        return self.sp.contains(np.asarray(M, dtype=np.int64) % P)


def nullspace_mod(M, p=P):
    """A basis (rows) of the right kernel of M modulo p."""
    M = np.asarray(M, dtype=np.int64) % p
    ncol = M.shape[1]
    if M.shape[0] == 0:
        return np.eye(ncol, dtype=np.int64)
    R, piv = rref(M, p)
    free = [j for j in range(ncol) if j not in set(piv)]
    out = np.zeros((len(free), ncol), dtype=np.int64)
    for t, f in enumerate(free):
        out[t, f] = 1
        for i, pj in enumerate(piv):
            out[t, pj] = (-R[i, f]) % p
    return out


class Ops:
    """Modes x_(m) of vectors x of V_K (rows over the keys of V_K,g) acting on the blocks (levels) of a sector S (V_K itself or
    V_{K + mu}), modulo P."""

    def __init__(self, S, VK, chunk=48):
        self.S, self.VK, self.chunk = S, VK, chunk

    def size(self, lev):
        return self.S.size(lev, ()) if lev >= 0 else 0

    def _tables(self, sub, g, m, lev):
        keys = self.VK.keys(g, ())
        r_, c_, ai, num, den = self.S.modes([keys[i] for i in sub], m, g, (), lev, ())
        vals = np.asarray(num, dtype=np.int64) % P
        return r_.astype(np.int64), c_.astype(np.int64), ai.astype(np.int64), vals

    def op(self, X, g, m, lev):
        """Sparse matrices (block lev -> block lev + g - m - 1) of the rows of X."""
        X = np.asarray(X, dtype=np.int64) % P
        lt = lev + g - m - 1
        shape = (self.size(lt), self.size(lev))
        out = [sps.csr_matrix(shape, dtype=np.int64) for _ in range(X.shape[0])]
        if shape[0] == 0 or shape[1] == 0 or X.shape[0] == 0:
            return out
        nz = np.nonzero(np.any(X != 0, axis=0))[0]
        for c in range(0, len(nz), self.chunk):
            sub = nz[c:c + self.chunk]
            r_, c_, ai, vals = self._tables(sub, g, m, lev)
            if len(r_) == 0:
                continue
            for t in range(X.shape[0]):
                w = X[t, sub][ai]
                sel = w != 0
                if not sel.any():
                    continue
                M = sps.csr_matrix(((vals[sel] * w[sel]) % P, (r_[sel], c_[sel])), shape=shape)
                M.sum_duplicates()
                M.data %= P
                out[t] = out[t] + M
                out[t].data %= P
        return out

    def apply_all(self, X, g, m, lev, Sv):
        """The rows x_(m) s for the rows x of X and s of Sv (vectors of the block lev): (len(X) len(Sv)) x size(lt), row i len(Sv) + j."""
        X = np.asarray(X, dtype=np.int64) % P
        lt = lev + g - m - 1
        nt, ns, ds = self.size(lt), self.size(lev), Sv.shape[0]
        if nt == 0 or ns == 0 or ds == 0 or X.shape[0] == 0:
            return np.zeros((0, max(nt, 0)), dtype=np.int64)
        nz = np.nonzero(np.any(X != 0, axis=0))[0]
        ST = np.ascontiguousarray(np.asarray(Sv, dtype=np.int64).T % P)
        out = np.zeros((X.shape[0], nt * ds), dtype=np.int64)
        for c in range(0, len(nz), self.chunk):
            sub = nz[c:c + self.chunk]
            r_, c_, ai, vals = self._tables(sub, g, m, lev)
            if len(r_) == 0:
                continue
            T = sps.csr_matrix((vals, (ai * nt + r_, c_)), shape=(len(sub) * nt, ns))
            T.sum_duplicates()
            T.data %= P
            TS = np.asarray(T @ ST) % P
            out = (out + mulmod(X[:, sub], np.ascontiguousarray(TS.reshape(len(sub), nt * ds)))) % P
        return np.ascontiguousarray(out.reshape(X.shape[0], nt, ds).transpose(0, 2, 1).reshape(-1, nt))


class Ring:
    """V_K modulo P with C_n (n <= nmax): reduced echelon bases B_n and pivots (coordinates of v in C_n: v[pivots])."""

    def __init__(self, nmax, log=None):
        from . import c269_coset as cc
        self.cc = cc
        self.GK = cc.data()["K_gram"]
        self.nmax = nmax
        self.VK = Sector(self.GK, lmax=nmax, maxosc=max(12, nmax), modulus=P)
        self.ops = Ops(self.VK, self.VK)
        vk = cc.VK(nmax, P, IDEAL)
        vk.raising(cc.letters(vk), nmax)
        self.C = {}
        for n in range(nmax + 1):
            B = vk.W[n] % P
            if B.shape[0]:
                B, piv = rref(B)
            else:
                piv = []
            self.C[n] = (B.astype(np.int64), np.asarray(piv, dtype=np.int64))
        self.dims = [int(self.C[n][0].shape[0]) for n in range(nmax + 1)]
        self.omega = vk.omega().astype(np.int64)
        (log or (lambda m: None))(f"   C: dimensions {self.dims}")

    def size(self, n):
        return self.VK.size(n, ())

    def keys(self, n):
        return self.VK.keys(n, ())

    def to_C(self, vecs, n):
        """Coordinates in C_n and the number of non-zero entries of the residual (0 for vectors of C_n)."""
        B, pv = self.C[n]
        vecs = np.atleast_2d(np.asarray(vecs, dtype=np.int64)) % P
        co = vecs[:, pv] % P
        res = (vecs - mulmod(co, B)) % P
        return co, int(np.count_nonzero(res))


# ------------------------------------------------------------------------------------------------ the glue classes
@functools.lru_cache(maxsize=None)
def glue_classes():
    """The 24 classes of Lambda / (Lambda_A + K): y in K-coordinates and z in Lambda_A-coordinates (modulo 1), q_K = |y|^2/2 mod 1,
    nu_K, nu_A, a minimal vector of K + y, h_a (None when U has no vector of weight <= 3 in the class).  Lambda_A in the basis Ab
    (LLL-reduced integer kernel), its Gram matrix GA."""
    import flint
    from . import c269
    from . import certificate
    from .c269_coset import data
    GL = c269.gram()
    Kb = data()["Kb"]
    GK = data()["K_gram"]
    M = [[sum(Kb[a][i] * GL[i][j] for i in range(8)) for j in range(8)] for a in range(4)]
    W = 10 ** 6
    L = flint.fmpz_mat([[int(i == j) for j in range(8)] + [W * M[a][i] for a in range(4)] for i in range(8)]).lll()
    Ab = [[int(x) for x in r[:8]] for r in L.tolist() if all(int(x) == 0 for x in r[8:])]
    GA = [[sum(Ab[a][i] * GL[i][j] * Ab[b][j] for i in range(8) for j in range(8)) for b in range(4)] for a in range(4)]
    inv = lambda G: [[F(int(x.p), int(x.q)) for x in row] for row in flint.fmpq_mat(4, 4, [x for r in G for x in r]).inv().tolist()]  # noqa: E731
    GKi, GAi = inv(GK), inv(GA)

    def proj(lam):
        pk = [sum(F(Kb[a][i] * GL[i][j]) * lam[j] for i in range(8) for j in range(8)) for a in range(4)]
        pa = [sum(F(Ab[a][i] * GL[i][j]) * lam[j] for i in range(8) for j in range(8)) for a in range(4)]
        return [sum(GKi[a][b] * pk[b] for b in range(4)) for a in range(4)], [sum(GAi[a][b] * pa[b] for b in range(4)) for a in range(4)]
    red = lambda v: tuple(x % 1 for x in v)                                                   # noqa: E731
    gens = [tuple(map(red, proj([F(int(i == j)) for j in range(8)]))) for i in range(8)]
    grp = {(tuple([F(0)] * 4), tuple([F(0)] * 4))}
    front = list(grp)
    while front:
        new = []
        for y, z in front:
            for gy, gz in gens:
                e = (red([a + b for a, b in zip(y, gy)]), red([a + b for a, b in zip(z, gz)]))
                if e not in grp:
                    grp.add(e)
                    new.append(e)
        front = new
    nK = lambda v: sum(v[i] * GK[i][j] * v[j] for i in range(4) for j in range(4))            # noqa: E731
    nA = lambda v: sum(v[i] * GA[i][j] * v[j] for i in range(4) for j in range(4))            # noqa: E731

    def minima(G, lam):
        b = sum(lam[i] * G[i][j] * lam[j] for i in range(4) for j in range(4))
        while True:
            f = lattice_vectors(G, list(lam), b)
            if f:
                m = min(q for _, q in f)
                return m, [tuple(v) for v, q in f if q == m]
            b += 2
    # the lowest weight of U at the minimal torus weights of each class: U_2 = W_2 (rows of Y), U_3 = W_3 modulo one prime ideal
    T = c269.forms()
    coefA = [c269._coords_in(T, Ab[k]) for k in range(4)]

    def zA_of_weight(w):
        n = [sum(c * wa for c, wa in zip(cf, w)) for cf in coefA]
        return tuple(sum(GAi[i][j] * n[j] for j in range(4)) for i in range(4))
    weights = {2: {zA_of_weight(c269.weight_of(y)) for y in c269.y_vectors()}}
    E = c269.engine(3)
    p = certificate.split_primes(c269.K, 1)[0]
    Wr = E.raising_spans(p, [c269.K.ideals(p)[0]], [{(0, E.zero): np.ones((1, 1), dtype=np.uint64)}], 3)[0]
    weights[3] = {zA_of_weight(w) for (n, w), B in Wr.items() if n == 3 and B.shape[0]}
    out = []
    for y, z in sorted(grp):
        if not any(y):
            continue
        nuK, minK = minima(GK, y)
        nuA, minA = minima(GA, z)
        h = None
        for w in (2, 3):
            if any(v in weights[w] for v in minA):
                h = w - nuA / 2
                break
        out.append({"y": list(y), "z": list(z), "qK": (nK(y) / 2) % 1, "nu_K": nuK, "nu_A": nuA, "shift_min": list(min(minK)),
                    "h_C": h})
    return {"Ab": Ab, "GA": GA, "GK": GK, "Kb": Kb, "classes": out}


# ------------------------------------------------------------------------------------------------ modules C psi_a and products
def sector(GK, lam, lmax):
    """V_{K + lam} (V_K for lam None or integral) by levels modulo P; keys carry the integer part n of a momentum n + lam."""
    coset = any(F(x).denominator != 1 for x in lam) if lam is not None else False
    S = Sector(GK, shift=list(lam) if coset else None, lmax=lmax, maxosc=12, modulus=P)
    S.lam_ = [F(x) for x in lam] if coset else [F(0)] * len(GK)
    return S


def singular_line(R, so, lt):
    """The C-singular vectors (killed by the lowering modes of C_2, C_3, C_4) at the level lt of the sector: a basis (rows)."""
    rows = []
    for g in (2, 3, 4):
        for dl in range(1, lt + 1):
            for M in so.op(R.C[g][0], g, g - 1 + dl, lt):
                if M.nnz:
                    rows.append(M.toarray())
    return nullspace_mod(np.vstack(rows)) if rows else np.eye(so.size(lt), dtype=np.int64)


def build_module(R, so, psi, lt, L, letters):
    """(C psi)_l for lt <= l <= L: the raising words of the basis vectors of C_g (g in letters) on psi."""
    M = {lt: rref(np.asarray(psi)[None, :])[0]}
    for ell in range(lt + 1, L + 1):
        span = Span(so.size(ell))
        for k in range(1, ell - lt + 1):
            src = M.get(ell - k)
            if src is None or src.shape[0] == 0:
                continue
            for g in letters:
                if g in R.C and R.C[g][0].shape[0]:
                    rows = so.apply_all(R.C[g][0], g, g - 1 - k, ell - k, src)
                    if rows.shape[0]:
                        span.append(rows)
        M[ell] = span.basis if span.rank() else np.zeros((0, so.size(ell)), dtype=np.int64)
    return M


class Product:
    """c_(m) c' for c in the sector K + lambda and c' in the sector K - lambda, through the rank-5 kernel of the first sector (basis
    (k_1..k_4, lambda), extended Gram matrix): the product lands in the momenta of K with oscillators in five colours, the fifth
    (lambda(-j)) rewritten as sum_i lambda_i k_i(-j); the cocycle of the extended lattice only rescales each product."""

    def __init__(self, R, Sp, Sm, lam):
        self.R, self.Sp, self.Sm, self.lam = R, Sp, Sm, [F(x) for x in lam]
        self._out, self._phi = {}, {}

    def out_keys(self, n):
        if n not in self._out:
            keys = []
            for lev in range(n + 1):
                for v in self.R.VK.vec.get((lev, ()), ()):
                    b = tuple(v) + (0,)
                    keys.extend((b, osc) for osc in oscillator_monomials(n - lev, 5))
            self._out[n] = keys
        return self._out[n]

    def phi(self, n):
        if n not in self._phi:
            keysK = {k: i for i, k in enumerate(self.R.keys(n))}
            lam = [md(x) for x in self.lam]
            R_, C_, V_ = [], [], []
            for j, (b, osc) in enumerate(self.out_keys(n)):
                terms = {tuple(sorted([o for o in osc if o[1] < 4], reverse=True)): 1}
                for mode in [o[0] for o in osc if o[1] == 4]:
                    nt = {}
                    for mon, cf in terms.items():
                        for i in range(4):
                            if lam[i]:
                                key = tuple(sorted(mon + ((mode, i),), reverse=True))
                                nt[key] = (nt.get(key, 0) + cf * lam[i]) % P
                    terms = nt
                for mon, cf in terms.items():
                    if cf:
                        R_.append(keysK[(tuple(b[:4]), mon)])
                        C_.append(j)
                        V_.append(cf)
            M = sps.csr_matrix((np.array(V_, dtype=np.int64), (R_, C_)), shape=(len(keysK), len(self.out_keys(n))))
            M.sum_duplicates()
            M.data %= P
            self._phi[n] = M
        return self._phi[n]

    def apply(self, x, l1, Y, l2, n):
        """The vectors of V_K,n: x_(m) y for the rows y of Y (level l2 of the sector -lambda), x a vector of level l1 of +lambda."""
        m = l1 + l2 + 1 - n
        keys1 = self.Sp.keys(l1, ())
        encY = self.Sm.encoded(l2, ()).copy()
        encY[:, 4] = -encY[:, 4]                                    # the coset coordinate of -lambda in the basis (k, lambda)
        out = self.out_keys(n)
        K = self.Sp.K
        tgt = K.target(encoded=K.encode(out))
        nz = np.nonzero(np.asarray(x) % P)[0]
        R_, C_, V_ = [], [], []
        for t in nz:
            rows, cols, num, den = tgt.block(keys1[t], m, encY)
            if len(rows) == 0:
                continue
            R_.append(rows.astype(np.int64))
            C_.append(cols.astype(np.int64))
            V_.append(np.asarray(num, dtype=np.int64) % P * int(x[t]) % P)
        if not R_:
            return np.zeros((Y.shape[0], self.R.size(n)), dtype=np.int64)
        Z = sps.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(len(out), encY.shape[0]))
        Z.sum_duplicates()
        Z.data %= P
        Wm = np.asarray(Z @ (np.asarray(Y, dtype=np.int64).T % P)) % P
        V = np.asarray(self.phi(n) @ Wm) % P
        return np.ascontiguousarray(V.T)


def c2_spaces(R, N):
    """C_2(C)_n in the coordinates of C_n: L_-1 C_{n-1} + sum_{2 <= g <= (n-1)/2} C_g (-2) C_{n-1-g}."""
    out = {}
    for n in range(2, N + 1):
        sp_ = Span(R.dims[n])
        V = R.ops.apply_all(R.omega[None, :], 2, 0, n - 1, R.C[n - 1][0])
        if V.shape[0]:
            sp_.append(R.to_C(V, n)[0])
        for g in range(2, (n - 1) // 2 + 1):
            k = n - 1 - g
            if R.dims[g] == 0 or R.dims[k] == 0:
                continue
            V = R.ops.apply_all(R.C[g][0], g, -2, k, R.C[k][0])
            if V.shape[0]:
                sp_.append(R.to_C(V, n)[0])
        out[n] = sp_.basis if sp_.rank() else np.zeros((0, R.dims[n]), dtype=np.int64)
    return out


def bring(R, nmax=8, L=5, letters=(2, 3, 4, 5, 6), samples=3, seed=1, classes_q=(F(1, 5), F(3, 5), F(4, 5)), max_classes=None,
          log=None, units=None):
    """The bounds dim B_n <= dim C_n - rank (C_2(C) + products of the classes)_n, class by class (in the order of the norm
    classes q_K = 1/5, 3/5, 4/5; the products c_(m) c', c in (C psi_a)_l1, c' in (C psi_-a)_l2: c = `samples` random combinations
    of the basis of the level l1, or every basis vector for samples=None).  Every product is checked to lie in C_n ("bad": the
    non-zero entries of the residuals).  `units`: a stage.Units (full mode) checkpointing each class (key class<i>: its record,
    the spans I_n after it and the state of the random generator)."""
    from . import stage
    U = units if units is not None else stage.Units()
    log = log or (lambda m: None)
    rng = np.random.default_rng(seed)
    gl = glue_classes()
    GK = gl["GK"]
    C2 = c2_spaces(R, nmax)
    I = {n: Span(R.dims[n], base=C2[n]) for n in range(2, nmax + 1)}
    rep = {"R_C": {str(n): int(R.dims[n] - C2[n].shape[0]) for n in C2}, "classes": []}
    todo = [c for q in classes_q for c in gl["classes"] if c["qK"] == q]
    if max_classes is not None:
        todo = todo[:max_classes]
    for ci, cls in enumerate(todo):
        key = f"class{ci:02d}"
        if U.done(key):
            try:
                st = U.load(key)
                for n in I:
                    I[n].sp.basis, I[n].sp.pivots = st["I"][str(n)]
                    I[n].sp.pending, I[n].sp.size = [], 0
                rng.bit_generator.state = st["rng"]
                rep["classes"].append(st["info"])
                rep["B"] = st["B"]
                continue
            except Exception:                         # an unreadable checkpoint: recompute this class
                pass
        t0 = time.time()
        lam = cls["shift_min"]
        Sp, Sm = sector(GK, lam, L), sector(GK, [-x for x in lam], L)
        sop, som = Ops(Sp, R.VK), Ops(Sm, R.VK)
        lt = cls["h_C"] - cls["nu_K"] / 2
        assert lt.denominator == 1
        lt = int(lt)
        mods, lines = [], []
        for so in (sop, som):
            ker = singular_line(R, so, lt)
            lines.append(int(ker.shape[0]))
            if ker.shape[0] != 1:
                raise ArithmeticError(f"class {cls['y']}: {ker.shape[0]} singular vectors at level {lt}")
            mods.append(build_module(R, so, ker[0], lt, L, letters))
        Mp, Mm = mods
        pr = Product(R, Sp, Sm, lam)
        info = {"y": [str(x) for x in cls["y"]], "qK": str(cls["qK"]), "h_C": str(cls["h_C"]), "singular_lines": lines,
                "dims_plus": {str(l): int(Mp[l].shape[0]) for l in sorted(Mp)}, "dims_minus": {str(l): int(Mm[l].shape[0]) for l in sorted(Mm)},
                "new": {}, "bad": {}}
        for n in range(4, nmax + 1):
            before = I[n].rank()
            bad = 0
            for l1 in range(lt, n - 2 - lt + 1):
                for l2 in range(lt, n - 2 - l1 + 1):
                    if l1 > L or l2 > L or Mp[l1].shape[0] == 0 or Mm[l2].shape[0] == 0:
                        continue
                    if samples is None:                          # every basis vector of the level l1
                        xs = list(Mp[l1])
                    elif Mp[l1].shape[0] == 1:
                        xs = [Mp[l1][0]]
                    else:                                        # random combinations of the basis of the level l1
                        xs = [(rng.integers(0, P, size=Mp[l1].shape[0]) @ Mp[l1]) % P for _ in range(samples)]
                    for x in xs:
                        V = pr.apply(x, l1, Mm[l2], l2, n)
                        co, res = R.to_C(V, n)
                        bad += res
                        I[n].append(co)
            info["new"][str(n)] = int(I[n].rank() - before)
            info["bad"][str(n)] = int(bad)
        info["seconds"] = round(time.time() - t0)
        rep["classes"].append(info)
        rep["B"] = {str(n): int(R.dims[n] - I[n].rank()) for n in range(2, nmax + 1)}
        U.save(key, {"info": info, "B": rep["B"], "rng": rng.bit_generator.state,
                     "I": {str(n): (I[n].sp.basis, I[n].sp.pivots) for n in I}}, time.time() - t0)
        log(f"   class {info['y']} (q {info['qK']}): modules {info['dims_plus']}; new {info['new']}; B {rep['B']} [{info['seconds']} s]")
    return rep


# ------------------------------------------------------------------------------------------------ the Zhu quotients
def binom_mod(r, m):
    out = 1
    for i in range(m):
        out = out * md(F(r) - i) % P
    return out * pow(factorial(m) % P, -1, P) % P


def rational(x, bound=4000):
    x %= P
    for b in range(1, bound + 1):
        a = (x * b) % P
        if a > P // 2:
            a -= P
        if abs(a) <= bound:
            return F(a, b)
    return None


class Zhu:
    """The Zhu quotients of the rationality step with the relations of weights <= N (default 6), built from C_{<=N}, the modules
    C psi_a of the classes with a C-singular line (letters of weights <= `letters`) and all products of weight <= N."""

    def __init__(self, N=6, letters=5, log=None):
        self.log = log or (lambda m: None)
        self.N = N
        R = self.R = Ring(N, log=self.log)
        gl = self.gl = glue_classes()
        GA, GK = gl["GA"], gl["GK"]
        self.GA, self.GK = GA, GK
        dims = self.dims = R.dims
        self.off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
        self.DT = int(self.off[-1])
        self.wt_of = np.concatenate([[n] * dims[n] for n in range(N + 1)]).astype(int)
        self._cprod = {}
        t0 = time.time()
        # O(C)
        relO = Span(self.DT)
        for g in range(2, N):
            for k in range(0, N - g):
                if dims[g] == 0 or dims[k] == 0:
                    continue
                acc = np.zeros((dims[g], dims[k], self.DT), dtype=np.int64)
                for j in range(g + 1):
                    acc = (acc + comb(g, j) * self.cproduct(g, k, g + k + 1 - j)) % P
                relO.append(acc.reshape(-1, self.DT))
        self.Ob = relO.basis
        self.log(f"   O(C): rank {self.Ob.shape[0]} of {self.DT} [{time.time() - t0:.0f} s]")
        # cosets of Lambda_A in its dual: the minimal vectors (Vor) and the vectors of each coset needed
        self.cosets = [("zero", [F(0)] * 4, None)] + [(str(i), c["z"], c) for i, c in enumerate(gl["classes"])]
        self.Vor, self.vecs = {}, {}
        dmax = max(0, (N - 2) // 2)
        for name, z, cls in self.cosets:
            b0 = self.norm(z)
            while True:
                f = lattice_vectors(GA, list(z), b0)
                if any(q > 0 or name == "zero" for v, q in f):
                    break
                b0 += 2
            numin = min(q for v, q in f) if name != "zero" else F(0)
            allv = lattice_vectors(GA, list(z), numin + 2 * dmax + (2 if name == "zero" else 0))
            self.vecs[name] = (numin, [(tuple(v), q) for v, q in allv if any(v)])
            for v, q in allv:
                if q == numin:
                    self.Vor[tuple(v)] = numin
            if name == "zero":
                self.Vor[tuple([F(0)] * 4)] = F(0)
        # charged sectors: modules and products
        self.sect = {}
        for name, z, cls in self.cosets:
            if cls is None or cls["h_C"] is None:
                continue
            lam = cls["shift_min"]
            lt = int(cls["h_C"] - cls["nu_K"] / 2)
            Lc = N - 2 - lt
            if Lc < lt:
                continue
            Sp, Sm = sector(GK, lam, Lc), sector(GK, [-x for x in lam], Lc)
            mods = []
            for S in (Sp, Sm):
                so = Ops(S, R.VK)
                ker = singular_line(R, so, lt)
                if ker.shape[0] != 1:
                    mods = None
                    break
                mods.append(build_module(R, so, ker[0], lt, Lc, tuple(g for g in (2, 3, 4, 5, 6) if g <= min(N, letters))))
            if mods is None:
                continue
            Mp, Mm = mods
            pr = Product(R, Sp, Sm, lam)
            prods = {}
            for l1 in range(lt, Lc + 1):
                for l2 in range(lt, N - 2 - l1 + 1):
                    if Mp[l1].shape[0] == 0 or Mm[l2].shape[0] == 0:
                        continue
                    for n in range(0, N + 1):
                        if dims[n] == 0:
                            continue
                        arr = np.zeros((Mp[l1].shape[0], Mm[l2].shape[0], self.DT), dtype=np.int64)
                        for i in range(Mp[l1].shape[0]):
                            arr[i] = self.put(n, pr.apply(Mp[l1][i], l1, Mm[l2], l2, n))
                        prods[(l1, l2, n)] = arr
            self.sect[name] = {"lt": lt, "Lc": Lc, "prods": prods, "mdims": [int(Mp[l].shape[0]) for l in range(lt, Lc + 1)]}
        self.log(f"   charged sectors with products: {len(self.sect)} [{time.time() - t0:.0f} s]")
        # omega_C (the multiple of the basis vector of C_2 with omega_(1) omega = 2 omega)
        v2 = R.C[2][0][0]
        vv = np.asarray(R.ops.op(v2[None, :], 2, 1, 2)[0] @ v2) % P
        j0 = int(np.flatnonzero(v2)[0])
        self.om = (2 * pow(int(vv[j0]) * pow(int(v2[j0]), -1, P) % P, -1, P) * v2) % P
        self._sec = {}

    def norm(self, v):
        return sum(F(v[i]) * self.GA[i][j] * F(v[j]) for i in range(4) for j in range(4))

    def ipA(self, v, w):
        return sum(F(v[i]) * self.GA[i][j] * F(w[j]) for i in range(4) for j in range(4))

    def put(self, n, vecs):
        co, res = self.R.to_C(vecs, n)
        if res:
            raise ArithmeticError(f"a vector outside C_{n}")
        out = np.zeros((co.shape[0], self.DT), dtype=np.int64)
        out[:, self.off[n]:self.off[n + 1]] = co
        return out

    def cproduct(self, g, k, n):
        """u_(g + k - n - 1) v for the basis vectors u of C_g, v of C_k, in the coordinates of C_{<=N}: (dims g, dims k, DT)."""
        key = (g, k, n)
        if key not in self._cprod:
            dims, N = self.dims, self.N
            res = np.zeros((dims[g], dims[k], self.DT), dtype=np.int64)
            if 0 <= n <= N and dims[n] and dims[g] and dims[k]:
                if g == 0:
                    if n == k:
                        res[0] = self.put(k, self.R.C[k][0])
                else:
                    V = self.R.ops.apply_all(self.R.C[g][0], g, g + k - n - 1, k, self.R.C[k][0])
                    if V.shape[0]:
                        res = self.put(n, V).reshape(dims[g], dims[k], self.DT)
            self._cprod[key] = res
        return self._cprod[key]

    # -------------------------------------------------------------------- the known modules
    def known_tops(self):
        """The tops of U, N (the roots of Lambda outside h) and of the three non-trivial cosets of Lambda, by torus weight."""
        import sympy as sp
        from . import c269
        GL = c269.gram()
        Ab, Kb, GA, GK = self.gl["Ab"], self.gl["Kb"], self.GA, self.GK
        GAi, GKi, GLs = sp.Matrix(GA).inv(), sp.Matrix(GK).inv(), sp.Matrix(GL)
        tofr = lambda col: tuple(F(int(x.p), int(x.q)) for x in col)                          # noqa: E731
        pA = lambda x: tofr(GAi * (sp.Matrix(Ab) * GLs * sp.Matrix(x)))                       # noqa: E731
        pK = lambda x: tofr(GKi * (sp.Matrix(Kb) * GLs * sp.Matrix(x)))                       # noqa: E731
        GLi = GLs.inv()
        nonint = [(j, sum(F(int(GLi[i, j].p), int(GLi[i, j].q)) * GL[i][k] * F(int(GLi[k, j].p), int(GLi[k, j].q)) for i in range(8) for k in range(8)))
                  for j in range(7) if any(GLi[i, j].q != 1 for i in range(8))]
        j56 = min(nonint, key=lambda t: t[1])[0]
        w56 = [F(int(GLi[i, j56].p), int(GLi[i, j56].q)) % 1 for i in range(8)]
        w2 = [F(0)] * 7 + [F(1, 2)]
        out = {}
        for nm, sh in (("(1,2)", w2), ("(56,1)", w56), ("(56,2)", [(x + y) % 1 for x, y in zip(w56, w2)])):
            f = lattice_vectors(GL, sh, 3)
            m = min(q for v, q in f)
            out[nm] = {"h": m / 2, "vecs": [(pA(v), pK(v)) for v, q in f if q == m]}
        roots = [v for v, q in lattice_vectors(GL, None, 2) if q == 2]
        out["N"] = {"h": F(1), "vecs": [(g_, m_) for g_, m_ in ((pA(v), pK(v)) for v in roots) if g_ in self.Vor and any(g_)]}
        for nm in out:
            ws = set(g_ for g_, m_ in out[nm]["vecs"])
            out[nm]["maxnorm"] = max(self.Vor.get(g_, F(99)) for g_ in ws)
            out[nm]["lexmax"] = max(ws)
        return out

    def sector_rep(self, mu0, lev_norm):
        """o(c) for the basis vectors c of C_{<=N} on the block of V_{K + mu0} holding the states of norm lev_norm."""
        ck = (tuple(x % 1 for x in mu0), lev_norm)
        if ck not in self._sec:
            coset = any(F(x).denominator != 1 for x in mu0)
            S = sector(self.GK, list(mu0) if coset else None, 0)
            lev = int((lev_norm - 2 * S.top) / 2)
            if lev > 0:
                S = sector(self.GK, list(mu0) if coset else None, lev)
            so = Ops(S, self.R.VK)
            keys = S.keys(lev, ())
            mats = [None] * self.DT
            mats[0] = sps.identity(len(keys), dtype=np.int64, format="csr")
            for l in range(2, self.N + 1):
                if self.dims[l]:
                    for i, M in enumerate(so.op(self.R.C[l][0], l, l - 1, lev)):
                        mats[int(self.off[l]) + i] = M.tocsr()
            self._sec[ck] = (S, lev, keys, mats, coset, tuple(mu0))
        return self._sec[ck]

    def top_rep(self, vecs_, gamma):
        mus = [m_ for g_, m_ in vecs_ if g_ == gamma]
        if not mus:
            return None
        S, lev, keys, mats, coset, sh = self.sector_rep(mus[0], self.normK(mus[0]))
        pos = {k: t for t, k in enumerate(keys)}
        idx = []
        for m_ in mus:
            n_ = self._sector_index(S, m_, coset)
            idx.append(pos[(n_ + (1,) if coset else n_, ())])
        Rho = np.zeros((self.DT, len(idx), len(idx)), dtype=np.int64)
        leak = 0
        for j in range(self.DT):
            sub = mats[j][:, idx]
            Rho[j] = np.asarray(sub[idx, :].todense()) % P
            leak += int(sub.count_nonzero() - np.count_nonzero(Rho[j]))
        return Rho, leak

    def _sector_index(self, S, m_, coset):
        """The integer part n of a momentum m_ = n + lam of the sector S (keys carry n)."""
        if not coset:
            return tuple(int(x) for x in m_)
        return tuple(int(F(x) - F(y)) for x, y in zip(m_, S.lam_))

    def normK(self, v):
        return sum(F(v[i]) * self.GK[i][j] * F(v[j]) for i in range(4) for j in range(4))

    # -------------------------------------------------------------------- one highest weight
    def analyse(self, beta, max_norm=True, known=None):
        Vor, N, DT, dims, off, R = self.Vor, self.N, self.DT, self.dims, self.off, self.R

        def allowed(t):
            if max_norm:
                return t in Vor and Vor[t] <= Vor[beta]
            return t in Vor and tuple(t) <= tuple(beta)
        rel = Span(DT, base=self.Ob)
        for name, z, cls in self.cosets:
            numin, lst = self.vecs[name]
            cases = set()
            for al, n_ in lst:
                t = tuple(b - x for b, x in zip(beta, al))
                if not allowed(t):
                    cases.add((int((n_ - numin) / 2), self.ipA(al, beta), n_))
            if name == "zero":
                for (dd, s, nu) in cases:
                    nu_i = int(nu)
                    for g in range(0, N + 1):
                        for k in range(0, N + 1 - g - nu_i):
                            if dims[g] == 0 or dims[k] == 0:
                                continue
                            acc = np.zeros((dims[g], dims[k], DT), dtype=np.int64)
                            for m in range(0, g + k + nu_i + 1):
                                n = g + k + nu_i - m
                                if n > N or dims[n] == 0:
                                    continue
                                acc = (acc + binom_mod(F(g) + F(nu_i, 2) + s, m) * self.cproduct(g, k, n)) % P
                            rel.append(acc.reshape(-1, DT))
                continue
            if name not in self.sect:
                continue
            S_ = self.sect[name]
            for (dd, s, nu) in cases:
                done = set()
                for (l1, l2, n) in S_["prods"]:
                    if (l1, l2) in done:
                        continue
                    done.add((l1, l2))
                    lead = l1 + l2 + 2 + 2 * dd
                    if lead > N:
                        continue
                    acc = None
                    for m in range(0, lead + 1):
                        if (l1, l2, lead - m) not in S_["prods"]:
                            continue
                        term = binom_mod(F(l1 + 1 + dd) + s, m) * S_["prods"][(l1, l2, lead - m)]
                        acc = term % P if acc is None else (acc + term) % P
                    if acc is not None:
                        rel.append(acc.reshape(-1, DT))
        Rb = rel.basis
        Rr_, piv_ = rref(np.ascontiguousarray(Rb[:, ::-1]))
        Rr = np.ascontiguousarray(Rr_[:, ::-1])
        piv = [DT - 1 - int(x) for x in piv_]
        free = [j for j in range(DT) if j not in set(piv)]
        res = {"beta": [str(x) for x in beta], "lattice_weight": str(Vor[beta] / 2), "dim": len(free),
               "weights_of_classes": [int(self.wt_of[j]) for j in free]}
        if known is not None:
            blocks, kn = [], []
            if not any(beta):
                Rho = np.zeros((DT, 1, 1), dtype=np.int64)
                Rho[0, 0, 0] = 1
                blocks.append(Rho.reshape(DT, -1))
                kn.append({"module": "U", "dim": 1, "relations_hold": True})
            for nm, kt in known.items():
                if (kt["maxnorm"] != Vor[beta]) if max_norm else (kt["lexmax"] != beta):
                    continue
                got = self.top_rep(kt["vecs"], beta)
                if got is None:
                    continue
                Rho, leak = got
                flat = Rho.reshape(DT, -1)
                bad = int(np.count_nonzero(mulmod(Rb % P, flat)))
                kn.append({"module": nm, "dim": int(Rho.shape[1]), "relations_hold": bad == 0, "leak": leak})
                if bad == 0:
                    blocks.append(flat)
            img = np.hstack(blocks) if blocks else None
            rk = len(rref(img)[1]) if blocks else 0
            low = int(off[min(4, N) + 1])
            res["image_rank_weights_le_4"] = len(rref(img[:low])[1]) if blocks else 0
            res["known"] = kn
            res["image_rank"] = rk
            res["saturated"] = bool(rk == len(free))
        if not free:
            return res
        if any(self.wt_of[j] + 2 > N for j in free):
            res["incomplete"] = True
            return res

        def cls_of(v):
            v = v % P
            v = (v - mulmod(v[None, piv], Rr)[0]) % P
            return v[free]
        Om = np.zeros((len(free), len(free)), dtype=np.int64)
        for t_, j in enumerate(free):
            n = int(self.wt_of[j])
            b = R.C[n][0][j - off[n]]
            acc = np.zeros(DT, dtype=np.int64)
            for m, cf in ((-1, 1), (0, 2), (1, 1)):
                nn = n + 2 - m - 1
                if nn < 0 or dims[nn] == 0:
                    continue
                V = R.ops.apply_all(self.om[None, :], 2, m, n, b[None, :])
                acc = (acc + cf * self.put(nn, V)[0]) % P
            Om[:, t_] = cls_of(acc)
        import flint
        cp = flint.nmod_mat(len(free), len(free), [int(x) for x in Om.ravel()], P).charpoly()
        vals = []
        for f_, e_ in cp.factor()[1]:
            if f_.degree() == 1:
                c0, c1 = [int(c) for c in f_.coeffs()]
                e = rational((-c0 * pow(c1, -1, P)) % P)
                vals.append({"omega_C": str(e), "h": str(e + Vor[beta] / 2) if e is not None else None, "multiplicity": int(e_)})
            else:
                vals.append({"factor_degree": int(f_.degree()), "multiplicity": int(e_)})
        res["values"] = vals
        return res

    def run(self, max_norm=True, known=True):
        kt = self.known_tops() if known else None
        cand = sorted(self.Vor, key=lambda v: (self.Vor[v], tuple(v)))
        return [self.analyse(b, max_norm=max_norm, known=kt) for b in cand]

    # -------------------------------------------------------------------- extensions of the vacuum
    def level_one(self):
        """The level-one relations (Section (f)): their rank on the torus-neutral weight-one spaces of N and of the coset (56, 2),
        and the validation on the top of the coset (1, 2)."""
        N, DT, dims, off, R = self.N, self.DT, self.dims, self.off, self.R
        rel = Span(DT)
        e0 = np.zeros((1, DT), dtype=np.int64)
        e0[0, 0] = 1
        rel.append(e0)
        count = {"neutral": 0, "lattice": 0, "charged": 0}
        charged_rows = []
        for g in range(2, N + 1):
            for k in range(0, N + 1):
                if dims[g] == 0 or dims[k] == 0:
                    continue
                for nn_ in range(2, N + 2 - g - k):
                    lead = g + k + nn_ - 1
                    acc = np.zeros((dims[g], dims[k], DT), dtype=np.int64)
                    for j in range(0, g):
                        acc = (acc + comb(g - 1, j) * self.cproduct(g, k, lead - j)) % P
                    rel.append(acc.reshape(-1, DT))
                    count["neutral"] += dims[g] * dims[k]
        numin0, lst0 = self.vecs["zero"]
        for nu in sorted(set(int(n_) for v, n_ in lst0)):
            for g in range(2, N + 1):
                for k in range(0, N + 1):
                    if dims[g] == 0 or dims[k] == 0:
                        continue
                    for nn_ in range(2, N + 2 - g - k - nu):
                        lead = g + k + nn_ + nu - 1
                        acc = np.zeros((dims[g], dims[k], DT), dtype=np.int64)
                        for j in range(0, g + nu // 2):
                            if lead - j < 0:
                                break
                            acc = (acc + comb(g + nu // 2 - 1, j) * self.cproduct(g, k, lead - j)) % P
                        rel.append(acc.reshape(-1, DT))
                        count["lattice"] += dims[g] * dims[k]
        for name, z, cls in self.cosets:
            if name not in self.sect:
                continue
            numin, lst = self.vecs[name]
            S_ = self.sect[name]
            pairs_ = sorted(set((l1, l2) for (l1, l2, n) in S_["prods"]))
            for dd in sorted(set(int((n_ - numin) / 2) for v, n_ in lst)):
                for (l1, l2) in pairs_:
                    nn_ = 2
                    while l1 + l2 + 1 + 2 * dd + nn_ <= N:
                        lead = l1 + l2 + 1 + 2 * dd + nn_
                        acc = None
                        for j in range(0, l1 + dd + 1):
                            if (l1, l2, lead - j) not in S_["prods"]:
                                continue
                            term = comb(l1 + dd, j) * S_["prods"][(l1, l2, lead - j)]
                            acc = term % P if acc is None else (acc + term) % P
                        if acc is not None:
                            rel.append(acc.reshape(-1, DT))
                            count["charged"] += acc.shape[0] * acc.shape[1]
                            charged_rows.append(acc.reshape(-1, DT))
                        nn_ += 1
        Rb = rel.basis
        Rr_, piv_ = rref(np.ascontiguousarray(Rb[:, ::-1]))
        Rr = np.ascontiguousarray(Rr_[:, ::-1])
        piv = [DT - 1 - int(x) for x in piv_]
        free = [j for j in range(DT) if j not in set(piv)]
        v = np.zeros(DT, dtype=np.int64)
        v[off[2]:off[3]] = R.to_C(self.om[None, :], 2)[0][0]
        v = (v - mulmod(v[None, piv], Rr)[0]) % P
        byw = {}
        for j in free:
            byw[str(int(self.wt_of[j]))] = byw.get(str(int(self.wt_of[j])), 0) + 1
        KNOWN = self.known_tops()
        checks = {}
        mus = [m_ for g_, m_ in KNOWN["(1,2)"]["vecs"] if not any(g_)]
        Sv = sector(self.GK, list(mus[0]), 1)
        sov = Ops(Sv, R.VK)
        n0, n1 = sov.size(0), sov.size(1)
        flat = np.zeros((DT, n1 * n0), dtype=np.int64)
        for l in range(2, N + 1):
            if dims[l]:
                for i, M in enumerate(sov.op(R.C[l][0], l, l - 2, 0)):
                    flat[int(off[l]) + i] = np.asarray(M.todense()).reshape(-1) % P
        CR = np.vstack(charged_rows) % P
        tot = mulmod(CR, flat)
        by_w = [int(np.count_nonzero(mulmod(CR[:, off[l]:off[l + 1]], flat[off[l]:off[l + 1]]))) for l in range(2, N + 1)]
        checks["charged_on_(1,2)"] = {"relations": int(CR.shape[0]), "top": n0, "level_one": n1,
                                      "nonzero_entries_of_the_sum": int(np.count_nonzero(tot)), "nonzero_entries_by_weight": by_w}
        inv = np.array([0 if self.wt_of[j] < 2 else pow(int(self.wt_of[j]) - 1, -1, P) for j in range(DT)], dtype=np.int64)
        spaces = {"N": (tuple([F(0)] * 4), F(2))}
        mus = [m_ for g_, m_ in KNOWN["(56,2)"]["vecs"] if not any(g_)]
        if mus:
            spaces["(56,2)"] = (mus[0], self.normK(mus[0]))
        for nm, (mu0, nk) in spaces.items():
            S, lev, keys, mats, coset, sh = self.sector_rep(mu0, nk)
            m_ = len(keys)
            fl = np.zeros((DT, m_ * m_), dtype=np.int64)
            for j in range(DT):
                if inv[j]:
                    fl[j] = (np.asarray(mats[j].todense()).reshape(-1) % P) * int(inv[j]) % P
            Dm = mulmod(Rb % P, fl).reshape(-1, m_)
            checks[nm] = {"dim": m_, "rank": len(rref(Dm)[1])}
        return {"p": P, "nmax": N, "dim_C": [int(x) for x in dims], "relations": count, "rank": int(Rb.shape[0]),
                "classes_left_by_weight": byw, "omega_in_span": not bool(np.any(v)), "known_modules": checks}
