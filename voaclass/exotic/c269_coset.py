"""
The commutant C = Com_U(V_{Lambda_A}) = U cap V_{Lambda_C} of No. 269, inside the lattice vertex operator algebra V_K of the rank-4
lattice K = Lambda_C (Part III, Section "No. 269", Proposition "certified computation" (ii)).  Data: data/exotic/269/coset.json
(the basis Kb of K in Lambda, its Gram matrix, exact bases of C_[2], C_[3] and the vectors of C_[4] that the raising words of
C_[2], C_[3] miss, in the coordinates of V_K).

Transport.  V_K -> V_Lambda, k_a(-n) e^x -> eta(x) (sum_i Kb[a][i] alpha_i(-n)) e^{x Kb}: both lattice kernels use the cocycle
eps(u, v) = (-1)^{u^T E v}, E = 1 + strict upper triangle of the Gram matrix modulo 2 in their own bases; D = Kb E_Lambda Kb^T - E_K
is symmetric modulo 2 and eta(x) = (-1)^{q(x)}, q(x) = sum_{a<b} D_ab x_a x_b + sum_a D_aa x_a (x_a - 1)/2.

Modulo the prime p0 = 2097091 of the paper (an ideal of degree one: sqrt5 -> 375455, sqrt-3 -> 178091):
    VK(p).raising(letters, nmax)       ranks of the raising words of the letters (lower bounds for dim C_[n])
    VK(p).module_qp(letters, nmax, target)   ranks of QP(M)_n, M = C . (V_K)_1: the vectors P_n t_(g-1-j) q, q in QP(M)_{n-j}, t a
                                       letter of weight g, P_n the projector on ker L_1 along L_-1; dim C_[n] <= dim V_K,n - sum_{m<=n}
                                       rank QP(M)_m (an upper bound; one prime suffices, Lemma "reduction modulo a prime" (a))
"""
import functools
import json
import os
import time
from fractions import Fraction as F

import numpy as np
import scipy.sparse as sps

from . import exact, modp, stage
from .field import Field
from .sector import Sector
from .coset import Transport, check_homomorphism, eps_matrix  # noqa: F401  (re-exported for c269)

DATA = os.path.join(stage.ROOT, "data", "exotic", "269", "coset.json")
K = Field(5, -3)
P0 = 2097091
IDEAL0 = (375455, 178091)
DIM_C = [1, 0, 1, 6, 21, 56, 151, 364, 857]


@functools.lru_cache(maxsize=None)
def data():
    with open(DATA) as f:
        return json.load(f)


def vectors(name):
    return [exact.KVec.from_json(K, v) for v in data()[name]]


# eps_matrix, Transport and check_homomorphism are the shared ones of coset.py (the same transport V_K -> V_Lambda).


class VK:
    """V_K modulo p (one block per weight), with sparse mode operators of given vectors."""

    def __init__(self, nmax, p=P0, ideal=IDEAL0):
        self.GK = data()["K_gram"]
        self.p, self.ideal, self.nmax = int(p), tuple(ideal), nmax
        self.S = Sector(self.GK, lmax=nmax, maxosc=max(12, nmax), modulus=self.p)
        self._ops = {}

    def size(self, n):
        return self.S.size(n, ()) if n >= 0 else 0

    def row(self, v):
        """A K-vector of V_K of one weight as a row modulo the ideal."""
        n = None
        keys = None
        out = None
        for k in v.co:
            w = int(sum(m for m, _ in k[1]) + F(sum(k[0][i] * self.GK[i][j] * k[0][j] for i in range(4) for j in range(4)), 2))
            if n is None:
                n = w
                keys = {kk: i for i, kk in enumerate(self.S.keys(n, ()))}
                out = np.zeros(len(keys), dtype=np.uint64)
            out[keys[k]] = K.reduce(v.coeff(k), self.ideal, self.p)
        return n, out

    def op(self, x, g, m, k):
        """The sparse matrix (CSR, int64 modulo p) of x_(m): V_K,k -> V_K,k+g-m-1 for a row x over the keys of weight g."""
        key = (x.tobytes(), g, m, k)
        if key in self._ops:
            return self._ops[key]
        n = k + g - m - 1
        nt, ns = self.size(n), self.size(k)
        if nt == 0 or ns == 0:
            M = sps.csr_matrix((nt, ns), dtype=np.int64)
        else:
            keys = self.S.keys(g, ())
            nz = np.nonzero(x)[0]
            M = sps.csr_matrix((nt, ns), dtype=np.int64)
            for c0 in range(0, len(nz), 8):                  # a few states at a time: the tables of all of them can be large
                part = nz[c0:c0 + 8]
                rows, cols, aidx, num, den = self.S.modes([keys[a] for a in part], m, g, (), k, ())
                if len(rows) == 0:
                    continue
                coef = np.array([int(x[a]) for a in part], dtype=np.int64)[aidx]
                vals = (np.asarray(num, dtype=np.int64) % self.p) * coef % self.p
                Mc = sps.csr_matrix((vals, (rows, cols)), shape=(nt, ns))
                Mc.sum_duplicates()
                M = M + Mc
                M.data %= self.p
            M.eliminate_zeros()
        self._ops[key] = M
        return M

    def apply(self, M, B):
        """Rows M b for the rows b of B (int64 modulo p, through float-safe chunks: entries < 2^21)."""
        out = np.asarray((M @ np.ascontiguousarray(B.T.astype(np.int64))) % self.p).T
        return np.ascontiguousarray(out)

    def raising(self, letters, nmax, log=None, units=None):
        """The ranks of the raising words (t_(m), m <= g - 2) of the letters [(g, row)] on the vacuum, n <= nmax.  `units`: a
        stage.Units (full mode) checkpointing W_n per weight (key W<n>)."""
        U = units if units is not None else stage.Units()
        W = {0: np.ones((1, 1), dtype=np.int64)}
        ranks = [1]
        for n in range(1, nmax + 1):
            def one(n=n):
                sp = modp.Span(self.p, self.size(n))
                for g, x in letters:
                    for k in range(n - 1, -1, -1):
                        m = k + g - 1 - n
                        if m > g - 2 or W[k].shape[0] == 0:
                            continue
                        sp.append(self.apply(self.op(x, g, m, k), W[k]))
                sp.flush()
                return sp.basis.astype(np.int64) if sp.rank() else np.zeros((0, self.size(n)), dtype=np.int64)
            W[n] = U(f"W{n}", one)
            ranks.append(int(W[n].shape[0]))
            if log:
                log(f"   W_{n}: rank {ranks[-1]}")
        self.W = W
        return ranks

    def strong_generators(self, nmax, log=None):
        """The strong generators of the span W computed by `raising` (call it first), weight by weight: s_n = dim W_n - dim P_n with
        P_n = sum over the generators x found so far (weight g < n) and j >= 1 of x_(-j) W_(n-g-j+1); the rows of W_n outside P_n
        (in the order of the reduced basis) are the new generators of weight n.  Returns {n: s_n} for 2 <= n <= nmax (the original
        computation's count of the strong generators "in the span computed")."""
        S, out = [], {}
        for n in range(2, nmax + 1):
            sp = modp.Span(self.p, self.size(n))
            for g, x in S:
                for j in range(1, n - g + 2):
                    k = n - g - j + 1
                    if k < 0 or k == 1 or self.W[k].shape[0] == 0:
                        continue
                    sp.append(self.apply(self.op(x, g, -j, k), self.W[k]))
            self._ops.clear()                               # the operators of one weight are not needed again
            new = modp.Span(self.p, self.size(n), base=sp.basis.astype(np.int64) if sp.rank() else None)
            added = []
            for row in self.W[n]:
                before = new.rank()
                new.append(row[None, :])
                if new.rank() > before:
                    added.append(row.astype(np.int64))
            S += [(n, row) for row in added]
            out[n] = len(added)
            if log:
                log(f"   weight {n}: dim P_n = {sp.rank()}, new strong generators {len(added)}")
        return out

    def omega(self):
        """The conformal vector of V_K as a row over V_K,2."""
        import flint
        GK = self.GK
        Gi = flint.fmpq_mat(4, 4, [x for row in GK for x in row]).inv()
        keys = {k: i for i, k in enumerate(self.S.keys(2, ()))}
        om = np.zeros(len(keys), dtype=np.int64)
        z = (0,) * 4
        for i in range(4):
            for j in range(4):
                q = Gi[i, j] / 2
                if q != 0:
                    key = (z, tuple(sorted(((1, i), (1, j)), reverse=True)))
                    om[keys[key]] = (int(om[keys[key]]) + int(q.p) % self.p * pow(int(q.q), -1, self.p)) % self.p
        return om

    def module_qp(self, letters, nmax, target, seed=1, log=None, units=None):
        """Ranks of QP(M)_n for n <= nmax, M = C . V_K,1 (letters [(g, row)] of C, omega among them), against the expected
        dim V_K,n - dim V_K,n-1 - (target_n - target_n-1); the upper bound dim C_[n] <= dim V_K,n - sum_{m <= n} rank QP(M)_m.
        `units`: a stage.Units (full mode) checkpointing each weight (key QP<n>: QP(M)_n when a later weight needs it, the state
        of the random generator, the cumulative rank)."""
        U = units if units is not None else stage.Units()
        p = self.p
        om = self.omega()
        rng = np.random.default_rng(seed)
        dims = [self.size(n) for n in range(nmax + 1)]
        QP = {1: np.eye(dims[1], dtype=np.int64)}
        cum = dims[1]
        out = {1: {"dim_VK": dims[1], "rank_QP": dims[1], "cumulative": cum, "bound_dim_C": 0}}
        for n in range(2, nmax + 1):
            key = f"QP{n}"
            if U.done(key):
                try:
                    st = U.load(key)
                    QP[n], cum, out[n] = st["QP"], st["cum"], st["out"]
                    rng.bit_generator.state = st["rng"]
                    continue
                except Exception:                     # an unreadable checkpoint: recompute this weight
                    pass
            t0 = time.time()
            need = (dims[n] - dims[n - 1]) - (target[n] - target[n - 1])
            a = projector_coefficients(n, p)
            L1 = {m: self.op(om, 2, 2, m) for m in range(1, n + 1)}
            Lm1 = {m: self.op(om, 2, 0, m) for m in range(0, n)}

            def project(Z):                       # Z: size_n x rows
                ys = [Z]
                for k in range(1, n):
                    ys.append(np.asarray(L1[n - k + 1] @ ys[-1]) % p)
                z = (a[n - 1] * ys[n - 1]) % p
                for k in range(n - 2, -1, -1):
                    z = (np.asarray(Lm1[n - k - 1] @ z) + a[k] * ys[k]) % p
                return z
            sp = modp.Span(p, dims[n])
            fams = [(g, x, 1) for g, x in letters] + [(g, x, j) for g, x in letters for j in (2, 3)]
            store = []
            for g, x, j in fams:
                if sp.rank() >= need or n - j < 1:
                    continue
                src = QP[n - j]
                ns = src.shape[0]
                per = min(ns, int(1.3 * (need - sp.rank())) + 16)
                if per < ns:
                    C = rng.integers(0, p, size=(per, ns), dtype=np.int64)
                    Ysrc = _mulmod(C, src, p)
                else:
                    Ysrc = src
                T = self.op(x, g, g - 1 - j, n - j)
                for b0 in range(0, Ysrc.shape[0], 1000):
                    Z = np.asarray(T @ np.ascontiguousarray(Ysrc[b0:b0 + 1000].T)) % p
                    PZ = project(Z)
                    if b0 == 0 and np.any(np.asarray(L1[n] @ PZ[:, :4]) % p):
                        raise ArithmeticError("the projector does not land in ker L_1")
                    sp.append(np.ascontiguousarray(PZ.T))
                    store.append(np.ascontiguousarray(PZ.T))
            rk = sp.rank()
            QP[n] = sp.basis.astype(np.int64)
            cum += rk
            out[n] = {"dim_VK": dims[n], "expected": need, "rank_QP": int(rk), "cumulative": int(cum), "bound_dim_C": int(dims[n] - cum),
                      "seconds": round(time.time() - t0)}
            U.save(key, {"QP": QP[n] if n < nmax else None, "cum": cum, "out": out[n], "rng": rng.bit_generator.state},
                   time.time() - t0)
            if log:
                log(f"   QP(M)_{n}: rank {rk} (expected {need}), dim C_[{n}] <= {dims[n] - cum} [{time.time() - t0:.0f} s]")
        return out


def projector_coefficients(n, p):
    """a_k modulo p with P = sum_k a_k L_-1^k L_1^k the projector of the weight-n states (n >= 1) of a positive-energy
    sl2-module on ker L_1 along L_-1 (on L_-1^j q, q quasi-primary of weight n - j, L_-1^k L_1^k acts by
    prod_{i<k} (j - i)(2n - j - i - 1))."""
    def c(j, k):
        v = 1
        for i in range(k):
            v *= (j - i) * (2 * n - j - i - 1)
        return v
    a = [F(1)]
    for j in range(1, n):
        a.append(-sum(a[k] * c(j, k) for k in range(j)) / c(j, j))
    return [(x.numerator % p) * pow(x.denominator % p, -1, p) % p for x in a]


def _mulmod(A, B, p):
    """(int64 variant for the 21-bit prime of the record) A B modulo p for int64 arrays with entries < p < 2^21 (blocks of the inner dimension keep the sums below 2^63)."""
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    step = 1 << 20
    for s in range(0, A.shape[1], step):
        out = (out + (A[:, s:s + step] @ B[s:s + step]) % p) % p
    return out


def letters(vk, with_c4=True):
    """The letters of C as (weight, row modulo the ideal): C_[2] (omega_C), C_[3], and the extra vectors of C_[4]."""
    out = []
    for name in ("C2", "C3") + (("C4_extra",) if with_c4 else ()):
        for v in vectors(name):
            n, row = vk.row(v)
            out.append((n, row.astype(np.int64)))
    return out


def weak_generators(vk):
    """The letters of the module M: omega, a complement of L_-1 C_[2] in C_[3], and the extra vectors of C_[4]."""
    om = vk.omega()
    C3 = [vk.row(v)[1].astype(np.int64) for v in vectors("C3")]
    base = vk.apply(vk.op(om, 2, 0, 2), om[None, :])
    sp = modp.Span(vk.p, vk.size(3), base=base)
    out = [(2, om)]
    for r in C3:
        b = sp.rank()
        sp.append(r[None, :])
        if sp.rank() > b:
            out.append((3, r))
    for v in vectors("C4_extra"):                         # elements of C of weight 4 (they reach QP(M)_2 through their modes 2)
        out.append((4, vk.row(v)[1].astype(np.int64)))
    return out
