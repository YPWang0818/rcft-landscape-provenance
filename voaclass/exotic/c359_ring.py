"""
No. 359: the ring of Proposition ex359-ring and the modules from above (Proposition ex-tops, paragraph "The modules from above"),
modulo a prime ideal of K, inside the lattice vertex algebra V_K, K = Gamma_7, and its modules V_{K + mu_a}.

P = sum_{a in Z_21} V_{Gamma_4 + a} (x) (C^(4))_a, and in the weights used here (C^(4))_a is the kernel of
T = (omega_C + omega_Ising)_(1) on V_{K + mu_a} (c359_sector; a = 0: the coset C = C^(4) itself, a vertex subalgebra of V_K).
Everything is computed from these kernels:

    Coset4(p, N)            C_n = ker T on V_{K,n} for n <= N (dense elimination up to `dense_max` states, the randomized kernel of
                            c359_sector above; every basis vector is checked to lie in ker T exactly), the conformal vector
                            omega_{C^(4)} (the idempotent of central charge 4), the lattice conformal vector omega_K
    Coset4.module(c, S, L)  (C^(4))_a on the levels <= L of the sector S = V_{K +- mu_a} (the same kernels; for the ring a basis need
                            not be complete: a smaller module gives fewer relations, so the quotient dimensions stay upper bounds)
    Product(R, Sp, Sm, mu)  u_(m) v for u in V_{K + mu}, v in V_{K - mu}: the intertwining operator V_{K+mu} x V_{K-mu} -> V_K computed in
                            the even lattice spanned by K and the shift (its last Gram entry is a placeholder >= |mu|^2: the extra direction
                            is orthogonal to K, and its oscillators are dropped by rewriting f(-j) -> mu(-j), i.e. the product is projected
                            to the vacuum of the orthogonal Heisenberg algebra; this changes it by a power of z and a sign only)

The ring (Proposition ex359-ring).  I' = C_2(C) + sum_{a != 0} span{u_(m) v : u in (C^(4))_a, v in (C^(4))_{-a}, m <= -nu_a}.  With
s_a = 2 top_a + nu_a (an integer), u of level l1 and v of level l2 give u_(m) v of weight n = s_a + l1 + l2 - m - 1, so m <= -nu_a
is l1 + l2 <= n + 1 - s_a.  For each of the ten pairs {a, -a} both orders (u in the class a, v in -a and the reverse) are used; every
product is checked to lie in C_n ("bad": the non-zero entries of the residuals).  Output: dim (C/C_2(C))_n, dim (C/I')_n (upper
bounds over K: ranks modulo p are lower bounds), and whether omega_{C^(4)}^(n/2) (the normal-ordered power) lies in I'_n.

The modules from above (Proposition ex-tops, the Cartan quotient of Zhu's algebra reduced to C).  For a simple P-module and a top
vector x = e^beta (x) t whose torus weight beta is maximal for an order on the torus weights (the norm: `maxnorm`; or
lexicographically: `lex`; beta among the 91 minimal vectors of the classes of Gamma_4^*/Gamma_4), y = e^alpha (x) u,
y' = e^-alpha (x) v (alpha in Gamma_4 + a, u in (C^(4))_a of level l1, v in (C^(4))_{-a} of level l2) act on x through

    pi_beta(y * y') = +- sum_m binom(s_a/2 + l1 + dd + (alpha, beta), m) u_(m - 1 - |alpha|^2) v,    |alpha|^2 = nu_a + 2 dd,

which must vanish when beta - alpha is not an allowed torus weight of the top (a = 0: the lattice part with C-states u, v of any
weight).  Q_beta = C_{<= N} / (O(C) + these relations) (all of weight <= N); [omega_{C^(4)}] acts on x by h - |beta|^2/2.  For each
beta: the dimension of Q_beta, the weights of its classes, and (when every class has weight <= N - 2, so that omega * b is known)
the eigenvalues of the map induced by omega_{C^(4)} * on the classes (roots of the characteristic polynomial, recognized as
rationals), shifted by |beta|^2/2: the possible lowest weights h.  No spanning assumption enters the list of lowest weights.  For
the lexicographic order the Q_beta are the quotients A_beta of step (9) of the certificate: their dimensions bound the number of
simple modules (step (9)(ii)-(iii); c359.zhu_bound), and the pairs are realized in the lattice modules (c359_pairs).

    ring(R, N, log)                     -> the record of the stage `ring` (work unit per pair: pair<i>)
    Zhu(R, N); Zhu.run(order)           -> {"p", "nmax", "dim_C", "order", "results": [one per beta]}  (one run of the stage `tops`;
                                           work unit per charged class: class_<a>)
    pairs(), torus_weights(l0, N)       the light parts: the ten pairs {a, -a} with s_a; the 91 candidate torus weights (l0: the
                                        first levels of the classes, from the dims of the stage `coset`: first_levels)

The values of the paper's run: the eigenvalue condition used here imposes chi(omega * b) = h chi(b) only for the basis classes b
of Q_beta, a necessary condition weaker than the gcd of the maximal minors of M_omega - h B of Proposition ex-tops(a) (doc/exotic.md,
"Paper discrepancies").
"""
import time
from fractions import Fraction as F
from math import comb, factorial

import numpy as np
import scipy.sparse as sps

from . import modp, stage
from .c359_alg import glue_classes
from .c359_sector import Coset, classes, class_name, krylov_kernel
from .sector import Sector, lattice_vectors, oscillator_monomials

P0 = 2097097          # the prime of the paper (one ideal: the smallest square roots, c359_sector.ideal_000)
P1 = 2097031          # p': the repetition of the modules from above -- not covered by Hypothesis ex359 (a check only)
DENSE_MAX = 3000      # sector levels above this size: the randomized kernel (Hypothesis ex359 at P0; at P1 a check only), as in step (2)


def md(x, p):
    x = F(x)
    return (x.numerator % p) * pow(x.denominator % p, -1, p) % p


def mulmod(A, B, p):
    """A B modulo p for int64 arrays with entries in [0, p), p < 2^21 (chunks of the inner dimension keep int64 exact)."""
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    step = 1 << 20
    for s in range(0, A.shape[1], step):
        out = (out + (A[:, s:s + step] @ B[s:s + step]) % p) % p
    return out


def rref(M, p):
    B, piv = modp.rref(np.asarray(M, dtype=np.int64) % p, p)
    return B.astype(np.int64), [int(x) for x in piv]


class Span:
    """modp.Span with int64 rows."""

    def __init__(self, p, n, base=None):
        self.p = p
        self.sp = modp.Span(p, n, base=None if base is None or len(base) == 0 else np.asarray(base, dtype=np.int64) % p)

    def append(self, M):
        M = np.asarray(M)
        if M.size:
            self.sp.append(M.astype(np.int64) % self.p)

    def rank(self):
        return self.sp.rank()

    @property
    def basis(self):
        self.sp.flush()
        return self.sp.basis.astype(np.int64)

    def contains(self, M):
        return self.sp.contains(np.asarray(M, dtype=np.int64) % self.p)

    def state(self):
        self.sp.flush()
        return (self.sp.basis, self.sp.pivots)

    def restore(self, st):
        self.sp.basis, self.sp.pivots = st
        self.sp.pending, self.sp.size = [], 0


class Ops:
    """Modes x_(m) of vectors x of V_K (rows over the keys of V_K,g) on the levels of a sector S (V_K or V_{K + mu}, built with
    modulus p: the kernel returns the structure constants modulo p)."""

    def __init__(self, S, VK, p, chunk=48):
        self.S, self.VK, self.p, self.chunk = S, VK, p, chunk

    def size(self, lev):
        return self.S.size(lev, ()) if lev >= 0 else 0

    def _tables(self, sub, g, m, lev):
        keys = self.VK.keys(g, ())
        r_, c_, ai, num, den = self.S.modes([keys[i] for i in sub], m, g, (), lev, ())
        if len(den) and np.any(np.asarray(den) != 1):
            raise ArithmeticError("the sector was not built modulo p")
        return r_.astype(np.int64), c_.astype(np.int64), ai.astype(np.int64), np.asarray(num, dtype=np.int64) % self.p

    def op(self, X, g, m, lev):
        """Sparse matrices (level lev -> level lev + g - m - 1) of the rows of X."""
        p = self.p
        X = np.atleast_2d(np.asarray(X, dtype=np.int64)) % p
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
                M = sps.csr_matrix(((vals[sel] * w[sel]) % p, (r_[sel], c_[sel])), shape=shape)
                M.sum_duplicates()
                M.data %= p
                out[t] = out[t] + M
                out[t].data %= p
        return out

    def apply_all(self, X, g, m, lev, W):
        """The rows x_(m) w for the rows x of X and w of W (vectors of the level lev): row i len(W) + j = X[i]_(m) W[j]."""
        p = self.p
        X = np.atleast_2d(np.asarray(X, dtype=np.int64)) % p
        W = np.atleast_2d(np.asarray(W, dtype=np.int64)) % p
        lt = lev + g - m - 1
        nt, ns = self.size(lt), self.size(lev)
        if nt == 0 or ns == 0 or W.shape[0] == 0 or X.shape[0] == 0:
            return np.zeros((0, max(nt, 0)), dtype=np.int64)
        out = np.zeros((X.shape[0] * W.shape[0], nt), dtype=np.uint64)
        nz = np.nonzero(np.any(X != 0, axis=0))[0]
        for c in range(0, len(nz), self.chunk):
            sub = nz[c:c + self.chunk]
            r_, c_, ai, vals = self._tables(sub, g, m, lev)
            if len(r_) == 0:
                continue
            part = modp.apply((r_, c_, ai, vals), X[:, sub], W, nt, p)
            out = (out + part) % np.uint64(p)
        return out.astype(np.int64)


def kernel_basis(M, p, dense_max=DENSE_MAX, seed=5):
    """A basis (rows, int64) of the kernel of the square sparse matrix M modulo p, and its record: dense elimination up to dense_max
    states, the randomized kernel of c359_sector above (complete with probability >= 1 - 2 p^-4; Hypothesis ex359 at P0, a check at P1).  Every basis
    vector is checked to lie in the kernel (exactly modulo p), so the basis spans a subspace of the kernel in any case."""
    n = M.shape[1]
    if n == 0:
        return np.zeros((0, 0), dtype=np.int64), {"states": 0, "method": "empty", "failure_bound": 0.0}
    if n <= dense_max:
        B = modp.Span(p, n, base=M.toarray() % p).kernel().T.astype(np.int64)
        info = {"states": int(n), "method": "dense elimination", "failure_bound": 0.0}
    else:
        B, info = krylov_kernel(M, p, seed=seed)
        B = B.astype(np.int64)
    if B.shape[0] and np.any(np.asarray(M @ (B.T % p)) % p):
        raise ArithmeticError("a kernel vector is not killed by T")
    info["dim"] = int(B.shape[0])
    return B, info


def _seed(name, lev, p):
    return (sum(ord(ch) * (i + 1) for i, ch in enumerate(name)) * 131 + 7 * lev + p) % (2 ** 31)


class Coset4:
    """V_K modulo p (one prime ideal of K) with C_n = (C^(4))_n for n <= N: reduced echelon bases and pivots (the coordinates of a
    vector v of C_n are v[pivots])."""

    def __init__(self, p=P0, N=5, dense_max=DENSE_MAX, log=None):
        self.log = log or (lambda m: None)
        self.p, self.N, self.dense_max = p, N, dense_max
        self.cs = Coset(p)
        self.GK = self.cs.GK
        self.VK = Sector(self.GK, lmax=N, maxosc=max(12, N), modulus=p)
        if self.VK.keys(2, ()) != self.cs.keys2:
            raise AssertionError("the key order of V_K,2 differs from that of the coset vectors")
        self.ops = Ops(self.VK, self.VK, p)
        self.omT = self.cs.omT % p
        self.group = f"c359_kernels_p{p}_d{dense_max}"
        self.C, self.info = {}, {}
        for n in range(N + 1):
            r = stage.unit(f"C_L{n}", lambda n=n: self._kernel(self.VK, "0,0,0,0", n), group=self.group)
            B = r["basis"] % p
            if B.shape[0]:
                B, piv = rref(B, p)
            else:
                B, piv = np.zeros((0, self.VK.size(n, ())), dtype=np.int64), []
            self.C[n] = (B.astype(np.int64), np.asarray(piv, dtype=np.int64))
            self.info[n] = r["info"]
        self.dims = [int(self.C[n][0].shape[0]) for n in range(N + 1)]
        self.omega = self.cs.omC2 % p                        # omega of C^(4) (central charge 4)
        self.omK = self.cs.omK % p                           # omega of V_K: L_-1 of V_K restricts to that of C
        if N >= 2 and not Span(p, self.VK.size(2, ()), base=self.C[2][0]).contains(self.omega[None, :]):
            raise ArithmeticError("omega_C^(4) is not in C_2")
        self.log(f"   C^(4) modulo {p}: dimensions {self.dims}")

    def _kernel(self, S, name, lev):
        so = Ops(S, self.VK, self.p)
        if S.size(lev, ()) == 0:
            return {"basis": np.zeros((0, 0), dtype=np.int64), "info": {"states": 0, "method": "empty", "failure_bound": 0.0, "dim": 0}}
        T = so.op(self.omT[None, :], 2, 1, lev)[0]
        B, info = kernel_basis(T, self.p, self.dense_max, seed=_seed(name, lev, self.p))
        return {"basis": B, "info": info}

    def size(self, n):
        return self.VK.size(n, ())

    def to_C(self, vecs, n):
        """Coordinates in C_n and the number of non-zero entries of the residual (0 for vectors of C_n)."""
        B, pv = self.C[n]
        vecs = np.atleast_2d(np.asarray(vecs, dtype=np.int64)) % self.p
        co = vecs[:, pv] % self.p
        res = (vecs - mulmod(co, B, self.p)) % self.p
        return co, int(np.count_nonzero(res))

    def sector(self, mu, L):
        return Sector(self.GK, shift=[F(x) for x in mu], lmax=L, maxosc=12, modulus=self.p)

    def level(self, c, S, lev):
        """(C^(4))_a on the level lev of the sector S = V_{K +- mu_a} of the class c: (basis rows in reduced echelon form, record)."""
        name = class_name(c) + ("+" if S.lam_sign > 0 else "-")
        key = name.replace("/", "_").replace(",", ".") + f"_L{lev}"
        r = stage.unit(key, lambda: self._kernel(S, name, lev), group=self.group)
        B = r["basis"] % self.p
        return (rref(B, self.p)[0] if B.shape[0] else np.zeros((0, S.size(lev, ())), dtype=np.int64)), r["info"]

    def module(self, c, S, L):
        """(C^(4))_a on the levels 0..L: {level: basis rows}, {level: kernel record}."""
        M, infos = {}, {}
        for lev in range(L + 1):
            M[lev], infos[lev] = self.level(c, S, lev)
        return M, infos

    def first_level(self, c, S, Lmax):
        """The first level <= Lmax with a non-zero kernel (None if there is none)."""
        return next((lev for lev in range(Lmax + 1) if self.level(c, S, lev)[0].shape[0]), None)


def class_sectors(R, c, L):
    """The sectors V_{K + mu} and V_{K - mu} (mu = the minimal representative mu_min of the class c) to the level L."""
    mu = [F(x) for x in c["mu_min"]]
    Sp, Sm = R.sector(mu, L), R.sector([-x for x in mu], L)
    Sp.lam_sign, Sm.lam_sign = 1, -1
    if Sp.top != F(c["top"]) or Sm.top != Sp.top:
        raise ArithmeticError(f"class {class_name(c)}: tops {Sp.top}, {Sm.top} against {c['top']}")
    return Sp, Sm, mu


class Product:
    """u_(m) v for u in the sector K + mu and v in K - mu, through the even lattice of the first sector (basis (k_1..k_r, f),
    Gram matrix with (f, k_i) = (mu, k_i) and (f, f) = d >= |mu|^2, d even): the product lands in the momenta of K with oscillators
    in r + 1 colours; f(-j) is rewritten as mu(-j) = sum_i mu_i k_i(-j) (the projection to the vacuum of the orthogonal direction
    f - mu).  In that lattice the states of the sectors have weight d/2 + level, so the mode giving weight n is m = d + l1 + l2 - 1 - n."""

    def __init__(self, R, Sp, Sm, mu):
        self.R, self.Sp, self.Sm, self.mu = R, Sp, Sm, [F(x) for x in mu]
        self.r = len(self.mu)
        self.d = int(Sp.G[self.r][self.r])
        if int(Sm.G[self.r][self.r]) != self.d:
            raise ArithmeticError("the two sectors have different placeholder norms")
        self._out, self._phi = {}, {}

    def out_keys(self, n):
        if n not in self._out:
            keys = []
            for lev in range(n + 1):
                for v in self.R.VK.vec.get((lev, ()), ()):
                    b = tuple(v) + (0,)
                    keys.extend((b, osc) for osc in oscillator_monomials(n - lev, self.r + 1))
            self._out[n] = keys
        return self._out[n]

    def phi(self, n):
        if n not in self._phi:
            p, r = self.R.p, self.r
            keysK = {k: i for i, k in enumerate(self.R.VK.keys(n, ()))}
            mu = [md(x, p) for x in self.mu]
            R_, C_, V_ = [], [], []
            for j, (b, osc) in enumerate(self.out_keys(n)):
                terms = {tuple(sorted([o for o in osc if o[1] < r], reverse=True)): 1}
                for mode in [o[0] for o in osc if o[1] == r]:
                    nt = {}
                    for mon, cf in terms.items():
                        for i in range(r):
                            if mu[i]:
                                key = tuple(sorted(mon + ((mode, i),), reverse=True))
                                nt[key] = (nt.get(key, 0) + cf * mu[i]) % p
                    terms = nt
                for mon, cf in terms.items():
                    if cf:
                        R_.append(keysK[(tuple(b[:r]), mon)])
                        C_.append(j)
                        V_.append(cf)
            M = sps.csr_matrix((np.array(V_, dtype=np.int64), (R_, C_)), shape=(len(keysK), len(self.out_keys(n))))
            M.sum_duplicates()
            M.data %= p
            self._phi[n] = M
        return self._phi[n]

    def apply(self, x, l1, Y, l2, n):
        """The vectors of V_K,n: x_(m) y for the rows y of Y (level l2 of the sector -mu), x a vector of the level l1 of +mu."""
        p, r = self.R.p, self.r
        Y = np.atleast_2d(np.asarray(Y, dtype=np.int64))
        m = self.d + l1 + l2 - 1 - n
        keys1 = self.Sp.keys(l1, ())
        encY = self.Sm.encoded(l2, ()).copy()
        encY[:, r] = -encY[:, r]                                   # the coset coordinate of -mu in the basis (k, mu)
        out = self.out_keys(n)
        K = self.Sp.K
        tgt = K.target(encoded=K.encode(out))
        nz = np.nonzero(np.asarray(x) % p)[0]
        R_, C_, V_ = [], [], []
        for t in nz:
            rows, cols, num, den = tgt.block(keys1[t], m, encY)
            if len(rows) == 0:
                continue
            R_.append(rows.astype(np.int64))
            C_.append(cols.astype(np.int64))
            V_.append(np.asarray(num, dtype=np.int64) % p * int(x[t]) % p)
        if not R_:
            return np.zeros((Y.shape[0], self.R.size(n)), dtype=np.int64)
        Z = sps.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(len(out), encY.shape[0]))
        Z.sum_duplicates()
        Z.data %= p
        Wm = np.asarray(Z @ (Y.T % p)) % p
        V = np.asarray(self.phi(n) @ Wm) % p
        return np.ascontiguousarray(V.T)


# ------------------------------------------------------------------------------------------------ the light parts
def s_of(c):
    s = 2 * F(c["top"]) + F(c["nu"])
    if s.denominator != 1:
        raise ArithmeticError(f"class {class_name(c)}: 2 top + nu = {s} is not an integer")
    return int(s)


def _neg_name(c):
    return ",".join(str((-F(x)) % 1) for x in c["a"])


def pairs(cls=None):
    """The ten pairs {a, -a} of charged classes (the first of each pair in the order of c359_sector.classes) with nu_a, top_a and
    s_a = 2 top_a + nu_a."""
    cls = cls or classes()
    done, out = set(), []
    for c in cls:
        if not any(F(x) for x in c["a"]) or class_name(c) in done:
            continue
        done.add(class_name(c))
        done.add(_neg_name(c))
        out.append(c)
    return out


def first_levels(coset_rec):
    """{class name: l0}, the first level with a non-zero kernel (from the dims of the stage `coset`, levels <= 2)."""
    out = {}
    for c in coset_rec["classes"]:
        l0 = next((l for l, x in enumerate(c["dims"]) if x), None)
        out[",".join(c["a"])] = l0
    return out


def torus_weights(l0, N=6):
    """The candidate top torus weights: the minimal vectors of the 21 classes of Gamma_4^* / Gamma_4 (Vor: vector -> nu), and per
    class (name, s_a, l0, dmax, nu, the non-zero vectors of norm <= nu + 2 max(dmax, 0) (+ 2 for the class 0)).  dmax: the largest
    dd with a relation of weight <= N (s_a + 2 l0 + 2 dd <= N)."""
    gl = glue_classes()
    G4 = gl["G4"]
    Vor, vecs = {}, []
    for c in classes():
        a = [F(x) for x in c["a"]]
        name = class_name(c)
        nu = F(c["nu"])
        if not any(a):
            s_a, lz, dmax = 0, 0, (N - 2) // 2
            allv = lattice_vectors(G4, None, 2 * dmax + 2)
        else:
            s_a, lz = s_of(c), l0[name]
            dmax = (N - s_a - 2 * lz) // 2 if lz is not None else -1
            allv = lattice_vectors(G4, a, nu + 2 * max(dmax, 0))
        mins = [tuple(v) for v, q in allv if q == nu]
        if not mins:
            raise ArithmeticError(f"class {name}: no vector of norm {nu}")
        for v in mins:
            Vor[v] = nu
        vecs.append({"class": c, "name": name, "s_a": s_a, "l0": lz, "dmax": dmax, "nu": nu,
                     "vectors": [(tuple(v), q) for v, q in allv if any(v)]})
    return Vor, vecs


# ------------------------------------------------------------------------------------------------ the ring
def c2_spaces(R, N):
    """C_2(C)_n in the coordinates of C_n: L_-1 C_{n-1} + sum_{2 <= g <= (n-1)/2} C_g (-2) C_{n-1-g} (enough: u_(-2) v - v_(-2) u
    lies in L_-1 C)."""
    out = {}
    for n in range(2, N + 1):
        sp_ = Span(R.p, R.dims[n])
        V = R.ops.apply_all(R.omK[None, :], 2, 0, n - 1, R.C[n - 1][0])
        if V.shape[0]:
            co, res = R.to_C(V, n)
            if res:
                raise ArithmeticError(f"L_-1 C_{n - 1} is not in C_{n}")
            sp_.append(co)
        for g in range(2, (n - 1) // 2 + 1):
            k = n - 1 - g
            if R.dims[g] == 0 or R.dims[k] == 0:
                continue
            V = R.ops.apply_all(R.C[g][0], g, -2, k, R.C[k][0])
            if V.shape[0]:
                co, res = R.to_C(V, n)
                if res:
                    raise ArithmeticError(f"C_{g}(-2) C_{k} is not in C_{n}")
                sp_.append(co)
        out[n] = sp_.basis if sp_.rank() else np.zeros((0, R.dims[n]), dtype=np.int64)
    return out


def omega_power(R, n):
    """omega_(-1)^(n/2 - 1) omega (the normal-ordered power omega^(n/2)) in V_K,n."""
    v = R.omega[None, :]
    for k in range(2, n, 2):
        v = R.ops.apply_all(R.omega[None, :], 2, -1, k, v)
    return v


def ring(R, N=5, log=None):
    """The record of Proposition ex359-ring (see the module docstring); one work unit per pair (its record and the spans I_n
    after it)."""
    log = log or (lambda m: None)
    p = R.p
    U = stage.units()
    t0 = time.time()
    C2 = c2_spaces(R, N)
    I = {n: Span(p, R.dims[n], base=C2[n]) for n in range(2, N + 1)}
    rep = {"source": "computed", "p": p, "nmax": N, "dim_C": R.dims,
           "R": {str(n): int(R.dims[n] - C2[n].shape[0]) for n in C2}, "pairs": []}
    kernels = []
    log(f"   R_n = dim C_n - dim C_2(C)_n: {rep['R']} [{time.time() - t0:.0f} s]")
    for ci, c in enumerate(pairs()):
        key = f"pair{ci:02d}"
        if U.done(key):
            try:
                st = U.load(key)
                for n in I:
                    I[n].restore(st["I"][str(n)])
                if st["info"] is not None:
                    rep["pairs"].append(st["info"])
                kernels.extend(st["kernels"])
                continue
            except Exception:                         # an unreadable checkpoint: recompute this pair
                pass
        t1 = time.time()
        s_a = s_of(c)
        Lneed = N + 1 - s_a                                       # l1 + l2 <= Lneed at the top weight N
        Sp, Sm, mu = class_sectors(R, c, max(Lneed, 0))
        # the first non-zero level l0 (levels <= Lneed / 2 suffice), then the modules to the level L = Lneed - l0
        l0 = R.first_level(c, Sp, max(Lneed, 0) // 2)
        if l0 is None or Lneed - l0 < l0:
            log(f"   class {class_name(c)} (nu {c['nu']}): no relation up to weight {N}")
            U.save(key, {"info": None, "I": {str(n): I[n].state() for n in I}, "kernels": []}, time.time() - t1)
            continue
        L = Lneed - l0
        Mp, ip_ = R.module(c, Sp, L)
        Mm, im_ = R.module(c, Sm, L)
        kern = [dict(v, sector=class_name(c) + s, level=l) for s, d in (("+", ip_), ("-", im_)) for l, v in d.items() if l <= L]
        pr, pr2 = Product(R, Sp, Sm, mu), Product(R, Sm, Sp, [-x for x in mu])
        info = {"a": c["a"], "nu": c["nu"], "top": c["top"], "s_a": s_a,
                "modules": [[int(Mp[l].shape[0]) for l in range(L + 1)], [int(Mm[l].shape[0]) for l in range(L + 1)]],
                "new": {}, "bad": 0}
        for n in range(2, N + 1):
            before = I[n].rank()
            for (P1_, M1, M2) in ((pr, Mp, Mm), (pr2, Mm, Mp)):
                for l1 in range(l0, L + 1):
                    for l2 in range(l0, L + 1):
                        if l1 + l2 > n + 1 - s_a or M1[l1].shape[0] == 0 or M2[l2].shape[0] == 0:
                            continue
                        for x in M1[l1]:
                            co, res = R.to_C(P1_.apply(x, l1, M2[l2], l2, n), n)
                            info["bad"] += res
                            I[n].append(co)
            info["new"][str(n)] = int(I[n].rank() - before)
        info["seconds"] = round(time.time() - t1, 1)
        rep["pairs"].append(info)
        kernels.extend(kern)
        U.save(key, {"info": info, "I": {str(n): I[n].state() for n in I}, "kernels": kern}, time.time() - t1)
        log(f"   class {class_name(c)} (nu {c['nu']}): modules {info['modules']}; new {info['new']}; bad {info['bad']}; "
            f"B <= {[R.dims[k] - I[k].rank() for k in range(2, N + 1)]} [{info['seconds']} s]")
    rep["B"] = {str(n): int(R.dims[n] - I[n].rank()) for n in range(2, N + 1)}
    rep["omega_power_in_ideal"] = {}
    for n in range(2, N + 1, 2):
        co, res = R.to_C(omega_power(R, n), n)
        if res:
            raise ArithmeticError(f"omega^{n // 2} is not in C_{n}")
        rep["omega_power_in_ideal"][str(n)] = bool(I[n].contains(co))
    kernels += [dict(R.info[n], sector="0,0,0,0", level=n) for n in range(N + 1)]
    rep["kernels"] = {"randomized": sum(1 for k in kernels if k.get("failure_bound")),
                      "total_failure_bound": float(sum(k.get("failure_bound", 0.0) for k in kernels)),
                      "largest_dense": max([k["states"] for k in kernels if k["method"] == "dense elimination"], default=0)}
    rep["seconds"] = round(time.time() - t0, 1)
    log(f"   B_n = {rep['B']}; omega powers in I': {rep['omega_power_in_ideal']} [{rep['seconds']} s]")
    return rep


# ------------------------------------------------------------------------------------------------ the modules from above
def binom_mod(r, m, p):
    out = 1
    for i in range(m):
        out = out * md(F(r) - i, p) % p
    return out * pow(factorial(m) % p, -1, p) % p


def rational(x, p, bound=4000):
    x %= p
    for b in range(1, bound + 1):
        a = (x * b) % p
        if a > p // 2:
            a -= p
        if abs(a) <= bound:
            return F(a, b)
    return None


class Zhu:
    """The quotients Q_beta with the relations of weight <= N (default 6), built from C_{<=N}, the modules (C^(4))_a and all
    products of weight <= N (one work unit per charged class: its products)."""

    def __init__(self, R, N=6, l0=None, log=None, unit_prefix=""):
        self.log = log or (lambda m: None)
        self.unit_prefix = unit_prefix
        self.R, self.N, self.p = R, N, R.p
        p = self.p
        dims = self.dims = R.dims
        self.off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
        self.DT = int(self.off[-1])
        self.wt_of = np.concatenate([[n] * dims[n] for n in range(N + 1)]).astype(int)
        self._cprod = {}
        t0 = time.time()
        relO = Span(p, self.DT)
        for g in range(2, N):
            for k in range(0, N - g):
                if dims[g] == 0 or dims[k] == 0:
                    continue
                acc = np.zeros((dims[g], dims[k], self.DT), dtype=np.int64)
                for j in range(g + 1):
                    acc = (acc + comb(g, j) * self.cproduct(g, k, g + k + 1 - j)) % p
                relO.append(acc.reshape(-1, self.DT))
        self.Ob = relO.basis
        self.log(f"   O(C): rank {self.Ob.shape[0]} of {self.DT} [{time.time() - t0:.0f} s]")
        if l0 is None:                                         # the first levels from the kernels (levels <= 2)
            l0 = {}
            for c in classes():
                if any(F(x) for x in c["a"]):
                    Sp, _, _ = class_sectors(R, c, 2)
                    l0[class_name(c)] = R.first_level(c, Sp, 2)
        self.G4 = glue_classes()["G4"]
        self.Vor, self.vecs = torus_weights(l0, N)
        self.sect, self.kernels = {}, []
        for e in self.vecs:
            if e["s_a"] == 0 or e["dmax"] < 0:
                continue
            r = stage.unit(self.unit_prefix + "class_" + e["name"].replace("/", "_").replace(",", "."), lambda e=e: self._class(e))
            self.sect[e["name"]] = r
            self.kernels.extend(r["kernels"])
        self.kernels += [dict(R.info[n], sector="0,0,0,0", level=n) for n in range(N + 1)]
        self.log(f"   charged classes with products: {len(self.sect)} [{time.time() - t0:.0f} s]")

    def _class(self, e):
        t0 = time.time()
        R, N, c, s_a, l0 = self.R, self.N, e["class"], e["s_a"], e["l0"]
        L = N - s_a - l0                                        # l1 + l2 <= N - s_a, l2 >= l0
        Sp, Sm, mu = class_sectors(R, c, L)
        Mp, ip_ = R.module(c, Sp, L)
        Mm, im_ = R.module(c, Sm, L)
        pr = Product(R, Sp, Sm, mu)
        prods = {}
        for l1 in range(l0, L + 1):
            for l2 in range(l0, N - s_a - l1 + 1):
                if Mp[l1].shape[0] == 0 or Mm[l2].shape[0] == 0:
                    continue
                for n in range(0, N + 1):
                    if self.dims[n] == 0:
                        continue
                    arr = np.zeros((Mp[l1].shape[0], Mm[l2].shape[0], self.DT), dtype=np.int64)
                    for i in range(Mp[l1].shape[0]):
                        arr[i] = self.put(n, pr.apply(Mp[l1][i], l1, Mm[l2], l2, n))
                    prods[(l1, l2, n)] = arr
        kern = [dict(v, sector=e["name"] + s, level=l) for s, d in (("+", ip_), ("-", im_)) for l, v in d.items()]
        self.log(f"   class {e['name']}: s_a {s_a}, l0 {l0}, modules by level {[int(Mp[l].shape[0]) for l in range(L + 1)]} "
                 f"[{time.time() - t0:.0f} s]")
        return {"prods": prods, "mdims": [int(Mp[l].shape[0]) for l in range(L + 1)], "kernels": kern}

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

    def ip4(self, v, w):
        G4 = self.G4
        return sum(F(v[i]) * G4[i][j] * F(w[j]) for i in range(4) for j in range(4))

    def analyse(self, beta, order="maxnorm"):
        Vor, N, DT, dims, off, R, p = self.Vor, self.N, self.DT, self.dims, self.off, self.R, self.p

        def allowed(t):
            if order == "maxnorm":
                return t in Vor and Vor[t] <= Vor[beta]
            return t in Vor and tuple(t) <= tuple(beta)
        rel = Span(p, DT, base=self.Ob)
        for e in self.vecs:
            cases = set()
            for al, n_ in e["vectors"]:
                if not allowed(tuple(x - y for x, y in zip(beta, al))):
                    cases.add((int((n_ - e["nu"]) / 2) if e["s_a"] else 0, self.ip4(al, beta), n_))
            if e["s_a"] == 0:                                  # the lattice part: u, v in C
                for (_, s, nu) in cases:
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
                                acc = (acc + binom_mod(F(g) + F(nu_i, 2) + s, m, p) * self.cproduct(g, k, n)) % p
                            rel.append(acc.reshape(-1, DT))
                continue
            if e["name"] not in self.sect:
                continue
            S_ = self.sect[e["name"]]
            for (dd, s, nu) in cases:
                done = set()
                for (l1, l2, n) in S_["prods"]:
                    if (l1, l2) in done:
                        continue
                    done.add((l1, l2))
                    lead = e["s_a"] + l1 + l2 + 2 * dd
                    if lead > N:
                        continue
                    acc = None
                    for m in range(0, lead + 1):
                        if (l1, l2, lead - m) not in S_["prods"]:
                            continue
                        term = binom_mod(F(e["s_a"], 2) + l1 + dd + s, m, p) * S_["prods"][(l1, l2, lead - m)]
                        acc = term % p if acc is None else (acc + term) % p
                    if acc is not None:
                        rel.append(acc.reshape(-1, DT))
        Rb = rel.basis
        Rr_, piv_ = rref(np.ascontiguousarray(Rb[:, ::-1]), p)
        Rr = np.ascontiguousarray(Rr_[:, ::-1])
        piv = [DT - 1 - int(x) for x in piv_]
        free = [j for j in range(DT) if j not in set(piv)]
        res = {"beta": [str(x) for x in beta], "lattice_weight": str(Vor[beta] / 2), "dim": len(free),
               "weights_of_classes": [int(self.wt_of[j]) for j in free]}
        if not free:
            return res
        if any(self.wt_of[j] + 2 > N for j in free):
            res["incomplete"] = True
            return res

        def cls_of(v):
            v = v % p
            v = (v - mulmod(v[None, piv], Rr, p)[0]) % p
            return v[free]
        Om = np.zeros((len(free), len(free)), dtype=np.int64)
        for t_, j in enumerate(free):
            n = int(self.wt_of[j])
            b = R.C[n][0][j - off[n]]
            acc = np.zeros(DT, dtype=np.int64)
            for m, cf in ((-1, 1), (0, 2), (1, 1)):             # omega * b = omega_(-1) b + 2 omega_(0) b + omega_(1) b
                nn = n + 2 - m - 1
                if nn < 0 or nn > N or dims[nn] == 0:
                    continue
                V = R.ops.apply_all(R.omega[None, :], 2, m, n, b[None, :])
                acc = (acc + cf * self.put(nn, V)[0]) % p
            Om[:, t_] = cls_of(acc)
        import flint
        cp = flint.nmod_mat(len(free), len(free), [int(x) for x in Om.ravel()], p).charpoly()
        vals = []
        for f_, e_ in cp.factor()[1]:
            if f_.degree() == 1:
                c0, c1 = [int(c) for c in f_.coeffs()]
                ev = rational((-c0 * pow(c1, -1, p)) % p, p)
                vals.append({"omega_C": str(ev), "h": str(ev + Vor[beta] / 2) if ev is not None else None, "multiplicity": int(e_)})
            else:
                vals.append({"factor_degree": int(f_.degree()), "multiplicity": int(e_)})
        res["values"] = vals
        return res

    def run(self, order="maxnorm", only=None):
        cand = sorted(self.Vor, key=lambda v: (self.Vor[v], tuple(v)))
        if only is not None:
            want = {tuple(F(x) for x in b) for b in only}
            cand = [v for v in cand if v in want]
        return {"p": self.p, "nmax": self.N, "dim_C": [int(x) for x in self.dims], "order": order,
                "results": [self.analyse(b, order) for b in cand]}
