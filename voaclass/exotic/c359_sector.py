"""
No. 359: the operator T = (omega_C1 + omega_Ising)_(1) on the lattice vertex algebra V_{Gamma_7} and its modules V_{Gamma_7 + mu_a},
and the kernels that give the dimensions of P (step (2) of the certificate).

    omega_C_K()             omega_C = omega_X - beta(-1)^2 1 / 24 as an exact vector of V_{Gamma_7} over K (pulled back along the
                            embedding V_{Gamma_7} -> V_{D4 + E8} of coset.Transport, the image checked exactly)
    Coset(p, ideal)         modulo the prime ideal: omega_C, the lattice conformal vector omega_K, the commutant of omega_C in
                            V_{Gamma_7, 2} (dimension 2), its two idempotents omega_Ising (c = 1/2) and omega_C2 (c = 4), and
                            T = (omega_C + omega_Ising)_(1); kernel(a, level) on the class a
    ising_exact()           omega_Ising = (1/16) b(-1)^2 1 + (1/4)(e^b - e^-b) over Q (b = 2 e_5, norm 4); st_ising proves that the
                            idempotent of c = 1/2 above is its reduction at all eight ideals over p and p' (formerly Hypothesis ex359(b))
    kernel dimensions       dense elimination for at most `dense_max` states; above, the randomized method of the paper
                            (Hypothesis ex359 covers its kernels modulo the ideal above p = 2097097 only; at p' they are a
                            check): the minimal polynomial x q(x) of T from a Krylov sequence (Berlekamp-Massey, verified on the
                            sequence), q(T) applied to random vectors, T q(T) v = 0 checked, the kernel dimension
                            taken as the rank of these vectors, drawn until at least `spares` of them are dependent on the others
    assemble(dims)          dim P_n = sum over the classes a, gamma in Gamma_4 + a and m of dim F_4[m] * dim ker T on the level
                            n - |gamma|^2/2 - top_a - m of the class a (exact arithmetic on the kernel dimensions)
"""
import functools
import math
import time
from fractions import Fraction as F

import numpy as np
import scipy.sparse as sps

from . import chunked, modp
from .c359_alg import FIELD, MSpace, glue_classes, gram12, gram16, load, omega_X, generators
from .coset import Transport
from .exact import KVec
from .sector import Sector, lattice_vectors, oscillator_monomials

P0 = 2097097          # the prime of the paper; it splits completely in K


@functools.lru_cache(maxsize=1)
def omega_C_K():
    """omega_C in V_{Gamma_7} (keys in the basis Lambda_7_basis), exactly; with the check that its image is omega_C."""
    import flint
    con = load()
    G12 = gram12(con)
    Kb, GK = con["Lambda_7_basis"], con["Lambda_7_gram"]
    tr = Transport(G12, Kb, GK)
    oX = omega_X()
    gens, _, _ = generators()
    J = [v for lab, _, v in gens if lab == "J"][0]
    M = MSpace(gram16(con))
    oC = oX - M.prod(J, -1, J).scale(F(1, 24))
    # drop to the 12 coordinates of D4 + E8
    co = {}
    for (b, o), v in oC.co.items():
        assert not any(b[12:]) and all(i < 12 for _, i in o), "omega_C leaves V_{D4 + E8}"
        co[(tuple(b[:12]), o)] = v
    target = KVec(FIELD, co, oC.den)
    out = {}
    bymom = {}
    for k in target.co:
        bymom.setdefault(k[0], []).append(k)
    for beta, keys in bymom.items():
        x = _solve_int(Kb, beta)                                    # x Kb = beta
        lev = 2 - F(sum(x[a] * GK[a][b] * x[b] for a in range(7) for b in range(7)), 2)
        src = [(tuple(x), o) for o in (oscillator_monomials(int(lev), 7) if lev > 0 else [()])]
        imgs = [tr.image(s) for s in src]
        rows = sorted({k for im in imgs for k in im} | set(keys))
        pos = {k: i for i, k in enumerate(rows)}
        A = flint.fmpq_mat(len(rows), len(src))
        for j, im in enumerate(imgs):
            for k, c in im.items():
                A[pos[k], j] = c
        for comp in range(FIELD.n):
            rhs = flint.fmpq_mat(len(rows), 1)
            for k in keys:
                rhs[pos[k], 0] = flint.fmpq(target.co[k][comp], target.den)
            # least squares on the normal equations (A has full column rank: the transport is injective), checked after
            c = (A.transpose() * A).solve(A.transpose() * rhs)
            if A * c != rhs:
                raise ArithmeticError("omega_C is not in the image of V_{Gamma_7}")
            for j, s in enumerate(src):
                q = c[j, 0]
                if q != 0:
                    v = out.setdefault(s, [F(0)] * FIELD.n)
                    v[comp] = F(int(q.p), int(q.q))
    return KVec.from_fractions(FIELD, {k: tuple(v) for k, v in out.items()})


def _solve_int(Kb, beta):
    """The integer coordinates x with x Kb = beta (checked)."""
    import flint
    A = flint.fmpq_mat([[int(x) for x in row] for row in Kb]).transpose()          # 12 x 7
    b = flint.fmpq_mat(len(beta), 1, [int(t) for t in beta])
    x = (A.transpose() * A).solve(A.transpose() * b)
    if A * x != b:
        raise ArithmeticError("a momentum of omega_C is not in the span of Gamma_7")
    xs = [F(int(x[i, 0].p), int(x[i, 0].q)) for i in range(x.nrows())]
    if any(v.denominator != 1 for v in xs):
        raise ArithmeticError("a momentum of omega_C is not in Gamma_7")
    return [int(v) for v in xs]


def ideal_000(p):
    """The ideal of the paper ('signs 000'): the square roots of 2, 7, -3 as returned by sympy.sqrt_mod (the smallest roots)."""
    import sympy
    return tuple(int(sympy.sqrt_mod(d % p, p)) for d in (2, 7, -3))


def _md(x, p):
    x = F(x)
    return x.numerator % p * pow(x.denominator % p, -1, p) % p


class Coset:
    def __init__(self, p=P0, ideal=None, log=None):
        self.p = p
        self.r = ideal or ideal_000(p)
        self.log = log or (lambda m: None)
        con = load()
        self.GK = con["Lambda_7_gram"]
        self.S2 = Sector(self.GK, lmax=2)
        self.keys2 = self.S2.keys(2)
        self.pos2 = {k: i for i, k in enumerate(self.keys2)}
        oC = omega_C_K()
        self.omC = np.zeros(len(self.keys2), dtype=np.int64)
        dinv = pow(oC.den % p, -1, p)
        for k, v in oC.co.items():
            self.omC[self.pos2[k]] = FIELD.reduce(tuple(F(x) for x in v), self.r, p) * dinv % p
        self.omK = self._lattice_omega()
        self._split()
        self.omT = (self.omC + self.ising) % p
        self._sectors = {}

    def _lattice_omega(self):
        import flint
        Gi = flint.fmpq_mat(self.GK).inv()
        z = (0,) * 7
        v = np.zeros(len(self.keys2), dtype=np.int64)
        for i in range(7):
            for j in range(7):
                g = F(int(Gi[i, j].p), int(Gi[i, j].q)) / 2
                if g:
                    k = (z, tuple(sorted(((1, i), (1, j)), reverse=True)))
                    v[self.pos2[k]] = (v[self.pos2[k]] + _md(g, self.p)) % self.p
        return v

    def op(self, S, vec, m, lev, keys=None):
        """vec_(m) on the level lev of the sector S (vec a vector of V_{Gamma_7, 2} modulo p): a sparse matrix modulo p."""
        p = self.p
        nz = np.nonzero(vec)[0]
        akeys = [self.keys2[i] for i in nz]
        tl = lev + 2 - m - 1
        n_src, n_tgt = S.size(lev, ()), S.size(tl, ())
        rows, cols, aidx, num, den = S.modes(akeys, m, 2, (), lev, ())
        if len(rows) == 0:
            return sps.csr_matrix((n_tgt, n_src), dtype=np.int64)
        vals = _modvals(num, den, p) * (vec[nz][aidx] % p) % p
        M = sps.csr_matrix((vals.astype(np.int64), (rows, cols)), shape=(n_tgt, n_src))
        M.sum_duplicates()
        M.data %= p
        return M

    def _split(self):
        p = self.p
        L0 = self.op(self.S2, self.omC, 1, 2).toarray() % p
        ker = modp.Span(p, L0.shape[1], base=L0).kernel().T.astype(np.int64)        # rows: the kernel of omega_C(1) on V_K,2
        self.commutant_dim = ker.shape[0]
        if ker.shape[0] != 2:
            raise ArithmeticError(f"the commutant of omega_C in V_K,2 has dimension {ker.shape[0]}, not 2")
        u = (self.omK - self.omC) % p
        sp_ = modp.Span(p, len(u), base=ker)
        if not sp_.contains(u[None, :]):
            raise ArithmeticError("omega_K - omega_C is not in the commutant")
        v = next(row for row in ker if modp.rank(np.vstack([u, row]), p) == 2)
        prod = lambda x, y: (self.op(self.S2, x, 1, 2) @ y) % p                       # noqa: E731
        vv = prod(v, v)
        idx = [int(i) for i in np.nonzero((u != 0) | (v != 0))[0]]
        sel = next((i, j, (int(u[i]) * int(v[j]) - int(u[j]) * int(v[i])) % p) for i in idx for j in idx
                   if (int(u[i]) * int(v[j]) - int(u[j]) * int(v[i])) % p)
        i, j, det = sel
        di = pow(det, -1, p)
        al = ((int(vv[i]) * int(v[j]) - int(vv[j]) * int(v[i])) * di) % p
        be = ((int(u[i]) * int(vv[j]) - int(u[j]) * int(vv[i])) * di) % p
        assert not ((vv - al * u - be * v) % p).any()
        import sympy
        rt = int(sympy.sqrt_mod((be * be + 8 * al) % p, p))
        cands = []
        for sgn in (1, -1):
            b_ = (sgn * 2 * pow(rt, -1, p)) % p
            a_ = ((2 - be * b_) * pow(4, -1, p)) % p
            x = (a_ * u + b_ * v) % p
            assert not ((prod(x, x) - 2 * x) % p).any()
            nx = int((self.op(self.S2, x, 3, 2) @ x)[0]) % p
            cands.append((x, nx))
        self.ising = next(x for x, nx in cands if nx == _md(F(1, 4), p))
        self.omC2 = next(x for x, nx in cands if nx == 2)
        self.central_charges = {"omega_C": _c(self, self.omC), "omega_Ising": _c(self, self.ising), "omega_C2": _c(self, self.omC2)}

    def sector(self, mu, lmax):
        key = tuple(mu)
        if key not in self._sectors or self._sectors[key].lmax < lmax:
            self._sectors[key] = Sector(self.GK, shift=list(mu) if any(mu) else None, lmax=lmax, maxosc=14)
        return self._sectors[key]

    def T(self, S, lev, chunk_above=3000):
        """T = (omega_C + omega_Ising)_(1) on the level lev of the sector: a sparse matrix; above chunk_above states the operator
        in column chunks (chunked.ChunkedOp: its table is never assembled), used through T @ V."""
        if S.size(lev, ()) <= chunk_above:
            return self.op(S, self.omT, 1, lev)
        nz = np.nonzero(self.omT)[0]
        return chunked.ChunkedOp.build(S, [self.keys2[i] for i in nz], self.omT[nz], 1, 2, (), lev, (), self.p)

    def kernel_dim(self, S, lev, dense_max=3000, spares=4, seed=5):
        n = S.size(lev, ())
        if n == 0:
            return 0, {"states": 0, "method": "empty", "failure_bound": 0.0}
        M = self.T(S, lev)
        if n <= dense_max:
            r = modp.rank(M.toarray() % self.p, self.p)
            return n - r, {"states": n, "method": "dense elimination", "failure_bound": 0.0}
        return krylov_kernel_dim(M, self.p, spares=spares, seed=seed)


def _c(C, x):
    """2 (x, x) for an idempotent x (x_(1) x = 2x): its central charge modulo p, as a small rational if possible."""
    p = C.p
    v = 2 * int((C.op(C.S2, x, 3, 2) @ x)[0]) % p
    for den in range(1, 64):
        n = v * den % p
        n = n if n < p // 2 else n - p
        if abs(n) < 1000:
            return str(F(n, den))
    return None


def _modvals(num, den, p):
    num = np.asarray(num, dtype=np.int64) % p
    den = np.asarray(den, dtype=np.int64)
    out = np.empty(len(num), dtype=np.int64)
    for d in np.unique(den):
        sel = den == d
        out[sel] = num[sel] * pow(int(d) % p, -1, p) % p
    return out


def _berlekamp_massey(seq, p):
    C, B, L, m, b = [1], [1], 0, 1, 1
    for n in range(len(seq)):
        d = seq[n]
        for i in range(1, L + 1):
            d = (d + C[i] * seq[n - i]) % p
        if d == 0:
            m += 1
            continue
        coef = d * pow(b, -1, p) % p
        T_ = list(C)
        C = C + [0] * (len(B) + m - len(C))
        for i in range(len(B)):
            C[i + m] = (C[i + m] - coef * B[i]) % p
        if 2 * L <= n:
            L, B, b, m = n + 1 - L, T_, d, 1
        else:
            m += 1
    return C[:L + 1]


CONFIRM = 4          # fresh kernel vectors that must lie in the span found; also the random vectors of the check T q(T) v = 0


def failure_bound(p):
    """The probability bound of one randomized kernel: the check T q(T) v = 0 on CONFIRM uniform vectors (a wrong polynomial passes
    with probability <= p^-CONFIRM) plus the confirmation (a proper subspace of the kernel contains CONFIRM fresh uniform kernel
    vectors with probability <= p^-CONFIRM): 2 p^-CONFIRM."""
    return 2.0 * float(p) ** (-CONFIRM)


def krylov_kernel(M, p, seed=5, batch=32):
    """The randomized method of Hypothesis ex359 (which covers its kernels modulo the ideal above 2097097 on the large blocks and
    sector spaces of No. 359 only; elsewhere, e.g. at p', a check): a basis (rows) of the kernel of M modulo p (p < 2^21) and its record.  x q(x) from the
    Krylov sequence u^T M^k v (Berlekamp-Massey); q(0) != 0 is checked (then x q(x) annihilating M gives ker M = im q(M)), and
    M q(M) v = 0 for CONFIRM uniform v; random kernel vectors q(M) r are drawn until their span stops growing, and CONFIRM fresh
    ones must lie in it.  Failure probability <= 2 p^-CONFIRM (failure_bound)."""
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    Mi = M.astype(np.int64)
    mul = lambda X: (Mi @ X) % p                                                     # noqa: E731
    u, v = rng.integers(0, p, n), rng.integers(0, p, n)
    seq, x = [], v.copy()
    deg_cap = min(n, 600)
    for _ in range(2 * deg_cap + 2):
        seq.append(int(u @ x % p))
        x = mul(x)
    C = _berlekamp_massey(seq, p)
    L = len(C) - 1
    poly = [C[L - i] for i in range(L + 1)]                                         # coefficient of x^k, monic
    info = {"states": int(n), "method": "Krylov (randomized)", "degree": L, "failure_bound": failure_bound(p)}
    if poly[0] != 0:
        test = rng.integers(0, p, (n, CONFIRM))
        acc = test.copy()
        for c in reversed(poly[:-1]):
            acc = (mul(acc) + c * test) % p
        if np.any(acc):
            raise ArithmeticError("the polynomial does not annihilate T")
        info["note"] = "no eigenvalue 0"
        return np.zeros((0, n), dtype=np.int64), info
    q = poly[1:]
    if q[0] == 0:
        raise ArithmeticError("x^2 divides the polynomial: the kernel is not im q(T)")

    def apply_q(V):
        acc = (q[-1] * V) % p
        for c in reversed(q[:-1]):
            acc = (mul(acc) + c * V) % p
        return acc
    if np.any(mul(apply_q(rng.integers(0, p, (n, CONFIRM))))):
        raise ArithmeticError("T q(T) v != 0: the polynomial is wrong")
    span = modp.Span(p, n)
    drawn = 0
    while True:
        V = apply_q(rng.integers(0, p, (n, batch)))
        span.append(V.T)
        drawn += batch
        rk = span.rank()
        if drawn - rk >= CONFIRM:
            break
    fresh = apply_q(rng.integers(0, p, (n, CONFIRM)))
    if np.any(mul(fresh)) or not span.contains(fresh.T):
        raise ArithmeticError("a fresh kernel vector is outside the span: draw more")
    info["drawn"] = drawn
    info["confirmed"] = CONFIRM
    return span.basis.astype(np.int64), info


def krylov_kernel_dim(M, p, spares=4, seed=5, batch=32):
    B, info = krylov_kernel(M, p, seed=seed, batch=batch)
    return int(B.shape[0]), info


# ------------------------------------------------------------------------------------------------ classes and assembly
@functools.lru_cache(maxsize=1)
def classes():
    """The 21 classes with a minimal representative mu of Gamma_7 + mu_a and its top (|mu|^2 / 2)."""
    g = glue_classes()
    GK = load()["Lambda_7_gram"]
    out = []
    for c in g["classes"]:
        mu = [F(x) for x in c["mu"]]
        if any(mu):
            b = F(0)
            found = []
            while not found:
                b += 1
                found = lattice_vectors(GK, mu, b)
            vmin, q = min(found, key=lambda t: t[1])
            out.append(dict(c, mu_min=[str(x) for x in vmin], top=str(q / 2)))
        else:
            out.append(dict(c, mu_min=["0"] * 7, top="0"))
    return out


def fock4(m):
    """dim F_4[m]: partitions of m into 4 colours."""
    a = [1] + [0] * m
    for _ in range(4):
        for k in range(1, m + 1):
            for t in range(k, m + 1):
                a[t] += a[t - k]
    return a[m]


def assemble(dims, nmax):
    """dim P_n, n <= nmax, from the kernel dimensions dims[a index][level] (missing levels: None -> the result is None)."""
    g = glue_classes()
    G4 = g["G4"]
    cl = classes()
    out = []
    for n in range(nmax + 1):
        tot = 0
        for ci, c in enumerate(cl):
            a, top = [F(x) for x in c["a"]], F(c["top"])
            if n - top < 0:
                continue
            for gam, q in lattice_vectors(G4, a if any(a) else None, 2 * (n - top)):
                rest = n - q / 2 - top
                for m in range(0, int(rest) + 1):
                    lev = rest - m
                    if lev.denominator != 1:
                        raise ArithmeticError("a level is not integral")
                    k = dims[ci].get(int(lev))
                    if k is None:
                        return out + [None]
                    tot += fock4(m) * k
        out.append(tot)
    return out


def st_coset(params):
    """omega_C in V_{Gamma_7}, the idempotents, C^(4)_n = ker T on V_{Gamma_7, n} for n <= nmax, the classes, their tops and the
    lowest weights of the summands of P (kernel levels <= lev_max), all by dense elimination."""
    t0 = time.time()
    p = params.get("p", P0)
    C = Coset(p)
    oC = omega_C_K()
    S2 = C.S2
    # exact Virasoro check of omega_C in V_{Gamma_7}
    from .exact import Algebra
    A = Algebra(C.GK, FIELD, lmax=2)
    vir = {"(1)": (A.prod(oC, 1, oC) - oC.scale(2)).iszero(), "(2)": A.prod(oC, 2, oC).iszero(),
           "(3)": [str(x) for x in A.vacuum(A.prod(oC, 3, oC))]}
    nmax, lev_max = params.get("nmax", 4), params.get("lev_max", 2)
    S0 = C.sector([0] * 7, nmax)
    vac = [C.kernel_dim(S0, n, dense_max=10 ** 9)[0] for n in range(nmax + 1)]
    cls = []
    for c in classes():
        if not any(F(x) for x in c["a"]):
            continue
        S = C.sector([F(x) for x in c["mu_min"]], lev_max)
        dims = [C.kernel_dim(S, l, dense_max=10 ** 9)[0] for l in range(lev_max + 1)]
        first = next((l for l, x in enumerate(dims) if x), None)
        h_P = str(F(c["top"]) + first + F(c["nu"]) / 2) if first is not None else None
        cls.append({"a": c["a"], "nu": c["nu"], "top": c["top"], "sizes": [S.size(l, ()) for l in range(lev_max + 1)], "dims": dims,
                    "lowest_weight_in_P": h_P})
    return {"p": p, "ideal": list(C.r), "omega_C_terms": len(oC), "omega_C_virasoro": vir, "commutant_dim": C.commutant_dim,
            "central_charges": C.central_charges, "C4_dims": vac, "classes": cls, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ the Ising vector, exactly
ISING_PRIMES = (P0, 2097031)      # p and p' (exact check, no hypothesis); the record covers all eight prime ideals above each


def _kvec(d):
    return KVec.from_fractions(FIELD, {k: (F(v),) + (F(0),) * (FIELD.n - 1) for k, v in d.items()})


def _b_combination(s1, s2):
    """(1/16) b(-1)^2 1 + (s1 e^b + s2 e^-b)/4 in V_{Gamma_7}, b the fourth basis vector of Gamma_7."""
    z = (0,) * 7
    b = tuple(int(i == 3) for i in range(7))
    mb = tuple(-x for x in b)
    return _kvec({(z, ((1, 3), (1, 3))): F(1, 16), (b, ()): F(s1, 4), (mb, ()): F(s2, 4)})


def ising_exact():
    """omega_Ising = (1/16) b(-1)^2 1 + (1/4) (e^b - e^-b) in V_{Gamma_7}, exactly (rational coordinates).  b is the fourth basis
    vector of Gamma_7: norm 4, and 2 e_5 in the orthonormal coordinates of the construction, e_5 the Cartan direction of the pair
    formed by the ninth fermion of so(9) and the fermion that so(7) leaves unpaired (st_ising checks both).  The sign of e^-b belongs
    to the cocycle of sector.Sector (eps(a_i, a_i) = -1, so eps(b, b) = -1, where Dong-Mason-Zhu have +1 and e^b + e^-b)."""
    return _b_combination(1, -1)


def ising_competitors():
    """The four vectors (1/16) b(-1)^2 1 + (s1 e^b + s2 e^-b)/4, s1, s2 = +-1, as {"s1s2": KVec}: "+-" is omega_I, "-+" is
    omega_I^- = (1/16) b(-1)^2 1 - (1/4)(e^b - e^-b)."""
    return {("+" if s1 > 0 else "-") + ("+" if s2 > 0 else "-"): _b_combination(s1, s2) for s1 in (1, -1) for s2 in (1, -1)}


def _b_coordinates(con):
    """b (the fourth basis vector of Gamma_7) in the orthonormal coordinates of the construction, and the momenta of the short
    root vectors of so(9) (generators of W) in the same coordinates."""
    basis = [[F(x) for x in row] for row in con["E8E8_basis_orthonormal"]]

    def orth(lat):
        return [sum((F(c) * basis[k][i] for k, c in enumerate(lat) if c), F(0)) for i in range(16)]
    b = orth(con["Lambda_7_basis"][3])
    short = [orth(k[0]) for lab, _, v in generators()[0] if lab.startswith("so9_short") for k in v.co]
    return b, short


def st_ising(params=None):
    """The Ising vector of No. 359 exactly (it was part (b) of Hypothesis ex359; now proved).  The idempotent of central charge 1/2
    that Coset._split finds modulo a prime ideal is the reduction of the exact rational vector ising_exact(), and this vector is omega
    of the Ising model of the ninth fermion.
    Exactly over K: omega_I = ising_exact() is a Virasoro vector of central charge 1/2 with L_1 omega_I = 0; omega_C_(n) omega_I = 0
    for n >= 0; x = omega_K - omega_C - omega_I is a Virasoro vector of central charge 4 with omega_I_(n) x = 0 = omega_C_(n) x
    (n >= 0; for n >= 4 by weight).  The competitor omega_I^- = (1/16) b(-1)^2 1 - (1/4)(e^b - e^-b) is a Virasoro vector of central
    charge 1/2 too, but omega_C_(1) omega_I^- != 0, so it is not in the kernel below; the other two sign patterns are not Virasoro
    vectors.  b = 2 e_5 in the orthonormal coordinates of the construction, and the short root vectors of so(9) have the momenta
    +-e_i +-e_5 (i <= 4): e_5 is the Cartan direction of the ninth fermion's pair.
    Modulo every one of the eight prime ideals above each prime of ISING_PRIMES (the ideal ideal_000 of the computations among them):
    the kernel of omega_C_(1) on V_{Gamma_7,2} has dimension 2 (dense; an upper bound over K, since omega_C is integral there),
    and Coset.ising, Coset.omC2 are the reductions of omega_I, x.  So the kernel over K is spanned by omega_I and x, and its only
    Virasoro vector of central charge 1/2 is omega_I (a omega_I + b x is Virasoro only for a, b in {0, 1}, because omega_I_(1) x = 0);
    the Ising vector of the ninth fermion lies in this kernel, hence equals omega_I.  Since omega_I is rational and the kernel has
    dimension 2 at every ideal, the c = 1/2 idempotent of the kernel modulo any of these ideals is the reduction of omega_I: the
    conclusion does not depend on which ideal a computation used.  (That the heavy records converted from the original computation
    used this vector rests on their description of how it was chosen -- the c = 1/2 idempotent of the 2-dimensional kernel modulo the
    ideal -- as for every converted record.)"""
    from .exact import Algebra
    t0 = time.time()
    primes = (params or {}).get("primes", ISING_PRIMES)
    con = load()
    GK = con["Lambda_7_gram"]
    A = Algebra(GK, FIELD, lmax=3)
    wI, oC, omK = ising_exact(), omega_C_K(), A.conformal()
    x = omK - oC - wI

    def vir(w):
        v3 = A.vacuum(A.prod(w, 3, w))
        return {"(0)=L_-1": (A.prod(w, 0, w) - A.prod(omK, 0, w)).iszero(), "(1)=2": (A.prod(w, 1, w) - w.scale(2)).iszero(),
                "(2)=0": A.prod(w, 2, w).iszero(), "(3)": str(v3[0]) if not any(v3[1:]) else None, "L_1=0": A.prod(omK, 2, w).iszero(),
                "L_0=2": (A.prod(omK, 1, w) - w.scale(2)).iszero()}
    comp = ising_competitors()
    others = {}
    for key, w in comp.items():
        is_vir = (A.prod(w, 1, w) - w.scale(2)).iszero()
        others[key] = {"is_omega_I": (w - wI).iszero(), "virasoro": vir(w) if is_vir else {"(1)=2": False},
                       "omega_C_(n)_zero": [A.prod(oC, n, w).iszero() for n in range(4)]}
    b_orth, short = _b_coordinates(con)
    rec = {"source": "computed", "b_norm": GK[3][3], "b_orthonormal": [str(t) for t in b_orth],
           "so9_short_momenta_use_e5": all(m[4] in (1, -1) and sum(abs(t) for t in m[:4]) == 1 and not any(m[5:]) for m in short)
           and len(short) > 0,
           "rational": all(not any(v[1:]) for v in wI.co.values()),
           "omega_I": vir(wI), "omega_4": vir(x), "sign_patterns": others,
           "omega_C_kills_omega_I": all(A.prod(oC, n, wI).iszero() for n in range(4)),
           "omega_C_kills_omega_4": all(A.prod(oC, n, x).iszero() for n in range(4)),
           "omega_I_kills_omega_4": all(A.prod(wI, n, x).iszero() for n in range(4)), "reductions": {}}
    for p in primes:
        r0 = list(ideal_000(p))
        rows = []
        for r in FIELD.ideals(p):
            C = Coset(p, tuple(int(t) for t in r))

            def red(v, C=C, p=p):
                out = np.zeros(len(C.keys2), dtype=np.int64)
                for k, c in v.co.items():
                    out[C.pos2[k]] = FIELD.reduce(tuple(F(t, v.den) for t in c), C.r, p)
                return out
            rows.append({"ideal": [int(t) for t in C.r], "commutant_dim": C.commutant_dim,
                         "ising_is_reduction": bool(not ((C.ising - red(wI)) % p).any()),
                         "omega_C2_is_reduction": bool(not ((C.omC2 - red(x)) % p).any())})
        rec["reductions"][str(p)] = {"ideal_000": r0, "ideals": rows}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def check_ising(rec, primes=ISING_PRIMES):
    for key, c in (("omega_I", "1/4"), ("omega_4", "2")):
        v = rec[key]
        assert v["(3)"] == c and all(v[k] for k in ("(0)=L_-1", "(1)=2", "(2)=0", "L_1=0", "L_0=2")), (key, v)
    assert rec["b_norm"] == 4 and rec["rational"]
    assert rec["b_orthonormal"] == ["0"] * 4 + ["2"] + ["0"] * 11 and rec["so9_short_momenta_use_e5"], "b = 2 e_5"
    assert rec["omega_C_kills_omega_I"] and rec["omega_C_kills_omega_4"] and rec["omega_I_kills_omega_4"]
    sp = rec["sign_patterns"]
    assert sorted(sp) == ["++", "+-", "-+", "--"] and sp["+-"]["is_omega_I"] and all(sp["+-"]["omega_C_(n)_zero"])
    m = sp["-+"]          # omega_I^-: an Ising vector too, but not in the commutant of omega_C
    assert m["virasoro"]["(3)"] == "1/4" and all(m["virasoro"][k] for k in ("(0)=L_-1", "(1)=2", "(2)=0", "L_1=0", "L_0=2"))
    assert not m["omega_C_(n)_zero"][1], "omega_C_(1) omega_I^- must be non-zero"
    assert not sp["++"]["virasoro"]["(1)=2"] and not sp["--"]["virasoro"]["(1)=2"]
    assert sorted(rec["reductions"]) == sorted(str(p) for p in primes)
    for p, r in rec["reductions"].items():
        ids = [tuple(x["ideal"]) for x in r["ideals"]]
        assert len(set(ids)) == 8 and tuple(r["ideal_000"]) in ids, (p, "all eight ideals, ideal_000 among them")
        for x in r["ideals"]:
            assert x["commutant_dim"] == 2 and x["ising_is_reduction"] and x["omega_C2_is_reduction"], (p, x)
    return True


# ------------------------------------------------------------------------------------------------ the heavy stage: step (2)
def _levels(params, c):
    """The levels of the class c to compute: the vacuum class to vacuum_max, the classes whose summand of P starts at weight 2
    (s_a = 2 top + nu = 2) to class_max_2, the others to class_max_3."""
    if not any(F(x) for x in c["a"]):
        return params["vacuum_max"]
    s_a = 2 * F(c["top"]) + F(c["nu"])
    return params["class_max_2"] if s_a == 2 else params["class_max_3"]


def class_name(c):
    return ",".join(c["a"])


def st_sector_dims(params, log=print):
    """Kernel dimensions of T on every level of every class (dense up to dense_max states, randomized above); unit per (class,
    level)."""
    from . import stage
    t0 = time.time()
    C = Coset(params.get("p", P0), log=log)
    out = {}
    for c in classes():
        lm = _levels(params, c)
        S = C.sector([F(x) for x in c["mu_min"]], lm)
        ent = {"nu": c["nu"], "top": c["top"], "dims": {}, "sizes": {}, "methods": {}, "failure_bounds": {}}
        for lev in range(lm + 1):
            if params.get("max_states") and S.size(lev, ()) > params["max_states"]:
                continue

            def one(lev=lev, S=S):
                d, info = C.kernel_dim(S, lev, dense_max=params.get("dense_max", 3000), spares=params.get("spares", 4))
                return {"dim": int(d), "info": info}
            r = stage.unit(f"{class_name(c).replace('/', '_').replace(',', '.')}_L{lev}", one)
            ent["dims"][str(lev)] = r["dim"]
            ent["sizes"][str(lev)] = r["info"]["states"]
            ent["methods"][str(lev)] = r["info"]["method"]
            ent["failure_bounds"][str(lev)] = r["info"].get("failure_bound", 0.0)
            if "degree" in r["info"]:
                ent.setdefault("degrees", {})[str(lev)] = r["info"]["degree"]
        out[class_name(c)] = ent
        log(f"    class {class_name(c)}: dims {ent['dims']} [{time.time() - t0:.0f} s]")
    tot = sum(x for e in out.values() for x in e["failure_bounds"].values())
    return {"source": "computed", "p": C.p, "classes": out, "per_kernel_bound": failure_bound(C.p),
            "randomized_kernels": sum(1 for e in out.values() for x in e["failure_bounds"].values() if x),
            "total_failure_bound": tot, "seconds": round(time.time() - t0, 1)}


def _sizes_of(rec):
    """{(class name, level): states} of a sector_dims record (computed: every class in `classes`; converted: the charged classes in
    `classes`, the vacuum class from `vacuum_class_sizes`)."""
    out = {(name, int(lev)): n for name, e in rec["classes"].items() for lev, n in e["sizes"].items()}
    for lev, n in enumerate(rec.get("vacuum_class_sizes", [])):
        out.setdefault(("0,0,0,0", lev), n)
    return out


def randomized_summary(rec, threshold=3000):
    """(number of randomized kernels, per-kernel bound, total) of a sector_dims record: computed records carry their bounds; for a
    converted record every level above the threshold counts with the bound 2 p^-4 of the confirmation rule (the vacuum class
    included: its levels 4, 5, 6 have 5642, 24779, 95358 states)."""
    if "total_failure_bound" in rec:
        return rec["randomized_kernels"], rec["per_kernel_bound"], rec["total_failure_bound"]
    k = sum(1 for n in _sizes_of(rec).values() if n > threshold)
    b = failure_bound(rec["p"])
    return k, b, k * b


def check_randomized(rec, threshold=3000):
    """A computed record: its randomized kernels are exactly the levels above the threshold, each with the bound of the confirmation
    rule, and their number and total are those stated.  A converted record: its `randomized` list is exactly the levels above the threshold (49: the vacuum class at levels 4, 5, 6
    and 46 charged levels), each with the record's dimension and size, confirmed (4 fresh kernel vectors in the span, the rank with
    them equal to the dimension)."""
    if "total_failure_bound" in rec:
        bounds = [e["failure_bounds"][lev] for e in rec["classes"].values() for lev, m in e["methods"].items() if "randomized" in m]
        assert len(bounds) == rec["randomized_kernels"], f"{len(bounds)} randomized kernels, the record says {rec['randomized_kernels']}"
        assert all(0 < x <= failure_bound(rec["p"]) * (1 + 1e-9) for x in bounds), "a randomized kernel without the bound of the confirmation rule"
        assert abs(sum(bounds) - rec["total_failure_bound"]) <= 1e-9 * rec["total_failure_bound"], "the total is not the sum of the bounds"
        big = {(name, lev) for (name, lev), n in _sizes_of(rec).items() if n > threshold}
        ran = {(name, str(lev)) for name, e in rec["classes"].items() for lev, m in e["methods"].items() if "randomized" in m}
        assert ran == {(name, str(lev)) for name, lev in big}, f"the randomized kernels are not the levels above {threshold} states"
        return True
    big = {f"{name}:{lev}": n for (name, lev), n in _sizes_of(rec).items() if n > threshold}
    ra = rec.get("randomized")
    assert ra is not None, "the converted record lists no randomized kernels"
    assert set(ra) == set(big), f"randomized kernels {sorted(set(ra) ^ set(big))} do not match the levels above {threshold} states"
    dims = dims_of(rec)
    names = [class_name(c) for c in classes()]
    for key, v in ra.items():
        name, lev = key.rsplit(":", 1)
        assert v["states"] == big[key] and v["dim"] == dims[names.index(name)][int(lev)], key
        assert v["killed_by_T"] and v["fresh_in_span"] and v["fresh_vectors"] >= CONFIRM and v["rank_with_fresh"] == v["dim"], key
    return True


def dims_of(rec):
    """[{level: dim}] in the order of classes() from a sector_dims record (computed or converted)."""
    out = []
    for c in classes():
        name = class_name(c)
        if not any(F(x) for x in c["a"]):
            if name in rec["classes"]:
                out.append({int(k): v for k, v in rec["classes"][name]["dims"].items()})
            else:
                out.append({n: v for n, v in enumerate(rec["vacuum_class"])})
        else:
            out.append({int(k): v for k, v in rec["classes"][name]["dims"].items()})
    return out


VACUUM_ROW = [1, 16, 89, 640, 3549, 17342, 72999]


def check_sector_dims(rec):
    """Every class present, dimensions at most the level sizes, and the assembly through weight 6 = the vacuum row of No. 359."""
    d = dims_of(rec)
    assert len(d) == 21
    got = assemble(d, 6)
    assert got == VACUUM_ROW, f"the assembled dimensions {got} differ from the vacuum row"
    assert check_randomized(rec)
    assert randomized_summary(rec)[2] < 1e-10, "the total failure probability is not below 1e-10"
    return True


def compare_sector_dims(smoke, full):
    """Every level of the smoke run has the record's dimension; a randomized level of the smoke run also the record's degree of the
    minimal polynomial x q(x) of T (converted records: their `randomized` list)."""
    fd = dims_of(full)
    sd = dims_of(smoke)
    n = 0
    for a, b in zip(sd, fd):
        for lev, v in a.items():
            assert b.get(lev) == v, f"level {lev}: {v} against the record's {b.get(lev)}"
            n += 1
    assert n > 0
    ra = full.get("randomized", {})
    for name, e in smoke["classes"].items():
        for lev, deg in e.get("degrees", {}).items():
            ref = ra.get(f"{name}:{lev}")
            if ref is not None:
                assert ref["minimal_polynomial_degree"] == deg, f"{name}:{lev}: degree {deg} against the record's {ref['minimal_polynomial_degree']}"
    return True


def plan_sector_dims(params):
    C_sizes = []
    units = []
    GK = load()["Lambda_7_gram"]
    for c in classes():
        lm = _levels(params, c)
        S = Sector(GK, shift=[F(x) for x in c["mu_min"]] if any(F(x) for x in c["mu_min"]) else None, lmax=lm, maxosc=14)
        for lev in range(lm + 1):
            units.append({"key": f"{class_name(c).replace('/', '_').replace(',', '.')}_L{lev}", "size": S.size(lev, ())})
    return {"units": units, "exponent": 2, "size_label": "states",
            "note": "one unit per (class, level); above 3000 states the randomized kernel (Hypothesis ex359)"}
