"""
No. 359: P inside V_{Gamma_P} by blocks of the torus of Gamma_4, modulo the prime ideal of the paper (p = 2097097), and the
computations of the certificate built on it (steps (1), (3)-(5), "The strong generators by weight").

A block (n, w) is the space of weight n whose momenta beta have the pairings w_j = (beta, l_j) with the basis l_j of Gamma_4.
beta = gamma + kappa with gamma in Gamma_4 + a determined by w (a its class in Gamma_4^*/Gamma_4) and kappa in Gamma_7 + mu_a,
so the block is enumerated from the rank-7 lattice alone (PSpace; keys in the basis Lambda_P_basis, whose first seven vectors are
those of Gamma_7, so that V_{Gamma_7} sits in V_{Gamma_P} with the same cocycle).

The kernel of T = (omega_C1 + omega_Ising)_(1) on a block factorizes (step (2)):

    ker T on (n, w) = sum_m F_4[m] (x) e^gamma (x) ker (T on the level n - |gamma|^2/2 - top_a - m of V_{Gamma_7 + mu_a})

The sector state h(osc) e^{kappa} (kappa = v + mu_a, v integral) goes to s(v) h(osc) f e^{kappa + gamma}, f a monomial in the
oscillators of the basis of Gamma_4 expanded in those of Gamma_P (integral coefficients CL), s(v) = (-1)^{v.d} the sign between
the cocycles: d = E_P[0:7] c - e_c (mod 2), c the Gamma_P-coordinates of mu_a + gamma, E_P = 1 + the strict upper triangle of the
Gram matrix (mod 2), e_c the column of the sector's Gram matrix for its shift.  PKernels.basis(n, w) returns this basis; it is
checked against T directly (T applied to the mapped vectors) and against the dense kernel on small blocks.

    S = PSpace(lmax)                    weights(n), size(n, w), keys(n, w), modes(...) (the interface of sector.Sector)
    K = PKernels(S, coset)              basis(n, w) (rows modulo p), with the randomized sector kernels of c359_sector above 3000
                                        states (their failure bounds collected in K.bounds)
    D = Spans(S, K)                     the spans D_n(w) = <s_(-k) x> of the strong-generator modes, complements S_n, orbits of W(A_3)
"""
import functools
import itertools
import time
from fractions import Fraction as F

import numpy as np
import scipy.sparse as sps

from . import chunked, lvoa, modp, stage
from .c359_alg import FIELD, gram12, glue_classes, load
from .c359_sector import P0, Coset, _modvals, classes, fock4, krylov_kernel
from .coset import _sketch, eps_matrix
from .sector import Sector, lattice_vectors, oscillator_monomials


def _int_coords(v):
    if any(F(x).denominator != 1 for x in v):
        raise ArithmeticError("not integral")
    return tuple(int(x) for x in v)


@functools.lru_cache(maxsize=1)
def lattice():
    """Gram matrices and the coordinates of the basis of Gamma_4 in that of Gamma_P (CL, integral)."""
    import flint
    con = load()
    G12 = gram12(con)
    Bas, L4 = con["Lambda_P_basis"], con["Lambda_4_basis"]
    GP = con["Lambda_P_gram"]
    Bq = flint.fmpq_mat([[int(x) for x in r] for r in Bas]).transpose()                 # 12 x 11
    N = (Bq.transpose() * Bq)
    CL = []
    for l in L4:
        b = flint.fmpq_mat(12, 1, [int(x) for x in l])
        x = N.solve(Bq.transpose() * b)
        assert Bq * x == b
        CL.append(_int_coords([F(int(x[i, 0].p), int(x[i, 0].q)) for i in range(11)]))
    G4 = glue_classes(con)["G4"]
    return {"GP": GP, "CL": CL, "G4": G4, "GK": con["Lambda_7_gram"]}


class PSpace(Sector):
    def __init__(self, lmax, maxosc=14):
        L = lattice()
        self.GP, self.CL, self.G4, self.GK = L["GP"], L["CL"], L["G4"], L["GK"]
        self.r, self.lmax, self.maxosc = 11, lmax, maxosc
        self.coset, self.form_mod, self.top = False, None, F(0)
        self.G = self.GP
        self.K = lvoa.Kernel(self.GP, maxosc=maxosc)
        self._mono, self._enc, self._tgt, self._keys = {}, {}, {}, {}
        self.cache_states = 3_000_000               # states held by each cache (keys: about 0.5 kB per state, encodings 40 bytes)
        self.den = 1
        self.cls = classes()
        self.by_a = {tuple(F(x) % 1 for x in c["a"]): i for i, c in enumerate(self.cls)}
        import flint
        Gi = flint.fmpq_mat(self.G4).inv()
        self.G4i = [[F(int(Gi[i, j].p), int(Gi[i, j].q)) for j in range(4)] for i in range(4)]
        self._weights = {}
        self._kappa = {}
        # forms: (beta, l_j) = beta^T GP CL_j
        self.forms = [[F(x) for x in c] for c in self.CL]
        self.GPC = np.array(self.GP, dtype=np.int64) @ np.array(self.CL, dtype=np.int64).T             # 11 x 4

    def gamma(self, w):
        """(g in Gamma_4-coordinates, class index, |g|^2/2) for a torus weight w."""
        g = [sum(self.G4i[i][j] * F(w[j]) for j in range(4)) for i in range(4)]
        a = tuple(x % 1 for x in g)
        half = sum(g[i] * self.G4[i][j] * g[j] for i in range(4) for j in range(4)) / 2
        return g, self.by_a[a], half

    def weight_of(self, key):
        b = np.array(key[0], dtype=np.int64)
        return tuple(F(int(x)) for x in b @ self.GPC)

    def weights(self, lev):
        if lev not in self._weights:
            out = set()
            for c in self.cls:
                a, top = [F(x) for x in c["a"]], F(c["top"])
                if lev - top < 0:
                    continue
                for g, q in lattice_vectors(self.G4, a if any(a) else None, 2 * (lev - top)):
                    out.add(tuple(sum(F(g[i]) * self.G4[i][j] for i in range(4)) for j in range(4)))
            self._weights[lev] = sorted(out)
        return self._weights[lev]

    def kappas(self, ci, bound):
        key = (ci, bound)
        if key not in self._kappa:
            mu = [F(x) for x in self.cls[ci]["mu_min"]]
            self._kappa[key] = lattice_vectors(self.GK, mu if any(mu) else None, bound)
        return self._kappa[key]

    def keys(self, lev, w=()):
        if (lev, w) in self._keys:
            return self._keys[(lev, w)]
        if lev < 0 or lev > self.lmax:
            return []
        g, ci, half = self.gamma(w)
        out = []
        if lev - half >= 0:
            gb = [sum(F(g[j]) * self.CL[j][t] for j in range(4)) for t in range(11)]
            moms = []
            for kap, q in self.kappas(ci, 2 * (lev - half)):
                beta = _int_coords([gb[t] + (kap[t] if t < 7 else 0) for t in range(11)])
                l2 = lev - half - q / 2
                if l2.denominator != 1:
                    raise ArithmeticError("a level is not integral")
                moms.append((int(l2), beta))
            moms.sort(key=lambda t: (-t[0], t[1]))
            for l2, beta in sorted(moms, key=lambda t: (t[0], t[1])):
                out.extend((beta, o) for o in (oscillator_monomials(l2, 11) if l2 else [()]))
        self._keys[(lev, w)] = out
        self._trim(self._keys, len, (lev, w))
        return out

    def _trim(self, cache, count, keep):
        """Drop the oldest entries of a cache until it holds at most cache_states states (the entry `keep` stays)."""
        tot = sum(count(v) for v in cache.values())
        for k in list(cache):
            if tot <= self.cache_states:
                break
            if k != keep:
                tot -= count(cache.pop(k))

    def levels(self, lev, w):
        """[(oscillator level, momentum)] of the block, without its keys."""
        g, ci, half = self.gamma(w)
        if lev - half < 0 or lev > self.lmax:
            return []
        out = []
        for kap, q in self.kappas(ci, 2 * (lev - half)):
            l2 = lev - half - q / 2
            if l2.denominator != 1:
                raise ArithmeticError("a level is not integral")
            out.append(int(l2))
        return out

    def size(self, lev, w=()):
        if (lev, w) in self._keys:
            return len(self._keys[(lev, w)])
        return sum(_count(l2) for l2 in self.levels(lev, w))

    def encoded(self, lev, w=()):
        if (lev, w) not in self._enc:
            ks = self.keys(lev, w)
            self._enc[(lev, w)] = self.K.encode(ks) if ks else np.zeros((0, self.r + 1 + 2 * self.maxosc), dtype=np.int8)
            self._trim(self._enc, len, (lev, w))
        return self._enc[(lev, w)]

    def _target(self, lev, w):
        if (lev, w) not in self._tgt:
            self._tgt[(lev, w)] = self.K.target(encoded=self.encoded(lev, w))
            self._trim(self._tgt, lambda t: t.n, (lev, w))
        return self._tgt[(lev, w)]

    def release(self):
        """Drop the cached keys, encodings and targets (rebuilt on demand)."""
        self._keys.clear()
        self._enc.clear()
        self._tgt.clear()

    def algebra_key(self, key):
        return key

    def zero(self):
        return (F(0),) * 4


KERNEL_GROUP = "p359_sector_kernels"


# ------------------------------------------------------------------------------------------------ operators modulo p
def op(S, keys, coef, m, g, wx, lev, w, p=P0):
    """The mode m of the vector sum coef_i keys_i (weight g, torus weight wx) from the block (lev, w): sparse matrix modulo p."""
    tl, tw = lev + g - m - 1, S.add(w, wx)
    if tl < 0 or tl > S.lmax or not len(keys):
        return None
    nt, ns = S.size(tl, tw), S.size(lev, w)
    if nt == 0 or ns == 0:
        return None
    rows, cols, aidx, num, den = S.modes(keys, m, g, wx, lev, w)
    if len(rows) == 0:
        return None
    vals = _modvals(num, den, p) * (np.asarray(coef, dtype=np.int64)[aidx] % p) % p
    M = sps.csr_matrix((vals, (rows, cols)), shape=(nt, ns))
    M.sum_duplicates()
    M.data %= p
    return M


def mulT(M, B, p=P0):
    """(M B^T)^T modulo p for a sparse M and int64 rows B (p < 2^21: exact in int64 for moderate row sums)."""
    if B.shape[0] == 0:
        return np.zeros((0, M.shape[0]), dtype=np.int64)
    return np.asarray((M @ (B.T % p)) % p).T.astype(np.int64)


class PKernels:
    """P_n(w) = ker T on the block (n, w), from the sector kernels (step (2)); dense below `dense_max` states, randomized above."""

    def __init__(self, S, coset=None, dense_max=3000, log=None):
        self.S, self.C = S, coset or Coset(P0)
        self.p = self.C.p
        self.dense_max = dense_max
        self.log = log or (lambda m: None)
        self._sk, self._skdim, self.bounds = {}, {}, {}
        self.keep_states = 400_000_000              # entries of sector kernel bases kept in memory (int64: 3 GB)
        self.EP = eps_matrix(S.GP)
        omT = self.C.omT
        nz = np.nonzero(omT)[0]
        self.T_keys = [(tuple(self.C.keys2[i][0]) + (0, 0, 0, 0), self.C.keys2[i][1]) for i in nz]
        self.T_coef = omT[nz]

    def sector_kernel(self, ci, lev):
        """Rows: a basis of ker T on the level lev of the class ci (sector keys of c359_sector.Coset.sector)."""
        key = (ci, lev)
        if key not in self._sk:
            def compute():
                c = self.S.cls[ci]
                Ss = self.C.sector([F(x) for x in c["mu_min"]], lev)
                n = Ss.size(lev, ())
                if n == 0:
                    return {"basis": np.zeros((0, 0), dtype=np.int64), "bound": 0.0}
                M = self.C.T(Ss, lev)
                if n <= self.dense_max:
                    B = modp.Span(self.p, n, base=M.toarray() % self.p).kernel().T.astype(np.int64)
                    return {"basis": B, "bound": 0.0}
                B, info = krylov_kernel(M, self.p, seed=1000 * ci + lev)
                return {"basis": B, "bound": info["failure_bound"]}
            r = stage.unit(f"sector_c{ci}_L{lev}", compute, group=KERNEL_GROUP)
            self._sk[key] = r["basis"]
            self._skdim[key] = int(r["basis"].shape[0])
            if r["bound"]:
                self.bounds[f"c{ci}_L{lev}"] = r["bound"]
            tot = sum(v.size for v in self._sk.values())
            for k in list(self._sk):                       # the oldest bases go first; they are reloaded from their units
                if tot <= self.keep_states:
                    break
                if k != key:
                    tot -= self._sk.pop(k).size
        return self._sk[key]

    def sector_dim(self, ci, lev):
        """dim ker T on the level lev of the class ci (computes the kernel if it is not there; its basis is not kept)."""
        key = (ci, lev)
        if key not in self._skdim:
            held = key in self._sk
            self.sector_kernel(ci, lev)
            if not held and self._sk[key].size > 10_000_000:
                del self._sk[key]
        return self._skdim[key]

    def pieces(self, n, w):
        """[(m, level)]: the block (n, w) is the sum over m of F_4[m] (x) e^gamma (x) (the level of the sector of its class)."""
        S = self.S
        g, ci, half = S.gamma(w)
        top = F(S.cls[ci]["top"])
        out = []
        for m in range(0, n + 1):
            lev = F(n) - half - top - m
            if lev < 0:
                break
            out.append((m, int(lev)))
        return g, ci, out

    def dim(self, n, w):
        """dim ker T on the block (n, w) = sum_m dim F_4[m] dim ker (T on the level of the sector): the number of rows of
        basis(n, w), without building them."""
        g, ci, pieces = self.pieces(n, w)
        return sum(len(_fock_monomials(m)) * self.sector_dim(ci, lev) for m, lev in pieces)

    def all_bounds(self, nmax):
        """The failure bounds of the randomized sector kernels of levels <= nmax that exist as work units (full mode), merged with
        those this process used: what a result assembled from the units of several runs can depend on."""
        out = dict(self.bounds)
        U = stage.units(KERNEL_GROUP)
        for k in U.keys():
            name = k[len("sector_"):]
            try:
                lev = int(name.rsplit("_L", 1)[1])
                b = U.peek(k).get("bound") if lev <= nmax else None
            except (ValueError, IndexError, OSError, AttributeError):
                continue
            if b:
                out[name] = b
        return out

    def _embed(self, n, w, ci, lev, m, g):
        """The matrices (block (n, w)) x (sector ci, level lev), one per Fock monomial f of level m."""
        S = self.S
        c = S.cls[ci]
        Ss = self.C.sector([F(x) for x in c["mu_min"]], lev)
        skeys = Ss.keys(lev, ())
        idx = {k: i for i, k in enumerate(S.keys(n, w))}
        mu = [F(x) for x in c["mu_min"]]
        gb = [sum(F(g[j]) * S.CL[j][t] for j in range(4)) for t in range(11)]
        cc = _int_coords([gb[t] + (mu[t] if t < 7 else 0) for t in range(11)])
        e_c = [Ss.G[i][7] % 2 for i in range(7)] if any(mu) else [0] * 7
        d = [(sum(int(self.EP[i, j]) * cc[j] for j in range(11)) - e_c[i]) % 2 for i in range(7)]
        mats = []
        for f in _fock_monomials(m):
            ex = _expand(f, S.CL)
            rows, cols, vals = [], [], []
            for si, (beta, osc) in enumerate(skeys):
                v = beta[:7]
                sgn = -1 if sum(v[i] * d[i] for i in range(7)) % 2 else 1
                sb = tuple(int(v[i]) + cc[i] if i < 7 else cc[i] for i in range(11))
                for o, cf in ex.items():
                    t = idx.get((sb, tuple(sorted(tuple(osc) + o, reverse=True))))
                    if t is None:
                        raise ArithmeticError("a mapped state is not in the block")
                    rows.append(t)
                    cols.append(si)
                    vals.append(sgn * cf % self.p)
            M = sps.csr_matrix((np.array(vals, dtype=np.int64), (rows, cols)), shape=(len(idx), len(skeys)))
            M.sum_duplicates()
            M.data %= self.p
            mats.append(M)
        return mats

    def basis(self, n, w):
        S = self.S
        g, ci, pieces = self.pieces(n, w)
        rows = []
        for m, lev in pieces:
            K = self.sector_kernel(ci, lev)
            if K.shape[0] == 0:
                continue
            for M in self._embed(n, w, ci, lev, m, g):
                rows.append(mulT(M, K, self.p))
        return np.vstack(rows) if rows else np.zeros((0, S.size(n, w)), dtype=np.int64)

    def T_block(self, n, w):
        return op(self.S, self.T_keys, self.T_coef, 1, 2, self.S.zero(), n, w, self.p)

    def check_block(self, n, w):
        """The mapped kernel against T on the block: T B = 0, and (small blocks) rank B = dim ker T."""
        B = self.basis(n, w)
        M = self.T_block(n, w)
        killed = M is None or not np.any(mulT(M, B, self.p))
        out = {"mapped": int(B.shape[0]), "killed_by_T": bool(killed), "independent": int(modp.rank(B, self.p)) == B.shape[0]}
        N = self.S.size(n, w)
        if N <= self.dense_max:
            out["dense"] = int(N - (modp.rank(M.toarray() % self.p, self.p) if M is not None else 0))
        return out


@functools.lru_cache(maxsize=64)
def _count(level, colours=11):
    """The number of oscillator monomials of the level in 11 colours (partitions with colours)."""
    a = [1] + [0] * level
    for k in range(1, level + 1):
        for _ in range(colours):
            for t in range(k, level + 1):
                a[t] += a[t - k]
    return a[level]


@functools.lru_cache(maxsize=16)
def _fock_monomials(m):
    items = sorted(((k, j) for k in range(1, m + 1) for j in range(4)), reverse=True)
    out = []

    def rec(start, rest, cur):
        if rest == 0:
            out.append(tuple(cur))
            return
        for t in range(start, len(items)):
            k, j = items[t]
            if k <= rest:
                rec(t, rest - k, cur + [items[t]])
    rec(0, m, [])
    return out


def _expand(f, CL):
    terms = {(): 1}
    for (k, j) in f:
        new = {}
        for osc, cf in terms.items():
            for i in range(11):
                if CL[j][i]:
                    o = tuple(sorted(osc + ((k, i),), reverse=True))
                    new[o] = new.get(o, 0) + cf * CL[j][i]
        terms = {o: c for o, c in new.items() if c}
    return terms


# ------------------------------------------------------------------------------------------------ Weyl group orbits
def orbit_fn(G4):
    roots = [x for x in itertools.product(range(-2, 3), repeat=4)
             if sum(x[i] * G4[i][j] * x[j] for i in range(4) for j in range(4)) == 2]
    assert len(roots) == 12
    Ga = [[sum(G4[j][i] * a[i] for i in range(4)) for j in range(4)] for a in roots]

    def orbit(w):
        seen, todo = {w}, [w]
        while todo:
            v = todo.pop()
            for a, ga in zip(roots, Ga):
                c = sum(a[j] * v[j] for j in range(4))
                u = tuple(v[j] - c * ga[j] for j in range(4))
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        return seen
    return orbit


def orbits(S, n):
    orbit = orbit_fn(S.G4)
    ws = [w for w in S.weights(n) if S.size(n, w)]
    done, out = set(), []
    for w in ws:
        if w in done:
            continue
        o = orbit(w)
        done |= o
        out.append((min(o, key=lambda u: (S.size(n, u), u)), len(o)))
    return out


def wkey(w):
    return ",".join(str(x) for x in w)


# ------------------------------------------------------------------------------------------------ spans of strong-generator modes
class Spans:
    def __init__(self, S, Kern, sketch_width=6000, seed=7, keep_entries=600_000_000):
        self.S, self.Kn, self.p = S, Kern, Kern.p
        self.sketch_width, self.seed = sketch_width, seed
        self.keep_entries = keep_entries            # entries of the bases P_n(w) kept in memory (int64: 4.8 GB)
        self.P = {(0, S.zero()): np.ones((1, 1), dtype=np.int64)}

    def P_block(self, n, w):
        """The basis of P_n(w) (PKernels.basis), kept while the bases held stay below keep_entries (the oldest go first)."""
        key = (n, w)
        if key not in self.P:
            if n == 0:
                return np.zeros((0, self.S.size(0, w)), dtype=np.int64)
            self.P[key] = self.Kn.basis(n, w)
            tot = sum(v.size for v in self.P.values())
            for k in list(self.P):
                if tot <= self.keep_entries:
                    break
                if k != key and k[0] > 0:
                    tot -= self.P.pop(k).size
        else:
            self.P[key] = self.P.pop(key)           # most recently used last
        return self.P[key]

    def gen(self, lev, w, v):
        nz = np.nonzero(v % self.p)[0]
        keys = self.S.keys(lev, w)
        return (lev, w, [keys[i] for i in nz], (v[nz] % self.p).astype(np.int64))

    def span(self, gens, n, w, sketch=False, modes=None, target=None):
        """The span of s_(m) x (m <= -1, or the given modes) for s in gens, x in P of the right weight, in the block (n, w); with
        `sketch` (blocks above the sketch width) its image under a sparse random projection (ranks: lower bounds).  The operators
        are streamed over chunks of the source states (chunked.images).  With `target` (an upper bound for the rank: dim P_n(w))
        the generators are taken in the given order until the rank reaches it: the others cannot raise it."""
        S, p = self.S, self.p
        N = S.size(n, w)
        Sk = None
        if sketch and N > self.sketch_width:
            Sk = chunked.sketch_matrix(_sketch(N, self.sketch_width, p, np.random.default_rng(self.seed)), p)
        sp_ = modp.Span(p, self.sketch_width if Sk is not None else N)
        if target is not None and target <= 0:
            return sp_
        for g in gens:
            src_w = tuple(x - y for x, y in zip(w, g[1]))
            ms = modes if modes is not None else [-k for k in range(1, n - g[0] + 2)]
            added = False
            for m in ms:
                lev = n - g[0] + m + 1
                if lev < 0:
                    continue
                B = self.P_block(lev, src_w) if S.size(lev, src_w) else None
                if B is None or B.shape[0] == 0:
                    continue
                img = chunked.images(S, g[2], g[3], m, g[0], g[1], lev, src_w, p, B, Sk)
                if img.any():
                    sp_.append(img)
                    added = True
            if target is not None and added and sp_.rank() >= target:
                break
        sp_.flush()
        return sp_

    def complement(self, B, sp_):
        R = modp.reduce(B, sp_.basis, sp_.pivots, self.p) if sp_.rank() else np.asarray(B, dtype=np.uint64)
        R = R[np.any(R != 0, axis=1)]
        return list(modp.rref(R, self.p)[0].astype(np.int64)) if R.shape[0] else []
