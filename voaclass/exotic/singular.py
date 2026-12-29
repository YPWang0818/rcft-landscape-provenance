"""
Lowest-weight vectors of U in V_Lambda and in the cosets V_{Lambda + lambda} (Lemma "split" (b), (d) of Part III), modulo one prime
ideal, block by block (level, h-weight).

A top vector of a U-submodule is killed by every lowering mode of U, in particular by the letters x_(1), x_(2) (x in U_1), y_(2),
y_(3) (y in U_2) and z_(3), z_(4), z_(5) (z in a spanning set of U_3, here the raising words of weight three).  The common kernel
modulo P of these letters on a block is at least as large as over K (Lemma "reduction modulo a prime" (b)): an upper bound for the
space of top vectors.  On a top space the zero modes x_(0), y_(1) act; a one-dimensional commutant modulo P (an upper bound for the
commutant over K) means that the top is irreducible for the Zhu algebra.

    kernels(C, p, r, sectors, bound, weight3=True) -> {sector name: {"top", "kernel_by_level", "states_by_level", "top_dim",
                                                                    "top_commutant"}}

C is a glued.Construction; the sectors are 0 (V_Lambda) and the classes k gen of Lambda^*/Lambda (k = 1 .. det - 1); `bound` is a
bound for the lowest weights of the U-modules.
"""
import math
import time
from fractions import Fraction as F

import numpy as np

from . import glued, modp
from .certificate import Engine
from .coset import _mulmod
from .sector import Sector


def _gens(C, p, r, weight3):
    """{g: {mu: rows over the keys (g, mu) of the algebra sector}} for U_1, U_2 (exact blocks reduced) and U_3 (raising words)."""
    letters = [({k: tuple(int(x) for x in co) for k, co in v.co.items()}, g)
               for v, g in [(x, 1) for x in C.h()] + [(y, 2) for y in C.Y_reduced()]]
    E = Engine(C.G, C.K, letters, 3 if weight3 else 2, forms=C.forms)
    S = E.sector(p)
    gens = {1: {}, 2: {}}
    for g, blocks in ((1, C.u1()), (2, C.u2())):
        for mu, B in blocks.items():
            idx = {k: i for i, k in enumerate(S.keys(g, mu))}
            X = np.zeros((len(B), len(idx)), dtype=np.uint64)
            for t, v in enumerate(B):
                for k in v.co:
                    X[t, idx[k]] = C.K.reduce(v.coeff(k), r, p)
            gens[g][mu] = X
    if weight3:
        vac = [{(0, E.zero): np.ones((1, 1), dtype=np.uint64)}]
        W = E.raising_spans(p, [r], vac, 3)[0]
        gens[3] = {b: B for (n, b), B in W.items() if n == 3 and B.shape[0]}
    return S, gens


def _right_kernel(M, k, p):
    """A basis (rows, k columns) of {c : M c = 0} modulo p."""
    sp = modp.Span(p, k)
    sp.append(M)
    return np.ascontiguousarray(sp.kernel().T)


class Letters:
    def __init__(self, S, T, gens, p):
        self.S, self.T, self.gens, self.p = S, T, gens, p
        self._tr = {}

    def images(self, g, m, n, w, src, only=None):
        """[(target block, images)]: x_(m) s for x in U_g (all blocks mu) and the rows s of src over the block (n, w) of T;
        images as an (L k) x nt array (row l k + i = x_l (m) s_i)."""
        T, p = self.T, self.p
        out = []
        for mu, X in self.gens[g].items():
            if only is not None and mu != only:
                continue
            lt, wt = n + g - m - 1, T.add(w, mu)
            nt = T.size(lt, wt)
            if nt == 0:
                continue
            key = (g, m, n, w, mu)
            if key not in self._tr:
                rows, cols, aidx, num, den = T.modes(self.S.keys(g, mu), m, g, mu, n, w)
                if len(rows):
                    o = np.lexsort((cols, rows))
                    self._tr[key] = (rows[o], cols[o], aidx[o], np.asarray(num, dtype=np.int64)[o].astype(np.uint64) % np.uint64(p))
                else:
                    self._tr[key] = None
            tr = self._tr[key]
            if tr is None:
                continue
            img = modp.apply_t(tr, X, np.ascontiguousarray(src.T), nt, p)          # L x nt x k
            out.append(((lt, wt), img))
        return out

    def kernel(self, n, w):
        p = self.p
        K = np.eye(self.T.size(n, w), dtype=np.uint64)
        letters = [(1, 1), (2, 2), (2, 3), (1, 2)] + ([(3, 3), (3, 4), (3, 5)] if 3 in self.gens else [])
        for g, m in letters:
            for mu in self.gens.get(g, {}):
                if K.shape[0] == 0:
                    return K
                got = self.images(g, m, n, w, K, only=mu)
                if not got:
                    continue
                img = got[0][1]
                L, nt, k = img.shape
                M = np.ascontiguousarray(img.reshape(L * nt, k))
                if not M.any():
                    continue
                ker = _right_kernel(M, k, p)
                K = _mulmod(ker, K, p) if ker.shape[0] else np.zeros((0, K.shape[1]), dtype=np.uint64)
        return K

    def commutant(self, n, tops):
        """The dimension modulo p of the commutant of the zero modes x_(0), y_(1) on the top space (block diagonal: the zero modes
        of the Cartan act by scalars on the blocks)."""
        p = self.p
        ws = [w for w in tops if tops[w].shape[0]]
        idx, off = {}, 0
        for w in ws:
            d = tops[w].shape[0]
            idx[w] = (off, d)
            off += d * d
        eqs = []
        for w in ws:
            B = tops[w]
            for g, m in ((1, 0), (2, 1)):
                for (lt, wt), img in self.images(g, m, n, w, B):
                    L, nt, k = img.shape
                    for l in range(L):
                        im = np.ascontiguousarray(img[l].T)                       # k x nt: rows o(b_i)
                        if wt not in idx:
                            if im.any():
                                raise ArithmeticError("a zero mode leaves the top space")
                            continue
                        Bt = tops[wt]
                        O = _coords(Bt, im, p)                                    # dw x dt
                        a0, dw = idx[w]
                        a1, dt = idx[wt]
                        for i in range(dw):
                            for j in range(dt):
                                row = {}
                                for kk in range(dw):
                                    if O[kk, j]:
                                        c = a0 + i * dw + kk
                                        row[c] = (row.get(c, 0) + int(O[kk, j])) % p
                                for l_ in range(dt):
                                    if O[i, l_]:
                                        c = a1 + l_ * dt + j
                                        row[c] = (row.get(c, 0) - int(O[i, l_])) % p
                                if any(row.values()):
                                    eqs.append(row)
        if not eqs:
            return off
        A = np.zeros((len(eqs), off), dtype=np.uint64)
        for t, row in enumerate(eqs):
            for c, v in row.items():
                A[t, c] = v % p
        return off - modp.rank(A, p)


def _coords(Bt, img, p):
    """X with X Bt = img modulo p (checked)."""
    R, piv = modp.rref(Bt, p)
    if R.shape[0] != Bt.shape[0]:
        raise ArithmeticError("the top basis is not independent")
    Q = np.ascontiguousarray(Bt[:, piv])                                          # Bt = Q R
    X0 = np.ascontiguousarray(img[:, piv])
    if np.any(_mulmod(X0, R, p) != img % np.uint64(p)):
        raise ArithmeticError("a zero mode does not map the top space into itself")
    n = Q.shape[0]
    aug = np.hstack([Q, np.eye(n, dtype=np.uint64)])
    Ri, pv = modp.rref(aug, p)
    if list(pv[:n]) != list(range(n)):
        raise ArithmeticError("singular change of basis")
    return _mulmod(X0, np.ascontiguousarray(Ri[:, n:]), p)


def sectors_of(C):
    """{name: shift} for V_Lambda ("0") and the classes k gen, k = 1 .. det - 1, of the cyclic discriminant group."""
    det, gen, _ = glued.discriminant_group(C.G)
    out = {"0": None}
    for k in range(1, det):
        out[str(k)] = [k * x - math.floor(k * x) for x in gen]
    return out


def kernels(C, p, r, names, bound, weight3=True, log=None):
    log = log or (lambda m: None)
    S, gens = _gens(C, p, r, weight3)
    secs = sectors_of(C)
    out = {}
    for name in names:
        shift = secs[name]
        t0 = time.time()
        if shift is None:
            T, top = S, F(0)
        else:
            top = glued.coset_minimum(C.G, shift)
            T = Sector(C.G, C.forms, shift=shift, lmax=max(0, int(F(bound) - top)), modulus=p)
            if T.top != top:
                raise ArithmeticError("unexpected top of the coset")
        lmax = int(F(bound) - top)
        L = Letters(S, T, gens, p)
        rec = {"top": str(top), "kernel_by_level": {}, "states_by_level": {}}
        tops = {}
        for n in range(0, lmax + 1):
            tot, blocks = 0, {}
            for w in T.weights(n):
                if T.size(n, w) == 0:
                    continue
                K = L.kernel(n, w)
                if K.shape[0]:
                    blocks[w] = K
                    tot += K.shape[0]
            rec["kernel_by_level"][str(n)] = int(tot)
            rec["states_by_level"][str(n)] = int(sum(T.size(n, w) for w in T.weights(n)))
            if tot and n == (1 if shift is None else 0):
                tops = blocks
            log(f"   sector {name} (top {top}) level {n}: kernel {tot} [{time.time() - t0:.0f} s]")
        if tops:
            nt = 1 if shift is None else 0
            rec["top_dim"] = int(sum(b.shape[0] for b in tops.values()))
            rec["top_commutant"] = int(L.commutant(nt, tops))
        out[name] = rec
    return out


def stage(C, p, r, bound, without_u3_levels=None, log=None):
    """The record of the singular-vector stage: every sector up to the bound; with `without_u3_levels`, V_Lambda once more without
    the letters of U_3 up to that level (the paper notes what survives then)."""
    names = list(sectors_of(C))
    rec = {"p": p, "sqrtD": r[0], "bound": str(bound), "sectors": kernels(C, p, r, names, bound, log=log)}
    if without_u3_levels is not None:
        rec["V_L_without_U3"] = kernels(C, p, r, ["0"], without_u3_levels, weight3=False, log=log)["0"]["kernel_by_level"]
    return rec


def check(rec, vl, tops):
    """vl: the kernel of V_Lambda by level; tops: {top weight: dimension}.  Every coset: its top only, irreducible (commutant 1)."""
    s = rec["sectors"]
    if s["0"]["kernel_by_level"] != vl or s["0"].get("top_commutant") != 1:
        raise AssertionError(f"V_Lambda: {s['0']}")
    B = F(rec["bound"])
    for name, x in s.items():
        if name == "0":
            continue
        t = F(x["top"])
        levels = {str(n): (tops[t] if n == 0 else 0) for n in range(int(B - t) + 1)}
        if x["kernel_by_level"] != levels or x.get("top_commutant") != 1 or x.get("top_dim") != tops[t]:
            raise AssertionError(f"sector {name}: {x}")
