"""
The lowest weights of the simple U-modules from the weights <= 4 of U (Proposition "tops" (a) of Part III; Proposition ex399-tops),
for a construction U = <h, Y> (glued.Construction) with h semisimple: the Cartan quotient of Zhu's algebra from above.

Let T be the torus of h, A = A(U) graded by the T-weight; a top M(0) of a simple module is an h-module; X = its space of highest
T-weight nu for a lexicographic order of the T-weights.  On X the classes of positive T-weight vanish, the Cartan acts by nu and
[omega] by h_M.  From above, in the weights <= 4, with E = U[0]_{<= 4}:

    I(nu) = the span of  a o b (a in U[-lam], b in U[lam], any lam: O(U)),  a * b (b of weight lam with nu + lam not a weight of the
            top),  [a, b] (both nu + lam and nu - lam not weights of the top),  x(-1) z - nu(x) z (x in the Cartan, z in U[0]_{<= 3}),
            closed under * with U[0]_1 and U[0]_2 from both sides (as far as the weights allow);

further bounds (the highest weights in other orders) enlarge the set of weights that are not weights of the top.  A diagonal matrix
element chi of the action on X is a linear form on E / I(nu) with chi(1) = 1 and chi(omega * e) = h_M chi(e) for the basis e of
U[0]_{<= 2}: either 1 lies in I(nu) (no such top), or h_M is a root of the gcd of the maximal minors of (M - h B) (M, B the classes
of omega * e and of e).

Exactness.  Every vector is an explicit word: the bases of the blocks U_n[w] are raising words in fixed letters (the exact basis of h
and the LLL-reduced basis of Y), the generators of I(nu) explicit products of those (closure products through their parents).  At
one prime ideal P0 a recipe is fixed for each leaf: generators S and basis vectors b of E with S + b a basis of E modulo P0 -- hence
over K, since dim_K E is known exactly (the strong-generation certificate) -- and pivot coordinates.  Each word carries an a priori
bound (the absolute value of its coordinates in the complex embedding, and a multiple of their denominators: Meta), so the entries
of the square system at the pivot coordinates are recovered exactly from their residues at the two ideals above enough primes
(Chinese remainder theorem); the system  target = c (S + b)  is then solved exactly (FLINT), the b-coordinates being the classes
modulo I(nu).  The gcd of maximal minors is taken over a fixed sample of row sets: a multiple of the gcd of all of them, so its roots
contain every possible h_M (the safe direction).

    Z = ZhuCartan(C, p, r)                         at the ideal sqrt D -> r over p (p < 2^31)
    Z.leaf_modp(leaf) -> {"dim", "one_in_ideal", "h": [rationals] | None, "recipe"}       leaf = {"order", "nu", "imposed"}
    tree(Z, levels, orders, log)                    the decision tree over the orders (modulo P0)
    residues(C, recipes, p, r)                      the pivot entries of every leaf at another ideal
    solve(leaves, residue_runs, D)                  exact classes, exclusion or the gcd polynomial and its rational roots
"""
import itertools
import math
import time
from fractions import Fraction as F
from math import comb

import numpy as np

from . import modp
from .sector import Sector

TOP = 4


class Meta:
    """log10 of a bound for |z| (z any coordinate, in the complex embedding) and a multiple of the denominators."""
    __slots__ = ("linf", "den")

    def __init__(self, linf, den):
        self.linf, self.den = float(linf), int(den)


def lsum(ls):
    m = max(ls)
    return m + math.log10(sum(10 ** (x - m) for x in ls))


def first_independent(M, p, base=None):
    """Indices of the rows of M independent of the earlier rows (and of base), modulo p."""
    nb = 0 if base is None else base.shape[0]
    A = M if nb == 0 else np.vstack([base, M])
    if A.shape[0] == 0:
        return []
    _, piv = modp.rref(np.ascontiguousarray(A.T), p)
    return [int(c) - nb for c in piv if c >= nb]


def _neg(w):
    return tuple(-x for x in w)


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def lex_above(t, order, nu):
    return tuple(abs(int(t[i])) for i in order) > tuple(int(nu[i]) for i in order)


class ZhuCartan:
    """exact=False: the computation modulo P only (Proposition ex-zhu): no a priori bounds (the exact structure constants are not
    computed), mode tables kept within `table_budget` entries (those of torus weight 0, used by every closure, are kept first).
    blocks: which blocks of the top levels are built -- "a1" (No. 399: at the level `top` only the weight 0 and the roots of
    A1^3), or ("pairs", s[, top_zero]) (the blocks U_j[w] for which some U_i[-w], i >= 1, i + j <= s, can pair with them: s = top
    + 1 for the quotients of U, s = TOP of the coset route; with top_zero, at the level `top` only the weight 0)."""

    def __init__(self, C, p, r, recipe=None, top=TOP, exact=True, blocks="a1", table_budget=40_000_000):
        if p >= 2 ** 31:
            raise ValueError("p < 2^31 (products of residues fit in 64 bits)")
        self.C, self.p, self.r = C, int(p), (int(r),)
        self.top = top
        self.exact, self.block_policy, self.table_budget, self._tab_entries = exact, blocks, table_budget, 0
        self.S = S = Sector(C.G, C.forms, lmax=top, modulus=self.p)
        self.Sx = Sector(C.G, C.forms, lmax=top) if exact else None         # exact constants, for the bounds
        _size = S.size
        _sizes = {}

        def size(lev, w=()):                                              # memoized: sizes are asked for about 10^6 times
            k = (lev, w)
            if k not in _sizes:
                _sizes[k] = _size(lev, w)
            return _sizes[k]
        S.size = size
        self.zero = tuple(F(0) for _ in C.forms)
        self.rk = len(C.forms)
        self.recipe = dict(recipe) if recipe else {}
        self.fixed = bool(recipe)
        self.cb = {(0, self.zero): (np.ones((1, 1), dtype=np.uint64), [Meta(0.0, 1)])}
        self.L = {1: {}, 2: {}}
        for lev, blocks, isletter in ((1, C.u1(), True), (2, C.affine2(), False)):
            for w, vs in blocks.items():
                for v in vs:
                    self._add_vector(lev, w, v, isletter)
        for v in C.Y_reduced():
            for w, comp in C.split(v).items():
                self._add_vector(2, w, comp, True)
        w0, self.omega, self.omega_meta = self.convert(2, C.omega())
        self.sizes = [S.size(n, self.zero) for n in range(top + 1)]
        self.off = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.NT = int(self.off[-1])
        self.tab = {}
        # the Cartan letters on the coroots (the forms): x_r = sum_g c_rg H_g, exactly
        import flint
        Xc = self.L[1][self.zero][2]
        fr = [[F(x) for x in c] for c in C.forms]
        self.cmat = []
        for v in Xc:
            a = [F(0)] * C.r
            for (beta, osc), co in v.co.items():
                a[osc[0][1]] = F(co[0], v.den)
            Mt = flint.fmpq_mat(C.r, self.rk, [flint.fmpq(fr[g][i].numerator, fr[g][i].denominator) for i in range(C.r) for g in range(self.rk)])
            rhs = flint.fmpq_mat(C.r, 1, [flint.fmpq(x.numerator, x.denominator) for x in a])
            sol = (Mt.transpose() * Mt).solve(Mt.transpose() * rhs)
            cr = [F(int(sol[g, 0].p), int(sol[g, 0].q)) for g in range(self.rk)]
            if any(sum(cr[g] * fr[g][i] for g in range(self.rk)) != a[i] for i in range(C.r)):
                raise ArithmeticError("a Cartan letter is not a combination of the coroots")
            self.cmat.append(cr)

    # --- vectors modulo P with their bounds
    def convert(self, lev, v):
        """(h-weight, row modulo P over the keys of the block, Meta) of a K-vector of one h-weight."""
        C, p, S = self.C, self.p, self.S
        ws = {C.hweight(k) for k in v.co}
        if len(ws) != 1:
            raise ValueError("not a weight vector")
        w = ws.pop()
        idx = {k: i for i, k in enumerate(S.keys(lev, w))}
        row = np.zeros(S.size(lev, w), dtype=np.uint64)
        mx = 0.0
        for k, (a, b) in v.co.items():
            row[idx[k]] = C.K.reduce(v.coeff(k), self.r, p)
            mx = max(mx, math.sqrt((a / v.den) ** 2 + abs(C.D) * (b / v.den) ** 2))
        return w, row, Meta(math.log10(mx) if mx else -300.0, v.den)

    def _add_vector(self, lev, w, v, isletter):
        w, row, mt = self.convert(lev, v)
        for store, key in ((self.cb, (lev, w)),) + (((self.L[lev], w),) if isletter else ()):
            rows, metas, *rest = store.get(key, (np.zeros((0, self.S.size(lev, w)), dtype=np.uint64), []))
            store[key] = (np.vstack([rows, row[None, :]]), metas + [mt]) if store is self.cb else \
                (np.vstack([rows, row[None, :]]), metas + [mt], (rest[0] if rest else []) + [v])

    def table(self, g, mu, m, n, nu):
        key = (g, mu, m, n, nu)
        if key not in self.tab:
            rows, cols, aidx, num, den = self.S.modes(self.S.keys(g, mu), m, g, mu, n, nu)
            if len(rows) == 0:
                self.tab[key] = None
            elif not self.exact:
                if self._tab_entries + len(rows) > self.table_budget:     # bounded memory: drop the tables of non-zero weight first
                    for k in [k for k in self.tab if k[1] != self.zero]:
                        del self.tab[k]
                    self._tab_entries = sum(len(t[0][0]) for t in self.tab.values() if t is not None)
                    if self._tab_entries + len(rows) > self.table_budget:
                        self.tab.clear()
                        self._tab_entries = 0
                o = np.lexsort((cols, rows))
                tr = (rows[o], cols[o], aidx[o], np.asarray(num, dtype=np.int64)[o].astype(np.uint64) % np.uint64(self.p))
                self.tab[key] = (tr, 0.0, 1)
                self._tab_entries += len(rows)
            else:
                size = self.S.size(n + g - m - 1, _add(nu, mu))
                er, ec, ea, enu, ede = self.Sx.modes(self.S.keys(g, mu), m, g, mu, n, nu)
                rs = np.bincount(ea * size + er, weights=np.abs(enu.astype(np.float64)) / ede.astype(np.float64)).max()
                o = np.lexsort((cols, rows))
                tr = (rows[o], cols[o], aidx[o], np.asarray(num, dtype=np.int64)[o].astype(np.uint64) % np.uint64(self.p))
                self.tab[key] = (tr, math.log10(rs) + 1e-9, int(np.lcm.reduce(ede)))
        return self.tab[key]

    def act(self, g, mu, X, m, n, nu, B):
        """(array (rows of X, rows of B, target size), log10 row sum, denominator) of x_(m) b, or None."""
        nt, tw = n + g - m - 1, _add(nu, mu)
        if nt < 0 or nt > self.top:
            return None
        size = self.S.size(nt, tw)
        if size == 0 or B.shape[0] == 0 or X.shape[0] == 0:
            return None
        tb = self.table(g, mu, m, n, nu)
        if tb is None:
            return np.zeros((X.shape[0], B.shape[0], size), dtype=np.uint64), -300.0, 1
        tr, lrs, dn = tb
        out = modp.apply_t(tr, np.ascontiguousarray(X, dtype=np.uint64), np.ascontiguousarray(B.T, dtype=np.uint64), size, self.p)
        return np.ascontiguousarray(out.transpose(0, 2, 1)), lrs, dn

    def l1(self, n, w, mt):
        return mt.linf + math.log10(max(1, self.S.size(n, w)))

    # --- the canonical bases of the blocks: raising words in the letters
    def basis(self, n, w):
        key = (n, w)
        if key in self.cb:
            return self.cb[key][:2]
        S, p = self.S, self.p
        size = S.size(n, w) if n <= self.top else 0
        if n <= 2 or size == 0:
            self.cb[key] = (np.zeros((0, max(size, 0)), dtype=np.uint64), [])
            return self.cb[key]
        rec = set(self.recipe[key]) if self.fixed else None
        vecs, metas, ents = [], [], []
        for g in (1, 2):
            for mu in sorted(self.L[g], key=lambda t: tuple(float(x) for x in t)):
                ws = _add(w, _neg(mu))
                for k in range(n - 1, -1, -1):
                    if S.size(k, ws) == 0:
                        continue
                    if rec is not None and not any(e[0] == g and e[1] == mu and e[3] == k for e in rec):
                        continue
                    Bk, Bmeta = self.basis(k, ws)
                    if Bk.shape[0] == 0:
                        continue
                    X, Xmeta, _ = self.L[g][mu]
                    res = self.act(g, mu, X, g + k - n - 1, k, ws, Bk)
                    if res is None:
                        continue
                    arr, lrs, dn = res
                    for r_ in range(X.shape[0]):
                        for j in range(Bk.shape[0]):
                            e = (g, mu, r_, k, j)
                            if rec is not None and e not in rec:
                                continue
                            vecs.append(arr[r_, j])
                            metas.append(Meta(self.l1(g, mu, Xmeta[r_]) + lrs + Bmeta[j].linf, Xmeta[r_].den * Bmeta[j].den * dn))
                            ents.append(e)
        M = np.array(vecs, dtype=np.uint64).reshape(len(vecs), size)
        if not self.fixed:
            sel = first_independent(M, p) if M.shape[0] else []
            self.recipe[key] = [ents[i] for i in sel]
        else:
            order = {e: i for i, e in enumerate(ents)}
            sel = [order[e] for e in self.recipe[key]]
        self.cb[key] = (M[sel], [metas[i] for i in sel])
        return self.cb[key]

    def embed(self, n, M):
        out = np.zeros((M.shape[0], self.NT), dtype=np.uint64)
        out[:, self.off[n]:self.off[n + 1]] = M
        return out

    def ebasis(self):
        if not hasattr(self, "_eb"):
            rows, wts, metas = [], [], []
            for n in range(self.top + 1):
                Bn, Mn = self.basis(n, self.zero)
                rows.append(self.embed(n, Bn))
                wts += [n] * Bn.shape[0]
                metas += Mn
            self._eb = (np.vstack(rows), np.array(wts), metas)
        return self._eb

    def product(self, g, A, n, B, shift):
        """sum_k coef_k A_(k - shift) B (shift 1: a * b, 2: a o b, 0: [a, b]) over the total space of the weight zero, with metas
        (None when exact=False); None when a component leaves the weights <= top."""
        (mu, Am, Ameta), (nu, Bm, Bmeta) = A, B
        p = np.uint64(self.p)
        res = np.zeros((Am.shape[0], Bm.shape[0], self.NT), dtype=np.uint64)
        ls = [[[] for _ in range(Bm.shape[0])] for _ in range(Am.shape[0])] if self.exact else None
        dn_all = 1
        for k in (range(g) if shift == 0 else range(g + 1)):
            m = k if shift == 0 else k - shift
            cf = comb(g - 1, k) if shift == 0 else comb(g, k)
            nt = n + g - m - 1
            if nt > self.top:
                return None
            if nt < 0:
                continue
            c = self.act(g, mu, Am, m, n, nu, Bm)
            if c is None:
                continue
            arr, lrs, dn = c
            dn_all = math.lcm(dn_all, dn)
            sl = slice(self.off[nt], self.off[nt + 1])
            res[:, :, sl] = (res[:, :, sl] + np.uint64(cf) * arr) % p
            if self.exact:
                for i in range(Am.shape[0]):
                    for j in range(Bm.shape[0]):
                        ls[i][j].append(math.log10(cf) + self.l1(g, mu, Ameta[i]) + lrs + Bmeta[j].linf)
        if not self.exact:
            return res.reshape(-1, self.NT), None
        metas = [Meta(lsum(ls[i][j]) if ls[i][j] else -300.0, Ameta[i].den * Bmeta[j].den * dn_all)
                 for i in range(Am.shape[0]) for j in range(Bm.shape[0])]
        return res.reshape(-1, self.NT), metas

    def allowed(self, n, w):
        """Is the block (n, w) built (see the parameter `blocks`)?"""
        if self.block_policy == "a1":
            return n < self.top or w == self.zero or (sum(1 for x in w if x) == 1 and all(abs(x) in (0, 2) for x in w))
        s = self.block_policy[1]
        if n == 0 or w == self.zero:
            return True
        if n >= self.top and len(self.block_policy) > 2 and self.block_policy[2]:
            return False                                                # ("pairs", s, True): the level `top` only at weight 0
        if 2 * n <= s:
            return True
        nw = _neg(w)
        return any(self.S.size(i, nw) and self.basis(i, nw)[0].shape[0] for i in range(1, min(n - 1, s - n) + 1))

    def blocks(self, n):
        out = []
        for w in sorted(self.S.weights(n), key=lambda t: tuple(float(x) for x in t)):
            if self.S.size(n, w) == 0:
                continue
            if not self.allowed(n, w):
                continue
            if self.basis(n, w)[0].shape[0]:
                out.append(w)
        return out

    def family(self, kind):
        if not hasattr(self, "_fam"):
            self._fam = {}
        if kind in self._fam:
            return self._fam[kind]
        T = self.top
        pairs = {"circ": [(i, j) for i in range(1, T) for j in range(0, T - i)],
                 "star": [(i, j) for i in range(1, T) for j in range(1, T - i + 1)],
                 "comm": [(i, j) for i in range(1, T + 1) for j in range(1, T + 2 - i)]}[kind]
        out = []
        for i, j in pairs:
            for lam in (self.blocks(j) if j else [self.zero]):
                if kind != "circ" and not any(lam):
                    continue
                if not self.allowed(i, _neg(lam)):
                    continue
                Bm, Bmeta = self.basis(j, lam)
                Am, Ameta = self.basis(i, _neg(lam))
                if Am.shape[0] == 0 or Bm.shape[0] == 0:
                    continue
                res = self.product(i, (_neg(lam), Am, Ameta), j, (lam, Bm, Bmeta), {"circ": 2, "star": 1, "comm": 0}[kind])
                if res is not None:
                    out.append(((i, j, lam), lam, res[0], res[1]))
        self._fam[kind] = out
        return out

    def top_weight(self, v):
        for n in range(self.top, -1, -1):
            if np.any(v[self.off[n]:self.off[n + 1]]):
                return n
        return -1

    def star_with(self, v, mt, n, side):
        """v * c (side 0) or c * v (side 1) for the basis c of U[0]_n, with metas; None out of range."""
        tv = self.top_weight(v)
        Cb, Cmeta = self.basis(n, self.zero)
        if tv < 0 or tv + n > self.top or Cb.shape[0] == 0:
            return None
        p = np.uint64(self.p)
        acc = np.zeros((Cb.shape[0], self.NT), dtype=np.uint64)
        ls = [[] for _ in range(Cb.shape[0])]
        dens = [mt.den * cm.den for cm in Cmeta]
        vm = [Meta(mt.linf, mt.den)]
        for g in range(0, tv + 1):
            comp = v[self.off[g]:self.off[g + 1]]
            if not np.any(comp):
                continue
            if g == 0:
                acc = (acc + np.uint64(int(comp[0])) * self.embed(n, Cb)) % p
                for t in range(Cb.shape[0]):
                    ls[t].append(mt.linf + Cmeta[t].linf)
                continue
            if side == 0:
                res = self.product(g, (self.zero, comp[None, :], vm), n, (self.zero, Cb, Cmeta), 1)
            else:
                res = self.product(n, (self.zero, Cb, Cmeta), g, (self.zero, comp[None, :], vm), 1)
            acc = (acc + res[0]) % p
            for t in range(Cb.shape[0] if res[1] is not None else 0):
                ls[t].append(res[1][t].linf)
                dens[t] = math.lcm(dens[t], res[1][t].den)
        return acc, [Meta(lsum(ls[t]) if ls[t] else -300.0, dens[t]) for t in range(Cb.shape[0])]

    def cart_rows(self, nu):
        """x_r(-1) z - nu(x_r) z for the Cartan letters x_r and the basis z of U[0]_{<= top - 1}."""
        E, wts, Emeta = self.ebasis()
        Xc, Xmeta, _ = self.L[1][self.zero]
        p = self.p
        rows, metas = [], []
        for rr in range(Xc.shape[0]):
            cex = sum(self.cmat[rr][g] * nu[g] for g in range(self.rk))
            cv = cex.numerator % p * pow(cex.denominator, -1, p) % p
            for n in range(0, self.top):
                idx = [i for i in range(E.shape[0]) if wts[i] == n]
                if not idx:
                    continue
                Z = np.ascontiguousarray(E[idx][:, self.off[n]:self.off[n + 1]])
                arr, lrs, dn = self.act(1, self.zero, Xc[rr][None, :], -1, n, self.zero, Z)
                for t, i in enumerate(idx):
                    v = (np.uint64((p - cv) % p) * E[i]) % np.uint64(p)
                    sl = slice(self.off[n + 1], self.off[n + 2])
                    v[sl] = (v[sl] + arr[0, t]) % np.uint64(p)
                    rows.append(v)
                    l_ = lsum([self.l1(1, self.zero, Xmeta[rr]) + lrs + Emeta[i].linf, math.log10(abs(float(cex)) + 1e-300) + Emeta[i].linf])
                    metas.append(Meta(l_, Xmeta[rr].den * Emeta[i].den * dn * cex.denominator))
        return np.array(rows, dtype=np.uint64), metas

    def omega_rows(self):
        E, wts, Emeta = self.ebasis()
        idx = [i for i in range(E.shape[0]) if wts[i] <= self.top - 2]
        rows, metas = [], []
        for i in idx:
            n = int(wts[i])
            res = self.product(2, (self.zero, self.omega[None, :], [self.omega_meta]), n,
                               (self.zero, np.ascontiguousarray(E[i][self.off[n]:self.off[n + 1]][None, :]), [Emeta[i]]), 1)
            rows.append(res[0][0])
            metas.append(res[1][0])
        return np.array(rows, dtype=np.uint64), metas, idx

    # --- a leaf
    def leaf_vectors(self, leaf):
        order = [int(c) for c in leaf["order"]]
        nu = leaf["nu"]
        bounds = [(order, nu)] + [([int(c) for c in b["order"]], b["nu"]) for b in leaf["imposed"]]

        def out_(t):
            return any(lex_above(t, o_, n_) for o_, n_ in bounds)
        for key, lam, V_, M_ in self.family("circ"):
            for t in range(V_.shape[0]):
                yield ("circ", key, t), V_[t], M_[t]
        for key, lam, V_, M_ in self.family("star"):
            if out_([nu[g] + lam[g] for g in range(self.rk)]):
                for t in range(V_.shape[0]):
                    yield ("star", key, t), V_[t], M_[t]
        for key, lam, V_, M_ in self.family("comm"):
            if out_([nu[g] + lam[g] for g in range(self.rk)]) and out_([nu[g] - lam[g] for g in range(self.rk)]):
                for t in range(V_.shape[0]):
                    yield ("comm", key, t), V_[t], M_[t]
        rows, metas = self.cart_rows(nu)
        for t in range(rows.shape[0]):
            yield ("cart", t), rows[t], metas[t]

    def build_leaf(self, leaf):
        """At this ideal: the labels of S (with the closure), the indices b in the basis of E, the pivot columns, the bound."""
        p = self.p
        E, wts, Emeta = self.ebasis()
        dimU = E.shape[0]
        chosen, cvec, cmeta = [], [], []
        basis = [np.zeros((0, self.NT), dtype=np.uint64)]

        def feed(lbls, vs, ms_):
            if not lbls:
                return []
            M = np.array(vs, dtype=np.uint64)
            sel = first_independent(M, p, base=basis[0])
            new = []
            for i in sel:
                chosen.append(lbls[i])
                cvec.append(vs[i])
                cmeta.append(ms_[i])
                new.append(len(chosen) - 1)
            if sel:
                basis[0] = modp.rref(np.vstack([basis[0], M[sel]]), p)[0]
            return new
        bl, bv, bm = [], [], []
        for lbl, v, mt in self.leaf_vectors(leaf):
            bl.append(lbl)
            bv.append(v)
            bm.append(mt)
            if len(bl) >= 400:
                feed(bl, bv, bm)
                bl, bv, bm = [], [], []
        feed(bl, bv, bm)
        front = list(range(len(chosen)))
        while front and len(chosen) < dimU:
            bl, bv, bm = [], [], []
            for ci in front:
                for n in (1, 2):
                    for side in (0, 1):
                        res = self.star_with(cvec[ci], cmeta[ci], n, side)
                        if res is None:
                            continue
                        for t in range(res[0].shape[0]):
                            bl.append(("cl", chosen[ci], n, side, t))
                            bv.append(res[0][t])
                            bm.append(res[1][t])
            front = feed(bl, bv, bm)
        S_ = np.array(cvec, dtype=np.uint64).reshape(len(cvec), self.NT)
        bsel = first_independent(E, p, base=basis[0])
        full = np.vstack([S_, E[bsel]])
        if full.shape[0] != dimU:
            raise ArithmeticError("S + b is not a basis of E")
        cols = first_independent(np.ascontiguousarray(full.T), p)
        if len(cols) != dimU:
            raise ArithmeticError("no square pivot block")
        return {"S": chosen, "b": [int(i) for i in bsel], "cols": [int(c) for c in cols], "S_vectors": S_,
                "log10_bound": max([m.linf for m in cmeta] + [Emeta[i].linf for i in bsel] + [-300.0])}

    def eval_labels(self, leaf, labels):
        """The vectors and metas of the labels at this ideal (closure labels through their parents)."""
        want = set()

        def need(l):
            if l in want:
                return
            want.add(l)
            if l[0] == "cl":
                need(l[1])
        for l in labels:
            need(l)
        got = {}
        for lbl, v, mt in self.leaf_vectors(leaf):
            if lbl in want:
                got[lbl] = (v, mt)

        def get(l):
            if l not in got:
                _, parent, n, side, t = l
                pv, pm = get(parent)
                res = self.star_with(pv, pm, n, side)
                for tt in range(res[0].shape[0]):
                    got[("cl", parent, n, side, tt)] = (res[0][tt], res[1][tt])
            return got[l]
        return [get(l) for l in labels]

    def leaf_modp(self, leaf):
        """The leaf modulo this ideal: dim E / I, whether 1 lies in I, the values of h (rational reconstruction; None: every h)."""
        p = self.p
        rec = self.build_leaf(leaf)
        E, wts, Emeta = self.ebasis()
        d = len(rec["b"])
        out = {"dim": d, "recipe": rec}
        if d == 0:
            rec.pop("S_vectors", None)
            out.update({"one_in_ideal": True, "h": []})
            return out
        full = np.vstack([rec.pop("S_vectors"), E[rec["b"]]])[:, rec["cols"]]
        Fi = _inverse(full, p)
        orows, _, oidx = self.omega_rows()
        one = np.zeros(self.NT, dtype=np.uint64)
        one[0] = 1
        T = np.vstack([one[None, :], E[oidx], orows])[:, rec["cols"]]
        coords = _mulmod(T, Fi, p)[:, len(rec["S"]):]                       # the classes (b-coordinates)
        out["one_in_ideal"] = not coords[0].any()
        if out["one_in_ideal"]:
            out["h"] = []
            return out
        Bm, Mm = coords[1:1 + len(oidx)], coords[1 + len(oidx):]
        out["h"] = _pencil_modp(Mm, Bm, coords[0], p)
        return out

    # --- modulo P only (exact=False): Proposition ex-zhu at every highest weight, the relations streamed into spans
    def export_level(self, n):
        """The bases of the blocks of level n that are built: {"<n>|<weight>": rows} (for the checkpoints of the full run)."""
        out = {}
        for w in self.S.weights(n):
            if self.S.size(n, w) and self.allowed(n, w):
                B = self.basis(n, w)[0]
                if B.shape[0]:
                    out[f"{n}|" + ",".join(str(x) for x in w)] = np.ascontiguousarray(B)
        return out

    def import_level(self, n, d):
        for w in self.S.weights(n):
            if self.S.size(n, w) and (n, w) not in self.cb:
                self.cb[(n, w)] = (np.zeros((0, self.S.size(n, w)), dtype=np.uint64), [])
        for key, B in d.items():
            lv, ws = key.split("|")
            w = tuple(F(x) for x in ws.split(","))
            self.cb[(int(lv), w)] = (np.ascontiguousarray(B, dtype=np.uint64), [Meta(0.0, 1)] * B.shape[0])

    def build_levels(self, nmax, unit=None):
        """Every block of the levels <= nmax that the relations use (checkpointed by level with `unit(key, fn)` in full mode)."""
        for n in range(3, nmax + 1):
            if unit is None:
                self.export_level(n)
            else:
                self.import_level(n, unit(f"blocks_L{n}", lambda n=n: self.export_level(n)))

    def modp_setup(self):
        if hasattr(self, "_U"):
            return
        E, wts, _ = self.ebasis()
        self._U, self._piv = modp.rref(E, self.p)
        if self._U.shape[0] != E.shape[0]:
            raise ArithmeticError("the raising words of the weight-zero blocks are dependent")
        self._wts = (np.searchsorted(self.off, self._piv, side="right") - 1).astype(np.int64)
        self.dimE = int(self._U.shape[0])
        rng = np.random.default_rng(20261225)                             # the membership test of to_c (a test for programming errors)
        self._R = rng.integers(0, self.p, size=(self.NT, 8), dtype=np.uint64)
        self._UR = _mulmod(self._U, self._R, self.p)

    def to_c(self, M, check=True):
        """Coordinates in the echelon basis of E = U[0]_{<= top} of rows M that lie in it.  Every row is tested against eight fixed
        random functionals (v R = v[piv] (U R)); products of vectors of U lie in U, so this only guards the implementation (a row
        outside E passes with probability p^-8)."""
        M = np.atleast_2d(np.asarray(M, dtype=np.uint64))
        C = np.ascontiguousarray(M[:, self._piv])
        if check and M.shape[0] and not np.array_equal(_mulmod(M, self._R, self.p), _mulmod(C, self._UR, self.p)):
            raise ArithmeticError("a product outside U[0]_{<= top}")
        return C

    def from_c(self, Cc):
        return _mulmod(np.atleast_2d(Cc), self._U, self.p)

    def star_batch(self, V, n):
        """v * c and c * v for the rows v of V (vectors of U[0]_{<= top}, over the total space) and the basis c of U[0]_n, as rows;
        only the rows v whose weight leaves room (wt v + n <= top)."""
        Cb = self.basis(n, self.zero)[0]
        out = []
        if Cb.shape[0] == 0 or V.shape[0] == 0:
            return out
        p = np.uint64(self.p)
        tw = np.full(V.shape[0], -1, dtype=np.int64)
        for g in range(self.top + 1):
            tw[np.any(V[:, self.off[g]:self.off[g + 1]] != 0, axis=1)] = g
        for t in range(0, self.top - n + 1):
            idx = np.flatnonzero(tw == t)
            if len(idx) == 0:
                continue
            Vt = V[idx]
            left = np.zeros((len(idx), Cb.shape[0], self.NT), dtype=np.uint64)       # v * c
            right = np.zeros((Cb.shape[0], len(idx), self.NT), dtype=np.uint64)      # c * v
            for g in range(t + 1):
                comp = np.ascontiguousarray(Vt[:, self.off[g]:self.off[g + 1]])
                if not np.any(comp):
                    continue
                if g == 0:
                    e = self.embed(n, Cb)
                    left = (left + comp[:, :1, None] * e[None, :, :]) % p
                    right = (right + e[:, None, :] * comp[None, :, :1].transpose(0, 1, 2)) % p
                    continue
                a = self.product(g, (self.zero, comp, None), n, (self.zero, Cb, None), 1)[0]
                b = self.product(n, (self.zero, Cb, None), g, (self.zero, comp, None), 1)[0]
                left = (left + a.reshape(left.shape)) % p
                right = (right + b.reshape(right.shape)) % p
            out.append(left.reshape(-1, self.NT))
            out.append(right.reshape(-1, self.NT))
        return out

    def close_from(self, span, front, closure=(1, 2)):
        """Close a span of coordinate rows (closed before) under * with U[0]_n, n in `closure`, from both sides, after adding the
        rows `front`: only the new directions are multiplied."""
        n = self.dimE
        F_ = np.atleast_2d(np.asarray(front, dtype=np.uint64))
        if span.rank() and F_.shape[0]:
            F_ = modp.reduce(F_, span.basis, span.pivots, self.p)
        F_ = F_[np.any(F_ != 0, axis=1)] if F_.shape[0] else F_
        while F_.shape[0] and span.rank() < n:
            F_ = modp.rref(F_, self.p)[0]
            span.append(F_)
            span.flush()
            if span.rank() == n:
                break
            V = self.from_c(F_)
            prods = []
            for m in closure:
                for M in self.star_batch(V, m):
                    prods.append(self.to_c(M))
            if not prods:
                break
            F_ = modp.reduce(np.vstack(prods), span.basis, span.pivots, self.p)
            F_ = F_[np.any(F_ != 0, axis=1)]

    def relation_spans(self, rule, labels, log=None):
        """O(U) (a o b, all torus weights) and, per label of the rule, the relations that do not depend on the charge: a * b with
        nu + lam outside Omega(nu), [a, b] with nu + lam and nu - lam outside (pairs of blocks with the weights allowing), each with
        O(U), closed under * with U[0]_1, U[0]_2 from both sides.  Returns ({label: echelon basis}, counts)."""
        log = log or (lambda m: None)
        self.modp_setup()
        T, n = self.top, self.dimE
        O = modp.Span(self.p, n)
        J = {lab: modp.Span(self.p, n) for lab in labels}
        cnt = {"circ": 0, "star": 0, "comm": 0}
        pairs = {"circ": [(i, j) for i in range(1, T) for j in range(0, T - i)],
                 "star": [(i, j) for i in range(1, T) for j in range(1, T - i + 1)],
                 "comm": [(i, j) for i in range(1, T + 1) for j in range(1, T + 2 - i)]}
        t0 = time.time()
        for kind, shift in (("circ", 2), ("star", 1), ("comm", 0)):
            for i, j in pairs[kind]:
                for lam in (self.blocks(j) if j else [self.zero]):
                    if kind != "circ" and not any(lam):
                        continue
                    if not self.allowed(i, _neg(lam)):
                        continue
                    targets = [] if kind == "circ" else \
                        [lab for lab in labels if rule.out(lab, lam) and (kind == "star" or rule.out(lab, lam, -1))]
                    if kind != "circ" and not targets:
                        continue
                    Bm = self.basis(j, lam)[0]
                    Am = self.basis(i, _neg(lam))[0]
                    if Am.shape[0] == 0 or Bm.shape[0] == 0:
                        continue
                    res = self.product(i, (_neg(lam), Am, None), j, (lam, Bm, None), shift)
                    if res is None:
                        continue
                    Cc = self.to_c(res[0])
                    Cc = Cc[np.any(Cc != 0, axis=1)]
                    cnt[kind] += Cc.shape[0]
                    if kind == "circ":
                        O.append(Cc)
                    else:
                        for lab in targets:
                            J[lab].append(Cc)
            log(f"   relations {kind}: {cnt[kind]} vectors [{time.time() - t0:.0f} s]")
        O.flush()
        out = {}
        for lab in labels:
            J[lab].flush()
            front = np.vstack([O.basis, J[lab].basis]) if J[lab].rank() else O.basis
            sp = modp.Span(self.p, n)
            self.close_from(sp, front)
            out[lab] = np.ascontiguousarray(sp.basis)
            log(f"   label {lab}: relations independent of the charge of rank {sp.rank()} of {n} [{time.time() - t0:.0f} s]")
        return out, cnt | {"rank_O": int(O.rank())}

    def omega_coords(self, idx):
        """The coordinates of omega * c for the echelon basis vectors c with the given indices (weights <= top - 2)."""
        rows = []
        for i in idx:
            g = int(self._wts[i])
            if g > self.top - 2:
                raise ValueError("omega * c leaves the weights <= top")
            v = np.ascontiguousarray(self._U[i][self.off[g]:self.off[g + 1]][None, :])
            rows.append(self.product(2, (self.zero, self.omega[None, :], None), g, (self.zero, v, None), 1)[0][0])
        return self.to_c(np.array(rows, dtype=np.uint64).reshape(len(rows), self.NT))

    def _cartan_parts(self):
        """The coordinates of x_r(-1) z (one array per Cartan letter x_r) and of z, for the basis z of U[0]_{<= top - 1}: the Cartan
        relation of nu is x_r(-1) z - nu(x_r) z."""
        if not hasattr(self, "_cp"):
            E, wts, _ = self.ebasis()
            Xc = self.L[1][self.zero][0]
            idx = [i for i in range(E.shape[0]) if wts[i] <= self.top - 1]
            Z = self.to_c(E[idx])
            X = []
            for rr in range(Xc.shape[0]):
                rows = np.zeros((len(idx), self.NT), dtype=np.uint64)
                for n in range(0, self.top):
                    sel = [t for t, i in enumerate(idx) if wts[i] == n]
                    if not sel:
                        continue
                    Zn = np.ascontiguousarray(E[[idx[t] for t in sel]][:, self.off[n]:self.off[n + 1]])
                    arr = self.act(1, self.zero, Xc[rr][None, :], -1, n, self.zero, Zn)[0]
                    rows[np.array(sel)[:, None], np.arange(self.off[n + 1], self.off[n + 2])[None, :]] = arr[0]
                X.append(self.to_c(rows))
            self._cp = (X, Z)
            self._cpr = {}
        return self._cp

    def quotient_at(self, JB, nu, key=None):
        """Proposition ex-zhu at the highest weight nu (torus coordinates) from the charge-independent relations JB of its label
        (a reduced echelon basis): the Cartan relations x(-1) z - nu(x) z (z in U[0]_{<= top - 1}) added and closed.  The Cartan rows
        are linear in nu: their reductions modulo JB are computed once per `key` (the label) and combined for each nu."""
        from . import zhu_slots
        self.modp_setup()
        p = self.p
        X, Z = self._cartan_parts()
        B, piv = modp.echelon(np.ascontiguousarray(JB, dtype=np.uint64), p)
        if key is None or key not in self._cpr:
            red = ([modp.reduce(x, B, piv, p) for x in X], modp.reduce(Z, B, piv, p))
            if key is not None:
                self._cpr[key] = red
        else:
            red = self._cpr[key]
        rows = []
        for rr, Xr in enumerate(red[0]):
            cex = sum(self.cmat[rr][g] * nu[g] for g in range(self.rk))
            cv = cex.numerator % p * pow(cex.denominator, -1, p) % p
            rows.append((Xr + np.uint64((p - cv) % p) * red[1]) % np.uint64(p))
        crow = np.vstack(rows)
        crow = crow[np.any(crow != 0, axis=1)]
        sp = modp.Span(p, self.dimE)
        sp.basis, sp.pivots = np.array(B, dtype=np.uint64), np.array(piv, dtype=np.int64)
        if crow.shape[0]:
            crow = modp.rref(crow, p)[0]
        self.close_from(sp, crow)
        one = np.zeros((1, self.dimE), dtype=np.uint64)
        one[0, 0] = 1                                                    # the first echelon row is the vacuum
        return zhu_slots.quotient(sp, self._wts, self.top, self.omega_coords, one, self.p)


def _inverse(M, p):
    n = M.shape[0]
    R, piv = modp.rref(np.hstack([M % np.uint64(p), np.eye(n, dtype=np.uint64)]), p)
    if list(piv[:n]) != list(range(n)):
        raise ArithmeticError("singular")
    return np.ascontiguousarray(R[:, n:])


def _mulmod(A, B, p):
    from .coset import _mulmod as mm
    return mm(np.ascontiguousarray(A, dtype=np.uint64), np.ascontiguousarray(B, dtype=np.uint64), p)


def _ratrec(x, p, bound=3000):
    x %= p
    for b in range(1, bound + 1):
        a = (x * b) % p
        if a > p // 2:
            a -= p
        if abs(a) <= bound:
            return F(a, b)
    return None


def _pencil_modp(Mm, Bm, c_one, p):
    """The values h (rational reconstructions) for which (M - h B) chi = 0 has a solution chi with chi(1) != 0, modulo p; None when
    every h has a solution."""
    import flint
    rng = np.random.default_rng(1)
    d = Mm.shape[1]

    def rank_at(h):
        return modp.rank((Mm.astype(object) - h * Bm.astype(object)) % p, p)
    if max(rank_at(int(t)) for t in rng.integers(1, p, 3)) < d:
        return None
    g = None
    for _ in range(4):
        Rm = rng.integers(0, p, (d, Mm.shape[0])).astype(np.uint64)
        A_, B_ = _mulmod(Rm, Mm, p), _mulmod(Rm, Bm, p)
        pts = list(range(1, d + 2))
        vals = [int(flint.nmod_mat(d, d, [int(x) for x in ((A_.astype(object) - t * B_.astype(object)) % p).ravel()], p).det()) for t in pts]
        Vm = flint.nmod_mat(d + 1, d + 1, [pow(t, e, p) for t in pts for e in range(d + 1)], p)
        co = Vm.solve(flint.nmod_mat(d + 1, 1, vals, p))
        pol = flint.nmod_poly([int(co[i, 0]) for i in range(d + 1)], p)
        g = pol if g is None else g.gcd(pol)
    out = []
    if g.degree() > 0:
        for f_, e_ in g.factor()[1]:
            if f_.degree() != 1:
                out.append(None)
                continue
            c0, c1 = [int(c) for c in f_.coeffs()]
            h = (-c0 * pow(c1, -1, p)) % p
            Mh = ((Mm.astype(object) - h * Bm.astype(object)) % p).astype(np.uint64)
            sp = modp.Span(p, d, base=Mh)
            K = sp.kernel()                                                   # d x k: the chi
            if K.shape[1] and np.any(_mulmod(c_one[None, :], K, p)):
                out.append(_ratrec(h, p))
    return out


# ------------------------------------------------------------------------------------------------ the tree
def tree(Z, levels, orders=("021", "120", "012", "102", "201", "210"), log=None):
    """The decision tree modulo the ideal of Z: a node fixes the highest weights of the top in some orders; it is a leaf when one of
    its systems excludes it or determines h, else it branches on the highest weight in the next order."""
    log = log or (lambda m: None)
    allnu = list(itertools.product(*[range(k + 1) for k in levels]))
    leaves = []

    def consistent(cons):
        return all(not lex_above(nj, [int(c) for c in oi], ni) for oi, ni in cons for oj, nj in cons)

    def explore(cons, depth):
        best = None
        for i in range(len(cons)):
            leaf = {"order": cons[i][0], "nu": list(cons[i][1]),
                    "imposed": [{"order": o_, "nu": list(n_)} for j, (o_, n_) in enumerate(cons) if j != i]}
            e = Z.leaf_modp(leaf)
            e["leaf"] = leaf
            if e["one_in_ideal"]:
                best = e
                break
            if e["h"] is not None and (best is None or best["h"] is None or len(e["h"]) < len(best["h"])):
                best = e
            elif best is None:
                best = e
        if best["one_in_ideal"] or best["h"] is not None:
            leaves.append(best)
            return
        if depth == len(orders):
            best["open"] = True
            leaves.append(best)
            return
        for nu in allnu:
            c2 = cons + [(orders[depth], list(nu))]
            if consistent(c2):
                explore(c2, depth + 1)
    for nu in allnu:
        explore([(orders[0], list(nu))], 1)
        log(f"   tree: {nu} done, {len(leaves)} leaves")
    return leaves


def compatible(nu, levels, first="021", second="120"):
    """The highest weights nu' (in the order `second`) compatible with nu (in the order `first`): nu' <=_first nu and
    nu <=_second nu'."""
    out = []
    for nu2 in itertools.product(*[range(k + 1) for k in levels]):
        nu2 = list(nu2)
        if lex_above(nu2, [int(c) for c in first], nu) or lex_above(nu, [int(c) for c in second], nu2):
            continue
        out.append(nu2)
    return out


def pairs(Z, nu, levels, first="021", second="120"):
    """Both systems of every pair (nu, nu') with nu' compatible with nu: the system on T[nu] (first, nu) with (second, nu')
    imposed and the system on T[nu'] (second, nu') with (first, nu) imposed.  Returns [{"nu2", "on_T_nu", "on_T_nu2"}] (each a
    leaf_modp result with its "leaf")."""
    out = []
    for nu2 in compatible(nu, levels, first, second):
        row = {"nu2": nu2}
        for name, leaf in (("on_T_nu", {"order": first, "nu": list(nu), "imposed": [{"order": second, "nu": nu2}]}),
                           ("on_T_nu2", {"order": second, "nu": nu2, "imposed": [{"order": first, "nu": list(nu)}]})):
            e = Z.leaf_modp(leaf)
            e["leaf"] = leaf
            row[name] = e
        out.append(row)
    return out


def refine(Z, nu, levels, first="021", second="120"):
    """The systems refining a leaf (first, nu): for every nu' (in the order `second`) compatible with nu, the system (second, nu')
    with (first, nu) imposed, and when that one leaves h free the system (first, nu) with (second, nu') imposed."""
    out = []
    for nu2 in compatible(nu, levels, first, second):
        a = {"order": second, "nu": nu2, "imposed": [{"order": first, "nu": list(nu)}]}
        e = Z.leaf_modp(a)
        e["leaf"] = a
        out.append(e)
        if not e["one_in_ideal"] and e["h"] is None:
            b = {"order": first, "nu": list(nu), "imposed": [{"order": second, "nu": nu2}]}
            e2 = Z.leaf_modp(b)
            e2["leaf"] = b
            out.append(e2)
    return out


# ------------------------------------------------------------------------------------------------ exactness
def residues(Z, entries):
    """At the ideal of Z (which must use the recipe of P0): for each entry (leaf, recipe) the pivot rows of S, b and of the targets
    1, e (basis of U[0]_{<= 2}), omega * e, and the bound (log10 |z|, denominator)."""
    E, wts, Emeta = Z.ebasis()
    orows, ometas, oidx = Z.omega_rows()
    one = np.zeros(Z.NT, dtype=np.uint64)
    one[0] = 1
    out = []
    for leaf, rec in entries:
        vm = Z.eval_labels(leaf, rec["S"])
        cols = np.array(rec["cols"])
        Sm = np.array([v for v, _ in vm], dtype=np.uint64).reshape(len(vm), Z.NT)[:, cols]
        Bm = E[rec["b"]][:, cols]
        Tm = np.vstack([one[None, cols], E[oidx][:, cols], orows[:, cols]])
        metas = [m for _, m in vm] + [Emeta[i] for i in rec["b"]] + [Emeta[i] for i in oidx] + ometas + [Meta(0.0, 1)]
        out.append({"S": Sm, "B": Bm, "T": Tm, "den": math.lcm(*[m.den for m in metas]), "linf": max(m.linf for m in metas),
                    "n_e": len(oidx)})
    return out


def solve(entries, runs, D):
    """Exact classes from the residues of the runs [(p, r, residues(...))] (both ideals of each prime), and the conclusions:
    [{"dim", "one_in_ideal", "polynomial", "roots", "primes", "log10_needed"}]."""
    import flint
    import sympy as sp
    by_p = {}
    for p, r, res in runs:
        by_p.setdefault(p, {})[r] = res
    pairs = [(p, d) for p, d in sorted(by_p.items()) if len(d) == 2]
    out = []
    for li, (leaf, rec) in enumerate(entries):
        den = math.lcm(*[int(d[r][li]["den"]) for _, d in pairs for r in d])
        linf = max(d[r][li]["linf"] for _, d in pairs for r in d)
        need = linf + math.log10(den) + math.log10(4)
        Pi, used, acc = 1, [], {}
        for p, d in pairs:
            (s1, a1), (s2, a2) = sorted(d.items())
            if (s1 + s2) % p:
                raise ArithmeticError("the two ideals of a prime do not have opposite square roots")
            z1, z2 = a1[li], a2[li]
            i2, i2s, dq = pow(2, -1, p), pow(2 * s1, -1, p), den % p
            for nm in ("S", "B", "T"):
                r1, r2 = z1[nm].astype(object), z2[nm].astype(object)
                x = ((r1 + r2) * i2 * dq) % p
                y = ((r1 - r2) * i2s * dq) % p
                if nm not in acc:
                    acc[nm] = [x, y]
                else:
                    t = pow(Pi, -1, p)
                    acc[nm][0] = acc[nm][0] + Pi * (((x - acc[nm][0]) * t) % p)
                    acc[nm][1] = acc[nm][1] + Pi * (((y - acc[nm][1]) * t) % p)
            Pi *= p
            used.append(p)
            if math.log10(Pi) > need + 1:
                break
        if math.log10(Pi) <= need:
            raise ArithmeticError(f"leaf {li}: the product of the primes is too small ({math.log10(Pi):.1f} <= {need:.1f})")
        half = Pi // 2
        for nm in acc:
            for t in (0, 1):
                acc[nm][t] = np.where(acc[nm][t] > half, acc[nm][t] - Pi, acc[nm][t])

        def big(a_, b_):
            n, m = a_.shape
            o = np.empty((2 * n, 2 * m), dtype=object)
            o[0::2, 0::2], o[0::2, 1::2] = a_, b_
            o[1::2, 0::2], o[1::2, 1::2] = D * b_, a_
            return o
        Mx = big(np.vstack([acc["S"][0], acc["B"][0]]), np.vstack([acc["S"][1], acc["B"][1]]))
        Tx = big(*acc["T"])
        n2 = Mx.shape[0]
        A = flint.fmpz_mat(n2, n2, [int(v) for v in Mx.T.ravel()])
        Bf = flint.fmpz_mat(n2, Tx.shape[0], [int(v) for v in Tx.T.ravel()])
        Xs = A.solve(Bf)
        d, nS = len(rec["b"]), len(rec["S"])

        def cls(t):
            return [(F(int(Xs[2 * (nS + j), 2 * t].p), int(Xs[2 * (nS + j), 2 * t].q)),
                     F(int(Xs[2 * (nS + j) + 1, 2 * t].p), int(Xs[2 * (nS + j) + 1, 2 * t].q))) for j in range(d)]
        ne = runs[0][2][li]["n_e"]
        c_one = cls(0)
        res = {"dim": d, "primes": len(used), "log10_needed": round(need, 2), "one_in_ideal": all(v == (0, 0) for v in c_one)}
        if d and not res["one_in_ideal"]:
            h = sp.Symbol("h")
            sq = sp.sqrt(D)
            toS = lambda v: sp.Rational(v[0].numerator, v[0].denominator) + sp.Rational(v[1].numerator, v[1].denominator) * sq  # noqa: E731
            Bs = sp.Matrix([[toS(v) for v in cls(1 + i)] for i in range(ne)])
            Ms = sp.Matrix([[toS(v) for v in cls(1 + ne + i)] for i in range(ne)])
            Pm = Ms - h * Bs
            import random
            rnd = random.Random(1)
            g = None
            for _ in range(12):
                sel = sorted(rnd.sample(range(ne), d))
                dt = sp.Poly(sp.expand(Pm[sel, :].det(method="berkowitz")), h, extension=sq)
                if dt.is_zero:
                    continue
                g = dt if g is None else sp.gcd(g, dt)
                if g.degree() == 0:
                    break
            res["polynomial"] = str(g.as_expr()) if g is not None else None
            res["roots"] = sorted({str(rt) for rt in sp.roots(g)}) if g is not None and g.degree() > 0 else ([] if g is not None else None)
        out.append(res)
    return out


# ------------------------------------------------------------------------------------------------ the whole computation
def tops(C, p0, r0, levels, refine_nu=((3, 0, 1),), pair_nu=(), only=None, extra_primes=None, log=None):
    """The decision tree at the ideal sqrt D -> r0 over p0 (or only the given first-order leaves), the refinements of the given
    leaves, both systems of every pair (nu, nu') for the nu of `pair_nu` (zhu_cartan.pairs), and every system made exact through
    the residues at the conjugate ideal and at both ideals of `extra_primes` further primes below 2^31 that split in K (as many as
    the a priori bound needs; a system that occurs twice is made exact once).  Only one ZhuCartan is held at a time (the recipe of
    P0 is kept, the engine of each ideal released after its residues).  Returns {"leaves": [...], "refinements": {nu: [...]},
    "pairs": {nu: [{"nu2", "node", "on_T_nu", "on_T_nu2"}]}, "primes": [...]}."""
    import gc
    import json
    log = log or (lambda m: None)
    t0 = time.time()
    Z0 = ZhuCartan(C, p0, r0)
    if only is None:
        found = tree(Z0, levels, log=log)
    else:
        found = []
        for nu in only:
            e = Z0.leaf_modp({"order": "021", "nu": list(nu), "imposed": []})
            e["leaf"] = {"order": "021", "nu": list(nu), "imposed": []}
            found.append(e)
    refs = {}
    for nu in refine_nu:
        if any(e["leaf"]["nu"] == list(nu) and not e["leaf"]["imposed"] for e in found):
            refs[tuple(nu)] = refine(Z0, list(nu), levels)
    prs, nodes = {}, {}
    for nu in pair_nu:
        nodes[tuple(nu)] = Z0.leaf_modp({"order": "021", "nu": list(nu), "imposed": []})
        prs[tuple(nu)] = pairs(Z0, list(nu), levels)
    log(f"   modulo P0: {len(found)} leaves, {sum(len(v) for v in refs.values())} refining systems, "
        f"{sum(len(v) for v in prs.values())} pairs [{time.time() - t0:.0f} s]")

    def skey(leaf):
        return json.dumps(leaf, sort_keys=True)
    every = found + [e for v in refs.values() for e in v] + [r[k] for v in prs.values() for r in v for k in ("on_T_nu", "on_T_nu2")]
    uniq = {}
    for e in every:
        uniq.setdefault(skey(e["leaf"]), e)
    systems = [(e["leaf"], e["recipe"]) for e in uniq.values()]
    runs = [(p0, r0, residues(Z0, systems))]
    recipe = Z0.recipe
    del Z0
    gc.collect()
    primes = [p0]
    need = max(x["linf"] + math.log10(x["den"]) + math.log10(4) for x in runs[0][2]) + 1 if systems else 0
    k = 1
    while math.log10(p0) + sum(math.log10(q) for q in modp.primes(k, bits=31, condition=C.K.split)) <= need:
        k += 1
    others = modp.primes(max(k, extra_primes or 0), bits=31, condition=C.K.split)
    for p in [p0] + others:
        for r in C.K.ideals(p):
            if p == p0 and r[0] == r0:
                continue
            Z = ZhuCartan(C, p, r[0], recipe=recipe)
            res = residues(Z, systems)
            del Z
            gc.collect()
            runs.append((p, r[0], res))
            log(f"   residues at {p}, sqrt -> {r[0]} [{time.time() - t0:.0f} s]")
        if p != p0:
            primes.append(p)
    exact = dict(zip(uniq, solve(systems, runs, C.D)))

    def entry(e):
        lf = e["leaf"]
        x = exact[skey(lf)]
        return {"order": lf["order"], "nu": lf["nu"], "imposed": lf["imposed"], "dim_E_mod_I": x["dim"],
                "one_in_ideal": x["one_in_ideal"], "polynomial": x.get("polynomial"), "roots": x.get("roots"),
                "modp": {"dim": e["dim"], "one_in_ideal": e["one_in_ideal"], "h": None if e["h"] is None else [str(v) for v in e["h"]]},
                "primes": x["primes"], "log10_needed": x["log10_needed"]}

    def modp_only(e):
        return {"dim": e["dim"], "one_in_ideal": e["one_in_ideal"], "h": None if e["h"] is None else [str(v) for v in e["h"]]}
    return {"leaves": [entry(e) for e in found],
            "refinements": {"".join(map(str, nu)): [entry(e) for e in v] for nu, v in refs.items()},
            "pairs": {"".join(map(str, nu)): [{"nu2": r["nu2"], "on_T_nu": entry(r["on_T_nu"]), "on_T_nu2": entry(r["on_T_nu2"])}
                                              for r in v] for nu, v in prs.items()},
            "pair_nodes": {"".join(map(str, nu)): modp_only(e) for nu, e in nodes.items()},
            "primes": primes, "seconds": round(time.time() - t0, 1)}
