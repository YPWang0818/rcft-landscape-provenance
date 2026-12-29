"""
The Cartan quotients of Zhu's algebra of U computed in a coset (Part III, Proposition ex-zhu-coset "the quotient in a coset"), modulo
one prime ideal.

U contains the lattice vertex operator algebra V_L of a positive definite even lattice L whose Cartan subalgebra is the torus t of
U_1; then U[0] = M(1) (x) C with C = Com(V_L, U) inside V_K, K = Lambda cap t-perp.  For a highest weight nu (torus coordinates: the
values nu(c_i) on the forms c_i of the torus) and z in U[0]

    o(z)|_{T[nu]} = o(Phi_nu(z))|_X,     Phi_nu(h_1(-n_1) ... h_r(-n_r) 1 (x) c) = prod_s (-1)^(n_s - 1) nu(h_s) . c,

X the lowest space of a C-module.  Phi_nu is applied to the monomials of the torus-neutral blocks of V_Lambda: an oscillator
alpha_i(-n) splits into its t-part, replaced by (-1)^(n-1) (alpha_i, nu) (lowering the weight by n), and its K-part
sum_a Q[i, a] k_a(-n); e^beta (beta in K) goes to eta(x) e^x (beta = x Kb, eta the cocycle correction of coset.Transport).  The image
of every vector used is checked to lie in C (in the span of its basis, the raising words of C[2], C[3]).

Relations (all modulo p, all p-integral, used only in the valid direction):
  * O(C): c o c' for basis vectors c, c' of C (weights c + c' + 1 <= TOP);
  * Phi_nu(a * b) and Phi_nu(a o b) for every pair of rows a of U_i[-w], b of U_j[w] (the blocks of U, raising words modulo p),
    w != 0, with nu + w not a weight of a lowest space with highest weight nu (zhu_slots.TopRule.out), i + j <= TOP (resp.
    i + j + 1 <= TOP for a o b);
  * closure: c * r and r * c for c in C[2] + C[3] and r a relation (the weights allowing).
The quotient: zhu_slots.quotient with omega * c replaced by Phi_nu(omega * c) = (1/2)(nu, nu) c + omega_C * c.

    Q = CosetQuotient(Z, Ec, transport, rule, top, umax)       Z: zhu_cartan.ZhuCartan (exact=False, top >= TOP) for U and V_Lambda;
                                                               Ec: coset.CosetEngine with W[n] = C[n] for n <= TOP
    Q.run(nus) -> {key: quotient}
"""
import time
from fractions import Fraction as F
from math import comb

import numpy as np
import scipy.sparse as sps

from . import modp, zhu_slots


def _neg(w):
    return tuple(-x for x in w)


class CosetQuotient:
    def __init__(self, Z, Ec, tr, rule, top, umax, log=None):
        self.Z, self.Ec, self.tr, self.rule = Z, Ec, tr, rule
        self.top, self.umax, self.p = int(top), int(umax), int(Z.p)
        self.log = log or (lambda m: None)
        C = Z.C
        G = C.G
        r = len(G)
        nt = len(C.forms)
        p = self.p
        # torus metric and its inverse; nu(c_k) -> the vector nu in t
        import flint
        M = [[sum(F(C.forms[i][a]) * G[a][b] * F(C.forms[j][b]) for a in range(r) for b in range(r)) for j in range(nt)] for i in range(nt)]
        Mi = flint.fmpq_mat(nt, nt, [flint.fmpq(x.numerator, x.denominator) for row in M for x in row]).inv()
        self.Minv = [[F(int(Mi[i, j].p), int(Mi[i, j].q)) for j in range(nt)] for i in range(nt)]
        self.Gc = [[sum(F(G[i][jj]) * F(C.forms[k][jj]) for jj in range(r)) for k in range(nt)] for i in range(r)]     # (alpha_i, c_k)
        # the projection of alpha_i onto K (x) Q: (alpha_i)_K = sum_a Q[i, a] k_a
        Kb = [[int(x) for x in row] for row in tr.Kb.tolist()]
        GK = tr.GK
        d = len(GK)
        GKi = flint.fmpq_mat(d, d, [int(x) for row in GK for x in row]).inv()
        GKb = [[sum(G[i][jj] * Kb[a][jj] for jj in range(r)) for a in range(d)] for i in range(r)]
        self.Q = [[sum(F(GKb[i][b]) * F(int(GKi[b, a].p), int(GKi[b, a].q)) for b in range(d)) for a in range(d)] for i in range(r)]
        self.Qp = [[zhu_slots.residue(x, p) for x in row] for row in self.Q]
        self.Kb = Kb
        KbM = flint.fmpz_mat(Kb)
        self._KKt = (flint.fmpq_mat(KbM * KbM.transpose())).inv()
        self._KbM = KbM
        # C_{<= top}: the echelon bases W[n] of the coset engine, coordinates at their pivots
        self.dims = [int(Ec.W[n].shape[0]) for n in range(self.top + 1)]
        self.offC = np.concatenate([[0], np.cumsum(self.dims)]).astype(np.int64)
        self.NC = int(self.offC[-1])
        self.wtC = np.concatenate([[n] * self.dims[n] for n in range(self.top + 1)]).astype(np.int64)
        self._posK = {}
        self._phi = {}
        self.omegaC = Ec.omega_row()
        self.to_cc(2, self.omegaC[None, :])                              # raises unless omega_K lies in C[2]

    # --- coordinates in C
    def posK(self, n):
        if n not in self._posK:
            self._posK[n] = {k: t for t, k in enumerate(self.Ec.keys(n))}
        return self._posK[n]

    def to_cc(self, n, V):
        """Rows V over V_K[n] that must lie in C[n] -> rows over C_{<= top} (checked: a vector outside C raises)."""
        V = np.atleast_2d(np.asarray(V, dtype=np.uint64))
        out = np.zeros((V.shape[0], self.NC), dtype=np.uint64)
        if V.shape[0] == 0:
            return out
        if self.dims[n] == 0:
            if np.any(V):
                raise ArithmeticError(f"a vector of V_K[{n}] outside C (C[{n}] = 0)")
            return out
        self.Ec.coords(n, V[:0])
        piv = self.Ec._piv[n]
        if np.any(modp.reduce(V, self.Ec.W[n], piv, self.p)):
            raise ArithmeticError(f"a vector of V_K[{n}] outside C")
        out[:, self.offC[n]:self.offC[n + 1]] = V[:, piv]
        return out

    def parts(self, R):
        """{n: rows over V_K[n]} of coordinate rows R over C_{<= top}."""
        out = {}
        for n in range(self.top + 1):
            seg = R[:, self.offC[n]:self.offC[n + 1]]
            if self.dims[n] and np.any(seg):
                out[n] = _mulmod(np.ascontiguousarray(seg), self.Ec.W[n], self.p)
        return out

    # --- Phi_nu
    def solve_x(self, beta):
        import flint
        x = self._KKt * flint.fmpq_mat(self._KbM * flint.fmpz_mat(len(beta), 1, [int(b) for b in beta]))
        xs = []
        for i in range(x.nrows()):
            if x[i, 0].q != 1:
                raise ArithmeticError(f"momentum {beta} is not in K")
            xs.append(int(x[i, 0].p))
        if [sum(xs[a] * self.Kb[a][j] for a in range(len(xs))) for j in range(len(beta))] != [int(b) for b in beta]:
            raise ArithmeticError(f"momentum {beta} is not in K")
        return tuple(xs)

    def phi_matrices(self, n, nu):
        """Phi_nu on the torus-neutral block of V_Lambda of level n: {n_out: sparse V_K[n_out] x size} modulo p."""
        key = (n, tuple(nu))
        if key in self._phi:
            return self._phi[key]
        p = self.p
        nuv = [sum(self.Minv[k][l] * F(nu[l]) for l in range(len(nu))) for k in range(len(nu))]
        sc = [zhu_slots.residue(sum(nuv[k] * self.Gc[i][k] for k in range(len(nu))), p) for i in range(len(self.Gc))]
        trip = {}
        for col, (beta, osc) in enumerate(self.Z.S.keys(n, self.Z.zero)):
            x = self.solve_x(beta)
            acc = {((), 0): self.tr.eta(x) % p}
            for (m, i) in osc:
                new = {}
                for (mono, low), c in acc.items():
                    s_ = sc[i] * (1 if m % 2 == 1 else p - 1) % p             # (-1)^(m-1) (alpha_i, nu)
                    if s_:
                        k2 = (mono, low + m)
                        new[k2] = (new.get(k2, 0) + c * s_) % p
                    for a in range(len(self.Qp[i])):
                        if self.Qp[i][a]:
                            k2 = (tuple(sorted(mono + ((m, a),), reverse=True)), low)
                            new[k2] = (new.get(k2, 0) + c * self.Qp[i][a]) % p
                acc = new
            for (mono, low), c in acc.items():
                if c:
                    no = n - low
                    t = trip.setdefault(no, ([], [], []))
                    t[0].append(self.posK(no)[(x, mono)])
                    t[1].append(col)
                    t[2].append(c)
        size = self.Z.S.size(n, self.Z.zero)
        out = {no: sps.csr_matrix((np.array(v, dtype=np.int64), (np.array(rr, dtype=np.int64), np.array(cc, dtype=np.int64))),
                                  shape=(self.Ec.size(no), size)) for no, (rr, cc, v) in trip.items()}
        self._phi[key] = out
        return out

    def phi(self, n, X, nu):
        """Rows X over the torus-neutral block (n, 0) of V_Lambda -> Phi_nu(X) as rows over C_{<= top} (checked to lie in C)."""
        X = np.atleast_2d(np.asarray(X, dtype=np.uint64))
        out = np.zeros((X.shape[0], self.NC), dtype=np.uint64)
        for no, M in self.phi_matrices(n, nu).items():
            V = _spmul(M, X, self.p)
            out = (out + self.to_cc(no, V)) % np.uint64(self.p)
        return out

    # --- products in V_K
    def product_rows(self, X, gx, Y, gy, kind):
        """x * y (kind "star") or x o y ("circ") for all rows x of X (V_K[gx]) and y of Y (V_K[gy]), as rows over C_{<= top} (row
        l len(Y) + i); None if a component leaves the weights <= top."""
        acc = None
        for jj in range(0, gx + 1):
            m = jj - 1 if kind == "star" else jj - 2
            n_out = gx + gy - m - 1
            if n_out < 0:
                continue
            if n_out > self.top:
                return None
            R = self.Ec.act(X, gx, m, gy, Y)
            if R.shape[0] == 0:
                continue
            Cc = (self.to_cc(n_out, R) * np.uint64(comb(gx, jj) % self.p)) % np.uint64(self.p)
            acc = Cc if acc is None else (acc + Cc) % np.uint64(self.p)
        return acc

    def o_c(self):
        sp = modp.Span(self.p, self.NC)
        for g1 in range(2, self.top + 1):
            for g2 in range(0, self.top + 1):
                if g1 + g2 + 1 > self.top or self.dims[g1] == 0 or self.dims[g2] == 0:
                    continue
                R = self.product_rows(self.Ec.W[g1], g1, self.Ec.W[g2], g2, "circ")
                if R is not None:
                    sp.append(R)
        sp.flush()
        return sp

    def close(self, span):
        """Close a span of relations under c * r and r * c, c in C[2] + C[3] (the weights allowing)."""
        gens = [(g, self.Ec.W[g]) for g in (2, 3) if self.dims[g]]
        done = 0
        while True:
            span.flush()
            B = span.basis
            if B.shape[0] == done:
                return
            new = B[done:]
            done = B.shape[0]
            tw = np.full(new.shape[0], -1, dtype=np.int64)
            for n in range(self.top + 1):
                tw[np.any(new[:, self.offC[n]:self.offC[n + 1]] != 0, axis=1)] = n
            out = []
            for g, X in gens:
                for t in range(0, self.top - g + 1):
                    idx = np.flatnonzero(tw == t)
                    if len(idx) == 0:
                        continue
                    pts = self.parts(new[idx])
                    left = np.zeros((X.shape[0] * len(idx), self.NC), dtype=np.uint64)
                    right = np.zeros((len(idx) * X.shape[0], self.NC), dtype=np.uint64)
                    for k, Vk in pts.items():
                        a = self.product_rows(X, g, Vk, k, "star")           # c * r (row l len(idx) + i)
                        b = self.product_rows(Vk, k, X, g, "star")           # r * c (row i len(X) + l)
                        if a is not None:
                            left = (left + a) % np.uint64(self.p)
                        if b is not None:
                            right = (right + b) % np.uint64(self.p)
                    out += [left, right]
            if out:
                span.append(np.vstack(out))

    # --- the relations from the charged pairs of U
    def charged(self, nus):
        """{key: Span} of the relations Phi_nu(a * b), Phi_nu(a o b) for the highest weights nus = [(key, label, nu)]."""
        Z, p = self.Z, self.p
        joint = {k: modp.Span(p, self.NC) for k, _, _ in nus}
        npairs, t0, tl = 0, time.time(), time.time()
        blocks = [(j, w) for j in range(1, self.umax + 1) for w in Z.blocks(j) if any(w)]
        for j, w in blocks:
            todo = [(k, nu) for k, lab, nu in nus if self.rule.out(lab, w)]
            if not todo:
                continue
            Bv = Z.basis(j, w)[0]
            nw = _neg(w)
            for i in range(1, self.umax + 1):
                if i + j > self.top or not Z.allowed(i, nw):
                    continue
                Av = Z.basis(i, nw)[0]
                if Av.shape[0] == 0 or Bv.shape[0] == 0:
                    continue
                for kind, shift in (("star", 1), ("circ", 2)):
                    if kind == "circ" and i + j + 1 > self.top:
                        continue
                    accs = {k: None for k, _ in todo}
                    for kk in range(0, i + 1):
                        m = kk - shift
                        n_out = i + j - m - 1
                        if n_out < 0 or n_out > self.top:
                            continue
                        res = Z.act(i, nw, Av, m, j, w, Bv)
                        if res is None:
                            continue
                        X = res[0].reshape(-1, res[0].shape[2])
                        if not np.any(X):
                            continue
                        cf = np.uint64(comb(i, kk) % p)
                        for k, nu in todo:
                            R = (self.phi(n_out, X, nu) * cf) % np.uint64(p)
                            accs[k] = R if accs[k] is None else (accs[k] + R) % np.uint64(p)
                    for k, A in accs.items():
                        if A is not None and np.any(A):
                            joint[k].append(A)
                    npairs += 1
            if time.time() - tl > 300:
                tl = time.time()
                self.log(f"   {npairs} block pairs [{time.time() - t0:.0f} s]")
        for sp in joint.values():
            sp.flush()
        self.log(f"   relations from the charged pairs: {npairs} pairs, ranks {[(k, sp.rank()) for k, sp in joint.items()]} "
                 f"[{time.time() - t0:.0f} s]")
        return joint, npairs

    def omega_rows(self, nu):
        half = zhu_slots.residue(self.pair(nu, nu) / 2, self.p)
        p = np.uint64(self.p)

        def rows(idx):
            out = []
            I = np.eye(self.NC, dtype=np.uint64)
            for c in idx:
                n = int(self.wtC[c])
                v = _mulmod(I[c][self.offC[n]:self.offC[n + 1]][None, :], self.Ec.W[n], self.p) if self.dims[n] else None
                R = self.product_rows(self.omegaC[None, :], 2, v, n, "star")
                row = (np.uint64(half) * I[c]) % p
                if R is not None:
                    row = (row + R[0]) % p
                out.append(row)
            return np.array(out, dtype=np.uint64).reshape(len(out), self.NC)
        return rows

    def pair(self, a, b):
        return sum(F(a[i]) * self.Minv[i][j] * F(b[j]) for i in range(len(a)) for j in range(len(b)))

    def run(self, nus, closure=True):
        """nus = [(key, label, nu)] -> {key: the quotient (zhu_slots.quotient) + relation counts}."""
        t0 = time.time()
        OC = self.o_c()
        self.log(f"   O(C) in C_<= {self.top}: rank {OC.rank()} of {self.NC} [{time.time() - t0:.0f} s]")
        joint, npairs = self.charged(nus)
        out = {}
        one = np.zeros((1, self.NC), dtype=np.uint64)
        one[0, 0] = 1
        for key, lab, nu in nus:
            t1 = time.time()
            sp = modp.Span(self.p, self.NC, base=OC.basis if OC.rank() else None)
            if joint[key].rank():
                sp.append(joint[key].basis)
            sp.flush()
            r0 = sp.rank()
            if closure:
                self.close(sp)
            res = zhu_slots.quotient(sp, self.wtC, self.top, self.omega_rows(nu), one, self.p)
            res.update({"label": lab, "nu": [int(x) for x in nu], "half_norm": str(self.pair(nu, nu) / 2),
                        "relations_before_closure": int(r0), "seconds": round(time.time() - t1, 1)})
            out[key] = res
            self.log(f"   nu = {key}: dim {res['dim']}, complement {res.get('complement_weights')}, eigenvalues "
                     f"{res.get('eigenvalues_display')}")
        return out, {"rank_O_C": int(OC.rank()), "charged_block_pairs": int(npairs), "dims_C": self.dims}


def _spmul(M, X, p):
    """(M @ X^T)^T modulo p for a sparse M and rows X, entries in [0, p): for p < 2^21 and fewer than 2^20 entries per row of M the
    sums of products stay below 2^63, and the product is one exact sparse-dense product in int64 (scipy); otherwise row by row
    with a reduction after every term (_spmul_ref, also the test oracle)."""
    Mc = M.tocsr()
    rownnz = int(np.diff(Mc.indptr).max()) if Mc.nnz else 0
    if p >= 2 ** 21 or rownnz >= 2 ** 20:
        return _spmul_ref(Mc, X, p)
    Y = Mc.astype(np.int64) @ np.ascontiguousarray(np.asarray(X, dtype=np.int64).T)
    return np.ascontiguousarray((np.asarray(Y) % p).T.astype(np.uint64))


def _spmul_ref(M, X, p):
    Mc = M.tocsr()
    Xt = np.asarray(X, dtype=object).T
    out = np.zeros((Mc.shape[0], X.shape[0]), dtype=object)
    for r_ in range(Mc.shape[0]):
        for t in range(Mc.indptr[r_], Mc.indptr[r_ + 1]):
            out[r_] = (out[r_] + int(Mc.data[t]) * Xt[Mc.indices[t]]) % p
    return np.ascontiguousarray(out.T.astype(np.uint64))


def _mulmod(A, B, p):
    from .coset import _mulmod as mm
    return mm(np.ascontiguousarray(A, dtype=np.uint64), np.ascontiguousarray(B, dtype=np.uint64), p)
