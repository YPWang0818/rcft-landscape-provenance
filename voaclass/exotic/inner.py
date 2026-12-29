"""
Inner automorphisms of V_{A_{n-1}} = L_1(sl_n) on its weight-two space, exactly.

(V_{A_{n-1}})_1 = sl_n: E_{i,i+1} <-> e^{alpha_i}, E_{i+1,i} <-> -+e^{-alpha_i} (the sign with [E_{i,i+1}, E_{i+1,i}] = alpha_i(-1)),
E_ij for |i - j| > 1 by brackets [x, y] = x_(0) y, and E_ii - E_{i+1,i+1} <-> alpha_i(-1) (alpha_i = eps_i - eps_{i+1} the simple
roots).  The map is checked to be a Lie algebra isomorphism on all pairs of basis vectors.

For g in GL_n(Q), Ad(g) is an automorphism of sl_n and extends uniquely to V_{A_{n-1}}.  On V_2, which is spanned by the x_(-1) y
and x_(-2) 1 (x, y in V_1), the extension is x_(-1) y -> (Ad(g) x)_(-1) (Ad(g) y): computed on a basis of V_2 chosen among these
products, and checked on all of them (the map respects every linear relation among the products).

    I = InnerV2(algebra)               algebra: exact.Algebra of A_{n-1} with lmax >= 2
    R = I.rho(g)                       g a rational n x n matrix (Fractions): the action on V_2 as a rational matrix on rows,
                                       v -> v R in the coordinates of algebra.keys(2)
    I.apply(R, x)                      the image of a K-vector of V_2
"""
import math
from fractions import Fraction as F

import flint
import numpy as np

from .exact import KVec


def _fq(x):
    x = F(x)
    return flint.fmpq(x.numerator, x.denominator)


def _mat(rows):
    rows = [list(r) for r in rows]
    return flint.fmpq_mat(len(rows), len(rows[0]) if rows else 0, [_fq(x) for r in rows for x in r])


def _to_fractions(M):
    return [[F(int(M[i, j].p), int(M[i, j].q)) for j in range(M.ncols())] for i in range(M.nrows())]


class InnerV2:
    def __init__(self, A):
        self.A = A
        K = A.K
        r = A.r
        self.n = n = r + 1
        z = (0,) * r
        one = (1,) + (0,) * (K.n - 1)

        def state(beta, osc=()):
            return KVec(K, {(tuple(beta), tuple(osc)): one})

        def unit(i, s=1):
            return tuple(s * int(j == i) for j in range(r))
        e = {i: state(unit(i)) for i in range(r)}
        h = {i: state(z, ((1, i),)) for i in range(r)}
        f = {}
        for i in range(r):
            fm = state(unit(i, -1))
            for s in (1, -1):
                if A.prod(e[i], 0, fm.scale(s)) == h[i]:
                    f[i] = fm.scale(s)
            if i not in f:
                raise ArithmeticError("no sign makes [e_i, f_i] = h_i")
        E = {}
        for i in range(r):
            E[(i, i + 1)], E[(i + 1, i)] = e[i], f[i]
        for length in range(2, n):
            for i in range(n - length):
                j = i + length
                E[(i, j)] = A.prod(e[i], 0, E[(i + 1, j)])
                E[(j, i)] = A.prod(E[(j, i + 1)], 0, f[i])
        self.keys1 = A.keys(1)
        self.keys2 = A.keys(2)
        idx1 = {k: i for i, k in enumerate(self.keys1)}
        self.units = [(a, b) for a in range(n) for b in range(n) if a != b]
        cols = [E[u] for u in self.units] + [h[i] for i in range(r)]
        d1 = len(self.keys1)
        if len(cols) != d1:
            raise ValueError("dim V_1 is not n^2 - 1")
        Lrows = [[F(0)] * d1 for _ in range(d1)]
        for c, v in enumerate(cols):
            for k, co in v.co.items():
                if any(co[1:]):
                    raise ArithmeticError("a root vector is not rational")
                Lrows[idx1[k]][c] = F(co[0], v.den)
        self.L = _mat(Lrows)                                      # sl_n coordinates -> V_1 coordinates (columns)
        self.Linv = self.L.inv()
        self.E, self.h, self.cols = E, h, cols
        self._products()

    def sl_coords(self, X):
        """Coordinates of a traceless n x n matrix in the basis (E_ab, a != b; E_ii - E_{i+1,i+1})."""
        n = self.n
        v = [X[a][b] for a, b in self.units]
        acc = F(0)
        for i in range(n - 1):
            acc += X[i][i]
            v.append(acc)
        return v

    def check_lie(self):
        """[X, Y] -> L(X)_(0) L(Y) on all pairs of basis matrices: the number of pairs checked (raises on a failure)."""
        n = self.n
        basis = []
        for a, b in self.units:
            X = [[F(0)] * n for _ in range(n)]
            X[a][b] = F(1)
            basis.append(X)
        for i in range(n - 1):
            X = [[F(0)] * n for _ in range(n)]
            X[i][i], X[i + 1][i + 1] = F(1), F(-1)
            basis.append(X)
        cnt = 0
        for s, X in enumerate(basis):
            for t, Y in enumerate(basis):
                C = [[sum(X[i][k] * Y[k][j] - Y[i][k] * X[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
                lhs = self.vec1(self.sl_coords(C))
                rhs = self.A.prod(self.cols[s], 0, self.cols[t])
                if not lhs == rhs:
                    raise ArithmeticError(f"sl_n -> V_1 is not a homomorphism on the pair {s}, {t}")
                cnt += 1
        return cnt

    def vec1(self, coords):
        """The vector of V_1 with sl_n coordinates `coords`."""
        out = None
        for c, x in zip(self.cols, coords):
            if x:
                v = c.scale(x)
                out = v if out is None else out + v
        return out if out is not None else KVec(self.A.K, {})

    def _products(self):
        """P: the coordinates of x_i(-1) x_j (row i d1 + j) and of x_i(-2) 1 (row d1^2 + i) in V_2, exactly."""
        A, K = self.A, self.A.K
        one = (1,) + (0,) * (K.n - 1)
        X = [KVec(K, {k: one}) for k in self.keys1]
        vac = KVec(K, {((0,) * A.r, ()): one})
        idx2 = {k: i for i, k in enumerate(self.keys2)}
        d1, d2 = len(self.keys1), len(self.keys2)
        rows = [[F(0)] * d2 for _ in range(d1 * d1 + d1)]
        for i in range(d1):
            for j in range(d1):
                v = A.prod(X[i], -1, X[j])
                for k, co in v.co.items():
                    rows[i * d1 + j][idx2[k]] = F(co[0], v.den)
            v = A.prod(X[i], -2, vac)
            for k, co in v.co.items():
                rows[d1 * d1 + i][idx2[k]] = F(co[0], v.den)
        self.P = rows
        PT = _mat(rows).transpose()
        R, rank = PT.rref()
        if rank != d2:
            raise ArithmeticError("V_2 is not spanned by the products of V_1")
        sel, c = [], 0
        for i in range(rank):
            while R[i, c] == 0:
                c += 1
            sel.append(c)
        self.sel = sel
        self.sub_inv = _mat([rows[s] for s in sel]).inv()
        den = 1
        for row in rows:
            for x in row:
                den = math.lcm(den, x.denominator)
        self.Pden = int(den)
        self.Pint = np.array([[int(x * den) for x in row] for row in rows], dtype=object)

    def ad(self, g):
        """Ad(g) on V_1 as a rational matrix acting on column vectors of V_1 coordinates."""
        gm = _mat(g)
        gi = gm.inv()
        n = self.n
        M = []
        for c, (a, b) in enumerate(self.units):
            X = flint.fmpq_mat(n, n)
            X[a, b] = 1
            M.append(self.sl_coords(_to_fractions(gm * X * gi)))
        for i in range(n - 1):
            X = flint.fmpq_mat(n, n)
            X[i, i], X[i + 1, i + 1] = 1, -1
            M.append(self.sl_coords(_to_fractions(gm * X * gi)))
        Mm = _mat(M).transpose()                                 # columns = images
        return self.L * Mm * self.Linv

    def rho(self, g):
        """(R, checked): the action of Ad(g) on V_2 as v -> v R, and the number of products on which it was verified."""
        Ad = _to_fractions(self.ad(g))
        d1 = len(self.keys1)
        den = 1
        for row in Ad:
            for x in row:
                den = math.lcm(den, x.denominator)
        Ai = np.array([[int(x * den) for x in row] for row in Ad], dtype=object)       # den * Ad
        T = self.Pint[:d1 * d1].reshape(d1, d1, -1)
        # img[(i, j)] = sum_{k,l} Ad[k, i] Ad[l, j] P[(k, l)];  img[d1^2 + i] = sum_k Ad[k, i] P_L[k]
        Xm = np.tensordot(Ai.T, T, axes=([1], [0]))                                       # [i, l, z]
        Im = np.tensordot(Xm, Ai, axes=([1], [0]))                                        # [i, z, j]
        Im = np.transpose(Im, (0, 2, 1)).reshape(d1 * d1, -1)
        IL = np.dot(Ai.T, self.Pint[d1 * d1:])
        scale_pairs, scale_L = den * den * self.Pden, den * self.Pden
        img = [[F(int(x), scale_pairs) for x in row] for row in Im] + [[F(int(x), scale_L) for x in row] for row in IL]
        R = self.sub_inv * _mat([img[s] for s in self.sel])
        # the map is well defined: every product row maps to its image
        if _mat(self.P) * R != _mat(img):
            raise ArithmeticError("x_(-1) y -> (g x)_(-1) (g y) is not well defined on V_2")
        return R, len(img)

    def apply(self, R, x):
        """The image of the K-vector x of V_2 under v -> v R."""
        K = self.A.K
        idx = {k: i for i, k in enumerate(self.keys2)}
        d2 = len(self.keys2)
        comps = [[F(0)] * d2 for _ in range(K.n)]
        for k, co in x.co.items():
            for s in range(K.n):
                comps[s][idx[k]] = F(co[s], x.den)
        Y = _mat(comps) * R
        out = {}
        for j in range(d2):
            v = tuple(F(int(Y[s, j].p), int(Y[s, j].q)) for s in range(K.n))
            if any(v):
                out[self.keys2[j]] = v
        return KVec.from_fractions(K, out)
