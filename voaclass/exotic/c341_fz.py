"""
No. 341: the Fock modules of the c = 17/10 model modulo a prime p, their Frenkel-Zhu functionals and the algebra B_0' by words (shared by
c341_fibres.py and c341_modules.py).  The mode matrices come from c-src/ffva (modes_p.c on the engine ffva.c).

Conventions.  F_y is the Fock module of top weight y, momentum lambda with 15 lambda^2 = lambda - 2y, i.e. lambda = (1 + s)/30 with
s^2 = 1 - 120 y; lambda = 0 is the vacuum module.  Levels are doubled (s2).  A linear functional on a module is a row of values on the Fock
basis of a level.  Reduction: the exact objects live over Q(lambda); fixing a root s modulo p is a prime ideal of degree one above p, and
every structure constant is p-integral for p > 61 (the denominators of the model divide powers of 2, 3, 5, 7, 61).

The external tops.  A curve top v_y (any y in F_p: only the eigenvalues e(y) = (y, o(W)(y), o(Q)(y)) enter, no momentum is needed), or a
point top p1, p2: the lowest vector G'_{-1/2} v of weight y + 1/2 at y = -2/5, 0 (momenta 4/15, 1/15), a multiple of psi_{-1/2}|lambda>.

Frenkel-Zhu functionals (`Channel`).  theta(u) = <l| o(u) |r> for u in a module M = F_x (even or odd part), l and r lowest vectors of
Neveu-Schwarz B'-modules with eigenvalues e^l, e^r, satisfies for g = T, W, Q of weight h, every u and s >= 0
    sum_i C(h, i) theta(g_(i-2-s) u) = 0,    sum_i C(h, i) theta(g_(i-1) u) = e^l_g theta(u),    sum_i C(h-1, i) theta(g_(i) u) = (e^l_g - e^r_g) theta(u)
(the last is the left relation minus the right one, and reaches one level less),
These are the relations of the algebra B_0'.  With super_=True also those of G' (Kac-Wang; l and r are lowest for B'):
sum_i C(2, i) theta(G'_(i-1-s) u') = 0 for u' of the other parity; they are not needed, and used only as a cross-check.
We take the relations all of whose terms have level <= L.  Every functional restricts to a solution, so
    dim {functionals on the levels <= L} <= dim of the solutions over Q(lambda) <= dim of the solutions modulo p:
the direction in which `kernel dimension <= 1` and `kernel zero` are used.  This is a statement about the WHOLE kernel at the truncation L.
The dimension of the restrictions of the solutions to lower levels has no such semicontinuity (two solutions may become congruent modulo p
on the low levels), so it is never used here.
"""
import ctypes
import os
import subprocess
from fractions import Fraction as F
from math import comb

import numpy as np

from . import modp
from ._clib import _CSRC

T, W, Q, GP, PSI = range(5)
H2 = {T: 4, W: 8, Q: 12, GP: 5, PSI: 9}                       # doubled weights
EVEN = ((T, 2), (W, 4), (Q, 6))
MARGIN = 30                                                   # doubled weights above the largest level used (composite fields)
PMAX = 1 << 21                                                # products summed in int64: at most 2^21 terms below 2^42
VAC_DIMS = [1, 0, 1, 1, 3, 3, 7, 8, 15, 19, 32, 41, 65, 85, 127, 168]        # dim B_0'_w, w <= 15 (exact over Q: vacuum_q, nilpotency)
POINTS = {"p1": (F(1, 10), F(4, 15)), "p2": (F(1, 2), F(1, 15))}             # point type -> (weight of the top, momentum)
_lib = None


def _load():
    global _lib
    if _lib is None:
        d, so = os.path.join(_CSRC, "ffva"), os.path.join(_CSRC, "build", "libffva.so")
        src = [os.path.join(d, f) for f in ("modes_p.c", "ffva.c", "b0model.c", "ffva.h", "b0model.h")]
        if not os.path.exists(so) or any(os.path.getmtime(s) > os.path.getmtime(so) for s in src):
            subprocess.run(["make", "-C", d, "../build/libffva.so"], check=True, capture_output=True, timeout=300)
        lib = ctypes.CDLL(so)
        vp, i, u64, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int64)
        lib.fm_open.restype, lib.fm_open.argtypes = vp, [u64, u64, i]
        lib.fm_close.restype, lib.fm_close.argtypes = None, [vp]
        lib.fm_dim.restype, lib.fm_dim.argtypes = i, [vp, i]
        lib.fm_states.restype, lib.fm_states.argtypes = None, [vp, i, ctypes.POINTER(u64), ctypes.POINTER(ctypes.c_uint8)]
        lib.fm_nnz.restype, lib.fm_nnz.argtypes = ctypes.c_long, [vp, i, i, i]
        lib.fm_get.restype, lib.fm_get.argtypes = None, [vp, i, i, i, i64, i64, i64]
        _lib = lib
    return _lib


# ------------------------------------------------------------------------------------------------ arithmetic modulo p
def red(x, p):
    """A rational number modulo p (its denominator must be a unit)."""
    x = F(x)
    if x.denominator % p == 0:
        raise ZeroDivisionError(f"{x} is not {p}-integral")
    return x.numerator * pow(x.denominator, -1, p) % p


def sqrt_mod(a, p):
    """The smaller square root of a modulo p; ValueError when a is not a square."""
    import flint
    a %= p
    if a and pow(a, (p - 1) // 2, p) != 1:
        raise ValueError(f"{a} is not a square modulo {p}")
    s = int(flint.nmod(a, p).sqrt())
    assert s * s % p == a
    return min(s, p - s)


def momentum(y, p, root=0):
    """lambda = (1 + s)/30, s^2 = 1 - 120 y modulo p, s the smaller (root = 0) or the larger (root = 1) root: the two prime ideals above p."""
    s = sqrt_mod(red(1 - 120 * F(y), p), p)
    return (1 + (p - s if root else s)) * pow(30, -1, p) % p


def rref(A, p):
    B, piv = modp.rref(np.asarray(A, dtype=np.int64) % p, p)
    return B.astype(np.int64), [int(j) for j in piv]


def nullspace(A, p):
    """Rows spanning {x : A x = 0} (reduced on the free columns)."""
    A = np.asarray(A, dtype=np.int64)
    n = A.shape[1]
    B, piv = rref(A, p) if A.shape[0] else (np.zeros((0, n), np.int64), [])
    free = [j for j in range(n) if j not in set(piv)]
    K = np.zeros((len(free), n), dtype=np.int64)
    K[np.arange(len(free)), free] = 1
    if piv:
        K[:, piv] = (-B[:, free].T) % p
    assert not (A @ K.T % p).any()
    return K


def solve(X, K, p):
    """The G with X G = K; X of full column rank and the system consistent (both checked)."""
    X, K = np.asarray(X, dtype=np.int64), np.asarray(K, dtype=np.int64)
    d = X.shape[1]
    R, piv = rref(np.hstack([X, K]), p)
    if piv != list(range(d)):
        raise ArithmeticError(f"rank-deficient or inconsistent system (unknowns {d}, pivots {piv[:5]}...)")
    return R[:, d:]


def pair(t1, H, t2, p):
    """t1 H^{-1} t2 for functionals t1, t2 on a space with the non-singular form H."""
    if len(t1) == 0:
        return 0
    return int(np.asarray(t1, dtype=np.int64) @ solve(H, np.asarray(t2, dtype=np.int64).reshape(-1, 1), p)[:, 0] % p)


def curve(y, p):
    """The eigenvalues (o(T), o(W), o(Q)) on the curve top of weight y, y a residue or a rational."""
    y = red(y, p) if isinstance(y, F) else y % p
    return [y, red(F(-45, 244), p) * y * (505 * y - 143) % p, red(F(1125, 52094), p) * y % p * (3213315 * y * y - 1376669 * y + 1270852) % p]


def external(t, p):
    """The eigenvalues of (o(T), o(W), o(Q)) on a top: "p1", "p2" (read off the zero modes on psi_{-1/2}|lambda>, with G'_{-1/2}|lambda> != 0
    checked, so that this is the lowest vector of the point type), or the weight y of a curve top."""
    if t in POINTS:
        M = Fock(p, red(POINTS[t][1], p), 8)
        assert M.dim(1) == 1 and M.mode(GP, 1, 0)[0, 0], "G'_{-1/2} kills the top"
        e = [int(M.mode(g, h - 1, 1)[0, 0]) for g, h in EVEN]
        assert e[0] == red(POINTS[t][0], p)
        return e
    return curve(F(t) if isinstance(t, str) else t, p)


def interpolate(xs, ys, p):
    """The polynomial (nmod_poly) of degree < len(xs) with these values."""
    import flint
    P, M = flint.nmod_poly([0], p), flint.nmod_poly([1], p)
    for x, y in zip(xs, ys):
        P = P + M * ((int(y) - int(P(int(x)))) * pow(int(M(int(x))), -1, p) % p)
        M = M * flint.nmod_poly([-int(x) % p, 1], p)
    return P


# ------------------------------------------------------------------------------------------------ the Fock modules
class Fock:
    """The Fock space of momentum lam modulo p, doubled levels <= s2max; mode(f, n, s2): the matrix of f_(n) (rows = images of the states)."""

    def __init__(self, p, lam, s2max):
        import flint
        if not (100 < p < PMAX and flint.fmpz(p).is_prime()):
            raise ValueError("the modulus must be a prime between 100 and 2^21")
        self.p, self.lam, self.s2max = p, lam % p, s2max
        self._h = _load().fm_open(p, self.lam, s2max + MARGIN)
        self._cache = {}

    def __del__(self):
        if getattr(self, "_h", None) and _lib is not None:
            _lib.fm_close(self._h)
            self._h = None

    def dim(self, s2):
        return 0 if s2 < 0 else _load().fm_dim(self._h, s2)

    def states(self, s2):
        """(fermion masks, boson counts) of the basis of level s2."""
        n = self.dim(s2)
        f, b = np.zeros(max(n, 1), np.uint64), np.zeros((max(n, 1), 64), np.uint8)
        _load().fm_states(self._h, s2, f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return f[:n], b[:n].astype(np.int64)

    def mode(self, f, n, s2):
        """f_(n) on level s2 as a dense array (dim s2) x (dim target), row u = the image of the state u; None when the target is negative."""
        t2 = s2 + H2[f] - 2 * (n + 1)
        if s2 < 0 or t2 < 0:
            return None
        if s2 > self.s2max or t2 > self.s2max:
            raise ValueError("a mode leaves the range of levels")
        if (f, n, s2) not in self._cache:
            lib = _load()
            M = np.zeros((self.dim(s2), self.dim(t2)), dtype=np.int64)
            k = lib.fm_nnz(self._h, f, n, s2) if M.size else 0
            if k:
                r, c, v = (np.zeros(k, np.int64) for _ in range(3))
                lib.fm_get(self._h, f, n, s2, *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) for a in (r, c, v)))
                M[c, r] = v
            self._cache[(f, n, s2)] = M
        return self._cache[(f, n, s2)]

    def zero_poly(self, w, odd=False):
        """The eigenvalue of o(u) on the top |lambda'> (odd: on psi_{-1/2}|lambda'>) of the Fock module of momentum lambda', for the states u
        of weight w of the vacuum Fock space: a matrix (states) x (powers of lambda').  Wick's theorem: a letter a_{-n} gives (-1)^(n-1) lambda',
        a pair psi_{-1/2} psi_{-r} gives (-1)^(r-1/2) on the odd top, every other fermion content gives 0."""
        f, b = self.states(2 * w)
        out = np.zeros((len(f), w + 1), dtype=np.int64)
        signs = np.array([(-1) ** (n - 1) for n in range(1, 65)])
        for k in range(len(f)):
            m, e = int(f[k]), 1
            if m:
                if not odd or m & 1 == 0 or bin(m).count("1") != 2:
                    continue
                e = (-1) ** ((m >> 1).bit_length())
            out[k, int(b[k].sum())] = e * int(np.prod(signs ** b[k])) % self.p
        return out


class Vacuum:
    """B_0' <= F_0 by words in T, W, Q through weight NV, with its invariant form G_w ((1, 1) = 1).  Checked: the dimensions are the exact
    ones, so the reduced basis modulo p is the reduction of a basis over Z_(p); G_w is non-singular modulo p."""

    def __init__(self, p, NV):
        if NV >= len(VAC_DIMS):
            raise ValueError("weights <= 15 only")
        self.p, self.NV = p, NV
        F0 = self.F = Fock(p, 0, 2 * NV + 6)
        self.B, self.piv, self.G = {0: np.ones((1, 1), np.int64)}, {0: [0]}, {0: np.ones((1, 1), np.int64)}
        for w in range(1, NV + 1):
            words, low = [], []
            for g, h in EVEN:
                for m in range(h, w + 1):
                    if len(self.B[w - m]):
                        words.append(self.B[w - m] @ F0.mode(g, h - 1 - m, 2 * (w - m)) % p)
                        low.append((g, h, m))
            if not words:
                self.B[w], self.piv[w], self.G[w] = np.zeros((0, F0.dim(2 * w)), np.int64), [], np.zeros((0, 0), np.int64)
            else:
                B, piv = rref(np.vstack(words), p)
                self.B[w], self.piv[w] = B, piv
                K = []
                for g, h, m in low:                                        # (g_(h-1-m) x, y) = (x, g_(h-1+m) y), h even
                    K.append(self.G[w - m] @ self.coords(B @ F0.mode(g, h - 1 + m, 2 * w) % p, w - m).T % p)
                G = solve(np.vstack([V[:, piv] for V in words]), np.vstack(K), p) if len(B) else np.zeros((0, 0), np.int64)
                assert np.array_equal(G, G.T) and rref(G, p)[0].shape[0] == len(B), "the form is not symmetric or singular modulo p"
                self.G[w] = G
            if len(self.B[w]) != VAC_DIMS[w]:
                raise ArithmeticError(f"dim B_0'_{w} = {len(self.B[w])} modulo {p}: a bad prime")

    def coords(self, V, w):
        """Coordinates of the rows of V in the basis of weight w (membership checked)."""
        C = V[:, self.piv[w]]
        assert np.array_equal(C @ self.B[w] % self.p, V), "a vector outside B_0'"
        return C

    def top_poly(self, w, odd=False):
        """The eigenvalue of o(u) on the top of momentum lambda', u in the basis of weight w: (dim B_w) x (powers of lambda')."""
        return self.B[w] @ self.F.zero_poly(w, odd) % self.p

    def top_y(self, w):
        """The same as polynomials in y = lambda'/2 - 15 lambda'^2/2: (dim B_w) x (powers of y), degree <= w/2.  That each is a polynomial in
        y is checked as an identity (successive division), so no interpolation is made."""
        p, P = self.p, self.top_poly(w).copy()
        a, b = red(F(1, 2), p), red(F(-15, 2), p)
        out = np.zeros((P.shape[0], w // 2 + 1), dtype=np.int64)
        for k in range(w // 2, -1, -1):                                  # subtract c y^k, c = the coefficient of lambda^(2k) / b^k
            yk = [comb(k, j) * pow(a, k - j, p) * pow(b, j, p) % p for j in range(k + 1)]       # y^k = sum_j yk[j] lambda^(k+j)
            c = P[:, 2 * k] * pow(b, -k, p) % p
            out[:, k] = c
            for j in range(k + 1):
                P[:, k + j] = (P[:, k + j] - c * yk[j]) % p
        assert not P.any(), "not a polynomial in y"
        return out


class Module(Fock):
    """F_x, x rational, with its contravariant form (|lambda>, |lambda>) = 1 on the integral levels <= LG.  Checked: the words in T, W, Q span
    every level l <= LG modulo p (hence over Q(lambda)), and the form is non-singular there modulo p, so F_x and L(x) agree through LG."""

    def __init__(self, p, x, L, LG=0, root=0):
        super().__init__(p, momentum(x, p, root), 2 * L + 2)
        self.x, self.L, self.LG = F(x), L, LG
        self.H = {0: np.ones((1, 1), np.int64)}
        for l in range(1, LG + 1):
            X, K = [], []
            for g, h in EVEN:
                for m in range(1, l + 1):                                # all states of level l - m: they are spanned by words
                    X.append(self.mode(g, h - 1 - m, 2 * (l - m)))
                    K.append(self.H[l - m] @ self.mode(g, h - 1 + m, 2 * l).T % p)
            H = solve(np.vstack(X), np.vstack(K), p)
            assert np.array_equal(H, H.T) and rref(H, p)[0].shape[0] == len(H), "the form is not symmetric or singular modulo p"
            self.H[l] = H


class Channel:
    """The Frenkel-Zhu relations on the part `parity` (0 even, 1 odd) of a Module, levels l + parity/2, l <= L, all terms in range.
    The relations independent of the externals are reduced once: `const` (reduced echelon basis), the quotient has the columns `free`; the
    left and right relations become rows on the quotient minus e_g times the class of u."""

    def __init__(self, M, L, parity=0, super_=False):
        p = self.p = M.p
        self.M, self.L, self.parity = M, L, parity
        self.levels = [2 * l + parity for l in range(L + 1)]
        self.off, n = {}, 0
        for s2 in self.levels:
            self.off[s2] = n
            n += M.dim(s2)
        self.n, top = n, self.levels[-1]

        def row(g, s2, terms):
            """sum coef g_(j) u over the states u of level s2 as rows; None when a term is above the truncation."""
            if any(s2 + H2[g] - 2 * (j + 1) > top for _, j in terms):
                return None
            R = np.zeros((M.dim(s2), n), dtype=np.int64)
            for cf, j in terms:
                A = M.mode(g, j, s2)
                if A is not None:
                    t = s2 + H2[g] - 2 * (j + 1)
                    R[:, self.off[t]:self.off[t] + A.shape[1]] += cf * A
            return R % p
        const, self.ext, self.super = [], [], super_
        for g, h in EVEN:
            for s2 in self.levels:
                for s in range(L + 2):
                    R = row(g, s2, [(comb(h, i), i - 2 - s) for i in range(h + 1)])
                    if R is None:
                        break
                    const.append(R)
                for side, terms in (("l", [(comb(h, i), i - 1) for i in range(h + 1)]), ("d", [(comb(h - 1, i), i) for i in range(h)])):
                    R = row(g, s2, terms)
                    if R is not None:
                        self.ext.append((side, g, s2, R))
        if super_:
            for s2 in range(1 - parity, top, 2):
                for s in range(L + 2):
                    R = row(GP, s2, [(comb(2, i), i - 1 - s) for i in range(3)])
                    if R is None:
                        break
                    const.append(R)
        self.rows = sum(len(R) for R in const) + sum(len(R) for *_, R in self.ext)
        self.const, self.piv = rref(np.vstack(const), p)
        self.free = [j for j in range(n) if j not in set(self.piv)]
        # the class of the state j in the quotient: the columns `free` of j reduced
        C = np.zeros((n, len(self.free)), dtype=np.int64)
        C[self.free, np.arange(len(self.free))] = 1
        C[self.piv] = (-self.const[:, self.free]) % p
        self.cls = C
        # rows of the quotient: A - e_g D (compressed by a row reduction of the pair (A | D) for each side and g)
        self.pencil = {}
        for side in "ld":
            for g, _ in EVEN:
                rr = [np.hstack([R @ C % p, C[self.off[s2]:self.off[s2] + M.dim(s2)]]) for sd, g_, s2, R in self.ext if sd == side and g_ == g]
                k = len(self.free)
                P = rref(np.vstack(rr), p)[0] if rr else np.zeros((0, 2 * k), np.int64)
                self.pencil[(side, g)] = (P[:, :k], P[:, k:])

    def matrix(self, el, er):
        """The relations on the quotient for the external eigenvalues el, er (triples of residues)."""
        out = []
        for side, e in (("l", el), ("d", [(a - b) % self.p for a, b in zip(el, er)])):
            for i, (g, _) in enumerate(EVEN):
                A, D = self.pencil[(side, g)]
                out.append((A - e[i] * D) % self.p)
        return np.vstack(out)

    def kernel(self, el, er):
        """A basis (rows) of the functionals on the whole truncated module."""
        return nullspace(self.matrix(el, er), self.p) @ self.cls.T % self.p

    def dim(self, el, er):
        return len(self.free) - rref(self.matrix(el, er), self.p)[0].shape[0]

    def functional(self, el, er):
        """The functional with value 1 on the top; the kernel must be a line on which the top does not vanish."""
        K = self.kernel(el, er)
        if len(K) != 1 or K[0, 0] == 0:
            raise ArithmeticError(f"the functionals form a space of dimension {len(K)}, value on the top {K[:, 0].tolist()}")
        return K[0] * pow(int(K[0, 0]), -1, self.p) % self.p

    def curve_functional(self, nodes=9):
        """The normalised functional theta_y between two tops v_y, for every y: an array (states) x (powers of y).  The entries are guessed
        by interpolation at `nodes` values of y and proved: relations(y) theta_y = 0 is checked as an identity of polynomials in y on all
        relations, and theta_y = 1 on the top.  So theta_y is a non-zero functional at every y of F_p (and the only one where dim = 1)."""
        p, xs = self.p, list(range(nodes))
        vals = np.array([self.functional(curve(y, p), curve(y, p))[self.free] for y in xs])
        N = np.zeros((len(self.free), nodes), dtype=np.int64)
        for j in range(len(self.free)):
            for k, c in enumerate(interpolate(xs, vals[:, j], p).coeffs()):
                N[j, k] = int(c)
        ok = not (self.pencil[("d", T)][0] @ N % p).any() and not (self.pencil[("d", W)][0] @ N % p).any() and not (
            self.pencil[("d", Q)][0] @ N % p).any()
        for i, (g, _) in enumerate(EVEN):
            A, D = self.pencil[("l", g)]
            e = [int(c) for c in interpolate(range(4), [curve(y, p)[i] for y in range(4)], p).coeffs()]          # degree <= 3 by formula
            R = np.zeros((A.shape[0], nodes + 3), dtype=np.int64)
            R[:, :nodes] = A @ N % p
            DN = D @ N % p
            for k, c in enumerate(e):
                R[:, k:k + nodes] = (R[:, k:k + nodes] - c * DN) % p
            ok = ok and not R.any()
        if not ok or self.free[0] != 0 or N[0].tolist() != [1] + [0] * (nodes - 1):
            raise ArithmeticError("theta_y is not a polynomial of this degree")
        return self.cls @ N % p

    def locus(self, y0=777):
        """Where the functionals between two tops v_y are more than a line.  A maximal minor D(y) of the relations on the columns other than
        the top, the rows chosen at y = y0 (the constant relations first, then T, W, Q), is a polynomial of degree at most the sum of the
        degrees of its rows in y (1, 2, 3 for T, W, Q); it is interpolated with that bound.  Away from its roots the dimension is 1 (theta_y
        exists), and it is computed at every root in F_p: so `dim_max` is the maximum over ALL y in F_p."""
        import flint
        p, k = self.p, len(self.free)

        def stack(y):
            e, rows, deg = curve(y, p), [], []
            for g, _ in EVEN:
                rows.append(self.pencil[("d", g)][0])
                deg += [0] * len(rows[-1])
            for i, (g, _) in enumerate(EVEN):
                A, D = self.pencil[("l", g)]
                rows.append((A - e[i] * D) % p)
                deg += [i + 1] * len(A)
            return np.vstack(rows)[:, 1:], deg
        A, deg = stack(y0)
        I = rref(A.T, p)[1]                                                  # noqa: E741
        if len(I) != k - 1:
            raise ArithmeticError("the functionals at y0 are not a line")
        bound = sum(deg[i] for i in I)
        ys = list(range(bound + 1))
        D = interpolate(ys, [int(flint.nmod_mat(k - 1, k - 1, [int(v) for v in stack(y)[0][I].ravel()], p).det()) for y in ys], p)
        assert int(D(y0)) != 0
        roots = sorted((int(r), int(m)) for r, m in D.roots()) if D.degree() > 0 else []
        dims = [self.dim(curve(r, p), curve(r, p)) for r, _ in roots]
        return {"unknowns": self.n, "rows": self.rows, "quotient": k, "degree_bound": bound, "degree": D.degree(),
                "minor": [int(c) for c in D.coeffs()], "roots": [r for r, _ in roots], "dims_at_roots": dims, "dim_max": max([1] + dims)}

    def level(self, th, s2):
        return th[self.off[s2]:self.off[s2] + self.M.dim(s2)]


def odd_tops(M, f, l, kappa):
    """The functional <G'_{-1/2}b| u |G'_{-1/2}b> on the states u of level l of M from f = <b| u |b>, {doubled level: values} (f on the levels
    <= l + 3 is needed), kappa = <b|G'_{1/2} G'_{-1/2}|b>:  <b|G'_(2) u G'_(1)|b> = kappa f(u) + sum_{j<=2, i<=1} C(2,j) f(G'_(i) G'_(j) u)."""
    s2, p = 2 * l, M.p
    out = kappa * f[s2] % p
    for j in range(3):
        A = M.mode(GP, j, s2)
        if A is None:
            continue
        t = s2 + 3 - 2 * j
        for i in range(2):
            B = M.mode(GP, i, t)
            if B is not None:
                out = (out + comb(2, j) * (A @ (B @ f[t + 3 - 2 * i] % p) % p)) % p
    return out


def kappa_odd(M):
    """<v|G'_{1/2} G'_{-1/2}|v> on the top of M: 45/4 y (5y + 2) (checked)."""
    k = int((M.mode(GP, 1, 0) @ M.mode(GP, 2, 1))[0, 0]) % M.p
    assert k == red(F(45, 4) * M.x * (5 * M.x + 2), M.p)
    return k


def vacuum_functional(V, lam, wmax):
    """{2w: the eigenvalues of o(u) on the top of momentum lam, for the states u of weight w of the vacuum Fock space}, w <= wmax."""
    p = V.p
    return {2 * w: V.F.zero_poly(w) @ np.array([pow(lam, i, p) for i in range(w + 1)], dtype=np.int64) % p for w in range(wmax + 1)}
