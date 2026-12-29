"""
No. 341, Section "The modules": at most twelve simple Neveu-Schwarz A-modules, so rank Rep(U) <= 12.  Computed modulo one prime p = 2096221
(one prime ideal of degree one of each of the fields Q(lambda) of F_10, F_{27/5}, F_{67/5}); deterministic, no random choice.

What is computed, and why a statement modulo p suffices.  All objects below are p-integral (structure constants of the model, the Frenkel-Zhu
relations, the forms of B_0' and of the Fock modules, non-singular modulo p on the levels used, the c = 7/10 blocks, tau_6), and so is y.

1. Functionals (`functionals`).  Dimensions of the spaces of Frenkel-Zhu functionals, as kernels of the whole truncated relation matrix
   (c341_fz.Channel): kernel dimensions can only grow modulo p, so `0` and `<= 1` hold over Q(lambda).
     - between two tops of the same type: 1 at EVERY residue y of F_p (a maximal minor D(y), its roots in F_p and the dimension at each of them),
       and at p1, p2;
     - between the curve top and the point top of the same weight (y = 1/10, 1/2), both orders, L(10) and L(27/5): 0;
     - on the odd part of L(27/5) between the two lines of a pair, both orders: at most 1, with a non-zero value on the lowest odd vector.
   theta_y (value 1 on the top) is a POLYNOMIAL in y modulo p of degree <= l/2 on level l, proved as an identity (Channel.curve_functional).
2. Line relations (`lines`).  On a line of label a and type t, o(tau) = mu; Zhu's o(e * e') = o(e) o(e') gives equations that are linear in
       X = (1, kappa', mu', nu', mu'^2),   kappa' = c(tau tau phi) o(phi_10), mu' = c(tau tau tau) mu, nu' = c(tau tau t_14) o(t_14)
   (tau, phi_10, t_14 of norm 1; mu'^2 = tau_6 mu^2; mu' = nu' = 0 for a = 0, where 3/5 x 0 does not contain 0):
       E1: tau * tau,  E2: tau * e8,  E4: tau' * tau,  E5: tau'' * tau,  E7: tau''' * tau,  Eo: x * x = o(x)^2 (= 0 on a line module),
   e8 = s' (x) (W_(1)b - (5 k/3) L_{-2}b), tau', tau'', tau''' the combinations of (L^A_{-1})^i L_{-1}^j tau below, x = s (x) G'_{-1/2}b.
   Their coefficients are polynomials in y over F_p (from the polynomials theta_y and the vacuum functionals, which are polynomials in y as an
   identity); at p1, p2 they are numbers.
3. The rank (`conclude`, everything recomputed by `check` from the stored coefficients).  A solution X over a field of characteristic 0 at a p-integral
   y (or at a point), divided by its coordinate of largest absolute value at a prime above p, reduces to a NON-ZERO vector Xbar of the kernel of
   the relations at the residue ybar, with Xbar_1 Xbar_5 = Xbar_3^2.  So
     - no such Xbar at ybar: no line there;            - kernel of dimension 1: at most one X, so at most one module of that type.
   mu' need not be p-integral for this.  The residues to be examined are the roots in F_p of the determinant of (E1, E2, E4, E5, E7) (a = 1/10,
   degree 12) and the common roots of the 2 x 2 minors (a = 0, degree 5).  The roots are simple, so over each residue ybar lies at most one y:
   let O be the local ring at a prime above p and A the localisation of O[y] at (its maximal ideal, y - ybar).  At ybar the functionals form a
   line on which the top is non-zero (item 1), so a maximal minor on the other columns is a unit of A, and solving these rows gives the
   functional with value 1 on the top over A; a functional at a p-integral y over ybar is a multiple of its value.  So the relations have
   coefficients in A, the determinant (each minor) vanishes at every y over ybar that carries a line, and two such y would give a double root.  For comparison with the paper the three
   eliminants in mu' are computed as well (the resultants, degrees 18, 18, 20, and for a = 0 the constant terms, degrees 8, 8); their common factor
   has one more, double, root: there the coefficient of kappa' in E4, by which the elimination multiplies, vanishes, and E1..E7 have no solution.
   Pairs: a line of label 0 and one of label 1/10 of the same h (compared modulo p) with o(x)^2 = P on both: the joint linear system in
   (1, kappa'_1, kappa'_2, mu', nu', mu'^2, P) has a kernel of dimension 1, so at most one module for each pair.

    compute(p) -> record;   check(record);   python -m voaclass.exotic.c341_modules [--out FILE]
"""
import time
from fractions import Fraction as F
from math import comb

import numpy as np

from . import c341_fz as fz
from .c341_fz import EVEN, T, W, red

P = 2096221
TAU6 = F(235465682816, 4334674875)                            # c(tau tau tau)^2 (stage crossing, exact)
YB = F(27, 5)
L10, L27, L67 = 8, 12, 8                                      # truncations of the channels
NV = 15
SYSTEMS = {"10": (8, 177, 337, 86, 8), "27/5": (10, 443, 1023, 141, 12)}      # L, unknowns, rows, quotient, degree of the minor
ROWS = ("E1", "E2", "E4", "E5", "E7", "Eo")
ROOTS = {"0": ["0", "2/35", "1/5", "3/7", "32/35"], "1/10": ["1/35", "4/35", "9/35", "2/5", "29/35", "3/5", "46/35"]}
DEGREES = {"1/10": [18, 18, 20], "0": [8, 8]}
SAME_WEIGHT = [("1/10", "p1"), ("p1", "1/10"), ("1/2", "p2"), ("p2", "1/2")]
PAIRS = [("1/5", "p1"), ("2/5", "p2")]                        # the types of the two lines of a pair (in either order of the labels)
LINES = ["(0,0)", "(0,2/35)", "(0,3/7)", "(0,32/35)", "(0,p1)", "(1/10,1/35)", "(1/10,4/35)", "(1/10,9/35)", "(1/10,p1)", "(1/10,p2)"]
PAIR_TYPES = ["{(0,1/5),(1/10,p1)}", "{(1/10,2/5),(0,p2)}"]      # the curve line first


# ------------------------------------------------------------------------------------------------ Virasoro blocks of c = 7/10
def virasoro_block(h, e1, e2, N, p):
    """sum over the level n <= N of L(7/10, h): gamma_1 G_n^{-1} gamma_2 with gamma_i(L_{-l1} L_{-l2} ... v) = prod (-1)^l ((l - 1) e_i + h + tail),
    the zero modes between two tops of weight e_i.  Modulo p; the Shapovalov forms have modulo p the ranks of the irreducible module (its exact
    character), and gamma_1, gamma_2 vanish on the null vectors, so the value is the reduction of the exact one."""
    from .c341 import _vir_char
    from .c341_universal import _partitions
    c12, hh, e1, e2 = red(F(7, 120), p), red(h, p), red(e1, p), red(e2, p)
    basis = [list(_partitions(n)) for n in range(N + 1)]
    pos = [{m: i for i, m in enumerate(b)} for b in basis]
    memo = {}

    def act(n, m):                                                        # L_n on the monomial m, any n != 0
        if (n, m) in memo:
            return memo[(n, m)]
        if n < 0 and (not m or -n >= m[0]):
            out = {(-n,) + m: 1}
        elif not m:
            out = {}
        else:
            k, rest, out = m[0], m[1:], {}
            for a, cf in act(n, rest).items():
                for b, cg in act(-k, a).items():
                    out[b] = (out.get(b, 0) + cf * cg) % p
            if n == k:
                out[rest] = (out.get(rest, 0) + 2 * n * (hh + sum(rest)) + c12 * (n ** 3 - n)) % p
            else:
                for a, cf in act(n - k, rest).items():
                    out[a] = (out.get(a, 0) + (n + k) * cf) % p
        memo[(n, m)] = out
        return out
    low = {}

    def lower(k, n):                                                      # rows = images of the monomials of level n under L_k
        if (k, n) not in low:
            M = np.zeros((len(basis[n]), len(basis[n - k])), dtype=np.int64)
            if k <= 2:
                for i, m in enumerate(basis[n]):
                    for a, cf in act(k, m).items():
                        M[i, pos[n - k][a]] = cf
            else:                                                         # (k - 2) L_k = [L_{k-1}, L_1]
                M = (lower(1, n) @ lower(k - 1, n - 1) - lower(k - 1, n) @ lower(1, n - k + 1)) % p * pow(k - 2, -1, p) % p
            low[(k, n)] = M
        return low[(k, n)]
    G, out, dims = {0: np.ones((1, 1), np.int64)}, [], _vir_char(F(h), N)
    for n in range(N + 1):
        if n:
            G[n] = np.vstack([lower(m[0], n) @ G[n - m[0]][pos[n - m[0]][m[1:]]] % p for m in basis[n]])
        assert np.array_equal(G[n], G[n].T)
        g = []
        for e in (e1, e2):
            row = []
            for m in basis[n]:
                t, tail = 1, sum(m)
                for l in m:                                               # noqa: E741
                    tail -= l
                    t = t * (-1) ** l * ((l - 1) * e + hh + tail) % p
                row.append(t)
            g.append(np.array(row, dtype=np.int64))
        R, piv = fz.rref(np.hstack([G[n], g[1].reshape(-1, 1), g[0].reshape(-1, 1)]), p)
        d = len(basis[n])
        if len(piv) != dims[n] or (piv and piv[-1] >= d):
            raise ArithmeticError(f"level {n}: rank {len(piv)} modulo p, dim L(7/10, {h})_{n} = {dims[n]}, or a forbidden fusion")
        out.append(int(g[0][piv] @ R[:, d] % p))
    return out


# ------------------------------------------------------------------------------------------------ the functionals on tops of type 27/5
class Data:
    """The tau side: the functionals between tops v_b, b = L(27/5), on B_0', F_10, F_{27/5}, F_{67/5}, and those derived from them:
    te(u) = <e|u|b>, e = W_(1)b - c53 L_{-2}b (quasi-primary: checked), and oo(u) = <G'_{-1/2}b| u |G'_{-1/2}b>."""

    def __init__(self, p=P, log=None):
        say = log or (lambda *a: None)
        self.p = p
        self.tau6inv = pow(red(TAU6, p), -1, p)
        eb = fz.curve(YB, p)
        self.V = V = fz.Vacuum(p, NV)
        say("vacuum done")
        M27 = fz.Module(p, YB, L27, 9)
        k = fz.kappa_odd(M27)
        wb, tb = M27.mode(W, 2, 0)[0], M27.mode(T, 0, 0)[0]                               # W_(2)b = kb L_{-1}b
        kb = int(wb[0]) * pow(int(tb[0]), -1, p) % p
        assert np.array_equal(wb, kb * tb % p)
        self.c53 = 5 * kb * pow(3, -1, p) % p
        self.e8 = (M27.mode(W, 1, 0)[0] - self.c53 * M27.mode(T, -1, 0)[0]) % p
        assert self.e8.any() and not (self.e8 @ M27.mode(T, 2, 4) % p).any()
        self.C27 = fz.Channel(M27, L27)
        self.M27, self.M10 = M27, fz.Module(p, F(10), L10, 5)
        self.C10 = fz.Channel(self.M10, L10)
        say("channels done")
        self.b = {}
        for name, C, top in (("10", self.C10, 5), ("27/5", self.C27, 9)):
            th = C.functional(eb, eb)
            f = {2 * l: C.level(th, 2 * l) for l in range(C.L + 1)}                       # noqa: B023
            self.b[name] = {"tt": {l: f[2 * l] for l in range(top + 1)}, "te": {l: self.tilde(C.M, f, l) for l in range(top + 1)},
                            "oo": {l: fz.odd_tops(C.M, f, l, k) for l in range({"10": 2, "27/5": 6}[name] + 1)}}
        M67 = fz.Module(p, F(67, 5), L67, 0)
        C67 = fz.Channel(M67, L67)
        th = C67.functional(eb, eb)
        self.f2 = int(self.tilde(M67, {2 * l: C67.level(th, 2 * l) for l in range(L67 + 1)}, 0)[0])
        fv = fz.vacuum_functional(V, M27.lam, NV + 2)
        self.b["vac"] = {"tt": {w: V.B[w] @ fv[2 * w] % p for w in range(NV + 1)},
                         "te": {w: V.B[w] @ self.tilde(V.F, fv, w) % p for w in range(NV)},
                         "oo": {w: V.B[w] @ fz.odd_tops(V.F, fv, w, k) % p for w in range(13)}}
        # u -> H^{-1} (functional of the tau side), as columns to be paired with the functional of the other side
        H = {"10": self.M10.H, "27/5": M27.H, "vac": V.G}
        self.dual = {n: {k_: {l: (fz.solve(H[n][l], v.reshape(-1, 1), p)[:, 0] if len(v) else v) for l, v in s.items()} for k_, s in d.items()}
                     for n, d in self.b.items()}
        say("tau side done")

    def tilde(self, M, f, l):
        """sum_j C(5,j) f(W_(j)u) - c53 sum_j C(3,j) f(T_(j)u) on the states of level l (<b|W_(5) and <b|T_(3) moved across o(u))."""
        out = np.zeros(M.dim(2 * l), dtype=np.int64)
        for g, top, cf in ((W, 5, 1), (T, 3, -self.c53)):
            for j in range(top + 1):
                A = M.mode(g, j, 2 * l)
                if A is not None:
                    out = (out + cf * (comb(top, j) * (A @ f[2 * l + fz.H2[g] - 2 * (j + 1)] % self.p))) % self.p
        return out

    def series(self, side):
        """The three families of series sum_u theta(u) H^{-1} (tau side) for the functionals `side` = {"vac", "10", "27/5"}: {level: array (dim) x k}
        (k = powers of y, or 1), as {channel: {kind: {level: array k}}}, and rho = theta(e8)."""
        out = {n: {k: {l: (v @ side[n][l] % self.p) for l, v in s.items()} for k, s in self.dual[n].items()} for n in ("vac", "10", "27/5")}
        return out, self.e8 @ side["27/5"][2] % self.p

    def curve_side(self):
        N10, N27 = self.C10.curve_functional(), self.C27.curve_functional()
        return {"vac": {w: self.V.top_y(w) for w in range(NV + 1)}, "10": {l: self.C10.level(N10, 2 * l) for l in range(6)},
                "27/5": {l: self.C27.level(N27, 2 * l) for l in range(10)}}

    def point_side(self, t):
        p, e = self.p, fz.external(t, self.p)
        lam = red(fz.POINTS[t][1], p)
        out = {"vac": {w: (self.V.top_poly(w, odd=True) @ np.array([pow(lam, i, p) for i in range(w + 1)], dtype=np.int64) % p).reshape(-1, 1)
                       for w in range(NV + 1)}}
        for g, i in EVEN:                                                 # o(T), o(W), o(Q) by Wick's theorem against the zero modes
            v = self.V.F.mode(g, -1, 0)
            assert int(self.V.coords(v, i)[0] @ out["vac"][i][:, 0] % p) == e[g]
        for n, C, top in (("10", self.C10, 5), ("27/5", self.C27, 9)):
            th = C.functional(e, e)
            out[n] = {l: C.level(th, 2 * l).reshape(-1, 1) for l in range(top + 1)}
        return out


# ------------------------------------------------------------------------------------------------ the relations
def relations(D, blocks, S, rho):
    """The rows E1, E2, E4, E5, E7, Eo in the unknowns (1, kappa', mu', nu', mu'^2), each entry a polynomial (list, low to high).
    blocks = (T0, T1, S0, S1): the c = 7/10 blocks of the channels 0 and 3/5 between (3/5, 3/5) resp. (1/10, 1/10) and (a, a)."""
    p = D.p
    f = lambda x: red(F(x), p)                                                                         # noqa: E731
    T0, T1, S0, S1 = blocks
    npw = 1 + NV // 2 + 2

    def pad(v):
        v = np.atleast_1d(v)
        assert not v[npw:].any()
        return np.concatenate([v[:npw], np.zeros(max(0, npw - len(v)), np.int64)])

    def comp(kind, w, B0, B1, fac):
        """o of the component of weight w on the line, without the couplings: ((-1)^w sum_n fac(h_A + n) block[n] series[w - off - n]) for the
        channels 0 x B_0', 0 x F_10, 3/5 x F_{27/5}; fac = the factor of the derivatives on the A-weight."""
        out = []
        for ch, off, B, h in (("vac", 0, B0, F(0)), ("10", 10, B0, F(0)), ("27/5", 6, B1, F(3, 5))):
            acc = np.zeros(npw, dtype=np.int64)
            for n in range(w - off + 1):
                cf = B[n] * f(fac(h + n, w)) % p
                if cf:
                    acc = (acc + cf * pad(S[ch][kind][w - off - n])) % p
            out.append((-1) ** w * acc % p)
        return out

    def zhu(kind, wt1, wt2, B0, B1, fac=lambda h, w: F(1)):
        """o(e * e') = sum_i C(wt e, i) o(e_(i-1) e'), weights wt e + wt e' - i."""
        out = [np.zeros(npw, dtype=np.int64) for _ in range(3)]
        for i in range(wt1 + 1):
            c = comp(kind, wt1 + wt2 - i, B0, B1, fac)
            out = [(a + comb(wt1, i) * b) % p for a, b in zip(out, c)]
        return out
    # on tau_(n)tau of A-weight h and weight w, L^A_{-1} on the first factor is h - 6/5, L_{-1} is w - 12 (exponents of z)
    a = lambda h: h - F(6, 5)                                                                          # noqa: E731
    fac4 = lambda h, w: a(h) - F(w - 12, 10)                                                           # noqa: E731
    fac5 = lambda h, w: a(h) * (a(h) - 1) - F(11, 35) * (w - 13) * a(h) + F(33, 2275) * (w - 12) * (w - 13)           # noqa: E731
    fac7 = lambda h, w: (a(h) * (a(h) - 1) * (a(h) - 2) - F(3, 5) * (w - 14) * a(h) * (a(h) - 1)       # noqa: E731
                         + F(11, 125) * (w - 13) * (w - 14) * a(h) - F(11, 4375) * (w - 12) * (w - 13) * (w - 14))
    # and on o(tau) (L^A_{-1} -> -3/5, -3/5 - 1, ...; L_{-1} -> -(weight)): 0, 81/325, 0
    q = F(-3, 5)
    c4, c5 = q + F(6, 10), q * (q - 1) - F(11, 35) * -7 * q + F(33, 2275) * 42
    c7 = q * (q - 1) * (q - 2) - F(3, 5) * -8 * q * (q - 1) + F(11, 125) * 56 * q - F(11, 4375) * -336
    assert (c4, c5, c7) == (0, F(81, 325), 0)
    ti = D.tau6inv
    one = lambda x: pad(np.array([x % p], dtype=np.int64))                                             # noqa: E731
    # the channel M_14 = 3/5 x F_{67/5} (weights 14, 15; its form on level 1 is h/2 = 67/10 of the top squared)
    t67 = 0 if T1 is None else 1
    f5 = f(fac5(F(3, 5), 14)) * t67
    f7 = 0 if T1 is None else (9 * f(fac7(F(3, 5), 14)) * T1[0] - f(fac7(F(3, 5), 15)) * T1[0] * f(F(67, 10)) - f(fac7(F(8, 5), 15)) * T1[1]) % p
    B1, C1 = T1 or [0] * (NV + 1), S1 or [0] * (NV + 1)
    zero = one(0)
    rows = {}
    rows["E1"] = zhu("tt", 6, 6, T0, B1) + [zero, one(-ti)]
    rows["E2"] = zhu("te", 6, 8, T0, B1) + [one(D.f2 * t67), pad(-ti * rho % p)]
    rows["E4"] = zhu("tt", 7, 6, T0, B1, fac4) + [zero, one(-ti * f(c4))]
    rows["E5"] = zhu("tt", 8, 6, T0, B1, fac5) + [one(f5), one(-ti * f(c5))]
    rows["E7"] = zhu("tt", 9, 6, T0, B1, fac7) + [one(f7), one(-ti * f(c7))]
    v, n, m = zhu("oo", 6, 6, S0, C1)
    rows["Eo"] = [v, n, -m % p, zero, zero]                               # the label factor of SM(3,5): (3h - 1/2)/(2h) = -1, h = 1/10
    return {k: [trim(x) for x in r] for k, r in rows.items()}


def trim(v):
    v = [int(x) for x in v]
    while len(v) > 1 and v[-1] == 0:
        v.pop()
    return v


# ------------------------------------------------------------------------------------------------ the conclusion (from the stored coefficients)
def _pol(c, p):
    import flint
    return flint.nmod_poly([int(x) % p for x in c], p)


def eliminants(R, p, label):
    """Label 1/10: three quadratics in mu' (kappa' eliminated with E4, nu' from (E2, E5) and (E5, E7)) and their pairwise resultants.
    Label 0 (mu' = nu' = 0): the 2 x 2 minors of (E1, E2, E4, E5, E7) in (1, kappa')."""
    X = {k: [_pol(c, p) for c in R[k]] for k in ROWS}
    if label == "0":
        r = [X[k] for k in ROWS[:5]]
        return [r[i][0] * r[j][1] - r[i][1] * r[j][0] for i in range(5) for j in range(i)]
    e4 = X["E4"]
    nu = lambda a, b: [x * b[3] - y * a[3] for x, y in zip(a, b)]                                      # noqa: E731
    quad = lambda r: [r[0] * e4[1] - r[1] * e4[0], r[2] * e4[1] - r[1] * e4[2], r[4] * e4[1]]          # noqa: E731
    qs = [quad(X["E1"]), quad(nu(X["E2"], X["E5"])), quad(nu(X["E5"], X["E7"]))]

    def res(a, b):
        t1, t2, t3 = a[2] * b[0] - a[0] * b[2], a[2] * b[1] - a[1] * b[2], a[1] * b[0] - a[0] * b[1]
        return t1 * t1 - t2 * t3
    return [res(qs[0], qs[1]), res(qs[0], qs[2]), res(qs[1], qs[2])]


def determinant(M):
    """The determinant of a square matrix of polynomials (Laplace expansion)."""
    if len(M) == 1:
        return M[0][0]
    d = None
    for j, x in enumerate(M[0]):
        t = x * determinant([r[:j] + r[j + 1:] for r in M[1:]])
        t = t if j % 2 == 0 else -t
        d = t if d is None else d + t
    return d


def gcd_all(ps):
    g = None
    for q in ps:
        if q.degree() >= 0:
            g = q if g is None else g.gcd(q)
    return g


def value(R, y, p, label, rows=ROWS):
    """The matrix of the relations at the residue y, in (1, kappa', mu', nu', mu'^2), or (1, kappa') for label 0."""
    M = np.array([[int(_pol(c, p)(int(y))) for c in R[k]] for k in rows], dtype=np.int64)
    return M[:, :2] if label == "0" else M


def solutions(M, p):
    """The kernel K of M and the number of points of P(K), over the algebraic closure, on the conic X_1 X_5 = X_3^2 (label 1/10): None = infinitely
    many; for label 0 (two unknowns) there is no conic."""
    import flint
    K = fz.nullspace(M, p)
    if len(K) == 0:
        return K, 0
    if M.shape[1] == 2:
        return K, (1 if len(K) == 1 else None)
    q = lambda u, v: int(u[0] * v[4] + v[0] * u[4] - 2 * u[2] * v[2]) % p                               # noqa: E731
    if len(K) == 1:
        return K, int(q(K[0], K[0]) == 0)
    if len(K) == 2:
        A, B, C = q(K[0], K[0]), 2 * q(K[0], K[1]) % p, q(K[1], K[1])                                    # A s^2 + B s t + C t^2
        if A == B == C == 0:
            return K, None
        return K, 1 if (B * B - 4 * A * C) % p == 0 else 2
    return K, None


def conclude(rel, points, p):
    """Everything of the paragraph "The rank" from the coefficients: the residues, the eliminants, the lines, the pairs."""
    out = {"residues": {}, "eliminant_degrees": {}, "eliminant_common_factor": {}, "lines": {}, "pairs": {}}
    cand = {}                                                              # label -> [(name, residue of h, relations, y)]
    for lab, a in (("0", F(0)), ("1/10", F(1, 10))):
        names = {red(F(y), p): y for y in ROOTS[lab]}
        show = lambda g: {"degree": g.degree(),                                                         # noqa: E731
                          "roots": sorted([names.get(int(r), f"residue {int(r)}"), int(m)] for r, m in g.roots())}     # noqa: B023
        E = eliminants(rel[lab], p, lab)
        X = {k: [_pol(c, p) for c in rel[lab][k]] for k in ROWS}
        if lab == "0":
            m = lambda i, j: X[i][0] * X[j][1] - X[i][1] * X[j][0]                                      # noqa: E731, B023
            assert m("E1", "E4").degree() < 0                             # E1 and E4 are proportional for label 0
            out["eliminant_degrees"][lab] = [m(k, "E4").degree() for k in ("E5", "E7")]
            D = gcd_all(E)
        else:
            out["eliminant_degrees"][lab] = [x.degree() for x in E]
            D = determinant([X[k] for k in ROWS[:5]])
        out["residues"][lab] = show(D)
        out["eliminant_common_factor"][lab] = show(gcd_all(E))
        extra = {int(r) for r, _ in gcd_all(E).roots()} - {int(r) for r, _ in D.roots()}
        out["eliminant_common_factor"][lab]["not_a_solution"] = sorted(
            [f"residue {r}", len(fz.nullspace(value(rel[lab], r, p, lab, ROWS[:5]), p)), int(X["E4"][1](r))] for r in extra)
        cand[lab] = [(names.get(int(r), f"residue {int(r)}"), (int(r) + red(a, p)) % p, rel[lab], int(r)) for r, _ in D.roots()]
        cand[lab] += [(t, red(a + fz.POINTS[t][0], p), points[t][lab], 0) for t in ("p1", "p2")]
        for name, h, R, y in sorted(cand[lab], key=lambda c: c[0]):
            Kt, nt = solutions(value(R, y, p, lab, ROWS[:5]), p)
            K, n = solutions(value(R, y, p, lab), p)
            out["lines"][f"({lab},{name})"] = {
                "kernel_tau": len(Kt), "solutions_tau": nt, "kernel": len(K), "solutions": n,
                "vector": [int(v) * pow(int(K[0][0]), -1, p) % p for v in K[0]] if len(K) == 1 and K[0][0] else None}
    for n0, h0, R0, y0 in cand["0"]:
        for n1, h1, R1, y1 in cand["1/10"]:
            if h0 != h1 or 0 in (out["lines"][f"(0,{n0})"]["solutions_tau"], out["lines"][f"(1/10,{n1})"]["solutions_tau"]):
                continue
            M = np.zeros((12, 7), dtype=np.int64)                          # (1, kappa'_1, kappa'_2, mu', nu', mu'^2, P)
            M[:6, :2] = value(R0, y0, p, "0")
            M[6:, [0, 2, 3, 4, 5]] = value(R1, y1, p, "1/10")
            M[5, 6] = M[11, 6] = p - 1
            K = fz.nullspace(M, p)
            ab = [f"(0,{n0})", f"(1/10,{n1})"]
            out["pairs"]["{" + ",".join(ab if n0 not in fz.POINTS else ab[::-1]) + "}"] = {
                "kernel": len(K), "vector": [int(v) * pow(int(K[0][0]), -1, p) % p for v in K[0]] if len(K) == 1 and K[0][0] else None}
    good = [k for k, v in out["lines"].items() if v["solutions"] != 0]
    out["lowest_types"] = sorted(good) + sorted(out["pairs"])
    simple = all(m == 1 for v in out["residues"].values() for _, m in v["roots"])
    unique = all(out["lines"][k]["kernel"] == 1 for k in good) and all(v["kernel"] == 1 for v in out["pairs"].values())
    out["rank_bound"] = len(out["lowest_types"]) if simple and unique else None
    return out


# ------------------------------------------------------------------------------------------------ the functional spaces
def _lex_states(M, s2):
    """The states of level s2 ordered by the fermion weight, then lexicographically (used only by whole_minor)."""
    f, b = M.states(s2)

    def key(i):
        fer = [2 * k + 1 for k in range(64) if int(f[i]) >> k & 1]
        return sum(fer), fer, [(n + 1, int(c)) for n, c in enumerate(b[i]) if c]
    return sorted(range(len(f)), key=key)


def whole_minor(x, L, p, root=0, y0=777):
    """The maximal minor in the form in which the paper quotes it: all left and right relations of B_0' (not their differences) with all terms of
    level <= L, on all the states; the first independent rows and columns at y = y0 in the order (T, W, Q; level; relation), states in the
    order of _lex_states.  Returns its rank, degree and monic coefficients.  The minor depends on this choice and is not used in the argument
    (Channel.locus is): its roots are not zeros of a rank."""
    import flint
    M = fz.Module(p, x, L, 0, root)
    ordr = [_lex_states(M, 2 * l) for l in range(L + 1)]                   # noqa: E741
    off = np.concatenate([[0], np.cumsum([len(o) for o in ordr])]).astype(int)
    blocks = []

    def rel(g, l, terms):                                                  # noqa: E741
        if any(l + fz.H2[g] // 2 - 1 - j > L for _, j in terms):
            return None
        R = np.zeros((len(ordr[l]), off[-1]), dtype=np.int64)
        for cf, j in terms:
            A, t = M.mode(g, j, 2 * l), l + fz.H2[g] // 2 - 1 - j
            if A is not None:
                R[:, off[t]:off[t + 1]] += cf * A[np.ix_(ordr[l], ordr[t])]
        return R % p
    for i, (g, h) in enumerate(EVEN):
        for l in range(L + 1):                                             # noqa: E741
            for s in range(L + 1):
                R = rel(g, l, [(comb(h, k), k - 2 - s) for k in range(h + 1)])
                if R is None:
                    break
                blocks.append((R, None, l))
            for e in (h, h - 1):
                R = rel(g, l, [(comb(e, k), k - 1) for k in range(e + 1)])
                if R is not None:
                    blocks.append((R, i, l))
    R0 = np.vstack([b[0] for b in blocks])
    diag, r0 = [], 0
    for R, i, l in blocks:                                                 # noqa: E741
        if i is not None:
            diag += [(r0 + k, off[l] + k, i) for k in range(len(R))]
        r0 += len(R)
    diag = np.array(diag)

    def at(y):
        R, e = R0.copy(), np.array(fz.curve(y, p))
        R[diag[:, 0], diag[:, 1]] = (R[diag[:, 0], diag[:, 1]] - e[diag[:, 2]]) % p
        return R
    A = at(y0)
    I = fz.rref(A.T, p)[1]                                                 # noqa: E741
    J = fz.rref(A[I], p)[1]
    deg = {int(r): int(i) + 1 for r, _, i in diag}
    const, var = [i for i in I if i not in deg], [i for i in I if i in deg]
    bound = sum(deg[i] for i in var)                                       # a priori degree
    # the constant rows are eliminated once: the minor is a constant times the determinant of the Schur complement
    C, pc = fz.rref(R0[np.ix_(const, J)], p)
    q = [j for j in range(len(J)) if j not in set(pc)]

    def minor(y):
        A = at(y)[np.ix_(var, J)]
        S = (A[:, q] - A[:, pc] @ C[:, q]) % p
        return int(flint.nmod_mat(len(q), len(q), [int(v) for v in S.ravel()], p).det())
    ys = list(range(bound + 1))
    D = fz.interpolate(ys, [minor(y) for y in ys], p)
    c = [int(v) for v in D.coeffs()]
    return {"rank": len(I), "degree_bound": bound, "degree": D.degree(), "monic": [v * pow(c[-1], -1, p) % p for v in c],
            "roots": sorted(int(r) for r, _ in D.roots())}


def functional_dims(D):
    """Item 1 of the module docstring."""
    p, out = D.p, {"equal_types": {}, "same_weight": {}, "pairs": {}, "whole_matrix": {}}
    C27 = fz.Channel(D.M27, 10)
    for name, C in (("10", D.C10), ("27/5", C27)):
        r = C.locus()
        r["L"] = C.L
        r["points"] = {t: C.dim(fz.external(t, p), fz.external(t, p)) for t in ("p1", "p2")}
        out["equal_types"][name] = r
        for a, b in SAME_WEIGHT:
            out["same_weight"][f"{name}: ({a}, {b})"] = C.dim(fz.external(a, p), fz.external(b, p))
        out["whole_matrix"][name] = whole_minor(C.M.x, C.L, p, root={"10": 1, "27/5": 0}[name])
    O = fz.Channel(D.M27, 10, parity=1)                                    # noqa: E741
    for a, b in PAIRS:
        for s, t in ((a, b), (b, a)):
            K = O.kernel(fz.external(s, p), fz.external(t, p))
            out["pairs"][f"27/5 odd: ({s}, {t})"] = {"dim": len(K), "lowest_value_nonzero": bool(len(K) == 1 and K[0, 0])}
    return out


def compute(p=P, log=None, functionals=True):
    t0 = time.time()
    say = (lambda *a: log(f"[{time.time() - t0:6.1f}s]", *a)) if log else (lambda *a: None)
    D = Data(p, log=say)
    rec = {"source": "computed", "p": p, "tau6": str(TAU6), "truncations": {"10": L10, "27/5": L27, "67/5": L67, "vacuum": NV}}
    if functionals:
        rec["functionals"] = functional_dims(D)
        say("functional spaces done")
    blocks = {}
    for lab, a in (("0", F(0)), ("1/10", F(1, 10))):
        B = [virasoro_block(F(0), e, a, NV, p) for e in (F(3, 5), F(1, 10))]
        C = [virasoro_block(F(3, 5), e, a, NV, p) if a else None for e in (F(3, 5), F(1, 10))]
        blocks[lab] = (B[0], C[0], B[1], C[1])
    S, rho = D.series(D.curve_side())
    rec["relations"] = {lab: relations(D, blocks[lab], S, rho) for lab in blocks}
    rec["points"] = {}
    for t in ("p1", "p2"):
        S, rho = D.series(D.point_side(t))
        rec["points"][t] = {lab: relations(D, blocks[lab], S, rho) for lab in blocks}
    say("relations done")
    rec["conclusion"] = conclude(rec["relations"], rec["points"], p)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def summary(r):
    """The record in the shape of the converted record modules.json (c341.check_modules applies to it)."""
    c = r["conclusion"]
    return {"source": "computed", "p": r["p"], "line_relation_degrees": {f"label {k}": v for k, v in c["eliminant_degrees"].items()},
            "common_factor_roots": {f"label {k}": [y for y in ROOTS[k] if [y, 1] in v["roots"]] for k, v in c["residues"].items()},
            "lowest_types": c["lowest_types"], "rank_bound": c["rank_bound"]}


def check(r):
    """The functional spaces against the statements of item 1, the shape of the coefficients (their constant entries included), and the whole
    conclusion recomputed from the coefficients."""
    p = r["p"]
    assert p == P and r["source"] == "computed" and r["tau6"] == str(TAU6)
    assert r["truncations"] == {"10": L10, "27/5": L27, "67/5": L67, "vacuum": NV}
    f = r["functionals"]
    assert set(f["equal_types"]) == {"10", "27/5"}
    for name, v in f["equal_types"].items():
        D = _pol(v["minor"], p)
        assert (v["L"], v["unknowns"], v["rows"], v["quotient"], v["degree"]) == SYSTEMS[name], name
        assert 0 <= D.degree() == v["degree"] <= v["degree_bound"] and v["points"] == {"p1": 1, "p2": 1}, name
        roots = sorted(int(x) for x, _ in D.roots()) if D.degree() else []
        assert v["roots"] == roots and v["dims_at_roots"] == [1] * len(roots) and v["dim_max"] == 1, name
    assert f["same_weight"] == {f"{n}: ({a}, {b})": 0 for n in ("10", "27/5") for a, b in SAME_WEIGHT}
    assert f["pairs"] == {f"27/5 odd: ({s}, {t})": {"dim": 1, "lowest_value_nonzero": True} for a, b in PAIRS for s, t in ((a, b), (b, a))}
    assert {k: (v["rank"], v["degree"]) for k, v in f["whole_matrix"].items()} == {"10": (173, 8), "27/5": (439, 10)}
    ti = p - pow(red(TAU6, p), -1, p)
    assert set(r["relations"]) == {"0", "1/10"} and set(r["points"]) == {"p1", "p2"}
    for lab in ("0", "1/10"):
        for point, R in [(False, r["relations"][lab])] + [(True, r["points"][t][lab]) for t in ("p1", "p2")]:
            assert set(R) == set(ROWS) and all(len(v) == 5 for v in R.values())
            for k, row in R.items():
                assert all(c and all(isinstance(x, int) and 0 <= x < p for x in c) and len(c) <= (1 if point else NV // 2 + 1) for c in row), (lab, k)
            assert [R[k][3] for k in ("E1", "E4", "Eo")] == [[0]] * 3 and R["Eo"][4] == [0]
            assert (R["E1"][4], R["E4"][4], R["E5"][4], R["E7"][4]) == ([ti], [0], [ti * red(F(81, 325), p) % p], [0])
            if lab == "0":
                assert all(R[k][j] == [0] for k in ROWS for j in (2, 3))
    c = conclude(r["relations"], r["points"], p)
    assert c == r["conclusion"], "the conclusion does not follow from the coefficients"
    assert c["eliminant_degrees"] == DEGREES
    for lab in ("0", "1/10"):
        assert c["residues"][lab]["roots"] == sorted([y, 1] for y in ROOTS[lab]), lab
    assert c["residues"]["1/10"]["degree"] == 12 and c["residues"]["0"]["degree"] == 5
    extra = c["eliminant_common_factor"]
    assert extra["0"]["not_a_solution"] == [] and extra["1/10"]["degree"] == 9
    assert [e[1:] for e in extra["1/10"]["not_a_solution"]] == [[0, 0]]
    assert c["lowest_types"] == LINES + PAIR_TYPES and c["rank_bound"] == 12
    assert all(v["kernel"] == 1 and v["vector"] and v["vector"][-1] for v in c["pairs"].values())          # P != 0: x exchanges the two lines
    return True


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="No. 341: the lowest types of the simple Neveu-Schwarz A-modules (rank Rep(U) <= 12)")
    ap.add_argument("--out")
    a = ap.parse_args()
    rec = compute(log=print)
    print(json.dumps(rec["conclusion"], indent=1))
    print("ok" if check(rec) else "FAIL")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rec, fh, indent=1)
