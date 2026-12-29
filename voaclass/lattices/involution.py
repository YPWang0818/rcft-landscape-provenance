"""Z_2-orbifolds V_L^g of a lattice vertex operator algebra by a lifted lattice involution times an inner automorphism.

L is an even lattice of rank r with Gram matrix G in a basis e_i, g0 an involution of L (an integer matrix acting on
coordinate columns, g0^T G g0 = G), N = L cap ker(g0 - 1) the fixed lattice (rank k), M = L cap ker(g0 + 1) (rank
m = r - k), and beta a vector of N (x) Q.  The automorphism is

    g = exp(2 pi i beta(0)) g0^,      g0^ the standard lift of g0 (g0^ e^x = e^x for x in N).

Since g0^ squares to (-1)^<x, g0 x> on e^x, g has order 2 exactly when 2 <beta, x> + <x, g0 x>/2 is an integer for
every x in L; the condition is linear in x and is checked on the basis.

Untwisted sector.  A coset lambda + L of L^*/L is g-stable when g0 lambda = lambda mod L.  A pair {lambda, g0 lambda}
of unstable cosets gives one module with character Z_lambda = theta_{lambda+L} / eta^r; a stable coset gives the two
eigenspaces of g on V_{lambda+L}, with characters (Z_lambda +- Z_lambda(1, g)) / 2, where the trace of g is supported
on the vectors of lambda + L fixed by g0:

    Z_lambda(1, g) = sum over x in (lambda + L) cap N_R of e(x) q^(<x, x>/2)
                     * q^(-r/24) prod_j (1 + q^j)^(-m) (1 - q^j)^(-k),       e(x) = exp(2 pi i <beta, x - mu>) = +-1.

The fixed vectors of lambda + L form a coset mu + N, or there are none (the two eigenspaces then have equal
characters).  The sign of Z_lambda(1, g) depends on the lift of g to the module, i.e. on the choice of mu; it only
exchanges the two eigenspaces.

Twisted sector.  Poisson summation on N turns Z_0(1, g)(-1/tau) into

    (2^(m/2) / sqrt(det N)) * sum over kappa in (N^* + beta) / pi_N(L) of Theta_kappa
        * q^(m/16 - r/24) prod_j (1 - q^(j - 1/2))^(-m) (1 - q^j)^(-k),     Theta_kappa = sum_{nu in kappa} q^(<nu, nu>/2),

with pi_N the orthogonal projection to N (x) Q (pi_N(L) is the dual of L^* cap N_R, and pi_N(L^*) = N^*).  By the
modular invariance of trace functions (Dong-Li-Mason) this function is sum_T S_{0,T} Z_T over the irreducible g-twisted
V_L-modules T, whose number is the number s of g-stable cosets.  A twisted module is a twisted Fock space times the
span of one class kappa times a finite-dimensional space of ground states (Lepowsky; Bakalov-Kac), so
Z_T = d_T Theta_kappa(T) * (the oscillator product above).  The twisted modules are the non-trivial component of a
Z_2-crossed extension of the pointed category Rep V_L, an invertible bimodule category over it; hence the simple
currents V_{lambda+L} permute them transitively, shifting kappa by pi_N(lambda).  So the twisted modules share one
quantum dimension, sqrt(det L / s), and one d_T = d, each of the c = |N^* / pi_N(L)| classes kappa carries s/c of
them, S_{0,T} = 1/sqrt(s), and comparing coefficients gives the character of each:

    d * Theta_kappa * q^(m/16 - r/24) prod_j (1 - q^(j - 1/2))^(-m) (1 - q^j)^(-k),     d = 2^(m/2) c / sqrt(s det N).

A g-twisted module splits into two modules of V_L^g, its classes of L_0 modulo 1.  The number of modules is
2 s + (det L - s)/2 + 2 s = det L / 2 + 7 s / 2.  For g0 = -1, beta = 0 this is V_L^+ (d = 2^((r - t)/2)).

What is computed and what is not.  Computed exactly: the eigenlattices, the stable cosets, all theta series and
oscillator products.  Quoted: V_L^g is strongly rational (Miyamoto; Carnahan-Miyamoto) and its irreducible modules are
the eigenspaces of g in the irreducible modules and g-twisted modules of V_L (Dong-Ren-Xu; Miyamoto-Tanabe).
Inferred, not constructed: the number of twisted modules in each class kappa and the dimension d of their spaces of
ground states, which come from the comparison of coefficients above and not from the explicit twisted modules.  The
code checks that d is a positive integer, that c divides s, that every eigenspace has non-negative integral graded
dimensions and that the number of modules is det L / 2 + 7 s / 2.  The formula is confirmed in three cases where the
answer is known otherwise (tests): g0 = -1 gives V_L^+; g0 = 1 gives the lattice vertex operator algebra of
{x in L : <2 beta, x> even}; the exchange of the two factors of A1 + A1 gives sl2 at level 2 times the Ising model.
"""
import itertools
import math
from fractions import Fraction as F

import flint
import numpy as np

from . import theta as th
from .lattice import Lattice, _label
from .qseries import euler_power, half_integer_power, leading, multiply, plus_power, spread


def _matvec(A, v):
    return [sum(F(A[i][j]) * v[j] for j in range(len(v))) for i in range(len(A))]


def hnf_basis(vectors):
    """An integer basis (rows) of the lattice spanned by the given integer vectors: the non-zero rows of the Hermite
    normal form."""
    H = flint.fmpz_mat([[int(x) for x in v] for v in vectors]).hnf()
    rows = [[int(H[i, j]) for j in range(H.ncols())] for i in range(H.nrows())]
    return [row for row in rows if any(row)]


def quotient_representatives(basis):
    """Representatives of Z^k / span(basis) for k basis rows of full rank: integer vectors, one per class."""
    k = len(basis)
    Binv = th.inverse(basis)

    def key(v):
        return tuple(sum(v[i] * Binv[i][j] for i in range(k)) % 1 for j in range(k))

    start = tuple([0] * k)
    seen, frontier, reps = {key(start)}, [start], []
    while frontier:
        v = frontier.pop()
        reps.append(v)
        for j in range(k):
            w = v[:j] + (v[j] + 1,) + v[j + 1:]
            kw = key(w)
            if kw not in seen:
                seen.add(kw)
                frontier.append(w)
    if len(reps) != abs(int(th.determinant(basis))):
        raise ArithmeticError("the classes of a quotient lattice were not all found")
    return reps


class Involution:
    """The data of (L, g0, beta) of the module docstring: the eigenlattices N (fixed, rank k, Gram matrix GN) and M
    (rank m) as integer bases (rows), the stable cosets, fixed vectors and the classes of the twisted sector.
    Raises ValueError when g0 is not an isometric involution, beta is not fixed by g0 or g does not have order 2
    (`check_order=False` skips the last test: the geometry of g0 alone)."""

    def __init__(self, gram, g0, beta=None, check_order=True):
        self.L = Lattice(gram)
        self.G = G = [[F(x) for x in row] for row in self.L.G]
        self.r = r = self.L.r
        self.g = g = [[int(x) for x in row] for row in g0]
        one = [[int(i == j) for j in range(r)] for i in range(r)]
        gz, Gz = flint.fmpz_mat(g), flint.fmpz_mat(self.L.G)              # exact integer checks
        if gz.transpose() * Gz * gz != Gz:
            raise ValueError("g0 is not an isometry of L")
        if gz * gz != flint.fmpz_mat(one):
            raise ValueError("g0 is not an involution")
        # x is fixed when (g0 - 1) x = 0 (columns): the row kernel of the transposed matrix
        self.N = th.integer_kernel([[g[j][i] - one[j][i] for j in range(r)] for i in range(r)])
        self.M = th.integer_kernel([[g[j][i] + one[j][i] for j in range(r)] for i in range(r)])
        self.k, self.m = len(self.N), len(self.M)
        if self.k + self.m != r:
            raise ArithmeticError("the eigenlattices do not have complementary ranks")
        self.beta = [F(x) for x in (beta if beta is not None else [0] * r)]
        if _matvec(g, self.beta) != self.beta:
            raise ValueError("beta is not fixed by g0")
        if check_order:
            for i in range(r):
                x = [F(int(a == i)) for a in range(r)]
                if (2 * self.L.inner(self.beta, x) + self.L.inner(x, _matvec(g, x)) / 2).denominator != 1:
                    raise ValueError("g = exp(2 pi i beta(0)) g0^ does not have order 2")
        self.GN = [[self.L.inner(a, b) for b in self.N] for a in self.N]
        self.detN = int(th.determinant(self.GN))

    def act(self, lam):
        """g0 lambda modulo L, for a coset representative with coordinates in [0, 1)."""
        return tuple(x % 1 for x in _matvec(self.g, lam))

    def stable(self, lam):
        """Is the coset lambda + L mapped to itself by g0?"""
        return all((a - b).denominator == 1 for a, b in zip(_matvec(self.g, lam), lam))

    def fixed_vector(self, lam):
        """A vector of (lambda + L) cap N_R, or None.  If x is such a vector then x = (1 + g0)/2 y for y = x, and the
        projection (1 + g0)/2 (lambda + l) depends, modulo L, only on l modulo 2L: the 2^r classes are tried."""
        r = self.r
        D = math.lcm(*[F(x).denominator for x in lam])
        lam_i = np.array([int(F(x) * D) for x in lam], dtype=np.int64)
        cls = np.array(list(itertools.product((0, 1), repeat=r)), dtype=np.int64).reshape(-1, r)
        X = lam_i + D * cls                                           # D (lambda + l)
        P2 = X + X @ np.array(self.g, dtype=np.int64).T               # 2 D (1 + g0)/2 (lambda + l)
        ok = np.all((P2 - 2 * lam_i) % (2 * D) == 0, axis=1)
        hit = np.nonzero(ok)[0]
        if len(hit) == 0:
            return None
        return [F(int(v), 2 * D) for v in P2[hit[0]]]

    def to_N(self, x):
        """The coordinates z of a vector x of N_R in the basis N (x = z N)."""
        if self.k == 0:
            return []
        GNinv = th.inverse(self.GN)
        pair = [self.L.inner(n, x) for n in self.N]
        z = [sum(pair[i] * GNinv[i][j] for i in range(self.k)) for j in range(self.k)]
        if [sum(z[i] * self.N[i][j] for i in range(self.k)) for j in range(self.r)] != [F(v) for v in x]:
            raise ArithmeticError("a vector that is not in N_R")
        return z

    def twining(self, lam, n):
        """(h, series) with sum over x in (lambda + L) cap N_R of exp(2 pi i <beta, x - mu>) q^(<x, x>/2)
        = q^h sum_j series[j] q^j (h half the least norm of the fixed vectors), or None when no vector of the coset
        is fixed."""
        mu = self.fixed_vector(lam)
        if mu is None:
            return None
        if self.k == 0:
            return F(0), [1] + [0] * (n - 1)
        w = [2 * self.L.inner(self.beta, nj) for nj in self.N]         # e(mu + y N) = (-1)^(w . y)
        if any(x.denominator != 1 for x in w):
            raise ArithmeticError("2 <beta, N> is not integral")
        w = [int(x) % 2 for x in w]
        return th.theta_series(self.GN, self.to_N(mu), n, signs=w if any(w) else None)

    def twisted_classes(self):
        """(Gram matrix of pi_N(L) in a basis, [shift]): the classes kappa of (N^* + beta) / pi_N(L), each as a shift
        in the coordinates of that basis, so that Theta_kappa is the theta series of the Gram matrix with this shift.
        (N^* is written in the basis dual to N, where pi_N(e_i) has the coordinates <e_i, N_j>.)"""
        k = self.k
        GNinv = th.inverse(self.GN)
        unit = [[F(int(a == i)) for a in range(self.r)] for i in range(self.r)]
        proj = [[int(self.L.inner(e, nj)) for nj in self.N] for e in unit]
        basis = hnf_basis(proj)
        if len(basis) != k:
            raise ArithmeticError("pi_N(L) does not have full rank")
        reps = quotient_representatives(basis)
        b_dual = [self.L.inner(self.beta, nj) for nj in self.N]
        gram = [[sum(a[i] * GNinv[i][j] * b[j] for i in range(k) for j in range(k)) for b in basis] for a in basis]
        Binv = th.inverse(basis)
        shifts = [[sum((rep[i] + b_dual[i]) * Binv[i][j] for i in range(k)) for j in range(k)] for rep in reps]
        return gram, shifts


def untwisted_modules(inv, n_terms):
    """([(h, series, label)], s): the modules of V_L^g in the untwisted sector (module docstring) and the number s of
    g-stable cosets."""
    L, r = inv.L, inv.r
    n = n_terms + 2
    fock = euler_power(-r, n)
    trace = multiply(plus_power(-inv.m, n), euler_power(-inv.k, n), n)
    mods, seen, s = [], set(), 0
    for lam in L.cosets():
        if lam in seen:
            continue
        glam = inv.act(lam)
        seen.update((lam, glam))
        h, t = L.theta(lam, n)
        full = multiply(t, fock, n)
        if glam != lam:
            mods.append((h, full[:n_terms], _label(lam)))
            continue
        s += 1
        tw = inv.twining(lam, n)
        if tw is None:
            if any(x % 2 for x in full):
                raise ArithmeticError("a stable coset without fixed vectors has an odd character")
            half = [x // 2 for x in full[:n_terms]]
            mods += [(h, half, _label(lam) + ",+"), (h, list(half), _label(lam) + ",-")]
            continue
        off = tw[0] - h
        if off.denominator != 1 or off < 0:
            raise ArithmeticError("a twining character starts below its module")
        twc = ([0] * int(off) + multiply(tw[1], trace, n))[:n]
        for sign in (1, -1):
            ser = [a + sign * b for a, b in zip(full, twc)]
            if any(x % 2 for x in ser):
                raise ArithmeticError(f"the eigenspace characters of {_label(lam)} are not integral")
            j, ser = leading([x // 2 for x in ser], n_terms)
            mods.append((h + j, ser, _label(lam) + (",+" if sign > 0 else ",-")))
    return mods, s


def twisted_modules(inv, s, n_terms):
    """[(h, series, label)]: the modules of V_L^g in the g-twisted sector, 2 s of them when both classes of L_0
    modulo 1 occur in every twisted module (module docstring; s is the number of g-stable cosets)."""
    m, k = inv.m, inv.k
    n = n_terms + 2
    if k:
        gram, shifts = inv.twisted_classes()
        thetas = [th.theta_series(gram, shift, 2 * n, step=2) for shift in shifts]
    else:
        thetas = [(F(0), [1] + [0] * (2 * n - 1))]
    c = len(thetas)
    if s % c:
        raise ArithmeticError(f"{s} twisted modules do not distribute over {c} classes")
    d2 = F(2 ** m * c * c, s * inv.detN)
    d = int(round(float(d2) ** 0.5))
    if F(d * d) != d2:
        raise ArithmeticError(f"the square {d2} of the multiplicity of the twisted ground states is not a square")
    # prod (1 - q^(j-1/2))^(-m) (1 - q^j)^(-k) in powers of q^(1/2)
    common = multiply(half_integer_power(m, n, 1), spread(euler_power(-k, n), 2, 2 * n), 2 * n)
    mods = []
    for ci, (h0, t) in enumerate(thetas):
        tot = multiply(t, common, 2 * n)                       # powers of q^(1/2) from q^(m/16 + h0)
        for parity in (0, 1):
            ser = [d * tot[2 * i + parity] for i in range(n)]
            if not any(ser):
                continue
            j, ser = leading(ser, n_terms)
            for copy in range(s // c):
                mods.append((F(m, 16) + h0 + F(parity, 2) + j, list(ser), f"T{ci}.{copy}" + "+-"[parity]))
    return mods


def involution_orbifold_modules(gram, g0, beta=None, n_terms=16):
    """[(h, series, label)]: the irreducible modules of V_L^g, g = exp(2 pi i beta(0)) g0^ (module docstring), with
    characters q^(h - r/24) sum_j series[j] q^j.  Raises ArithmeticError when the modules found are not
    det L / 2 + 7 s / 2 in number."""
    inv = Involution(gram, g0, beta)
    mods, s = untwisted_modules(inv, n_terms)
    mods += twisted_modules(inv, s, n_terms)
    if 2 * len(mods) != inv.L.det + 7 * s:
        raise ArithmeticError(f"{len(mods)} modules, expected det/2 + 7 s/2 = {F(inv.L.det + 7 * s, 2)}")
    return mods
