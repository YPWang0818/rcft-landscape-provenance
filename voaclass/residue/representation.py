"""The representation rho_V (x) conj(rho_U) carried by the characters of the commutant C = Com_V(U).

V is a candidate (its modular datum and central charge c), U a product of affine vertex operator algebras.  If
V = sum_lambda L(lambda) (x) C_lambda, the characters X_(i, lambda) of the multiplicity spaces of the V-module i satisfy

    X(-1/tau) = (S_V (x) conj(S_U)) X(tau),      X_(i, lambda) in q^(h_i - h_lambda - c'/24) Z[[q]],   c' = c - c_U.

A component is a pair (V-module i, U-module a).  Components exchanged by the simultaneous charge conjugation carry the same
function, so they share a *row*.  The exponent of a component is w - c'/24 with w = (h_i - h_lambda) mod 1 in [0, 1); a row
is *polar* when its exponent is <= 0: its first coefficient is one entry of the principal part.
"""
import functools
from fractions import Fraction

from .. import data
from . import blocks


class CommutantRep:
    """The components, rows, exponents and the S-matrix of rho_V (x) conj(rho_U).

    comps        [(i, a)]: V-module (position in the datum) and U-module (position in U.labels)
    row_of       the row of each component;  rep[r] one component of the row r;  size[r] the number of its components
    w            (h_i - h_a) mod 1 per component (Fractions);  exps = w - c'/24
    polar        the rows with exponent <= 0;  vac the row of (vacuum, vacuum)
    integral     the polar rows other than vac with w = 0 (non-vacuum components of integral weight)
    """

    def __init__(self, atlas_id, c, names):
        self.atlas_id, self.c = atlas_id, Fraction(c)
        self.datum = data.datum(atlas_id)
        self.U = blocks.product(tuple(names))
        self.cp = self.c - self.U.c
        if not 0 < self.cp < 24:
            raise ValueError(f"c' = {self.cp}: the commutant must have 0 < c' < 24")
        self.hV = [Fraction(x) for x in self.datum["spins"]]
        self.conjV = data.conjugation(self.datum)
        P, nU = self.datum["rank"], len(self.U.labels)
        self.comps = [(i, a) for i in range(P) for a in range(nU)]
        self.index = {ca: k for k, ca in enumerate(self.comps)}
        self.conj = [self.index[(self.conjV[i], self.U.conj[a])] for (i, a) in self.comps]
        cls, self.row_of = {}, []
        for k in range(len(self.comps)):
            self.row_of.append(cls.setdefault(min(k, self.conj[k]), len(cls)))
        self.R = len(cls)
        self.rep = [self.row_of.index(r) for r in range(self.R)]
        self.size = [self.row_of.count(r) for r in range(self.R)]
        self.w = [(self.hV[i] - self.U.h[a]) % 1 for (i, a) in self.comps]
        self.exps = [x - self.cp / 24 for x in self.w]
        self.polar = [r for r in range(self.R) if self.exps[self.rep[r]] <= 0]
        self.vac = self.row_of[self.index[(0, self.U.vacuum)]]
        if self.hV[0] != 0:
            raise ValueError("the vacuum must be the first object of the datum")
        self.integral = [r for r in self.polar if r != self.vac and self.w[self.rep[r]] == 0]
        self._S = {}

    def label(self, r):
        """(V-module, labels of the U-module) of the representative component of the row r."""
        i, a = self.comps[self.rep[r]]
        return i, self.U.labels[a]

    def describe(self, r):
        i, lab = self.label(r)
        return {"V_module": i, "U_module": [list(x) for x in lab], "weight_mod_1": str(self.w[self.rep[r]]),
                "components": self.size[r]}

    def dual_exps(self):
        """The exponents of the dual representation, in [0, 1): (-exponent) mod 1 per component.  A component of
        exponent 0 has the dual exponent 0, not 1: a form that does not vanish at the cusp there pairs with the constant
        term of that component."""
        return [(-e) % 1 for e in self.exps]

    def S(self, prec):
        """S_V (x) conj(S_U) on the components (rows of acb)."""
        if prec not in self._S:
            SV, SU = data.modular_S(self.datum, prec), self.U.S(prec)
            with blocks.working_precision(prec + 32):
                conjU = [[z.conjugate() for z in row] for row in SU]
                self._S[prec] = [[SV[i][j] * conjU[a][b] for (j, b) in self.comps] for (i, a) in self.comps]
        return self._S[prec]

    def check_relations(self, prec=128):
        """An upper bound (a float) for the entries of S^2 - C and (S T)^3 - S^2 for the two factors: (S_V, T_V = diag
        exp(2 pi i (h_i - c/24))) and (S_U, T_U = diag exp(2 pi i (h_lambda - c_U/24))), in ball arithmetic.  Both
        differences vanish exactly when the factors are representations of SL(2, Z); then so is
        (S_V (x) conj(S_U), diag exp(2 pi i exps)), and its dual."""
        from flint import acb, acb_mat
        worst = 0.0
        with blocks.working_precision(prec):
            for S, exps, conj in ((data.modular_S(self.datum, prec), [h - self.c / 24 for h in self.hV], self.conjV),
                                  (self.U.S(prec), [h - self.U.c / 24 for h in self.U.h], self.U.conj)):
                n = len(exps)
                M = acb_mat(n, n, [S[i][j] for i in range(n) for j in range(n)])
                T = acb_mat(n, n, [acb.exp_pi_i(acb(2 * exps[i].numerator) / exps[i].denominator) if i == j else 0
                                   for i in range(n) for j in range(n)])
                C = acb_mat(n, n, [int(conj[i] == j) for i in range(n) for j in range(n)])
                S2, ST = M * M, M * T
                for D in (S2 - C, ST * ST * ST - S2):
                    worst = max([worst] + [float(abs(D[i, j]).upper()) for i in range(n) for j in range(n)])
        return worst


@functools.lru_cache(maxsize=None)
def commutant_rep(atlas_id, c, names):
    return CommutantRep(atlas_id, Fraction(c), tuple(names))


def dimension_formula(S, exps, conj, weight=2, prec=128):
    """dim M_k(rho) for even k >= 2 by the Riemann-Roch (Selberg trace) formula, certified.

    rho is the representation of SL(2, Z) with rho(S) = S (rows of acb), rho(T) = diag exp(2 pi i exps), exps in [0, 1),
    restricted to the vectors fixed by rho(-1) (the permutation `conj`); M_k(rho) is the space of holomorphic F with
    F(-1/tau) = tau^k S F(tau), F_i in q^(exps_i) C[[q]].  For a unitary representation with finite image

        dim M_k(rho) = d + d k / 12 - alpha(e^(pi i k/2) rho(S)) - alpha((e^(pi i k/3) rho(S T))^-1) - alpha(rho(T)),

    where d is the dimension of the fixed space and alpha(A) = sum of beta_j in [0, 1) over the eigenvalues e^(2 pi i beta_j)
    of A (for k = 2 there is no correction: a weight-0 cusp form of the dual representation vanishes).  The eigenvalue
    multiplicities of rho(S) and rho(S T) (of orders 2 and 3 on the fixed space) are obtained from traces, in ball
    arithmetic; every multiplicity must be a ball that contains exactly one integer, else ArithmeticError.
    """
    from flint import acb, fmpq
    if weight % 2 or weight < 2:
        raise ValueError("an even weight >= 2 is needed")
    with blocks.working_precision(prec):
        n = len(exps)
        exps = [Fraction(e) for e in exps]
        if any(not 0 <= e < 1 for e in exps):
            raise ValueError("exponents in [0, 1) are needed")
        fixed = sum(1 for k in range(n) if conj[k] == k)
        d = (n + fixed) // 2                                           # dimension of the conj-symmetric vectors
        t = [acb.exp_pi_i(acb(fmpq(2 * e.numerator, e.denominator))) for e in exps]
        # traces on the symmetric vectors: tr(A (1 + C) / 2)
        trS = sum((S[k][k] + S[k][conj[k]] for k in range(n)), acb(0)) / 2
        trST = sum((S[k][k] * t[k] + S[k][conj[k]] * t[conj[k]] for k in range(n)), acb(0)) / 2
        s = (-1) ** (weight // 2)                                      # e^(pi i k / 2)

        def integer(x, what):
            if not abs(x.imag) < 1e-10:
                raise ArithmeticError(f"{what}: not real")
            u = x.real.unique_fmpz()
            if u is None:
                raise ArithmeticError(f"{what}: the ball {x} does not contain exactly one integer")
            return int(u)
        n_minus_s = integer((d - s * trS) / 2, "multiplicity of an eigenvalue of S")       # eigenvalue -s of S
        omega = acb.exp_pi_i(acb(fmpq(2, 3)))
        mult = [integer((d + omega ** (-j) * trST + omega ** j * trST.conjugate()) / 3, "multiplicity of an eigenvalue of ST")
                for j in range(3)]                                      # eigenvalue omega^j of S T
        if sum(mult) != d:
            raise ArithmeticError("S T does not have order 3 on the symmetric vectors")
        alpha_S = Fraction(n_minus_s, 2)
        alpha_ST = sum(Fraction((-(j + weight // 2)) % 3, 3) * mult[j] for j in range(3))
        seen, alpha_T = set(), Fraction(0)
        for k in range(n):
            if min(k, conj[k]) not in seen:
                seen.add(min(k, conj[k]))
                alpha_T += exps[k]
        dim = d + Fraction(d * weight, 12) - alpha_S - alpha_ST - alpha_T
        if dim.denominator != 1:
            raise ArithmeticError(f"the dimension formula gives {dim}: (S, T) is not a representation with these exponents")
        return int(dim)
