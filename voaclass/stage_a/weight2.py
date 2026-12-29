"""The weight-two vector-valued modular forms of a datum at its central charge, exactly (used by the second-moment test).

M_2 is the space of holomorphic G = (G_j) on the reduced rows with G(-1/tau) = tau^2 S' G(tau) and
G_j = q^{e_j} (g_{j,0} + g_{j,1} q + ...), e_j = (h_j mod 1) - c/24.  (A non-vacuum row of spin 0 starts at q^{-c/24} here, one
level below its character.)

Since eta^4 = q^{1/6} prod (1 - q^n)^4 has weight 2 and eta^4(-1/tau) = -tau^2 eta^4(tau), H = G / eta^4 has weight 0, transforms
with -S', and has the exponents e_j - 1/6 = (h_j mod 1) - (c + 4)/24.  So H is a combination of the columns of the fundamental
matrix Xi' of the representation (-S', exponents e - 1/6): H = Xi' P, where P_j = 0 on the rows whose exponent was lifted
(s_j >= 1) and (Xi'[n] P)_j = 0 for 1 <= n < s_j.  Conversely every such P gives a form.  Hence

    M_2 = { eta^4 Xi' P : P in the kernel of these linear conditions },

a rational vector space computed exactly; Xi' is found and verified as in xi.fundamental_matrix (the Riemann-Hilbert equations
hold exactly for its chi).

    space(R, n_levels) -> {"basis": [form], "dim", "exponents"}      form[r][n] = coefficient of q^{e_r + n} (Fractions)
"""
from fractions import Fraction

from flint import arb_mat, ctx

from . import xi


class Twisted:
    """The representation (-S', exponents (h mod 1) - (c + 4)/24) on the reduced rows of R, in the interface of xi.Reduced."""

    def __init__(self, R):
        self.datum, self.prec, self.d, self.reps, self.conj, self.w2 = R.datum, R.prec, R.d, R.reps, R.conj, R.w2
        self.c = R.c + 4
        self.h = [x % 1 for x in R.h]
        self.Delta = [x - self.c / 24 for x in self.h]
        with ctx.workprec(R.prec + 128):         # outside it a negation would be rounded to the default 53 bits
            self.Sp = arb_mat([[-R.Sp[i, j] for j in range(R.d)] for i in range(R.d)])
        self.atlas_id = R.atlas_id


def space(R, n_levels=12, fm=None):
    T = Twisted(R)
    fm = fm or xi.fundamental_matrix(T)
    if not fm.ok:
        raise ValueError(f"{R.atlas_id}: no fundamental matrix for the weight-two space ({fm.failure})")
    d, s = T.d, fm.s
    X = fm.series(max(s) + n_levels)
    free = [j for j in range(d) if s[j] == 0]
    E = [[xi._F(X[n][j, k]) for k in free] for j in range(d) for n in range(1, s[j])]
    _, Nb = xi._affine_solution(E, [Fraction(0)] * len(E), len(free))
    dim = len(Nb[0]) if Nb else 0
    phi4 = [1] + [0] * n_levels
    phi = xi.euler_phi(n_levels)
    for _ in range(4):
        phi4 = xi._mul(phi4, phi, n_levels)
    basis = []
    for t in range(dim):
        P = [Fraction(0)] * d
        for idx, j in enumerate(free):
            P[j] = Nb[idx][t]
        Pq = [xi._q(x) for x in P]
        form = []
        for j in range(d):
            row = [xi._F(sum((X[s[j] + n][j, k] * Pq[k] for k in range(d) if P[k] != 0), xi.fmpq(0))) for n in range(n_levels + 1)]
            form.append(xi._mul(row, phi4, n_levels)[:n_levels])
        basis.append(form)
    return {"basis": basis, "dim": dim, "exponents": [h - R.c / 24 for h in T.h], "fundamental": fm}
