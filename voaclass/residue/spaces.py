"""The two spaces of modular objects of the residue test for rho = rho_V (x) conj(rho_U), and their duality.

    E  the residue equations:  the holomorphic forms f of weight 2 of the dual representation (exponents (-e) mod 1); the
       residue theorem applied to the invariant 1-form sum_c X_c f_c dtau gives, for every weight-0 function X of rho whose
       components have at most the pole q^(e_c) p_c + ... (e_c <= 0),   sum_c p_c f_c[0] = 0;
    K  the functions:  the weight-0 functions of rho whose component c lies in q^(e_c) C[[q]] (every e_c > -1).

Duality (Serre duality on the modular curve): a vector p on the polar components is the principal part of a function of K
if and only if it satisfies every equation of E.  So  rank E + dim K = (number of polar rows),  E . K = 0.

Both spaces are computed numerically (voaclass.residue.solver), one invariant subspace of rho at a time
(voaclass.residue.sectors: products of invariant subspaces of rho_V and of rho_U with equal parity under charge
conjugation -- the forms of even weight live on the vectors fixed by C).  What is certified and what is recognized:

  * dim E is computed exactly from the dimension formula (voaclass.residue.representation.dimension_formula) with the
    S-matrix in ball arithmetic; the numerical dimensions must add up to it;
  * the equations are brought to reduced row echelon form and their coefficients recognized as rational numbers p/q with
    q <= 10^6; a coefficient that is not within 10^-25 of such a number raises ArithmeticError (two fractions with
    denominators <= 10^6 differ by at least 10^-12, so the recognized fraction is unique);
  * the independent computation of K must satisfy the duality: its dimension is (polar rows) - rank E, and the recognized
    equations vanish on its principal parts to 10^-25.

An equation that is not a true equation would have to pass the duality with a space computed from different linear systems
(another weight, other exponents); the numerical solver itself has no error bound, so this is a consistency proof of the
numerics, not a proof in the strict sense.  The continuation of a principal part (`Functions.continuation`) is the linear
combination of K with that principal part; its coefficients are recognized as integers (distance to the nearest integer
reported).
"""
import functools
from fractions import Fraction

from .. import data
from . import blocks, representation, sectors, solver

PREC = 256                # working precision of the solver (bits); results are good to about 30 digits
N_FORMS = 12              # levels of the weight-2 systems (only the level 0 is used; truncation error e^(-2 pi N))
N_EXTRA = 8               # levels of the weight-0 systems beyond those returned (error at level n: e^(pi n - 2 pi N))
N_MIN = 14                # and at least this many
TOL_DIGITS = 25           # digits to which rationals / integers / the duality must hold
MAX_DEN = 10 ** 6


def _sector_list(rep, split=True):
    """The invariant subspaces W (x) Y of rho with C = +1: (basis, exps, S, dim2, dim0) with basis = [(x, y)], x and y
    sparse vectors of the V- and U-factor, exps the exponents w - c'/24 of the basis vectors, S an mpmath matrix, dim2 the
    dimension of the weight-2 forms of the dual of the subrepresentation (dimension formula; S enters as balls of radius
    2^-PREC around the computed entries) and dim0 = (basis vectors with exponent <= 0) - dim2 that of its functions."""
    import mpmath as mp
    from flint import acb, arb
    cache = rep.__dict__.setdefault("_sector_cache", {})
    if split in cache:
        return cache[split]
    prec = PREC + 128
    digits = int(prec * 0.30103)
    SV = data.modular_S(rep.datum, prec)
    eV = [h - rep.c / 24 for h in rep.hV]
    subV = sectors.invariant_subspaces(SV, eV, rep.conjV, prec=prec, split=split)
    U = rep.U
    subU = sectors.invariant_subspaces(U.S(prec), [h - U.c / 24 for h in U.h], U.conj, prec=prec, split=split)
    out = []
    old = mp.mp.prec
    mp.mp.prec = prec
    try:
        for a in subV:
            for b in subU:
                if a.parity * b.parity != 1:
                    continue
                basis = [(x, y) for x in a.vectors for y in b.vectors]
                exps = []
                for (x, y) in basis:
                    i, lam = min(x), min(y)
                    exps.append((rep.hV[i] - U.h[lam]) % 1 - rep.cp / 24)
                d = len(basis)
                S = mp.matrix(d, d)
                for p in range(d):
                    for q in range(d):
                        S[p, q] = a.S[p // b.dim, q // b.dim] * mp.conj(b.S[p % b.dim, q % b.dim])
                # the dimensions of the two spaces on this subspace, from the dimension formula and duality
                with blocks.working_precision(prec):
                    rad = arb(2) ** (-PREC)
                    Sb = [[acb(arb(mp.nstr(S[p, q].real, digits), rad), arb(mp.nstr(S[p, q].imag, digits), rad))
                           for q in range(d)] for p in range(d)]
                    dim2 = representation.dimension_formula(Sb, [(-e) % 1 for e in exps], list(range(d)), weight=2)
                dim0 = sum(1 for e in exps if e <= 0) - dim2
                out.append((basis, exps, S, dim2, dim0))
    finally:
        mp.mp.prec = old
    cache[split] = out
    return out


def _value(rep, basis, coeffs, k):
    """The component k = (i, a) of sum_j coeffs[j] basis[j]."""
    import mpmath as mp
    i, a = rep.comps[k]
    return mp.fsum(c * x[i] * y[a] for c, (x, y) in zip(coeffs, basis) if i in x and a in y)


def _rationalize(x):
    import mpmath as mp
    f = Fraction(int(mp.nint(x * 10 ** 40)), 10 ** 40).limit_denominator(MAX_DEN)
    dev = abs(x - mp.mpf(f.numerator) / f.denominator)
    if dev > mp.mpf(10) ** (-TOL_DIGITS):
        raise ArithmeticError(f"{mp.nstr(x, 30)} is not recognized as a rational number")
    return f, dev


class Equations:
    """The residue equations of rho = rho_V (x) conj(rho_U) (see the module docstring).

    n_forms          dim of the space of weight-2 forms of the dual representation (numerical = dimension formula)
    rows             the polar rows, in the order of the columns of `matrix`
    matrix           reduced row echelon form (Fractions): sum_r matrix[e][r] p_r = 0 for the principal part p, a vector
                     over the polar rows (the coefficient includes the number of components of the row)
    numeric          the same equations before recognition (mpmath), for the duality check
    max_denominator, deviation   of the recognition
    """

    def __init__(self, rep, split=True):
        import mpmath as mp
        self.rep = rep
        old = mp.mp.prec
        mp.mp.prec = PREC
        try:
            if rep.check_relations(128) > 1e-30:
                raise ArithmeticError("(S, T) is not a representation of SL(2, Z)")
            self.dim_formula = representation.dimension_formula(rep.S(128), rep.dual_exps(), rep.conj, weight=2)
            self.sector_dims, raw, self.smallest_pivot = [], [], 1.0
            for basis, exps, S, dim2, dim0 in _sector_list(rep, split):
                sp = solver.space(S, [(-e) % 1 for e in exps], 2, N_FORMS, 2, dim2, PREC)
                self.sector_dims.append((len(basis), sp["dim"]))
                self.smallest_pivot = min(self.smallest_pivot, sp["rest_min"])
                for ser in sp["basis"]:
                    lead = [ser[j][0] for j in range(len(basis))]
                    raw.append([rep.size[r] * _value(rep, basis, lead, rep.rep[r]) for r in rep.polar])
            self.n_forms = len(raw)
            if self.n_forms != self.dim_formula:
                raise ArithmeticError(f"{self.n_forms} forms found, the dimension formula gives {self.dim_formula}")
            self.rows = list(rep.polar)
            self.numeric, self.matrix, self.pivots = self._echelon(raw)
            self.rank = len(self.matrix)
            self.max_denominator = max([x.denominator for row in self.matrix for x in row] + [1])
        finally:
            mp.mp.prec = old

    def _echelon(self, raw):
        import mpmath as mp
        rows = [list(r) for r in raw]
        ncol = len(self.rep.polar)
        tiny = mp.mpf(10) ** (-TOL_DIGITS)
        pivots = []
        for col in range(ncol):
            k = len(pivots)
            if k == len(rows):
                break
            piv = max(range(k, len(rows)), key=lambda t: abs(rows[t][col]))
            if abs(rows[piv][col]) < tiny:
                continue
            rows[k], rows[piv] = rows[piv], rows[k]
            lead = rows[k][col]
            rows[k] = [x / lead for x in rows[k]]
            for t in range(len(rows)):
                if t != k:
                    f = rows[t][col]
                    rows[t] = [x - f * y for x, y in zip(rows[t], rows[k])]
            pivots.append(col)
        numeric = rows[:len(pivots)]
        if any(abs(x) > tiny for row in rows[len(pivots):] for x in row):
            raise ArithmeticError("the elimination of the residue equations left a non-zero row")
        exact, self.deviation = [], 0.0
        for row in numeric:
            out = []
            for x in row:
                f, dev = _rationalize(x)
                self.deviation = max(self.deviation, float(dev))
                out.append(f)
            exact.append(out)
        return numeric, exact, pivots

    def holds(self, p):
        """Does the principal part p ({row: integer}; rows not named are 0) satisfy every equation, exactly?"""
        return all(sum(row[j] * p.get(r, 0) for j, r in enumerate(self.rows)) == 0 for row in self.matrix)

    def strings(self):
        """The equations as text: "p(i; lambda)" is the coefficient of the row of (V-module i, U-module lambda); the
        coefficient of the vacuum row, which is 1, appears as a constant."""
        out = []
        for row in self.matrix:
            text = ""
            for x, r in zip(row, self.rows):
                if not x:
                    continue
                i, lab = self.rep.label(r)
                name = "p(%d; %s)" % (i, " ".join("".join(str(v) for v in part) for part in lab))
                size = str(abs(x)) if r == self.rep.vac else ("" if abs(x) == 1 else f"{abs(x)} ") + name
                text += (" - " if x < 0 else " + ") + size if text else ("-" if x < 0 else "") + size
            out.append(text + " = 0")
        return out


class Functions:
    """The space K of weight-0 functions of rho with component c in q^(e_c) C[[q]] (see the module docstring), to `levels`
    coefficients per component, and the check of the duality with the residue equations."""

    def __init__(self, rep, equations, levels=10, split=True):
        import mpmath as mp
        self.rep, self.levels = rep, levels
        old = mp.mp.prec
        mp.mp.prec = PREC
        try:
            self.basis = []                       # per function: series[row][n] (mpmath)
            for basis, exps, S, dim2, dim0 in _sector_list(rep, split):
                if dim0 < 0:
                    raise ArithmeticError("more forms than polar components in an invariant subspace")
                sp = solver.space(S, exps, 0, max(levels + N_EXTRA, N_MIN), levels, dim0, PREC)
                for ser in sp["basis"]:
                    rows = []
                    for r in range(rep.R):
                        k = rep.rep[r]
                        rows.append([_value(rep, basis, [ser[j][n] for j in range(len(basis))], k) for n in range(levels)])
                    self.basis.append(rows)
            self.dim = len(self.basis)
            # duality with the residue equations
            if self.dim + equations.rank != len(rep.polar):
                raise ArithmeticError(f"duality fails: dim K = {self.dim}, rank E = {equations.rank}, "
                                      f"{len(rep.polar)} polar rows")
            self.duality_defect = 0.0
            for rows in self.basis:
                scale = max(abs(rows[r][0]) for r in rep.polar) if rep.polar else mp.mpf(1)
                for eq in equations.matrix:
                    v = mp.fsum(mp.mpf(x.numerator) / x.denominator * rows[r][0] for x, r in zip(eq, equations.rows))
                    self.duality_defect = max(self.duality_defect, float(abs(v) / scale))
            if self.duality_defect > 10.0 ** (-TOL_DIGITS):
                raise ArithmeticError(f"duality fails: the equations do not vanish on K ({self.duality_defect:.1e})")
        finally:
            mp.mp.prec = old

    def continuation(self, p):
        """The function of K with principal part p ({row: integer} over the polar rows; rows not named are 0):
        {"series": [row][n] integers, "max_frac": the largest distance of a coefficient to the nearest integer,
         "defect": how far the principal part of the combination found is from p}; None when K has no such function.
        The principal parts of a basis of K are linearly independent, so the combination is unique."""
        import mpmath as mp
        rep = self.rep
        old = mp.mp.prec
        mp.mp.prec = PREC
        try:
            m, polar = self.dim, rep.polar
            target = [mp.mpf(p.get(r, 0)) for r in polar]
            if m == 0:
                return None if any(target) else {"series": [[0] * self.levels for _ in range(rep.R)], "max_frac": 0.0,
                                                 "defect": 0.0}
            A = mp.matrix(len(polar), m)
            for j, rows in enumerate(self.basis):
                for a, r in enumerate(polar):
                    A[a, j] = rows[r][0]
            coef = mp.lu_solve(A.T * A, A.T * mp.matrix(target))
            defect = float(max(abs(mp.fsum(A[a, j] * coef[j] for j in range(m)) - target[a]) for a in range(len(polar))))
            if defect > 10.0 ** (-TOL_DIGITS + 5):
                return None
            series, max_frac = [], 0.0
            for r in range(rep.R):
                row = []
                for n in range(self.levels):
                    v = mp.fsum(coef[j] * self.basis[j][r][n] for j in range(m))
                    near = int(mp.nint(v))
                    max_frac = max(max_frac, float(abs(v - near)))
                    row.append(near)
                series.append(row)
            return {"series": series, "max_frac": max_frac, "defect": defect}
        finally:
            mp.mp.prec = old


@functools.lru_cache(maxsize=None)
def _equations(atlas_id, c, names, split):
    return Equations(representation.commutant_rep(atlas_id, c, names), split)


@functools.lru_cache(maxsize=None)
def _functions(atlas_id, c, names, levels, split):
    return Functions(representation.commutant_rep(atlas_id, c, names), _equations(atlas_id, c, names, split), levels, split)


def equations(atlas_id, c, names, split=True):
    """The residue equations of the datum `atlas_id` at central charge c and U = the product of the affine algebras `names`
    (such as ("A1,1", "A1,1")).  They depend on the datum, c and U only, not on the candidate; computed once per process.
    split=False solves on the whole representation instead of its invariant subspaces (same result, slower)."""
    return _equations(atlas_id, str(Fraction(c)), tuple(names), bool(split))


def functions(atlas_id, c, names, levels=10, split=True):
    """The space K for the same data, to `levels` coefficients, checked against the residue equations."""
    return _functions(atlas_id, str(Fraction(c)), tuple(names), int(levels), bool(split))
