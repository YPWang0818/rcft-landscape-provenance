"""Spaces of vector-valued modular forms with all exponents > -1, numerically (Hejhal's horocycle method).

For a representation of SL(2, Z) given by a matrix S and exponents e_1, ..., e_d (rho(T) = diag exp(2 pi i e_j)) and an
even weight k, the forms

    F_j(tau) = q^(e_j) (a_(j,0) + a_(j,1) q + ...),      F(-1/tau) = tau^k S F(tau),

are determined by their first coefficients a_(.,0) in the two cases used here (rho unitary): k = 0 with every e_j > -1
(the difference of two such functions vanishes at the cusp, so it is bounded on the modular curve and vanishes there:
it is zero), and k = 2 with every e_j >= 0 (the difference divided by the discriminant Delta is holomorphic at the cusp
and has weight -10: it is zero).  `unit_solutions` runs a C program (c-src/residue/hejhal_real when S is real,
which is the case on the invariant subspaces used by this package; else c-src/vvmf/vvmf_hejhal, the same method in
complex arithmetic): for each unit vector of first coefficients it solves the Fourier projections of the functional
equation on the horocycle Im tau = 1/2 at the levels n >= 1 (a square, diagonally dominant system, solved in midpoint
arithmetic at `prec` bits), and returns the Gram matrix G of the residuals of the projections at level 0.  The space of
forms is the null space of G (`space`).

This step is numerical: the program reports no error bound.  The callers recognize rational numbers in its output and
check them by exact statements (the dimension formula, duality between the weights 0 and 2).
"""
import os
import subprocess
from fractions import Fraction

from ..vvmf import engine

EXE = engine.EXE_HEJHAL                                           # any S, complex arithmetic
EXE_REAL = os.path.join(os.path.dirname(os.path.dirname(engine.EXE)), "residue", "hejhal_real")    # real S


class SolverError(RuntimeError):
    pass


def available():
    """Is one of the two programs built?  (c-src/vvmf/vvmf_hejhal serves every S; c-src/residue/hejhal_real is the
    same method in real arithmetic for a real S, about three times faster.)"""
    return any(os.path.exists(e) and os.access(e, os.X_OK) for e in (EXE, EXE_REAL))


def _digits(prec):
    return int(prec * 0.30103) + 15


def _run(exe, text):
    res = subprocess.run([exe], input=text, capture_output=True, text=True)
    if res.returncode != 0:
        raise SolverError(f"{os.path.basename(exe)} exited with {res.returncode}: {res.stderr[-1000:]}")
    out = res.stdout.splitlines()
    if not out or out[0].startswith("FAIL"):
        raise SolverError(out[0] if out else f"{os.path.basename(exe)} wrote nothing")
    return out


def unit_solutions(S, exps, weight, n_terms, n_out, prec=256, real=None):
    """(G, X): G the d x d Gram matrix (mpmath, real symmetric) of the level-0 residuals of the unit first-coefficient
    vectors; X[t][j][n] (n = 1 .. n_out - 1) the coefficient a_(j,n) of the solution with first coefficients e_t.

    S: a d x d mpmath matrix;  exps: Fractions, all > -1.  real: use the program for a real S (default: when it is
    built and the imaginary parts of S vanish to the working precision)."""
    import mpmath as mp
    if not available():
        raise SolverError("no solver is built (make -C c-src/vvmf; make -C c-src/residue)")
    d = len(exps)
    exps = [Fraction(e) for e in exps]
    if any(e <= -1 for e in exps):
        raise ValueError("exponents must be > -1")
    if n_out > n_terms:
        raise ValueError("n_out <= n_terms is needed")
    old = mp.mp.prec
    mp.mp.prec = prec + 32
    try:
        digits = _digits(prec)
        is_real = all(abs(mp.im(S[i, j])) < mp.mpf(2) ** (-prec) for i in range(d) for j in range(d))
        have_real = os.path.exists(EXE_REAL) and os.access(EXE_REAL, os.X_OK)
        if real is None:
            real = is_real and have_real
        if real and not (is_real and have_real):
            raise SolverError("the real program needs a real S and c-src/residue/hejhal_real (make -C c-src/residue)")
        if not real and not (os.path.exists(EXE) and os.access(EXE, os.X_OK)):
            raise SolverError("c-src/vvmf/vvmf_hejhal is not built (make -C c-src/vvmf)")
        ex = " ".join(f"{e.numerator} {e.denominator}" for e in exps)
        if real:
            lines = [f"{prec} {d} {n_terms} {n_out} {weight}", ex]
            lines += [mp.nstr(mp.re(S[i, j]), digits) for i in range(d) for j in range(d)]
            out = _run(EXE_REAL, "\n".join(lines) + "\n")
        else:
            lines = [f"w2 {prec} {d} {d} {n_terms} {n_out} {weight} 100 1", " ".join(str(j) for j in range(d)), ex]
            lines += [f"{mp.nstr(mp.re(S[i, j]), digits)} {mp.nstr(mp.im(S[i, j]), digits)}"
                      for i in range(d) for j in range(d)]
            out = _run(EXE, "\n".join(lines) + "\n")
        mp.mp.prec = prec
        pos = 1
        G = mp.matrix(d, d)
        for i in range(d):
            for j in range(d):
                G[i, j] = mp.mpf(out[pos].split()[1])
                pos += 1
        X = [[[None] * n_out for _ in range(d)] for _ in range(d)]
        for t in range(d):
            for j in range(d):
                for n in range(1, n_out):
                    X[t][j][n] = mp.mpf(out[pos].split()[1])
                    pos += 1
        return G, X
    finally:
        mp.mp.prec = old


def null_space(G, dim):
    """The null space of a positive semidefinite matrix G (mpmath, d x d) whose rank is known to be d - dim: Gaussian
    elimination with pivots on the diagonal (the largest remaining diagonal entry; for a positive semidefinite matrix
    it bounds every remaining entry).  Returns (vectors, null_max, rest_min): dim vectors x with x = e_j on the j-th
    coordinate that was not a pivot; the largest entry of the Schur complement left after d - dim steps, relative to
    the largest diagonal entry of G (0 for an exact null space); and the smallest pivot, relative to the same."""
    import mpmath as mp
    d = G.rows
    A = [[G[i, j] for j in range(d)] for i in range(d)]
    scale = max(abs(A[i][i]) for i in range(d))
    if scale == 0:
        return [[mp.mpf(int(i == j)) for i in range(d)] for j in range(d)], 0.0, 1.0
    pivots, rest_min = [], 1.0
    left = list(range(d))
    for _ in range(d - dim):
        p = max(left, key=lambda i: abs(A[i][i]))
        piv = A[p][p]
        rest_min = min(rest_min, float(abs(piv) / scale))
        if piv == 0:
            break
        left.remove(p)
        pivots.append(p)
        for i in left:
            f = A[i][p] / piv
            if f:
                Ai, Ap = A[i], A[p]
                for j in left:
                    Ai[j] -= f * Ap[j]
    null_max = max([float(abs(A[i][j]) / scale) for i in left for j in left] + [0.0])
    # x_F = e_j, x_P = -G_PP^-1 G_Pj: back substitution through the pivots in reverse order
    vectors = []
    for j in left:
        x = [mp.mpf(0)] * d
        x[j] = mp.mpf(1)
        for t in range(len(pivots) - 1, -1, -1):
            p = pivots[t]
            # row p after its elimination step: A[p][p] x_p + sum over the rows eliminated later and the free ones = 0
            rest = pivots[t + 1:] + left
            x[p] = -mp.fsum(A[p][q] * x[q] for q in rest if x[q]) / A[p][p]
        vectors.append(x)
    return vectors, null_max, rest_min


def space(S, exps, weight, n_terms, n_out, expected, prec=256):
    """A basis of the forms of weight `weight` (see the module docstring): a list of series[j][n] (mpmath reals, n < n_out).

    `expected` is the dimension of the space, known exactly from the dimension formula.  G must have a null space of
    exactly that dimension: after `d - expected` elimination steps the remaining block must be below 10^-20 and every
    pivot above 10^-12, relative to the largest diagonal entry (in the runs of this package: about 10^-38, the resolution
    of the output of the program, against 10^-4 and more); otherwise SolverError is raised."""
    import mpmath as mp
    d = len(exps)
    G, X = unit_solutions(S, exps, weight, n_terms, n_out, prec)
    old = mp.mp.prec
    mp.mp.prec = prec
    try:
        vectors, null_max, rest_min = null_space(G, expected)
        if null_max > 1e-20 or rest_min < 1e-12:
            raise SolverError(f"the null space of dimension {expected} is not separated: remaining block {null_max:.1e}, "
                              f"smallest pivot {rest_min:.1e}")
        basis = []
        for v in vectors:
            support = [t for t in range(d) if v[t]]
            ser = [[v[j]] + [mp.fsum(v[t] * X[t][j][n] for t in support) for n in range(1, n_out)] for j in range(d)]
            basis.append(ser)
        return {"dim": expected, "basis": basis, "null_max": null_max, "rest_min": rest_min}
    finally:
        mp.mp.prec = old
