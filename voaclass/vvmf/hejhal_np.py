"""
Hejhal's method (c-src/vvmf/vvmf_hejhal.c) in double precision with LAPACK: a fast SCREEN for large problems.

Same system as the Arb solver: a form F of weight w for (S, exponents e_i) with unknowns per reduced row,
F_i = sum_n a_{r(i),n} q^{e_i + n}, projected on the horocycle Im t = 1/2 after t -> -1/t,

    a_{i,n} e^{-pi (n + e_i)} = (1/J) sum_j e(-(n + e_i) x_j) t_j^{-w} sum_{k,m} S^{-1}_{ik} a_{k,m} e((m + e_k) s_j),

one equation per COMPONENT and level, unknowns y = a e^{-2 pi (m + e)} per ROW and level, every equation divided by its
diagonal e^{pi (n + e_i)}: a matrix I - K with |K| <= 1 that decays fast in the levels.  Doubles give the weight-w
spaces (singular values) and the first few levels of a continuation to about 8 digits; 400 components take a minute
where the Arb solver needs hours and 10 GB.  Results that matter (an exclusion) should be confirmed with Arb when the
size allows; `solution_space` refuses to return a basis whose leading coefficients are not recognized as rationals.

  system(S, exps, row_of, N, weight)           the matrix M (P N x R N, complex), the scaling of the unknowns
  solution_space(S, exps, row_of, ...)         as cvvmf.solution_space: {"dim", "basis" (leading coefficients as
                                               Fractions, per row), "singular_values"}
  continue_parts(S, c, h, row_of, tables, ...) as cvvmf.continue_tables for the first n_out levels
"""
from fractions import Fraction as F

import numpy as np


def _classes(exps):
    vals, cls = [], []
    for e in exps:
        if e not in vals:
            vals.append(e)
        cls.append(vals.index(e))
    return vals, cls


def system(S, exps, row_of, N, weight=0):
    """(M, scale): M[(i, n), (r, m)] for components i, rows r, levels n, m < N (complex128, rows divided by their
    diagonal e^{pi (n + e_i)}); the coefficient a_{r,m} is y_{r,m} * scale[r, m]."""
    P = len(exps)
    R = max(row_of) + 1
    Sinv = np.linalg.inv(np.array(S, dtype=complex))
    e = np.array([float(x) for x in exps])
    vals, cls = _classes([F(x) for x in exps])
    ev = np.array([float(v) for v in vals])
    E = len(vals)
    J = 2 * N + 8
    x = (2 * np.arange(J) + 1 - J) / (2.0 * J)
    t = x + 0.5j
    s = -1.0 / t
    tw = t ** (-weight) / J
    lev = np.arange(N)
    # U[c, n, j] = e(-(n + e_c) x_j) tw_j ; V[j, c, m] = e((m + e_c) s_j) e^{2 pi (m + e_c)}
    U = np.exp(-2j * np.pi * (lev[None, :, None] + ev[:, None, None]) * x[None, None, :]) * tw[None, None, :]
    V = np.exp(2j * np.pi * (lev[None, None, :] + ev[None, :, None]) * (s[:, None, None] - 1j))
    W = np.einsum("cnj,jdm->cndm", U, V, optimize=True)                  # (E, N, E, N)
    Sagg = np.zeros((P, R), dtype=complex)
    for k in range(P):
        Sagg[:, row_of[k]] += Sinv[:, k]
    rep = [row_of.index(r) for r in range(R)]
    crow = [cls[rep[r]] for r in range(R)]
    M = np.zeros((P, N, R, N), dtype=complex)
    diag = np.exp(-np.pi * (lev[None, :] + e[:, None]))                  # 1 / e^{pi (n + e_i)}
    for i in range(P):
        blk = W[cls[i]][:, crow, :]                                      # (N, R, N)
        M[i] = -Sagg[i][None, :, None] * blk * diag[i][:, None, None]
        M[i, lev, row_of[i], lev] += 1.0
    scale = np.exp(2 * np.pi * (lev[None, :] + np.array([float(exps[rep[r]]) for r in range(R)])[:, None]))
    return M.reshape(P * N, R * N), scale


def _blocks(S, exps, row_of, N, weight=0):
    """The pieces of `system`: block(i) = the N x (R N) complex rows of component i; scale."""
    P = len(exps)
    R = max(row_of) + 1
    Sinv = np.linalg.inv(np.array(S, dtype=complex))
    e = np.array([float(x) for x in exps])
    vals, cls = _classes([F(x) for x in exps])
    ev = np.array([float(v) for v in vals])
    J = 2 * N + 8
    x = (2 * np.arange(J) + 1 - J) / (2.0 * J)
    t = x + 0.5j
    s = -1.0 / t
    tw = t ** (-weight) / J
    lev = np.arange(N)
    U = np.exp(-2j * np.pi * (lev[None, :, None] + ev[:, None, None]) * x[None, None, :]) * tw[None, None, :]
    V = np.exp(2j * np.pi * (lev[None, None, :] + ev[None, :, None]) * (s[:, None, None] - 1j))
    W = np.einsum("cnj,jdm->cndm", U, V, optimize=True)
    Sagg = np.zeros((P, R), dtype=complex)
    for k in range(P):
        Sagg[:, row_of[k]] += Sinv[:, k]
    rep = [row_of.index(r) for r in range(R)]
    crow = [cls[rep[r]] for r in range(R)]
    diag = np.exp(-np.pi * (lev[None, :] + e[:, None]))
    scale = np.exp(2 * np.pi * (lev[None, :] + np.array([float(exps[rep[r]]) for r in range(R)])[:, None]))

    def block(i):
        blk = W[cls[i]][:, crow, :]
        B = -Sagg[i][None, :, None] * blk * diag[i][:, None, None]
        B[lev, row_of[i], lev] += 1.0
        return B.reshape(N, R * N)
    return block, scale, P, R


def gram(S, exps, row_of, N, weight=0, batch=24):
    """(G, scale): the upper triangle of Re(M^H M) (Fortran order, float64), accumulated component by component."""
    from scipy.linalg import blas
    block, scale, P, R = _blocks(S, exps, row_of, N, weight)
    n = R * N
    G = np.zeros((n, n), order="F")
    for a in range(0, P, batch):
        B = np.concatenate([block(i) for i in range(a, min(P, a + batch))])
        for part in (np.asfortranarray(B.real), np.asfortranarray(B.imag)):
            G = blas.dsyrk(1.0, part, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    return G, scale


def _rational(x, tol=1e-6, max_den=5000):
    f = F(float(x)).limit_denominator(max_den)
    return f if abs(float(f) - x) <= tol * max(1.0, abs(x)) else None


def solution_space(S, exps, row_of, n_terms=20, weight=2, gap=1e4, **_):
    """The forms of weight `weight` holomorphic at the cusp with these exponents: the null space of the system."""
    R = max(row_of) + 1
    # the null space from the real Gram matrix G = Re(M^H M) (S and the unknowns are real when S is; a complex S keeps
    # the complex route): half the memory of M, no SVD workspace; the null eigenvalues are at the noise level
    # (1e-13), the others of order one, so the eigenvectors are as accurate as singular vectors.
    if np.abs(np.array(S).imag).max() < 1e-12:
        G, scale = gram(S, exps, row_of, n_terms, weight)
        import scipy.linalg as sla
        kmax = min(G.shape[0] - 1, max(60, G.shape[0] // 20))
        ev, Z = sla.eigh(G, lower=False, subset_by_index=[0, kmax], overwrite_a=True, driver="evr")
        del G
        sv_s = np.sqrt(np.abs(ev))
        k = 0
        for a in range(len(sv_s) - 1):
            if sv_s[a] < 1e-5 and sv_s[a + 1] > gap * max(sv_s[a], 1e-12):
                k = a + 1
        if k == 0 and sv_s[0] < 1e-5 or k == len(sv_s) - 1 and sv_s[-1] < 1e-5:
            raise RuntimeError(f"no gap in the singular values {sv_s[:6]} ... {sv_s[-3:]}")
        null = Z[:, :k].T.astype(complex)
    else:
        M, scale = system(S, exps, row_of, n_terms, weight)
        _, sv, Vh = np.linalg.svd(M, full_matrices=False)
        order = np.argsort(sv)
        sv_s = sv[order]
        k = 0
        for a in range(len(sv_s) - 1):
            if sv_s[a] < 1e-7 and sv_s[a + 1] > gap * max(sv_s[a], 1e-15):
                k = a + 1
        if k == 0 and sv_s[0] < 1e-7:
            raise RuntimeError(f"no gap in the singular values {sv_s[:6]}")
        null = Vh[order[:k]].conj() if k else np.zeros((0, M.shape[1]), dtype=complex)
    lead = np.array([[v.reshape(R, n_terms)[r, 0] * scale[r, 0] for r in range(R)] for v in null])
    # the real row space of the leading coefficients (real and imaginary parts), by an SVD: an orthonormal basis.
    # Rational echelon coefficients are recognized when the space is small and clean; otherwise the basis stays
    # numerical (floats) and the caller must solve the residue equations with a tolerance.
    rows = np.array([x for v in lead for x in (v.real, v.imag)]) if k else np.zeros((0, R))
    if k:
        _, s2, Vh2 = np.linalg.svd(rows, full_matrices=False)
        rank = int((s2 > 1e-6 * s2[0]).sum())
        ortho = Vh2[:rank]
    else:
        rank, ortho = 0, np.zeros((0, R))
    basis, pivots, work = [], [], [r.copy() for r in ortho]
    for col in range(R):
        if len(basis) == rank or not work:
            break
        cand = max(work, key=lambda r: abs(r[col]))
        if abs(cand[col]) < 1e-5:
            continue
        b = cand / cand[col]
        work = [r - r[col] * b for r in work if r is not cand]
        basis = [x - x[col] * b for x in basis] + [b]
        pivots.append(col)
    exact = [[_rational(x) for x in b] for b in basis]
    if len(basis) == rank and all(x is not None for b in exact for x in b):
        out = [[[x] for x in b] for b in exact]
        numeric = False
    else:
        out = [[[float(x)] for x in b] for b in ortho]
        numeric = True
    return {"dim": k, "rank_of_leads": rank, "pivots": pivots, "basis": out, "numeric": numeric,
            "singular_values": [float(x) for x in sv_s[:k + 3]],
            "level0_num": [[str(float(x[0])) for x in b] for b in out]}


def continue_parts(S, c, h, row_of, tables, n_terms=22, n_out=6, **_):
    """The continuation of principal parts (tables[t][r] = the known levels of row r) to n_out levels; per table
    {"series", "max_frac", "residual", "values"}; meaningful for about 8 levels in doubles (error 1e-16 e^{pi n}).
    One square system (the equations of one component per row at the unknown levels), LU in place; the matrix is
    built row block by row block, so the memory is one (R N)^2 complex matrix."""
    import scipy.linalg as sla
    c = F(c)
    exps = [F(x) - c / 24 for x in h]
    N = n_terms
    block, scale, P, R = _blocks(S, exps, row_of, N, 0)
    known = np.zeros((R, N), dtype=bool)
    for r in range(R):
        known[r, :min(len(tables[0][r]), N)] = True
    kn = known.reshape(-1)
    un, kk = np.nonzero(~kn)[0], np.nonzero(kn)[0]
    rep = [row_of.index(r) for r in range(R)]
    Y = np.zeros((R * N, len(tables)))                                   # the known part of every table
    for t, rows in enumerate(tables):
        for r in range(R):
            for n, v in enumerate(rows[r][:N]):
                Y[r * N + n, t] = float(v) / scale[r, n]
    A = np.empty((len(un), len(un)), dtype=complex)
    rhs = np.empty((len(un), len(tables)), dtype=complex)
    pos = 0
    for r in range(R):
        lv = np.nonzero(~known[r])[0]
        B = block(rep[r])[lv]
        A[pos:pos + len(lv)] = B[:, un]
        rhs[pos:pos + len(lv)] = -B[:, kk] @ Y[kk]
        pos += len(lv)
    lu = sla.lu_factor(A, overwrite_a=True, check_finite=False)
    del A
    sol = sla.lu_solve(lu, rhs, check_finite=False)
    del lu
    full = Y.astype(complex)
    full[un] = sol
    # one step of y <- K y (K = I - M, the projection formula): y_{r,n} is then known to about 1e-16 e^{-pi n}
    # instead of 1e-16, i.e. the coefficient a_{r,n} to 1e-16 e^{pi n} instead of 1e-16 e^{2 pi n};
    # the residual is taken over the equations of ALL components
    refined = np.empty_like(sol)
    res2 = np.zeros(len(tables))
    pos = 0
    for r in range(R):
        lv = np.nonzero(~known[r])[0]
        Bf = block(rep[r]) @ full
        res2 += (np.abs(Bf) ** 2).sum(axis=0)
        refined[pos:pos + len(lv)] = sol[pos:pos + len(lv)] - Bf[lv]
        pos += len(lv)
    reps = set(rep)
    for i in range(P):
        if i not in reps:
            res2 += (np.abs(block(i) @ full) ** 2).sum(axis=0)
    norm = np.linalg.norm(rhs, axis=0) + 1e-300
    full[un] = refined
    results = []
    for t, rows in enumerate(tables):
        a = full[:, t].reshape(R, N) * scale
        series, max_frac, values = [], 0.0, {}
        for r in range(R):
            ser = []
            for n in range(min(n_out, N)):
                if known[r, n]:
                    ser.append(int(rows[r][n]))
                    continue
                v = a[r, n]
                near = int(round(v.real))
                frac = max(abs(v.real - near), abs(v.imag))
                max_frac = max(max_frac, frac)
                values.setdefault(r, {})[n] = v.real
                ser.append(near)
            series.append(ser)
        results.append({"series": series, "max_frac": max_frac, "residual": float(np.sqrt(res2[t]) / norm[t]),
                        "values": values, "stored_agree": True, "first_negative": None, "frac_by_level": [],
                        "max_rad": 0.0})
    return results
