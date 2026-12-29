"""
Exact continuation of a character table: the weight-0 vector-valued modular function it is the
beginning of.

A character vector chi_i = q^{h_i - c/24} sum_n a_{i,n} q^n of a modular datum (S, T) is a
weight-0 vector-valued modular function of the representation rho.  Such a function is fixed by
its principal part (up to rho-invariant constant vectors, which a table also stores), so a table
that holds every term of exponent <= 0 -- any table of depth >= 1 at c <= 24 -- has at most ONE
continuation.  This module computes it:

    chi(-1/tau) = S chi(tau)

is imposed at sample points tau around i on the series truncated at `n_terms`; the stored levels
are moved to the right-hand side and the remaining coefficients are the least-squares solution,
solved in ball arithmetic (python-flint) at `prec` bits.  T-covariance is built into the exponents.
The result is rounded; `continue_table` reports the distance to the integers, the least-squares
residual and the first negative coefficient.  A table whose continuation is not integral, or not
non-negative, or whose own deeper stored levels disagree with the continuation of its first levels,
is the character table of no VOA with this modular datum.  `max_rad` is the largest ball
radius of a computed coefficient: when it is not small the precision was too low for the size of
the system (the normal equations square its condition number) and the run says nothing.

`solution_space` gives instead the whole affine family: the continuation as a linear function of
chosen free coefficients (default: every level-0 slot), with the consistency conditions among them.

Conventions: weights h_i in [0, 1) (the search's h mod 1), one series per reduced row (a conjugate
pair shares its row), `rows[r]` = state counts of row r from q^{h_r - c/24}.
"""

from fractions import Fraction

from flint import acb, arb, arb_mat, ctx


def _exp2pii(z):
    return (acb(0, 2) * acb.pi() * z).exp()


def sample_points(n_points, radius=0.32):
    """Points around tau = i (three circles, staggered)."""
    pts = []
    rings = (radius, 0.66 * radius, 0.33 * radius)
    per = -(-n_points // len(rings))
    for k, r in enumerate(rings):
        for m in range(per):
            ang = 2 * acb.pi() * (acb(m) + acb(k) / 3) / per
            pts.append(acb(0, 1) + acb(r) * (acb(0, 1) * ang).exp())
    return pts[:n_points]


def _system(S, exps, row_of, n_terms, points, weight=0):
    """Complex matrix rows (one per (point, primary)), columns (row r, level n), scaled by q0^n."""
    P = len(exps)
    R = max(row_of) + 1
    members = [[j for j in range(P) if row_of[j] == r] for r in range(R)]
    q0 = (-2 * acb.pi()).exp()
    out = []
    for tau in points:
        q = _exp2pii(tau)
        qt = _exp2pii(-1 / tau)
        lq, lqt = q.log(), qt.log()
        # q^{e} for fractional e through the principal log of q = exp(2 pi i tau): use tau itself
        def powq(t, e):
            return (acb(0, 2) * acb.pi() * t * e).exp()
        qn = [(q / q0) ** n for n in range(n_terms)]
        qtn = [(qt / q0) ** n for n in range(n_terms)]
        for i in range(P):
            row = []
            for r in range(R):
                e = acb(exps[members[r][0]].numerator) / exps[members[r][0]].denominator
                left = powq(-1 / tau, e) * tau ** (-weight) if row_of[i] == r else acb(0)
                right = sum((S[i][j] for j in members[r]), acb(0)) * powq(tau, e)
                for n in range(n_terms):
                    row.append(left * qtn[n] - right * qn[n])
            out.append(row)
    return out, q0


def _lstsq_many(rows_c, knowns, n_cols):
    """Least squares over the reals of a complex system for several right-hand sides at once;
    `knowns` = list of {column: value} with the SAME columns.  Returns a list of
    (solution dict column -> arb, residual norm as float)."""
    cols = set(knowns[0])
    if any(set(k) != cols for k in knowns):
        raise ValueError("the tables must fix the same coefficients")
    free = [k for k in range(n_cols) if k not in cols]
    idx = {k: t for t, k in enumerate(free)}
    kn = sorted(cols)
    m, T = len(rows_c), len(knowns)
    A = arb_mat(2 * m, len(free))
    K = arb_mat(2 * m, len(kn))
    for a, row in enumerate(rows_c):
        for k in free:
            A[2 * a, idx[k]] = row[k].real
            A[2 * a + 1, idx[k]] = row[k].imag
        for t, k in enumerate(kn):
            K[2 * a, t] = -row[k].real
            K[2 * a + 1, t] = -row[k].imag
    V = arb_mat(len(kn), T)
    for j, known in enumerate(knowns):
        for t, k in enumerate(kn):
            V[t, j] = acb(known[k]).real
    b = K * V
    At = A.transpose()
    x = (At * A).solve(At * b)
    res = A * x - b
    out = []
    for j in range(T):
        r2 = sum(float(res[i, j].mid()) ** 2 for i in range(2 * m))
        out.append(({k: x[idx[k], j] for k in free}, r2 ** 0.5))
    return out


def _lstsq(rows_c, known, n_cols):
    return _lstsq_many(rows_c, [known], n_cols)[0]


def continue_table(S, c, h, row_of, rows, n_terms=36, n_out=24, use_levels=None, prec=3000,
                   oversample=1.4):
    """One table: see continue_tables."""
    return continue_tables(S, c, h, row_of, [rows], n_terms, n_out, use_levels, prec, oversample)[0]


def continue_tables(S, c, h, row_of, tables, n_terms=36, n_out=24, use_levels=None, prec=3000,
                    oversample=1.4):
    """
    The continuations of several tables of one datum (state counts per reduced row), with one
    factorization; the tables are cut to their common row lengths.

    S       N_P x N_P matrix of acb (or complex); c, h Fractions (h_i in [0, 1), all primaries)
    row_of  reduced row of each primary
    use_levels  how many stored levels of each row are used as input (default: all); the others
                are predicted and compared (`stored_agree`)
    Returns {series (ints, n_out per row), max_frac and frac_by_level (distance to the integers; the
             levels near n_terms feel the truncation),
             residual, stored_agree, first_negative}.
    """
    old = ctx.prec
    ctx.prec = prec
    try:
        c = Fraction(c)
        exps = [Fraction(x) - c / 24 for x in h]
        R = max(row_of) + 1
        P = len(h)
        S = [[acb(z) for z in row] for row in S]
        n_pts = int(oversample * R * n_terms / P) + 2
        sys_rows, q0 = _system(S, exps, row_of, n_terms, sample_points(n_pts))
        lens = [min(len(t[r]) for t in tables) for r in range(R)]
        if use_levels is not None:
            lens = [min(use_levels, m) for m in lens]
        knowns = []
        for rows in tables:
            known = {}
            for r in range(R):
                for n in range(min(lens[r], n_terms)):
                    known[r * n_terms + n] = acb(int(rows[r][n])) * q0 ** n
            knowns.append(known)
        results = []
        for rows, known, (sol, residual) in zip(tables, knowns, _lstsq_many(sys_rows, knowns, R * n_terms)):
            series, max_frac, agree, first_neg = [], 0.0, True, None
            frac_by_level = [0.0] * n_out
            max_rad = 0.0
            for r in range(R):
                out = []
                for n in range(n_out):
                    k = r * n_terms + n
                    if k in known:
                        out.append(int(rows[r][n]))
                        continue
                    v = (acb(sol[k]) / q0 ** n).real
                    max_rad = max(max_rad, float(v.rad()))
                    try:
                        near = int((v.mid() + arb(1) / 2).floor().unique_fmpz())
                    except (ValueError, TypeError):
                        near, max_rad = 0, float("inf")
                    frac = abs(float((v - near).mid()))
                    max_frac = max(max_frac, frac)
                    frac_by_level[n] = max(frac_by_level[n], frac)
                    out.append(near)
                    if n < len(rows[r]) and near != int(rows[r][n]):
                        agree = False
                    if near < 0 and first_neg is None:
                        first_neg = (r, n, near)
                series.append(out)
            results.append({"series": series, "max_frac": max_frac, "residual": residual,
                            "stored_agree": agree, "first_negative": first_neg,
                            "frac_by_level": frac_by_level, "max_rad": max_rad})
        return results
    finally:
        ctx.prec = old


# ---------------------------------------------------------------------------
# the whole space of modular functions with given exponents
# ---------------------------------------------------------------------------

def _rationalize(x, max_den=10 ** 6, tol=1e-18):
    """The Fraction nearest to the mpmath number x with denominator <= max_den; None when x is
    not within tol * max(1, |x|) of it."""
    import mpmath as mp
    f = Fraction(int(mp.nint(x * 10 ** 40)), 10 ** 40).limit_denominator(max_den)
    return f if abs(x - mp.mpf(f.numerator) / f.denominator) < tol * max(1, abs(x)) else None


def solution_space(S, exps, row_of, n_terms=24, n_out=16, prec=3000, oversample=1.4, zero_tol=1e-30,
                   weight=0):
    """
    Every vector-valued modular form F of weight `weight` (F(-1/tau) = tau^weight S F(tau); default 0)
    of the representation with S-matrix `S` whose
    component i is q^{exps[i]} (a_0 + a_1 q + ...): the T-matrix is exp(2 pi i exps).  With all
    exps > -1 the level-0 coefficients determine F (a function vanishing at the cusp is zero), so
    the space is a subspace U of the level-0 vectors; it is found as the null space of the
    least-squares residual and returned in echelon form:

        {"dim", "pivots" (rows), "basis": [series per reduced row, Fractions, n_out terms], "level0"}

    basis[k] has level-0 coefficient 1 at pivots[k] and 0 at the other pivots.  Components that
    share a row (row_of) are forced equal.  `exps` are Fractions, one per component.
    """
    import mpmath as mp
    old = ctx.prec
    ctx.prec = prec
    try:
        exps = [Fraction(e) for e in exps]
        if any(e <= -1 for e in exps):
            raise ValueError("exponents must be > -1")
        R = max(row_of) + 1
        P = len(exps)
        S = [[acb(z) for z in row] for row in S]
        n_pts = int(oversample * R * n_terms / P) + 2
        rows_c, q0 = _system(S, exps, row_of, n_terms, sample_points(n_pts), weight)
        par = [r * n_terms for r in range(R)]
        free = [k for k in range(R * n_terms) if k % n_terms]
        idx = {k: t for t, k in enumerate(free)}
        m = len(rows_c)
        A = arb_mat(2 * m, len(free))
        K = arb_mat(2 * m, R)
        for a, row in enumerate(rows_c):
            for k in free:
                A[2 * a, idx[k]] = row[k].real
                A[2 * a + 1, idx[k]] = row[k].imag
            for r, k in enumerate(par):
                K[2 * a, r] = -row[k].real
                K[2 * a + 1, r] = -row[k].imag
        At = A.transpose()
        X = (At * A).solve(At * K)                      # free coefficients per unit level-0 vector
        Res = A * X - K
        G = Res.transpose() * Res                       # R x R Gram matrix of the residual map
        mp.mp.prec = prec // 2
        Gm = mp.matrix(R, R)
        for i in range(R):
            for j in range(R):
                Gm[i, j] = mp.mpf(G[i, j].mid().str(prec // 4, radius=False))
        ev, evec = mp.eigsy(Gm)
        null = [[evec[i, k] for i in range(R)] for k in range(R) if abs(ev[k]) < zero_tol]
        # echelon form of the null space
        pivots = []
        rows = [list(v) for v in null]
        for col in range(R):
            k = len(pivots)
            if k == len(rows):
                break
            piv = max(range(k, len(rows)), key=lambda t: abs(rows[t][col]))
            if abs(rows[piv][col]) < mp.mpf(10) ** (-prec // 20):
                continue
            rows[k], rows[piv] = rows[piv], rows[k]
            lead = rows[k][col]
            rows[k] = [x / lead for x in rows[k]]
            for t in range(len(rows)):
                if t != k:
                    f = rows[t][col]
                    rows[t] = [x - f * y for x, y in zip(rows[t], rows[k])]
            pivots.append(col)
        basis = rows[:len(pivots)]
        out_basis, level0 = [], []
        for p in basis:
            lv = [_rationalize(x) for x in p]
            series = []
            for r in range(R):
                ser = [lv[r]]
                for n in range(1, n_out):
                    val = sum((X[idx[r * n_terms + n], j] * acb(mp.nstr(p[j], prec // 4)) for j in range(R)), acb(0))
                    v = mp.mpf((acb(val) / q0 ** n).real.mid().str(prec // 4, radius=False))
                    ser.append(_rationalize(v))
                series.append(ser)
            out_basis.append(series)
            level0.append(lv)
        return {"dim": len(basis), "pivots": pivots, "basis": out_basis, "level0": level0,
                "eigenvalues": [float(abs(x)) for x in ev]}
    finally:
        ctx.prec = old
