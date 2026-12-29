"""The commutant residue test in ball arithmetic (certified), for a representation rho = rho_V (x) conj(rho_U) of
voaclass.residue.representation (any object with its attributes: S(prec), exps, dual_exps(), conj, row_of, rep, size, polar,
vac, integral, U, hV, index, w).

What is certified, and from what:

  (R)  The weight-2 forms f of the dual representation (exponents (-e) mod 1).  Their number n is exact (the dimension formula,
       voaclass.residue.representation.dimension_formula, a lower bound).  voaclass.vvmf.certify (weight 2) proves that n free
       coefficients determine f (an upper bound), so the forms f_t with the unit vectors e_t as free values exist and are a
       basis.  The same certificate encloses their constant terms f_t[0] on the polar rows in balls: the residue equations
       sum_r size_r p_r f_t,r[0] = 0 hold for a true principal part p, so a p for which one of these ball sums excludes 0 fails
       (R).  The equations are never rounded to rationals; the points that survive form a certified superset of the solutions.
  (B)  Exact, from the integer rows of the vector (`rows`).
  (P), (T)  The weight-0 functions K of rho with component c in q^(e_c) C[[q]].  A certified 5 x 5 (in general rank x rank)
       non-singular minor of the ball matrix (size_r f_t,r[0]) shows that the equations have full rank, so the principal
       parts of K are the vectors determined by their values at the other polar rows (`free_polar`); voaclass.vvmf.certify
       (weight 0) proves that these values determine an F in K, and encloses all coefficients of the F_p with principal part
       p (if it exists: if it does not, p fails (R)).  A p is excluded when a ball of F_p contains no integer or only negative
       ones (P), when a ball of the reassembled rows sum_lambda chi_lambda X_(i, lambda) excludes the integer of the vector
       (T), or when a ball of F_p at a polar row not among the free ones excludes p_r (then F_p does not exist).

Nothing is recognized or rounded: an exclusion is a certified statement about the true forms and functions.  A principal part
that is not excluded is reported with the radii of its balls (a test that is passed is not a certified statement: the
balls contain the integers, they do not prove equality).

    equation_balls(rep, N, prec)            -> {"n_forms", "certificate" (public), "free", "matrix" [t][polar row] (acb), ...}
    functions_certificate(rep, eqs, N, prec)-> the weight-0 certificate with the free positions (r, 0), r in free_polar
    test(rep, eqs, kcert, rows, levels)     -> the certified test of one vector (rows: integers, convention of
                                               principal.candidate_rows)
    principal_parts(index, names)           -> the principal parts for a candidate, with verdicts (used by voaclass.classify)
"""
import functools
import time

from ..vvmf import certify
from . import principal, representation


def _ball_str(z, digits=8):
    return z.real.str(digits, radius=True) + ("" if z.imag.contains(0) and z.imag.rad() < 1e-30 else
                                              " + i " + z.imag.str(digits, radius=True))


def equation_balls(rep, N=12, prec=256):
    """The residue equations in balls: the weight-2 forms of the dual representation, their number from the dimension formula,
    the certified upper bound with the same number of free coefficients, and the constant terms of the basis forms (unit free
    values) on the polar rows, multiplied by the number of components of the row."""
    from flint import acb, acb_mat
    t0 = time.time()
    n = representation.dimension_formula(rep.S(128), rep.dual_exps(), rep.conj, weight=2)
    S = rep.S(prec)
    res = certify.dimension_bound(S, rep.dual_exps(), rep.row_of, n, N=N, prec=prec, weight=2)
    out = {"n_forms": n, "certificate": _public(res), "seconds_bound": res["seconds"]}
    if not res["certified"]:
        out["certified"] = False
        return out
    free = [tuple(x) for x in res["free"]]
    matrix = []
    for pos in free:
        enc = certify.enclose(res, {q: (1 if q == pos else 0) for q in free})
        matrix.append([rep.size[r] * enc[(r, 0)] for r in rep.polar])
    out["free"] = [list(x) for x in free]
    out["matrix"] = matrix
    out["max_radius"] = max((float(max(z.real.rad(), z.imag.rad())) for row in matrix for z in row), default=0.0)
    # a non-singular minor of full rank n (columns chosen on the midpoints by pivoted QR; certified by the ball determinant)
    import numpy as np
    import scipy.linalg as sla
    mid = np.array([[complex(z.mid()) for z in row] for row in matrix]) if n else np.zeros((0, len(rep.polar)))
    cols = []
    if n:
        _, _, piv = sla.qr(mid, pivoting=True, mode="economic")
        cols = sorted(int(c) for c in piv[:n])
        det = acb_mat([[matrix[t][c] for c in cols] for t in range(n)]).det()
        out["minor_determinant"] = _ball_str(det)
        out["full_rank"] = not det.contains(0)
    else:
        out["full_rank"] = True
    out["pivot_rows"] = [rep.polar[c] for c in cols]
    out["free_polar"] = [r for r in rep.polar if r not in out["pivot_rows"]]
    out["certified"] = bool(out["full_rank"])
    out["seconds"] = round(time.time() - t0, 2)
    return out


def functions_certificate(rep, eqs, N=16, prec=256):
    """The weight-0 functions K: dim K <= (polar rows) - rank, with the free coefficients those of q^(e_r) at the rows
    eqs["free_polar"] (certified; the result of voaclass.vvmf.certify.dimension_bound with its ball matrices)."""
    free = [(r, 0) for r in eqs["free_polar"]]
    return certify.dimension_bound(rep.S(prec), rep.exps, rep.row_of, len(free), free=free, N=N, prec=prec)


def residue_sums(eqs, rep, p):
    """The balls sum_r size_r p_r f_t,r[0] for the basis forms f_t (p: {row: integer}, rows not named are 0)."""
    from flint import acb
    return [sum((row[j] * p.get(r, 0) for j, r in enumerate(rep.polar)), acb(0)) for row in eqs["matrix"]]


def _integer_status(z):
    """'ok' (exactly one integer in the ball, >= 0), 'negative' (every real value < 0), 'not_integral' (no integer in the
    ball), 'undecided' (real radius >= 1/2 and not certainly negative)."""
    if not z.imag.contains(0):
        return "not_integral"
    re = z.real
    if re.rad() < 0.5:
        u = re.unique_fmpz()
        if u is None:
            return "not_integral"
        return "ok" if int(u) >= 0 else "negative"
    return "negative" if re.upper() < 0 else "undecided"


def reassemble(rep, series, n):
    """sum_lambda chi_lambda X_(i, lambda) for every V-module i in balls (principal.reassemble with acb series)."""
    from flint import acb
    U = rep.U
    out = []
    for i in range(len(rep.hV)):
        tot = [acb(0)] * n
        for a in range(len(U.labels)):
            k = rep.index[(i, a)]
            shift = U.h[a] + rep.w[k] - rep.hV[i]
            if shift.denominator != 1 or shift < 0:
                raise ArithmeticError("a component has a weight that does not match its V-module")
            shift = int(shift)
            u = U.series(a, n)
            x = series[rep.row_of[k]]
            for m in range(shift, n):
                tot[m] += sum((u[j] * x[m - shift - j] for j in range(m - shift + 1)), acb(0))
        out.append(tot)
    return out


def test(rep, eqs, kcert, rows, levels=10, free_integral=False, keep_series=False):
    """The certified test of one vector with integer rows `rows` (per V-module, convention of principal.candidate_rows, at
    least `levels` each).  Returns {"enumerated" (points tried), "survivors" (those that satisfy (B) and (R)): [{"principal_part",
    "excluded", "reason", ...}], "excluded" (every principal part excluded)}."""
    cand = {"rank": len(rows), "h": ["0"] * len(rows), "characters": rows}
    forced = [] if free_integral else list(rep.integral)
    free = [r for r in rep.polar if r != rep.vac and r not in forced]
    ineq = principal.bounds(rep, cand, free)
    upper = {}
    for r in free:
        b = [bound // c[r] for c, bound in ineq if r in c]
        if not b:
            raise ValueError(f"the row {rep.describe(r)} is not bounded by the first levels of the vector")
        upper[r] = min(b)
    out = {"free_rows": free, "upper_bounds": {str(r): v for r, v in upper.items()}}
    if any(v < 0 for v in upper.values()) or any(bound < 0 for _, bound in ineq):
        out.update(enumerated=0, survivors=[], excluded=True)
        return out
    pts, tried = _points(eqs, rep, free, ineq, upper)
    out["enumerated"] = tried
    survivors = []
    for pt in pts:
        p = {**dict(zip(free, pt)), rep.vac: 1}
        if all(z.contains(0) for z in residue_sums(eqs, rep, p)):
            survivors.append(p)
    out["survivors"] = [_judge(rep, kcert, eqs, p, rows, levels, keep_series) for p in survivors]
    out["excluded"] = all(s["excluded"] for s in out["survivors"])
    return out


def _points(eqs, rep, free, ineq, upper):
    """(points, number enumerated): a list of integer points 0 <= x_r <= upper[r], r in `free`, that satisfy the inequalities (B)
    and contains every one that satisfies (R).

    The n residue equations are solved for n of the unknowns, those with the widest ranges among which they are independent
    (a pivoted QR of the columns weighted by the ranges), so only the others are enumerated, coordinate by coordinate for all
    points at once.  The solved unknowns are x_piv = A y + b with A, b balls; they are evaluated in double precision, and a
    point is kept when each is within `tol` of an integer in its range, `tol` covering the radii and the rounding."""
    import numpy as np
    import scipy.linalg as sla
    from flint import acb_mat
    m, n = len(free), eqs["n_forms"]
    col = {r: j for j, r in enumerate(rep.polar)}
    M = [[row[col[r]] for r in free] for row in eqs["matrix"]]
    rhs = [-row[col[rep.vac]] for row in eqs["matrix"]]
    piv = []
    if n and m >= n:
        mid = np.array([[complex(z.mid()) for z in row] for row in M]) * np.array([upper[r] + 1e-3 for r in free])
        _, R, order = sla.qr(mid, pivoting=True, mode="economic")
        piv = sorted(int(k) for k in order[:n])
        try:
            inv = acb_mat([[M[t][k] for k in piv] for t in range(n)]).inv()
        except ZeroDivisionError:                                  # some equations involve the vacuum only, or not independent
            piv = []
    rest = [k for k in range(m) if k not in piv]
    ups = [upper[r] for r in free]
    rules = [([c.get(r, 0) for r in free], bound) for c, bound in ineq]
    P = np.zeros((1, 0), dtype=np.int64)
    C = np.array([[c[k] for k in rest] for c, _ in rules], dtype=np.int64).reshape(len(rules), len(rest))
    bnd = np.array([b for _, b in rules], dtype=np.int64)
    for t, k in enumerate(rest):
        v = np.arange(ups[k] + 1)
        P = np.hstack([np.repeat(P, len(v), axis=0), np.tile(v, len(P))[:, None]])
        P = P[np.all(P @ C[:, :t + 1].T <= bnd, axis=1)]
        if len(P) > 5 * 10 ** 7:
            raise ValueError("too many points to enumerate")
    tried = len(P)
    X = np.zeros((tried, m), dtype=np.int64)
    X[:, rest] = P
    if piv:
        A = inv * acb_mat([[-M[t][k] for k in rest] for t in range(n)]) if rest else None
        b = inv * acb_mat([[z] for z in rhs])
        rad = lambda z: float(z.real.rad()) + float(z.imag.rad())                                               # noqa: E731
        Am = np.array([[complex(A[a, e].mid()) for e in range(len(rest))] for a in range(n)]).reshape(n, len(rest))
        bm = np.array([complex(b[a, 0].mid()) for a in range(n)])
        tol = np.array([rad(b[a, 0]) + sum((rad(A[a, e]) + 2.0 ** -40 * abs(Am[a, e])) * ups[k] for e, k in enumerate(rest))
                        + 2.0 ** -40 * (1 + abs(bm[a])) for a in range(n)])
        if not np.all(tol < 0.25):
            raise ArithmeticError("the residue equations are not enclosed well enough")
        Y = P @ Am.T + bm
        near = np.rint(Y.real)
        ok = np.all((np.abs(Y.real - near) <= tol) & (np.abs(Y.imag) <= tol) & (near >= 0) & (near <= np.array([ups[k] for k in piv])), axis=1)
        X[:, piv] = near.astype(np.int64)
        X = X[ok]
    full = np.array([c for c, _ in rules], dtype=np.int64).reshape(len(rules), m)
    X = X[np.all(X @ full.T <= bnd, axis=1)]
    return [tuple(int(v) for v in x) for x in X], tried


@functools.lru_cache(maxsize=None)
def principal_parts(index, names, levels=10, free_integral=False):
    """The principal parts of the multiplicity function of U = the product of `names` in candidate `index` that satisfy (B) and (R),
    with certified verdicts, in the layout of principal.judge: [{"principal_part": [{..., "p"}], "survives", "vacuum" (integers, or
    None when a part is excluded), "non_negative", "rows_reproduced", "matches_candidates"}].  free_integral=False puts the
    non-vacuum components of integral weight to 0 at weight 0; the caller must justify it."""
    from .. import data
    from . import principal, representation
    cand = data.candidate(index)
    rep = representation.commutant_rep(cand["atlas_id"], cand["c"], tuple(names))
    eqs = equation_balls(rep)
    fun = functions_certificate(rep, eqs) if eqs["certified"] else {"certified": False}
    if not fun["certified"]:
        raise ArithmeticError(f"candidate {index}, {names}: the spaces of the residue test are not certified")
    res = test(rep, eqs, fun, principal.candidate_rows(cand, levels + 2), levels=levels, free_integral=free_integral,
               keep_series=True)
    out = []
    for v in res["survivors"]:
        part = [{**rep.describe(int(r)), "p": n} for r, n in sorted(v["principal_part"].items(), key=lambda t: int(t[0])) if n]
        new = {"principal_part": part, "survives": not v["excluded"], "non_negative": not v["excluded"], "vacuum": None,
               "rows_reproduced": not v["excluded"], "matches_candidates": [], "reason": v["reason"]}
        if not v["excluded"]:
            series = [[int(z.real.unique_fmpz()) for z in row] for row in v["series"]]
            got = principal.reassemble(rep, series, levels)
            new.update(vacuum=series[rep.vac], matches_candidates=principal.matching_candidates(cand, got),
                       rows_reproduced=got == principal.candidate_rows(cand, levels))
            new["survives"] = new["rows_reproduced"]
        out.append(new)
    return out


def _judge(rep, kcert, eqs, p, rows, levels, keep_series=False):
    from flint import acb
    vals = {(r, 0): p.get(r, 0) for r in eqs["free_polar"]}
    enc = certify.enclose(kcert, vals)
    N = kcert["certificate"]["N"]
    if levels > N:
        raise ValueError("levels > N of the weight-0 certificate")
    rec = {"principal_part": {str(r): v for r, v in sorted(p.items()) if r != rep.vac}, "excluded": False, "reason": None}
    # a polar row outside the free ones: its ball must contain p_r, else F_p does not exist
    for r in eqs["pivot_rows"]:
        if not enc[(r, 0)].contains(acb(p.get(r, 0))):
            rec.update(excluded=True, reason=f"(R): the function with these free values has {_ball_str(enc[(r, 0)])} at row {r}")
            return rec
    series = [[enc[(r, n)] for n in range(levels)] for r in range(rep.R)]
    if keep_series:
        rec["series"] = series
    status = {}
    for r in range(rep.R):
        for n in range(levels):
            s = _integer_status(series[r][n])
            status[s] = status.get(s, 0) + 1
            if s in ("negative", "not_integral") and not rec["excluded"]:
                rec.update(excluded=True, reason=f"(P): coefficient {n} of row {r} is {_ball_str(series[r][n])} ({s})")
    rec["coefficient_status"] = status
    rec["max_radius"] = max(float(max(z.real.rad(), z.imag.rad())) for row in series for z in row)
    rec["vacuum"] = [_ball_str(z, 12) for z in series[rep.vac]]
    got = reassemble(rep, series, levels)
    mismatch = [(i, n) for i in range(len(rows)) for n in range(levels) if not got[i][n].contains(acb(rows[i][n]))]
    rec["mismatch"] = [{"V_module": i, "level": n, "reassembled": _ball_str(got[i][n], 12), "vector": rows[i][n]}
                       for i, n in mismatch[:4]]
    rec["rows_contain_vector"] = not mismatch
    if mismatch and not rec["excluded"]:
        rec.update(excluded=True, reason="(T): the reassembled rows exclude the vector")
    return rec


def _public(res):
    keys = ("certified", "d", "unknowns", "equations", "free", "N", "J", "y0", "prec", "sigma", "B", "eta", "inv_norm",
            "kappa_log10", "reason", "seconds", "weight")
    return {k: v for k, v in certify.public(res).items() if k in keys}
