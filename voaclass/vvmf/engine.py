"""
The continuation of character tables and the spaces of weight-w forms through the C program
c-src/vvmf/vvmf_solve (Arb ball arithmetic; `make -C c-src/vvmf`).

Same results as voaclass.vvmf.continuation.continue_tables / solution_space, with a different solver:
the least-squares problem is solved by Householder QR in midpoint arithmetic instead of through
the normal equations (which square the condition number and so need twice the precision), and
the sample points are taken from one quadrant of the symmetries tau -> -conj tau, -1/tau, so no
equation is repeated.  The C code runs its column updates on several threads.  The program runs as a subprocess (its memory is its own and is freed
when it exits).

  available()                 is the program built?
  continue_tables(...)        as vc.continue_tables, plus "check_residual" per table
  solution_space(...)         as vc.solution_space (weight w), the null space of the check residuals
"""

import os
import subprocess
from fractions import Fraction

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(_ROOT, "c-src", "vvmf", "vvmf_solve")
EXE_HEJHAL = os.path.join(_ROOT, "c-src", "vvmf", "vvmf_hejhal")
# the method: "qr" (vvmf_solve: least squares near tau = i, thousands of bits) or "hejhal" (vvmf_hejhal: Fourier
# projection on the horocycle Im tau = 1/2, a square well-conditioned system; same input and output).  Hejhal's
# method needs far less precision: the working precision of a call is capped at HEJHAL_PREC bits.
# "np": the same method in doubles with LAPACK (voaclass/vvmf/hejhal_np.py), a screen for problems too large for Arb.
METHOD = os.environ.get("VVMF_METHOD", "hejhal")
HEJHAL_PREC = int(os.environ.get("VVMF_HEJHAL_PREC", "640"))


def _exe():
    return EXE_HEJHAL if METHOD == "hejhal" and os.path.exists(EXE_HEJHAL) else EXE


def _prec(prec):
    return min(prec, HEJHAL_PREC) if _exe() == EXE_HEJHAL else prec


def _terms(n_terms, n_out):
    """Hejhal's method: the truncation error of the level n is of size e^(pi n - 2 pi N) a_N, so N = n_out + 14 (at
    least 20) levels are enough for 40 digits; more only costs time and memory."""
    return min(n_terms, max(n_out + 14, 20)) if _exe() == EXE_HEJHAL else n_terms


def available():
    return os.path.exists(_exe()) and os.access(_exe(), os.X_OK)


class SolveFailed(RuntimeError):
    """The factorization met a zero column (raise the precision or the oversampling)."""


def _dec(x, digits):
    """A decimal string of the midpoint of an arb, one token (a ball around 0 prints as "0")."""
    m = x.mid()
    if m == 0:
        return "0"
    t = m.str(digits, radius=False)
    if " " in t or "[" in t:
        raise ValueError(f"cannot write {x} as one decimal token")
    return t


def _header(mode, prec, S, exps, row_of, n_terms, n_out, weight, oversample, threads):
    P = len(exps)
    R = max(row_of) + 1
    digits = int(prec * 0.30103) + 20
    out = [f"{mode} {prec} {P} {R} {n_terms} {n_out} {weight} {int(round(100 * oversample))} {threads}",
           " ".join(str(r) for r in row_of),
           " ".join(f"{Fraction(e).numerator} {Fraction(e).denominator}" for e in exps)]
    for row in S:
        for z in row:
            out.append(f"{_dec(z.real, digits)} {_dec(z.imag, digits)}")
    return out


def _run(text, timeout=None):
    if not available():
        raise RuntimeError("c-src/vvmf/vvmf_solve is not built (make -C c-src/vvmf)")
    res = subprocess.run([_exe()], input=text, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"vvmf_solve exited with {res.returncode}: {res.stderr[-2000:]}")
    lines = res.stdout.splitlines()
    if not lines:
        raise RuntimeError("vvmf_solve wrote nothing")
    if lines[0].startswith("FAIL"):
        raise SolveFailed(lines[0][5:])
    return lines


def _acb_rows(S, prec):
    from flint import acb, ctx
    old = ctx.prec
    ctx.prec = prec
    try:
        return [[acb(z) for z in row] for row in S]
    finally:
        ctx.prec = old


def continue_tables(S, c, h, row_of, tables, n_terms=36, n_out=24, prec=3000, oversample=1.6,
                    threads=1, use_levels=None):
    """
    The continuations of several tables of one datum (state counts per reduced row).  Returns, per
    table, {"series", "max_frac", "frac_by_level", "max_rad", "residual" (the largest check
    residual), "stored_agree", "first_negative"} as voaclass.vvmf.continuation.continue_tables.
    """
    c = Fraction(c)
    if METHOD == "np":                                  # double-precision screen (voaclass/vvmf/hejhal_np.py)
        from . import hejhal_np
        Sc = [[complex(z) for z in row] for row in S]
        return hejhal_np.continue_parts(Sc, c, h, row_of, tables,
                                        n_terms=min(n_terms, int(os.environ.get("VVMF_NP_TERMS", "22"))),
                                        n_out=min(n_out, int(os.environ.get("VVMF_NP_LEVELS", "4"))))
    prec = _prec(prec)
    n_terms = _terms(n_terms, n_out)
    exps = [Fraction(x) - c / 24 for x in h]
    R = max(row_of) + 1
    P = len(h)
    lens = [min(len(t[r]) for t in tables) for r in range(R)]
    if use_levels is not None:
        lens = [min(use_levels, m) for m in lens]
    lines = _header("cont", prec, _acb_rows(S, prec), exps, row_of, n_terms, n_out, 0, oversample, threads)
    lines.append(str(len(tables)))
    for rows in tables:
        for r in range(R):
            L = min(lens[r], n_terms)
            lines.append(f"{L} " + " ".join(str(int(x)) for x in rows[r][:L]))
    out = _run("\n".join(lines) + "\n")
    pos = 1
    results = []
    for rows in tables:
        head = out[pos].split()
        if head[0] != "TABLE":
            raise RuntimeError(f"vvmf_solve: unexpected line {out[pos]!r}")
        residual = float(head[2])
        pos += 1
        series, max_frac, max_rad, agree, first_neg, values = [], 0.0, 0.0, True, None, {}
        frac_by_level = [0.0] * n_out
        for r in range(R):
            ser = []
            for n in range(min(n_out, n_terms)):
                parts = out[pos].split()
                pos += 1
                if parts[0] == "K":
                    ser.append(int(parts[1]))
                    continue
                near, diff = int(parts[1]), float(parts[2])
                frac, rad = abs(diff), 0.0
                values.setdefault(r, {})[n] = near + diff
                max_frac = max(max_frac, frac)
                frac_by_level[n] = max(frac_by_level[n], frac)
                max_rad = max(max_rad, rad)
                ser.append(near)
                if n < len(rows[r]) and near != int(rows[r][n]):
                    agree = False
                if near < 0 and first_neg is None:
                    first_neg = (r, n, near)
            series.append(ser)
        results.append({"series": series, "max_frac": max_frac, "residual": residual, "stored_agree": agree,
                        "first_negative": first_neg, "frac_by_level": frac_by_level, "max_rad": max_rad,
                        "values": values})
    return results


def solution_space(S, exps, row_of, n_terms=24, n_out=16, prec=3000, zero_tol=None, weight=0,
                   oversample=1.6, threads=1, min_gap=30, full_pivot=False):
    """
    Every form of weight `weight` with these exponents (all > -1): as vc.solution_space,
    {"dim", "pivots", "basis" (Fractions, n_out terms per reduced row; None where a coefficient is
     not recognized as a rational), "level0", "eigenvalues"}.
    """
    import mpmath as mp
    from .continuation import _rationalize
    exps = [Fraction(e) for e in exps]
    if METHOD == "np":                                  # double-precision screen (voaclass/vvmf/hejhal_np.py)
        from . import hejhal_np
        Sc = [[complex(z) for z in row] for row in S]
        return hejhal_np.solution_space(Sc, exps, row_of, n_terms=min(n_terms, 18), weight=weight)
    prec = _prec(prec)
    n_terms = _terms(n_terms, n_out)
    if any(e <= -1 for e in exps):
        raise ValueError("exponents must be > -1")
    R = max(row_of) + 1
    P = len(exps)
    lines = _header("w2", prec, _acb_rows(S, prec), exps, row_of, n_terms, n_out, weight, oversample, threads)
    out = _run("\n".join(lines) + "\n")
    mp.mp.prec = prec // 2
    pos = 1
    G = mp.matrix(R, R)
    for i in range(R):
        for j in range(R):
            G[i, j] = mp.mpf(out[pos].split()[1])
            pos += 1
    X = [[[None] * n_out for _ in range(R)] for _ in range(R)]      # X[unit t][row r][level n]
    for t in range(R):
        for r in range(R):
            for n in range(1, min(n_out, n_terms)):
                X[t][r][n] = mp.mpf(out[pos].split()[1])
                pos += 1
    ev, evec = mp.eigsy(G)
    # the null space: the eigenvalues below the widest gap of the log-spectrum (a virtual eigenvalue
    # 1 on top lets every direction be null); the scale of the non-null eigenvalues depends on the
    # sample points, so a fixed threshold does not do
    order = sorted(range(R), key=lambda k: abs(ev[k]))
    logs = [float(mp.log10(abs(ev[k]))) if ev[k] != 0 else -10 ** 6 for k in order] + [0.0]
    gaps = [logs[i + 1] - logs[i] for i in range(R)]
    # the non-null eigenvalues lie within a few orders of each other, the null ones can be spread over hundreds of
    # orders (one of them may vanish to the working precision): the cut is the LAST gap of min_gap orders
    # the Gram matrix is printed with prec * log10(2) / 2 + 10 digits, so a null eigenvalue sits near 10^-floor:
    # the thresholds (40 orders below one, a gap of min_gap orders) are scaled down when the precision is low
    floor_ = int(prec * 0.30103) // 2
    thr = min(40.0, 0.6 * floor_)
    min_gap = min(min_gap, 0.5 * floor_)
    wide = [i for i in range(R) if gaps[i] >= min_gap]
    cut = max(wide) if wide else max(range(R), key=lambda i: gaps[i])
    if gaps[cut] < min_gap:
        if logs[0] > -thr:
            # every eigenvalue is far from zero (null directions sit near 10^-100 at this precision): no form at all
            return {"dim": 0, "pivots": [], "basis": [], "level0": [], "level0_num": [],
                    "eigenvalues": [float(abs(x)) for x in ev]}
        raise SolveFailed(f"no gap of {min_gap} orders in the spectrum {[round(x) for x in logs[:-1]]}")
    null_idx = set(order[:cut + 1]) if logs[cut] < -thr else set()
    null = [[evec[i, k] for i in range(R)] for k in range(R) if k in null_idx]
    if full_pivot:
        res = _full_pivot_basis(null, X, R, n_out, n_terms, prec, mp)
        res["eigenvalues"] = [float(abs(x)) for x in ev]
        return res
    pivots, rows = [], [list(v) for v in null]
    for col in range(R):
        k = len(pivots)
        if k == len(rows):
            break
        piv = max(range(k, len(rows)), key=lambda t: abs(rows[t][col]))
        # a pivot must be a genuine coefficient: the null vectors are normalized and known to about 10^-90, and a
        # column on which the remaining vectors vanish holds noise of that size (dividing by it ruins the basis)
        if abs(rows[piv][col]) < mp.mpf(10) ** (-min(prec // 20, 30, floor_ // 3)):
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
                if n >= n_terms:
                    ser.append(None)
                    continue
                val = sum((X[t][r][n] * p[t] for t in range(R)), mp.mpf(0))
                ser.append(_rationalize(val))
            series.append(ser)
        out_basis.append(series)
        level0.append(lv)
    return {"dim": len(basis), "pivots": pivots, "basis": out_basis, "level0": level0,
            "level0_num": [[mp.nstr(x, 60) for x in p] for p in basis],
            "eigenvalues": [float(abs(x)) for x in ev]}


def values_agree(a, b, n_good, tol=1e-6):
    """Do two continuations of the same table (different precisions) agree on the first n_good
    levels, as unrounded values?  The test that a non-integral continuation is not a precision
    artefact."""
    for r, by_n in a["values"].items():
        for n, x in by_n.items():
            if n < n_good:
                y = b["values"].get(r, {}).get(n)
                if y is None or abs(x - y) > tol * max(1.0, abs(x)):
                    return False
    return True


def _full_pivot_basis(null, X, R, n_out, n_terms, prec, mp, max_pivot_level=6):
    """A well-scaled rational basis of the null space: every coefficient (row r, level n) of every null vector
    is computed, and Gauss-Jordan elimination with full pivoting over all (r, n) positions picks pivot
    coordinates where the vectors are largest; the reduced vectors (1 at their pivot, 0 at the others) are
    rationalized.  "pivots" are then (row, level) pairs."""
    from .continuation import _rationalize
    coords = [(r, n) for r in range(R) for n in range(min(n_out, n_terms))]
    piv_ok = set(c for c in coords if c[1] < max_pivot_level)

    def coeff(v, r, n):
        if n == 0:
            return v[r]
        return sum((X[t][r][n] * v[t] for t in range(R)), mp.mpf(0))
    vecs = [[coeff(v, r, n) for (r, n) in coords] for v in null]
    piv = []
    k = 0
    for _ in range(len(vecs)):
        best = None
        for i in range(k, len(vecs)):
            for j, x in enumerate(vecs[i]):
                if j in piv or coords[j] not in piv_ok:
                    continue
                if best is None or abs(x) > abs(vecs[best[0]][best[1]]):
                    best = (i, j)
        i, j = best
        vecs[k], vecs[i] = vecs[i], vecs[k]
        lead = vecs[k][j]
        vecs[k] = [x / lead for x in vecs[k]]
        for t in range(len(vecs)):
            if t != k:
                f = vecs[t][j]
                vecs[t] = [x - f * y for x, y in zip(vecs[t], vecs[k])]
        piv.append(j)
        k += 1
    basis = []
    for v in vecs:
        ser = [[None] * n_out for _ in range(R)]
        for (r, n), x in zip(coords, v):
            ser[r][n] = _rationalize(x)
        basis.append(ser)
    return {"dim": len(vecs), "pivots": [list(coords[j]) for j in piv], "basis": basis,
            "level0": [[b[r][0] for r in range(R)] for b in basis], "eigenvalues": [], "full_pivot": True}
