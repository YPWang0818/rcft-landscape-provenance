"""Step 4 of stage A: every selected vector against its modular linear differential equation (doc/stage-a.md, step 4).

The rows of Z = Xi P(a) come from the fundamental matrix.  This step recomputes them by a route that does not use Xi: the
components of a vector-valued modular function satisfy a modular linear differential equation (MLDE), which the first K
coefficients determine; its power-series solutions are then compared with Z to a larger depth.  A disagreement would be an
error of Xi (or of this code), never a property of the vector, so the step verifies and does not exclude.

Setup.  The rows are put on the grid h_r in [0, 1) (a non-vacuum row of spin 0 starts with a zero).  Rows of equal h are brought
to reduced echelon form, which gives n components b_j = q^{alpha_j}(1 + ...) with distinct leading exponents alpha_j.  With the
Serre derivative D_(r) = q d/dq - (r/12) E_2 and D^j = D_(2j-2) ... D_(0), the Wronskian argument gives

    f D^n chi - (D_(2l) f) D^{n-1} chi + sum_{k=2}^n g_k D^{n-k} chi = 0,     l = n(n-1)/2 - 6 sum_j alpha_j,

with f in M_{2l} (f = 1 at the cusp) and g_k in M_{2l+2k}, where M_w are the modular forms of weight w for SL(2, Z), with basis
E_4^a E_6^b.  The coefficients of f and of the g_k in these bases are the unknowns; every known coefficient of every component
gives one linear equation.  When the solution is unique, the recursion

    L_0(alpha + m) a_m = - sum_{s=1}^m L_s(alpha + m - s) a_{m-s},    L[q^beta] = q^beta sum_s L_s(beta) q^s,

extends each component, and the rows are recombined.  Everything is exact rational arithmetic.

    check(rows, h, c, depth) -> {"status": "verified" | "mismatch" | "unchecked", "K", "n", "ell", "unknowns", ...}
        rows[r][m] = coefficient of q^{h_r - c/24 + m} (true lowest weights h_r as in xi.Reduced; len >= depth + 1)
        K runs over LADDER; the first K whose equations have a unique solution with no vanishing or dependent row is used.
"""
import functools
from fractions import Fraction

from flint import fmpq, fmpq_mat

from .xi import _sigma

LADDER = (1, 2, 3, 5, 8, 12, 18, 25)


def _q(x):
    x = Fraction(x)
    return fmpq(x.numerator, x.denominator)


@functools.lru_cache(maxsize=None)
def _eisenstein(N):
    E2 = [fmpq(1)] + [fmpq(-24 * _sigma(m, 1)) for m in range(1, N + 1)]
    E4 = [1] + [240 * _sigma(m, 3) for m in range(1, N + 1)]
    E6 = [1] + [-504 * _sigma(m, 5) for m in range(1, N + 1)]
    return E2, E4, E6


def _imul(a, b, N):
    out = [0] * (N + 1)
    for i, x in enumerate(a[:N + 1]):
        if x:
            for j, y in enumerate(b[:N + 1 - i]):
                if y:
                    out[i + j] += x * y
    return out


@functools.lru_cache(maxsize=None)
def _monomials(w, N):
    """The series of E_4^a E_6^b, 4a + 6b = w, through q^N (integers): a basis of M_w."""
    if w < 0 or w % 2:
        return ()
    _, E4, E6 = _eisenstein(N)
    out = []
    for b in range(w // 6 + 1):
        rest = w - 6 * b
        if rest % 4:
            continue
        s = [1] + [0] * N
        for _ in range(rest // 4):
            s = _imul(s, E4, N)
        for _ in range(b):
            s = _imul(s, E6, N)
        out.append(tuple(s))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _unknowns(n, ell, N):
    """[(J, b, Db)]: one entry per unknown; its term of the operator is b D^J chi - Db D^{J-1} chi (Db = None for the g_k)."""
    E2 = _eisenstein(N)[0]
    out = []
    for b in _monomials(2 * ell, N):
        bq = [fmpq(x) for x in b]
        Db = [fmpq(m) * bq[m] - fmpq(ell, 6) * sum((E2[t] * bq[m - t] for t in range(m + 1)), fmpq(0)) for m in range(N + 1)]
        out.append((n, bq, Db))
    nf = len(out)
    for k in range(2, n + 1):
        for b in _monomials(2 * ell + 2 * k, N):
            out.append((n - k, [fmpq(x) for x in b], None))
    return out, nf


def _dvalues(beta, n, S):
    """V[j][s] = P_{j,s}(beta): D^j[q^beta] = q^beta sum_s P_{j,s}(beta) q^s, for j <= n and s <= S."""
    E2 = _eisenstein(S)[0]
    V = [[fmpq(1)] + [fmpq(0)] * S]
    for j in range(n):
        prev = V[-1]
        c = fmpq(2 * j, 12)
        V.append([(beta + s) * prev[s] - c * sum((E2[t] * prev[s - t] for t in range(s + 1) if prev[s - t] != 0), fmpq(0))
                  for s in range(S + 1)])
    return V


def _grid(rows, h):
    """Rows on the grid h mod 1 (a row of weight 1 is the spin-0 row shifted by one), grouped: {h: [(r, row)]}."""
    groups = {}
    for r, (row, hr) in enumerate(zip(rows, h)):
        hr = Fraction(hr)
        if hr >= 1:
            row, hr = [0] * int(hr) + list(row), hr % 1
        groups.setdefault(hr, []).append((r, [Fraction(x) for x in row]))
    return groups


def _rref(rows):
    M = [list(r) for r in rows]
    piv, k = [], 0
    for c in range(len(M[0]) if M else 0):
        p = next((i for i in range(k, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[k], M[p] = M[p], M[k]
        inv = 1 / M[k][c]
        M[k] = [x * inv for x in M[k]]
        for i in range(len(M)):
            if i != k and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[k])]
        piv.append(c)
        k += 1
    return M[:k], piv


def _components(groups, c, K):
    """The components of the rows cut at K + 1 grid coefficients: [(alpha, series, h, pivot)], the recombination
    {r: [(component, coefficient)]}, whether some group has fewer independent rows than rows (`dependent`: equal characters,
    or a cut too short to tell rows apart), and a reason when a row vanishes on the cut."""
    comps, recon, dependent = [], {}, False
    for h, items in sorted(groups.items()):
        cut = [row[:K + 1] for _, row in items]
        if any(not any(row) for row in cut):
            return None, None, False, "a vanishing row"
        R, piv = _rref(cut)
        if len(R) < len(cut):
            dependent = True
        base = len(comps)
        for row, p in zip(R, piv):
            comps.append((h + p - Fraction(c) / 24, row[p:], h, p))
        for (r, _), row in zip(items, cut):
            recon[r] = [(base + j, row[p]) for j, p in enumerate(piv) if row[p] != 0]
    return comps, recon, dependent, ""


def _solve(comps, n, ell, K):
    """The unknowns from the known coefficients: ("unique", x) | ("family", dim) | ("none", None)."""
    unk, nf = _unknowns(n, ell, K)
    U = len(unk)
    eqs = [[fmpq(1) if u < nf else fmpq(0) for u in range(U)] + [fmpq(1)]]          # f = 1 at the cusp
    for alpha, series, _, _ in comps:
        a = [_q(x) for x in series]
        M = len(a) - 1
        V = [_dvalues(_q(alpha + j), n, M - j) for j in range(M + 1)]
        for m in range(M + 1):
            row = []
            for J, b, Db in unk:
                tot = fmpq(0)
                for j in range(m + 1):
                    if a[j] == 0:
                        continue
                    s = m - j
                    Vj = V[j]
                    v = sum((b[t] * Vj[J][s - t] for t in range(s + 1)), fmpq(0))
                    if Db is not None:
                        v -= sum((Db[t] * Vj[J - 1][s - t] for t in range(s + 1)), fmpq(0))
                    tot += a[j] * v
                row.append(tot)
            if any(x != 0 for x in row):
                eqs.append(row + [fmpq(0)])
    A = fmpq_mat(eqs)
    Rm, rank = A.rref()
    pivots = []
    for i in range(rank):
        pivots.append(next(j for j in range(U + 1) if Rm[i, j] != 0))
    if U in pivots:
        return "none", None, U
    if rank < U:
        return "family", U - rank, U
    return "unique", [Rm[i, U] for i in range(U)], U


def _extend(comp, x, n, ell, depth):
    """The power-series solution of the MLDE with the known coefficients of the component, through `depth` coefficients
    beyond its leading one (ValueError at a log term or a mismatch with a known coefficient)."""
    alpha, series, _, _ = comp
    unk, nf = _unknowns(n, ell, depth)
    # the operator: sum over J of C_J(q) D^J, C_J the combined coefficient series
    C = [[fmpq(0)] * (depth + 1) for _ in range(n + 1)]
    for (J, b, Db), xu in zip(unk, x):
        if xu == 0:
            continue
        for t in range(depth + 1):
            C[J][t] += xu * b[t]
            if Db is not None:
                C[J - 1][t] -= xu * Db[t]
    a = [_q(v) for v in series]
    known = len(a)
    a += [fmpq(0)] * (depth + 1 - known)
    # L_s(beta) for beta = alpha + j: Ls[j][s]
    Ls = []
    for j in range(depth + 1):
        V = _dvalues(_q(alpha + j), n, depth - j)
        Ls.append([sum((C[J][t] * V[J][s - t] for J in range(n + 1) for t in range(s + 1) if C[J][t] != 0), fmpq(0))
                   for s in range(depth - j + 1)])
    for m in range(depth + 1):
        rhs = -sum((Ls[m - s][s] * a[m - s] for s in range(1, m + 1) if a[m - s] != 0), fmpq(0))
        lead = Ls[m][0]
        if m < known:
            if lead * a[m] != rhs:
                raise ValueError(f"the equation fails at a known coefficient (order {m})")
            continue
        if lead == 0:
            raise ValueError(f"a resonance at order {m}" + ("" if rhs == 0 else " with a log term"))
        a[m] = rhs / lead
    return a


def check(rows, h, c, depth=30, ladder=LADDER):
    """A failure met while the cut has dependent rows is not conclusive (the cut may be too short to separate two rows): the
    next K is tried.  With independent rows a failure is a mismatch."""
    groups = _grid(rows, h)
    length = min(len(row) for items in groups.values() for _, row in items)
    depth = min(depth, length - 1)
    last = "no K on the ladder"
    for K in ladder:
        if K >= depth:
            break
        comps, recon, dependent, why = _components(groups, c, K)
        if comps is None:
            last = f"K = {K}: {why}"
            continue
        n = len(comps)
        ell = Fraction(n * (n - 1), 2) - 6 * sum((cp[0] for cp in comps), Fraction(0))
        info = {"K": K, "n": n, "ell": str(ell), "dependent": dependent}

        def fail(why):
            return {"status": "mismatch", "why": why, **info}
        if ell.denominator != 1 or ell < 0 or ell == 1:
            if dependent:
                last = f"K = {K}: l = {ell} with dependent rows"
                continue
            return fail("l is not in {0, 2, 3, ...}")
        ell = int(ell)
        info["ell"] = ell
        status, x, U = _solve(comps, n, ell, K)
        info["unknowns"] = U
        if status == "family":
            last = f"K = {K}: a family of dimension {x}"
            continue
        if status == "none":
            if dependent:
                last = f"K = {K}: no MLDE with dependent rows"
                continue
            return fail("no MLDE fits the known coefficients")
        try:
            ext = [_extend(cp, x, n, ell, depth - cp[3]) for cp in comps]
        except ValueError as e:
            if dependent:
                last = f"K = {K}: {e} (dependent rows)"
                continue
            return fail(str(e))
        bad = None
        for hh, items in groups.items():
            for r, row in items:
                for m in range(depth + 1):
                    v = fmpq(0)
                    for j, coef in recon[r]:
                        p = comps[j][3]
                        if m >= p:
                            v += _q(coef) * ext[j][m - p]
                    if v != _q(row[m]):
                        bad = f"row {r}, grid coefficient {m}: the MLDE gives {v}, the vector has {row[m]}"
                        break
                if bad:
                    break
            if bad:
                break
        if bad:
            if dependent:
                last = f"K = {K}: dependent rows do not extend"
                continue
            return fail(bad)
        return {"status": "verified", "depth": depth, **info}
    return {"status": "unchecked", "why": last}
