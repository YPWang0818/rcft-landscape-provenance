"""The principal parts a candidate allows for the commutant of U, and the test of each of them.

For a candidate V (characters chi_i) and U = a product of affine vertex operator algebras in V_1, suppose
V = sum_lambda L(lambda) (x) C_lambda.  The character X_(i, lambda) of the multiplicity space of L(lambda) in the V-module i
begins q^(w - c'/24) (p_(i,lambda) + ...), w = (h_i - h_lambda) mod 1; the numbers p of the polar rows (w - c'/24 <= 0) are
the principal part.  It is a vector of non-negative integers with p = 1 at (vacuum, vacuum), subject to

  (R)  the residue equations (voaclass.residue.spaces.Equations), exact rational linear equations;
  (B)  the bounds of the candidate: the states L(lambda)_m (x) (polar states of C_(i, lambda)) are states of the V-module i,
       so for every i and level n
            sum_{lambda, m : h_lambda + w + m = (h_i mod 1) + n}  dim L(lambda)_m  p_(i, lambda)   <=   chi_i[n]
       (chi_i[n] the coefficient of q^((h_i mod 1) - c/24 + n); exact integers);
  (P)  the continuation of p (the weight-0 function with that principal part) has non-negative integral coefficients;
  (T)  sum_lambda chi_lambda X_(i, lambda) = chi_i for every V-module i.

`admissible` enumerates the integer points of (R) and (B) exactly; `judge` tests (P) and (T) on the first coefficients.
Two variants: in the first, the polar rows of integral weight other than the vacuum are 0 (true when the multiplicity
spaces of distinct U-modules are distinct C-modules, i.e. when every U-module occurs in V and U is its own double
commutant); in the second (`free_integral=True`) they are unknowns like the others, so nothing is assumed.
"""
import functools
import itertools
from fractions import Fraction

from .. import data

N_BOUND = 3               # levels of the candidate used for the bounds (B)


def candidate_rows(cand, n):
    """chi_i[0 .. n-1] in the convention of the datum: the coefficients of q^((h_i mod 1) - c/24 + m).  The stored
    characters start at the true lowest weight h_i, so floor(h_i) zeros come first."""
    out = []
    for i in range(cand["rank"]):
        shift = int(Fraction(cand["h"][i]))
        row = [0] * shift + [int(x) for x in cand["characters"][i]]
        if len(row) < n:
            raise ValueError("the candidate does not store enough coefficients")
        out.append(row[:n])
    return out


def bounds(rep, cand, free):
    """The inequalities (B) for the unknown rows `free`: a list of (coefficients {row: integer > 0}, bound)."""
    rows = candidate_rows(cand, N_BOUND)
    U = rep.U
    freeset = set(free)
    polar = set(rep.polar)
    out = []
    for i in range(len(rep.hV)):
        for n in range(N_BOUND):
            coef, const = {}, 0
            for a in range(len(U.labels)):
                k = rep.index[(i, a)]
                r = rep.row_of[k]
                if r not in polar:
                    continue
                m = rep.hV[i] + n - U.h[a] - rep.w[k]
                if m.denominator != 1 or m < 0:
                    continue
                dim = U.series(a, int(m) + 1)[int(m)]
                if r == rep.vac:
                    const += dim
                elif r in freeset:
                    coef[r] = coef.get(r, 0) + dim
            if coef or const:
                out.append((coef, rows[i][n] - const))
    return out


def integer_points(equations, rhs, ineq, upper):
    """Every integer vector 0 <= x <= upper with  equations . x = rhs  and  sum_j c_j x_j <= bound  for (c, bound) in ineq
    (c a dict over the positions; all c_j > 0).  Exact: the equations are Fractions; depth-first search over the
    coordinates, a branch being cut when an inequality is violated by the coordinates already set or when an equation
    cannot be met by any values of the remaining ones within their ranges."""
    n = len(upper)
    eqs = [([Fraction(v) for v in row], Fraction(b)) for row, b in zip(equations, rhs)]
    # the range of the tail sum_{j >= t} a_j x_j of every equation
    tails = []
    for row, _ in eqs:
        lo, hi = [Fraction(0)] * (n + 1), [Fraction(0)] * (n + 1)
        for j in range(n - 1, -1, -1):
            lo[j] = lo[j + 1] + min(0, row[j] * upper[j])
            hi[j] = hi[j + 1] + max(0, row[j] * upper[j])
        tails.append((lo, hi))
    points, x = [], [0] * n
    partial = [Fraction(0)] * len(eqs)

    def search(t):
        if t == n:
            points.append(tuple(x))
            return
        for v in range(upper[t] + 1):
            x[t] = v
            ok = True
            for c, bound in ineq:
                if t in c and sum(cj * x[j] for j, cj in c.items() if j <= t) > bound:
                    ok = False
                    break
            if not ok:
                break                                  # larger values violate the same inequality
            new = [partial[e] + eqs[e][0][t] * v for e in range(len(eqs))]
            if all(tails[e][0][t + 1] <= eqs[e][1] - new[e] <= tails[e][1][t + 1] for e in range(len(eqs))):
                saved = partial[:]
                partial[:] = new
                search(t + 1)
                partial[:] = saved
        x[t] = 0

    search(0)
    return points


def admissible(rep, eqs, cand, free_integral=False):
    """The principal parts allowed by (R) and (B): {"free": the unknown rows, "upper_bounds": {row: bound},
    "solutions": [{row: value}]} (the vacuum row is 1 and is not listed)."""
    forced = [] if free_integral else list(rep.integral)
    free = [r for r in rep.polar if r != rep.vac and r not in forced]
    ineq = bounds(rep, cand, free)
    upper = {}
    for r in free:
        b = [bound // c[r] for c, bound in ineq if r in c]
        if not b:
            raise ValueError(f"the row {rep.describe(r)} is not bounded by the first {N_BOUND} levels of the candidate")
        upper[r] = min(b)
    if any(v < 0 for v in upper.values()) or any(bound < 0 for _, bound in ineq):
        return {"free": free, "upper_bounds": upper, "solutions": []}
    pos = {r: j for j, r in enumerate(free)}
    col = {r: j for j, r in enumerate(eqs.rows)}
    A = [[row[col[r]] for r in free] for row in eqs.matrix]
    b = [-row[col[rep.vac]] for row in eqs.matrix]
    pts = integer_points(A, b, [({pos[r]: v for r, v in c.items()}, bound) for c, bound in ineq], [upper[r] for r in free])
    sols = [dict(zip(free, pt)) for pt in pts]
    for s in sols:
        assert eqs.holds({**s, rep.vac: 1})
    return {"free": free, "upper_bounds": upper, "solutions": sols}


def reassemble(rep, series, n):
    """sum_lambda chi_lambda X_(i, lambda) for every V-module i: the first n coefficients (of q^((h_i mod 1) - c/24 + m)),
    from the series of the rows of the commutant (n coefficients each are needed)."""
    U = rep.U
    out = []
    for i in range(len(rep.hV)):
        tot = [0] * n
        for a in range(len(U.labels)):
            k = rep.index[(i, a)]
            shift = U.h[a] + rep.w[k] - rep.hV[i]
            if shift.denominator != 1 or shift < 0:
                raise ArithmeticError("a component has a weight that does not match its V-module")
            shift = int(shift)
            u = U.series(a, n)
            x = series[rep.row_of[k]]
            for m in range(shift, n):
                tot[m] += sum(u[j] * x[m - shift - j] for j in range(m - shift + 1))
        out.append(tot)
    return out


@functools.lru_cache(maxsize=None)
def automorphisms(atlas_id):
    """The permutations of the simple objects of a datum that fix the vacuum and preserve the spins and the fusion rules
    (as tuples: object i goes to position perm[i]).  Two character vectors that differ by one of them are the same
    candidate."""
    d = data.datum(atlas_id)
    N = data.fusion_tensor(d)
    r = d["rank"]
    classes = {}
    for i in range(r):
        classes.setdefault((d["spins"][i], sum(N[i][j][k] for j in range(r) for k in range(r))), []).append(i)
    groups = list(classes.values())
    out = []
    for choice in itertools.product(*[itertools.permutations(g) for g in groups]):
        perm = list(range(r))
        for g, image in zip(groups, choice):
            for i, j in zip(g, image):
                perm[i] = j
        if perm[0] == 0 and all(N[perm[i]][perm[j]][perm[k]] == N[i][j][k]
                                for i in range(r) for j in range(i, r) for k in range(r)):
            out.append(tuple(perm))
    return out


def matching_candidates(cand, rows):
    """The numbers of the candidates of the same datum and central charge whose characters begin with `rows` (one list
    of coefficients per simple object, in the convention of candidate_rows), up to an automorphism of the datum."""
    n = len(rows[0])
    out = []
    for other in data.candidates():
        if other["atlas_id"] != cand["atlas_id"] or Fraction(other["c"]) != Fraction(cand["c"]):
            continue
        theirs = candidate_rows(other, n)
        if any(all(theirs[perm[i]] == rows[i] for i in range(len(rows))) for perm in automorphisms(cand["atlas_id"])):
            out.append(other["index"])
    return out


def judge(rep, fun, cand, solution):
    """Tests (P) and (T) for one principal part on the first fun.levels coefficients.  Returns
    {"principal_part", "integral", "max_frac", "non_negative", "negative" (the first negative coefficients),
     "rows_reproduced", "mismatch" (the first rows that differ), "matches_candidates" (the numbers of the candidates of the
     same datum and central charge whose first coefficients equal the reassembled characters, up to an automorphism of
     the datum), "vacuum", "survives"}."""
    n = fun.levels
    p = {**solution, rep.vac: 1}
    res = fun.continuation(p)
    named = [{**rep.describe(r), "p": int(v)} for r, v in sorted(solution.items()) if v]
    if res is None:
        return {"principal_part": named, "exists": False, "survives": False}
    series = res["series"]
    integral = res["max_frac"] < 1e-12
    negative = [{**rep.describe(r), "level": m, "coefficient": int(x)}
                for r in range(rep.R) for m, x in enumerate(series[r]) if x < 0]
    got = reassemble(rep, series, n)
    want = candidate_rows(cand, n)
    mismatch = [{"V_module": i, "reassembled": got[i], "candidate": want[i]} for i in range(len(got)) if got[i] != want[i]]
    matches = matching_candidates(cand, got) if integral and not negative else []
    return {"principal_part": named, "exists": True, "integral": integral, "max_frac": res["max_frac"],
            "non_negative": not negative, "negative": negative[:6], "rows_reproduced": not mismatch,
            "mismatch": mismatch[:3], "matches_candidates": matches, "vacuum": series[rep.vac],
            "survives": bool(integral and not negative and not mismatch)}
