"""Step 5 of stage A: the exclusion tests on a selected vector (doc/stage-a.md, step 5).

The tests that decide use what every unitary, strongly rational vertex operator algebra V on the datum satisfies (doc/stage-a.md):
V_1 is a reductive Lie algebra g = (+) g_j (+) u(1)^r with positive integer levels k_j (Dong-Mason); the commutant of the
subalgebra it generates carries a unitary Virasoro algebra of central charge c' = c - c_Sug - r, so c' = 0, c' >= 1 or
c' = 1 - 6/(m(m+1)), m >= 3 (Friedan-Qiu-Shenker); the space of weight two of the vacuum module has at least `need2` states;
and the second moments of the Cartan currents form a modular form of weight two (Zhu, Krauel-Mason).  The conditions on one
current algebra are in voaclass.stage_a.weightone.

  current algebra           with n_1 = rows[0][1] > 0 and n_2 = rows[0][2]: no current algebra of dimension n_1 has a unitary
                            coset central charge and need2 <= n_2 (weightone.current_algebras); the levels above 64 are
                            dismissed together, by c' < 0 or by the bound at weight two (both monotonic in the level); a
                            tail that neither dismisses means no exclusion.
  second moment             voaclass.moments.second with the exact weight-two space of weight2.space: no reductive algebra
                            is left for V_1 although n_1 > 0.
  weight-one structure      the two tests on ONE algebra: the current algebras built
                            from the simple ideals (with levels) and the centre that the second-moment test allows, of
                            dimension n_1, with a unitary coset central charge and need2 <= n_2 (weightone.passing).  None:
                            excluded.  The list is the vector's *current algebras left by stage A*, the starting point of
                            the exclusions of stage B.  When the second moments leave some ideal undecided (a level
                            whose sl_2 test is undecided, or levels without a proved bound): no exclusion.

Cross-checks, recorded with every verdict and never deciding it (earlier tests of stage A):

Rows are in the grid h_r in [0, 1): row r is q^{h_r - c/24} sum_n rows[r][n] q^n (a module of lowest weight 1 has a leading 0).
The first LEVELS = 10 coefficients are used.

  current algebra (cheap)   * L_{-1} is injective on a module of positive weight and on the vacuum above level 0:
                              rows[r][n+1] >= rows[r][n] (n >= 1 in the vacuum row).
                            * With n_1 = rows[0][1] > 0: every reductive algebra of dimension n_1 with Sugawara central charge
                              <= c, at every level (levels 1..64 and one entry for the levels above), must fail one of
                                central charge   c' = c - c_Sug is 0, >= 1, or in the unitary series 1 - 6/(m(m+1));
                                vacuum           the vacuum row dominates ch L_g(k, 0) * phi^-r * (Virasoro vacuum of c');
                                top space        the lowest space of each row is a sum of top spaces L(lambda) of integrable
                                                 weights that can sit at that weight
                              for the vector to be excluded.  A list cut at 20000 candidates, an algebra with a level in the
                              open tail that passes the vacuum test, or more than 10^5 affine modules: no exclusion.  On an
                              open tail the central charge excludes only when c' < 0 at its first level (or, for one open
                              factor with c' < 1/2 throughout, when no level gives c' = 0); the tail is otherwise decided by
                              the vacuum test with the universal vacuum module and without the Virasoro factor.
  Lagrangian algebra        at c = 8: for a Lagrangian algebra A = (+) n_a a of the datum, V extends to a holomorphic VOA of
                            central charge 8 with character sum_a n_a chi_a, which must be j^{1/3} = E_4 / eta^8.

    current_algebra(c, rows) / second_moment(h, rows, basis, c) -> None or a certificate (dict): the tests that decide
    weight_one(h, rows, basis, c)                                 -> (left, None) or ([], certificate): the third test
    cheap(c, h, rows) / lagrangian(datum, R, rows)                -> None or a certificate (dict): the cross-checks
    verdict(datum, R, rows, basis) -> {"verdict": "consistent" | "excluded", "test", "reason", "certificate",
                                       "left" (consistent, n_1 > 0), "cross_checks": {"cheap": bool, "lagrangian": bool}}
"""
import functools
from fractions import Fraction

from .. import affine
from ..moments import second
from ..moments.branching import _representable, commutant_kind
from ..moments.series import inv_phi_power, minimal_characters, mul, partitions
from . import weightone, xi

LEVELS = 10
LEVEL_CAP = 64
MAX_CANDIDATES = 20000
MAX_MODULES = 100000
_EXC = (("G2", 14, 4), ("F4", 52, 9), ("E6", 78, 12), ("E7", 133, 18), ("E8", 248, 30))


def grid(R, rows, levels=LEVELS):
    """(h mod 1, rows on the grid cut to `levels` coefficients) from the rows of xi.CharacterSpace (true lowest weights)."""
    return [x % 1 for x in R.h], [([0] * int(h) + [int(x) for x in r])[:levels] for h, r in zip(R.h, rows)]


# --- the current-algebra test ----------------------------------------------------------------------------------------------

def current_algebra(c, rows):
    """None, or the certificate of an exclusion: rows on the grid (rows[0] the vacuum row)."""
    vac = rows[0]
    n1 = vac[1] if len(vac) > 1 else 0
    if n1 == 0:
        return None
    n2 = vac[2]
    res = weightone.current_algebras(Fraction(c), n1, n2)
    if res["passing"] or res["open"]:
        return None
    return {"reason": f"{n1} currents: no current algebra has a unitary coset central charge (c' = 0, c' >= 1 or "
                      f"1 - 6/(m(m+1)), Friedan-Qiu-Shenker) and need2 <= {n2}", "n1": n1, "n2": n2}


# --- the cheap current-algebra tests (a cross-check) --------------------------------------------------------------------

def simple_algebras(max_dim):
    """[(series, n, dim, h_dual)]: A_n (n >= 1), B_n (n >= 2), C_n (n >= 3), D_n (n >= 4) and the exceptional algebras."""
    out = []
    n = 1
    while n * (n + 2) <= max_dim:
        out.append(("A", n, n * (n + 2), n + 1))
        n += 1
    n = 2
    while n * (2 * n + 1) <= max_dim:
        out.append(("B", n, n * (2 * n + 1), 2 * n - 1))
        if n >= 3:
            out.append(("C", n, n * (2 * n + 1), n + 1))
        n += 1
    n = 4
    while n * (2 * n - 1) <= max_dim:
        out.append(("D", n, n * (2 * n - 1), 2 * n - 2))
        n += 1
    out += [(s, None, d, h) for s, d, h in _EXC if d <= max_dim]
    return out


def _csug(f):
    return Fraction(f[4] * f[2], f[4] + f[3])


def candidates(n1, c, level_cap=LEVEL_CAP, limit=MAX_CANDIDATES):
    """([(factors, n_u1)], complete): every reductive algebra of dimension n1 with Sugawara central charge <= c.  A factor is
    (series, n, dim, h_dual, k, open); open = True stands for every level >= k (= level_cap + 1)."""
    c = Fraction(c)
    algs = simple_algebras(n1)
    pool = []
    for s, n, dim, hv in algs:
        for k in range(1, level_cap + 2):
            f = (s, n, dim, hv, k, k == level_cap + 1)
            if _csug(f) > c:
                break
            pool.append(f)
    pool.sort(key=lambda f: (f[2], f[0], f[1] or 0, f[4]))
    cost = [_csug(f) for f in pool]
    items = [(1, Fraction(1))] + [(dim, Fraction(dim, 1 + hv)) for _, _, dim, hv in algs]
    cheapest = [None] * (n1 + 1)                          # the least central charge of an algebra of dimension d
    cheapest[0] = Fraction(0)
    for d in range(1, n1 + 1):
        for dim, v in items:
            if dim <= d and cheapest[d - dim] is not None:
                t = cheapest[d - dim] + v
                if cheapest[d] is None or t < cheapest[d]:
                    cheapest[d] = t
    out, chosen = [], []

    def rec(i, dim_left, c_left):
        if len(out) >= limit:
            return
        ch = cheapest[dim_left]
        if ch is None or c_left < ch:
            return
        if dim_left == 0:
            out.append((tuple(chosen), 0))
            return
        if c_left >= dim_left:
            out.append((tuple(chosen), dim_left))
        for j in range(i, len(pool)):
            f = pool[j]
            if f[2] > dim_left:
                break
            if c_left < cost[j]:
                continue
            chosen.append(f)
            rec(j, dim_left - f[2], c_left - cost[j])
            chosen.pop()
    rec(0, n1, c)
    return out, len(out) < limit


def label(factors, n_u1):
    parts = [f"{f[0]}{f[1] if f[1] else ''},{f[4]}{'+' if f[5] else ''}" for f in factors]
    if n_u1:
        parts.append(f"u(1)^{n_u1}")
    return " ".join(parts) or "trivial"


@functools.lru_cache(maxsize=None)
def _vacuum(series, n, k, N):
    rd = affine.root_data(series, n)
    return tuple(affine.wzw_qseries(series, n, (0,) * rd.rank, k, N))


@functools.lru_cache(maxsize=None)
def _weights(series, n, k):
    """((h_lambda, dim lambda), ...) of the integrable weights of level k."""
    rd = affine.root_data(series, n)
    return tuple((affine.conformal_weight(rd, lab, k), affine.weyl_dimension(rd, lab)) for lab in affine.level_weights(rd, k))


def _count_weights(series, n, k):
    rd = affine.root_data(series, n)
    ways = [0] * (k + 1)
    ways[0] = 1
    for a in rd.comarks:
        for t in range(a, k + 1):
            ways[t] += ways[t - a]
    return sum(ways)


def test_candidate(c, h, rows, factors, n_u1):
    """(status, detail) of one algebra: "central charge" | "vacuum" | "top" (it cannot be V_1), or "ok" | "untested"."""
    c = Fraction(c)
    factors = list(factors)
    opens = [i for i, f in enumerate(factors) if f[5]]
    if len(opens) == 1:
        i = opens[0]
        f = factors[i]
        X = c - (sum((_csug(g) for g in factors), Fraction(0)) + n_u1 - _csug(f))
        if X - _csug(f) < Fraction(1, 2):
            # c' < 1/2 on the whole tail: only c' = 0 is unitary, at the level k* = X h^vee / (dim - X)
            ks = X * f[3] / (f[2] - X) if X < f[2] else None
            if ks is not None and ks.denominator == 1 and ks >= f[4]:
                factors[i] = (f[0], f[1], f[2], f[3], int(ks), False)
            else:
                return "central charge", "no level in the tail leaves a unitary commutant"
    is_open = any(f[5] for f in factors)
    cp = c - sum((_csug(f) for f in factors), Fraction(0)) - n_u1
    kind = commutant_kind(cp)
    if is_open:
        # cp is the value at the first level of each open tail; c' decreases along a tail, so only cp < 0 excludes the
        # whole tail.  (A value of the discrete series can be reached at a higher level: for c = 32/5 and A1,k B2,1 the
        # level k = 358 gives c' = 11/12.)  Otherwise the tail is left to the vacuum test below.
        if cp < 0:
            return "central charge", f"c' <= {cp} < 0 on the whole tail of levels"
        kind = ("verma", None)
    elif kind is None:
        return "central charge", f"c' = {cp} is not a unitary Virasoro central charge"
    vac = rows[0]
    N = len(vac) - 1
    if is_open or kind[0] in ("none", "free"):
        need = [1] + [0] * N
    elif kind[0] == "verma":
        need = partitions(N, 2)
    else:
        need = list(next(s for hh, s in minimal_characters(kind[1], N) if hh == 0))
    need = mul(need, inv_phi_power(n_u1, N), N)
    for f in factors:
        ser = inv_phi_power(f[2], N) if (f[5] or f[4] >= N) else list(_vacuum(f[0], f[1], f[4], N))
        need = mul(need, ser, N)
    for i in range(N + 1):
        if vac[i] < need[i]:
            return "vacuum", f"level {i} has {vac[i]} states, the algebra needs {need[i]}"
    if is_open:
        return "untested", "open level tail"
    count = 1
    for f in factors:
        count *= _count_weights(f[0], f[1], f[4])
        if count > MAX_MODULES:
            return "untested", "too many modules for the top-space test"
    W = {Fraction(0): {1}}
    for f in factors:
        nw = {}
        for h0, dims in W.items():
            for hl, dl in _weights(f[0], f[1], f[4]):
                nw.setdefault(h0 + hl, set()).update(dl * x for x in dims)
        W = nw
    pinned = n_u1 == 0 and kind[0] in ("none", "minimal")
    hcom = sorted({hh for hh, _ in minimal_characters(kind[1], 1)}) if kind[0] == "minimal" else [Fraction(0)]
    for r, row in enumerate(rows):
        n0 = next((n for n, v in enumerate(row) if v), None)
        if n0 is None:
            continue
        leads, found = set(), False
        for hl, dims in W.items():
            if pinned:
                if any(hl + hc - h[r] == n0 for hc in hcom):
                    found = True
                    leads |= dims
            elif h[r] + n0 >= hl:
                found = True
                leads |= dims
        if not found:
            return "top", f"row h = {h[r]}: no integrable weight can sit at level {n0}"
        if _representable(row[n0], leads) is False:
            return "top", f"row h = {h[r]}: the lowest space of dimension {row[n0]} is not a sum of the dimensions {sorted(leads)}"
    return "ok", "the vacuum and top-space tests pass"


def cheap(c, h, rows):
    """None, or the certificate of an exclusion by the cheap current-algebra tests."""
    for r, row in enumerate(rows):
        for n in range(1 if r == 0 else 0, len(row) - 1):
            if row[n + 1] < row[n]:
                return {"reason": f"row h = {h[r]}: the dimensions fall at level {n} ({row[n]} -> {row[n + 1]})"}
    n1 = rows[0][1] if len(rows[0]) > 1 else 0
    if n1 == 0:
        return None
    cands, complete = candidates(n1, c)
    if not complete:
        return None
    failed = []
    for factors, n_u1 in cands:
        status, detail = test_candidate(c, h, rows, factors, n_u1)
        if status in ("ok", "untested"):
            return None
        failed.append([label(factors, n_u1), status, detail])
    return {"reason": f"{n1} currents: " + ("no reductive algebra has Sugawara central charge <= c" if not failed else
                                             "every admissible algebra fails the central-charge, vacuum or top-space test"),
            "n1": n1, "candidates": failed}


# --- Lagrangian algebras -------------------------------------------------------------------------------------------------

def lagrangian_algebras(datum, R):
    """The multiplicity vectors n of datum.condensable that are Lagrangian, validated exactly: n_0 = 1, spin 0 on the
    support, invariant under conjugation, and (sum_a n_a d_a)^2 = D^2."""
    F, S = datum.F, datum.S
    D2 = F.rational(0)
    for a in range(datum.rank):
        D2 = D2 + F.mul(S[0][a], S[0][a])
    out = []
    for n in datum.condensable:
        if len(n) != datum.rank or n[0] != 1 or any(x < 0 for x in n):
            continue
        if any(n[a] and datum.spins[a] != 0 for a in range(datum.rank)) or any(n[R.conj[a]] != n[a] for a in range(datum.rank)):
            continue
        tot = F.rational(0)
        for a in range(datum.rank):
            if n[a]:
                tot = tot + F.mul(F.rational(n[a]), S[0][a])
        if F.mul(tot, tot) == D2:
            out.append(list(n))
    return out


def j_third(n):
    """The first n coefficients of j^{1/3} = E_4 / eta^8 = q^{-1/3} (1 + 248 q + 4124 q^2 + ...)."""
    E4 = [1] + [240 * xi._sigma(k, 3) for k in range(1, n)]
    return mul(E4, inv_phi_power(8, n - 1), n - 1)


def lagrangian(datum, R, rows):
    """None, or the certificate: a Lagrangian algebra A with sum_a n_a chi_a != j^{1/3} (c = 8).  rows: true lowest weights
    (xi.CharacterSpace.rows)."""
    if datum.c != 8:
        return None
    row_of = {}
    for j, a in enumerate(R.reps):
        row_of[a] = j
        row_of[R.conj[a]] = j
    for n in lagrangian_algebras(datum, R):
        L = min(len(r) for r in rows)
        g = [0] * L
        for a, na in enumerate(n):
            if na:
                j = row_of[a]
                k = int(R.h[j])
                for t in range(L - k):
                    g[t + k] += na * int(rows[j][t])
        want = j_third(L)
        for i in range(L):
            if g[i] != want[i]:
                return {"reason": "sum_a n_a chi_a is not the character of a holomorphic VOA of central charge 8",
                        "algebra": n, "coefficient": i, "value": g[i], "expected": want[i]}
    return None


# --- second moment ----------------------------------------------------------------------------------------------------------

def second_moments(h, rows, basis, c, levels=LEVELS, slack=None, record=None):
    """(res, log): voaclass.moments.second.current_algebras on the vector, computed once for the second-moment test and the
    weight-one structure.  slack: errors of the basis as an approximation of M_2; record: receives the proofs of the
    removals."""
    log = []
    res = second.current_algebras([[r[:levels] for r in b] for b in basis], rows, h, c, n_levels=levels, max_list=1, log=log,
                                  slack=slack, record=record)
    return res, log


def second_moment(h, rows, basis, c, levels=LEVELS, slack=None, record=None, sm=None):
    """None, or the certificate: n_1 > 0 and the second-moment test leaves no reductive algebra for V_1.  sm: the output of
    `second_moments` when already computed."""
    n1 = rows[0][1]
    if n1 == 0:
        return None
    res, log = sm or second_moments(h, rows, basis, c, levels, slack, record)
    if res["algebras"] or res["truncated"]:
        return None
    cert = {"reason": "the second-moment test leaves no reductive Lie algebra for V_1", "n1": n1,
            "feasible": res["feasible"], "t1": [str(x) for x in res["t1"]] if res["t1"] else None,
            "abelian": res["abelian"],
            "ideals": [{"name": e["name"], "level_bound": e["level_bound"], "passed": e["passed"], "undecided": e["undecided"],
                        "rejected": e["rejected"], "example": e.get("example", "")} for e in log]}
    if res["feasible"] is False and res.get("certificate"):
        tags = res["tags"]
        cert["farkas"] = [[list(tags[m]), str(v)] for m, v in sorted(res["certificate"].items())]
    return cert


def weight_one(h, rows, basis, c, levels=LEVELS, slack=None, record=None, sm=None):
    """The current algebras left by stage A: ([(ideals [(name, level)], r, c')], None), or ([], certificate) when n_1 > 0 and
    no reductive algebra passes the second-moment test and the conditions of the current-algebra test together.  For
    n_1 = 0: ([], None).  When the second moments leave some ideal undecided (an entry with ok = None: a level whose sl_2
    test is undecided, or the levels above a missing bound): (None, None), the test says nothing.  sm: as in
    `second_moment`."""
    n1, n2 = rows[0][1], rows[0][2]
    if n1 == 0:
        return [], None
    res, _ = sm or second_moments(h, rows, basis, c, levels, slack, record)
    if any(ok is None for _, _, _, ok in res["factors"]):
        return None, None
    info = {a[0]: a for a in second.simple_algebras(max(n1, 3), 8)}
    factors = [(name, dim, info[name][3], k) for name, dim, k, _ in res["factors"]]
    left = weightone.passing(Fraction(c), n1, n2, factors, bool(res["abelian"]))
    left = [([(n_, int(k)) for n_, k in ideals], int(r), cp) for ideals, r, cp in left]
    if left:
        return left, None
    return [], {"reason": "the reductive algebras that the second-moment test allows all fail the current-algebra "
                          "conditions (a unitary coset central charge and need2 <= n_2): no current algebra is left",
                "n1": n1, "n2": n2, "abelian": bool(res["abelian"]),
                "factors": [[name, dim, k] for name, dim, k, _ in res["factors"]]}


def show_algebra(ideals, r):
    """"A1,8 + u(1)^1" from [(name, level)] and the dimension r of the centre."""
    return " + ".join([f"{n},{k}" for n, k in ideals] + ([f"u(1)^{r}"] if r else [])) or "0"


def cross_checks(datum, R, h, g, rows):
    """Earlier tests of stage A, as independent checks: does each exclude the vector?"""
    return {"cheap": cheap(datum.c, h, g) is not None,
            "lagrangian": lagrangian(datum, R, [r[:LEVELS] for r in rows]) is not None}


def verdict(datum, R, rows, basis, slack=None, record=None):
    """rows: the rows of the vector with true lowest weights, at least LEVELS + 1 coefficients; basis: weight2.space(R)["basis"];
    slack, record: as in second_moment (on the grid of the weight-two forms).  The tests decide in the order current algebra,
    second moment, weight-one structure (the two on one algebra); the cross-checks are recorded.  A consistent vector with n_1 > 0 carries "left": its current algebras left by stage A."""
    h, g = grid(R, rows)
    xc = cross_checks(datum, R, h, g, rows)
    c = current_algebra(datum.c, g)
    if c is not None:
        return {"verdict": "excluded", "test": "current algebra", "reason": c["reason"], "certificate": c, "cross_checks": xc}
    sm = second_moments(h, g, basis, datum.c, slack=slack, record=record) if g[0][1] > 0 else None
    c = second_moment(h, g, basis, datum.c, sm=sm)
    if c is not None:
        return {"verdict": "excluded", "test": "second moment", "reason": c["reason"], "certificate": c, "cross_checks": xc}
    left, cert = weight_one(h, g, basis, datum.c, sm=sm)
    if cert is not None:
        return {"verdict": "excluded", "test": "weight-one structure", "reason": cert["reason"], "certificate": cert,
                "cross_checks": xc}
    out = {"verdict": "consistent", "cross_checks": xc}
    if g[0][1] > 0:
        out["left"] = None if left is None else [show_algebra(ideals, r) for ideals, r, _ in left]
    return out
