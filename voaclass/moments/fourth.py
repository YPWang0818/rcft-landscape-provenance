"""The fourth-moment test for the weight-one currents of a character vector.

Let V be a unitary strongly rational VOA with modules M_i, and J in a Cartan subalgebra of V_1 with J(z) J(w) ~ k_J (z-w)^-2.
The flavoured characters phi_i(tau, x) = Tr_{M_i} e^{x J_0} q^{L_0 - c/24} (x = 2 pi i z) form a vector-valued Jacobi form of
weight 0 and index m = k_J / 2 for the representation rho of the characters.  The factor exp(-m E_2 x^2 / 12) cancels the
automorphy factor, so every Taylor coefficient in x of exp(-m E_2(tau) x^2 / 12) phi(tau, x) is a vector-valued modular form
for rho with the exponents of the characters, the coefficient of x^n of weight n.  With T_n = Tr J_0^n q^{L_0 - c/24}:

    F_2 = T_2 - (m/6) E_2 chi                                 weight 2   (the second-moment test)
    F_4 = T_4 - m E_2 T_2 + (m^2/12) E_2^2 chi                weight 4

For J = H the coroot of a long root of a simple ideal g of V_1 at level k: k_J = 2k, m = k, H_0 has integer eigenvalues, and
the zero modes of the sl_2-triple of the root preserve every space M_{i,n} of weight D = h_i + n and dimension d_{i,n}; so
there the eigenvalues of H_0 are the weights of an sl_2-module.  The test: for every admissible table T_2 find F_4 in the space
of weight-4 forms such that at every (i, n)

    (T_2, T_4)_{i,n} = (sum m^2, sum m^4) over the weights of an sl_2-module of dimension d_{i,n} whose irreducibles have
                       highest weights s with  s^2 <= 4 k D  (unitarity for the Heisenberg algebra of H)  and
                       s (s + 2) <= 4 (k + 2) D  (unitarity for the affine sl_2 of the root at level k),

with T_2 = T_4 = 0 on the vacuum, T_2 = 4 h^vee and T_4 = 4 h^vee + 24 on V_1 (under the sl_2 of a long root g is the adjoint,
2 h^vee - 4 doublets and singlets, and H acts trivially on the other ideals of V_1).

Both tables are found by an exact depth-first search over an affine family: a cell (i, n) whose value is not fixed by the
equations is branched over its finitely many admissible values (fewest options first), every cell whose value becomes
determined is checked exactly, and when no cell can be branched on, the linear bounds of the remaining cells are tested by a
linear program with an exact Farkas certificate.  In addition every complete assignment must branch into the affine sl_2 of
the root: every module is sum_lambda L(k, lambda) (x) B_lambda with B_lambda graded by weights >= 0, so row by row and level by
level the remainder of (dim, Tr H^2, Tr H^4), after the grades of the modules started at lower levels, must be a non-negative
integer combination of the top spaces (lambda + 1, p_2(lambda), p_4(lambda)), lambda <= k, h_lambda <= h_i + n.

A simple ideal is "excluded" only when the search is complete and every branch fails a proved condition; a budget overflow,
a solver failure or an undecided branching gives "untested".  All arithmetic is exact (integers and Fractions).  The inputs are
the spaces of forms of weight 2 and 4 (voaclass.moments.tables.forms, with the checks stated there).
"""
import math
from fractions import Fraction as F
from functools import lru_cache

from .lp import exact_lp
from .series import e2_times


# ---------------------------------------------------------------------------
# moments of sl_2-modules
# ---------------------------------------------------------------------------

def p2(s):
    """sum m^2 over the weights s, s-2, ..., -s of the irreducible sl_2-module of highest weight s."""
    return s * (s + 1) * (s + 2) // 3


@lru_cache(maxsize=None)
def p4(s):
    """sum m^4 over the weights of the irreducible sl_2-module of highest weight s."""
    return sum((s - 2 * j) ** 4 for j in range(s + 1))


def spin_bound(k, D, d=None):
    """The largest highest weight s with s^2 <= 4 k D and s (s + 2) <= 4 (k + 2) D (and s <= d - 1): unitarity of the
    Heisenberg algebra of H and of the affine sl_2 of the root at level k on states of weight D."""
    D = F(D)
    s = math.isqrt(int(4 * k * D))
    while s > 0 and (s * s > 4 * k * D or s * (s + 2) > 4 * (k + 2) * D):
        s -= 1
    if d is not None:
        s = min(s, max(d - 1, 0))
    return s


class _Budget(Exception):
    pass


_PAIR = {}


def pair_status(m2, m4, d, s_max=None, budget=50000):
    """
    Is there an sl_2-module of dimension d, with irreducibles of highest weight <= s_max, whose weights have sum m^2 = m2
    and (when m4 is not None) sum m^4 = m4?  True / False (proved) / None (search budget exhausted).

    With n_s irreducibles of highest weight s: p2(1) = p4(1) = 2, so n_1 = (m2 - sum_{s>=2} n_s p2(s)) / 2 and
    n_0 = d - sum_{s>=1} n_s (s + 1) are determined, and the search runs over n_s, s = s_max, ..., 2, with
    sum n_s (p4 - p2)(s) = m4 - m2, sum n_s p2(s) <= m2 and n_0 >= 0, pruned by the extreme ratios of the remaining s.
    """
    if s_max is None:
        s_max = max(d - 1, 0)
    s_max = min(s_max, max(d - 1, 0))
    m2 = F(m2)
    if m4 is not None:
        m4 = F(m4)
        if m4.denominator != 1:
            return False
        m4 = int(m4)
    if m2.denominator != 1 or d < 0:
        return False
    m2 = int(m2)
    key = (m2, m4, d, s_max)
    if key in _PAIR:
        return _PAIR[key]
    res = _pair_search(m2, m4, d, s_max, budget)
    if len(_PAIR) < 2_000_000:
        _PAIR[key] = res
    return res


def moment4_lower(m2, d):
    """min sum m^4 over d integers with sum m^2 = m2: d times the convex piecewise-linear interpolation of u -> u^2 at the
    squares u = j^2 (Jensen)."""
    if d <= 0:
        return 0 if m2 == 0 else math.inf
    j = math.isqrt(m2 // d)
    return d * j ** 4 + (m2 - d * j * j) * (2 * j * j + 2 * j + 1)


@lru_cache(maxsize=None)
def _pair_tables(s_max):
    """For the search of `pair_status` over the highest weights s = s_max, ..., 2: a_s = p4 - p2, b_s = p2,
    g_s = p2 - (s + 1), and the maxima of the ratios a/b, g/a, g/b over the remaining s (integer fractions)."""
    ss = list(range(s_max, 1, -1))
    a = {s: p4(s) - p2(s) for s in ss}
    b = {s: p2(s) for s in ss}
    g = {s: p2(s) - (s + 1) for s in ss}

    def suffix_max(f):
        out, best = [], None
        for s in reversed(ss):
            x = F(*f(s))
            best = x if best is None or x > best else best
            out.append((best.numerator, best.denominator))
        return out[::-1]
    return (ss, a, b, g, suffix_max(lambda s: (a[s], b[s])), suffix_max(lambda s: (g[s], a[s])),
            suffix_max(lambda s: (g[s], b[s])))


def _pair_search(m2, m4, d, s_max, budget):
    if m2 < 0 or m2 % 2:
        return False
    if m4 is not None:
        R = m4 - m2
        if R < 0 or R % 24:
            return False
        if m2 == 0:
            return R == 0
        if m4 > s_max * s_max * m2:
            return False
        if m4 < moment4_lower(m2, d):
            return False
    else:
        R = None
        if m2 == 0:
            return True
    if m2 > d * s_max * s_max:
        return False
    if s_max <= 1:
        return (R is None or R == 0) and m2 <= d
    ss, a, b, g, ab_max, ga_max, gb_max = _pair_tables(s_max)
    need = m2 - d                       # n_0 >= 0  <=>  sum n_s g_s >= m2 - d
    count = [0]
    last = len(ss) - 1

    def rec(i, Rrem, Prem, G):
        count[0] += 1
        if count[0] > budget:
            raise _Budget
        if i == len(ss):
            return (Rrem is None or Rrem == 0) and G >= need
        if Rrem is not None:
            n_, d_ = ab_max[i]
            if Rrem * d_ > n_ * Prem:
                return False
            n_, d_ = ga_max[i]
            if G * d_ + n_ * Rrem < need * d_:
                return False
            if Rrem == 0:
                return G >= need
        else:
            n_, d_ = gb_max[i]
            if G * d_ + n_ * Prem < need * d_:
                return False
        s = ss[i]
        top = Prem // b[s]
        if Rrem is not None:
            top = min(top, Rrem // a[s])
            if i == last:                       # the last variable is determined
                if Rrem % a[s]:
                    return False
                n = Rrem // a[s]
                return n <= top and G + n * g[s] >= need
        for n in range(top, -1, -1):
            if rec(i + 1, None if Rrem is None else Rrem - n * a[s], Prem - n * b[s], G + n * g[s]):
                return True
        return False
    try:
        return rec(0, R, m2, 0)
    except _Budget:
        return None


def brute_force_pairs(d, s_max=None):
    """{(m2, m4)} of all sl_2-modules of dimension d (all partitions of d into irreducible dimensions); for tests."""
    s_max = d - 1 if s_max is None else s_max
    reach = [set() for _ in range(d + 1)]
    reach[0].add((0, 0))
    for s in range(0, s_max + 1):
        e, u, v = s + 1, p2(s), p4(s)
        for size in range(e, d + 1):
            for (x, y) in list(reach[size - e]):
                reach[size].add((x + u, y + v))
    return reach[d]


# ---------------------------------------------------------------------------
# the exact search over an affine family of tables
# ---------------------------------------------------------------------------

def _substitute(funcs, cell, value):
    """Fix the (undetermined) functional of `cell` to `value`: eliminate one free parameter."""
    const, vec = funcs[cell]
    j = next(i for i, x in enumerate(vec) if x)
    piv = vec[j]
    shift = (F(value) - const) / piv
    unit = [y / piv for y in vec]
    out = {}
    for c, (k, v) in funcs.items():
        f = v[j]
        if f:
            out[c] = (k + f * shift, [x - f * y for i, (x, y) in enumerate(zip(v, unit)) if i != j])
        else:
            out[c] = (k, v[:j] + v[j + 1:])
    return out


def _apply_equations(funcs, equations):
    """Impose {cell: value}; None when inconsistent."""
    for cell, val in equations.items():
        const, vec = funcs[cell]
        if any(vec):
            funcs = _substitute(funcs, cell, val)
        elif const != val:
            return None
    return funcs


class SearchResult:
    """The outcome of `search`: the solutions found, whether the tree was searched completely with every rejection proved,
    the number of nodes, the reasons of the rejections with their counts, and the first rejected (cell, value) pairs."""

    def __init__(self):
        self.solutions = []
        self.complete = True
        self.nodes = 0
        self.fails = {}                # reason -> count
        self.note = ""
        self.undecided_leaves = 0
        self.failed_cells = []         # the first (cell, value) pairs that were proved inadmissible

    def fail(self, why, cell=None, value=None):
        self.fails[why] = self.fails.get(why, 0) + 1
        if cell is not None and len(self.failed_cells) < 12:
            self.failed_cells.append((cell, value))


def search(funcs, check, options, bounds, max_nodes=200000, max_solutions=1, max_options=400, leaf_check=None):
    """
    Every assignment of the free parameters of an affine family of tables for which every cell passes `check`:
      funcs      {cell: (constant, [coefficients of the free parameters])}, exact
      check      (cell, value) -> True | False (proved inadmissible) | None (undecided: passes)
      options    (cell) -> the sorted list of all admissible values (a superset) or None
      bounds     (cell) -> (lo, hi), necessary linear bounds for the linear-program fallback
      leaf_check (solution) -> True | False (proved) | None, applied to a full assignment
    Depth-first, branching on the undetermined cell with the fewest options.  Stops after max_solutions solutions;
    `complete` stays True only if the whole tree was searched and every rejection was proved.
    """
    res = SearchResult()
    opt_cache = {}

    def opts(cell):
        if cell not in opt_cache:
            o = options(cell)
            opt_cache[cell] = None if o is None or len(o) > max_options else o
        return opt_cache[cell]

    def rec(fs):
        res.nodes += 1
        if res.nodes > max_nodes:
            res.complete = False
            res.note = "node budget"
            return True
        und = []
        for cell, (k, v) in fs.items():
            if any(v):
                und.append(cell)
            elif check(cell, k) is False:
                res.fail(f"cell {cell}", cell, k)
                return False
        if not und:
            sol = {cell: k for cell, (k, _) in fs.items()}
            if leaf_check is not None:
                lc = leaf_check(sol)
                if lc is False:
                    res.fail("affine sl2 branching")
                    return False
                if lc is None:
                    res.undecided_leaves += 1
            res.solutions.append(sol)
            return len(res.solutions) >= max_solutions
        best = None
        for cell in und:
            o = opts(cell)
            if o is not None and (best is None or len(o) < len(best[1])):
                best = (cell, o)
        if best is None:
            # no cell to branch on: the linear bounds of the undetermined cells, exactly
            nfree = len(fs[und[0]][1])
            A, b = [], []
            for cell in und:
                k, v = fs[cell]
                lo, hi = bounds(cell)
                if lo is not None:
                    A.append([-x for x in v]); b.append(k - F(lo))
                if hi is not None:
                    A.append(list(v)); b.append(F(hi) - k)
            lp = exact_lp([F(0)] * nfree, A, b)
            if lp["status"] == "infeasible":
                res.fail("LP bounds")
                return False
            res.complete = False
            res.note = "free parameters not pinned by enumerable cells"
            return False
        cell, o = best
        for x in o:
            if rec(_substitute(fs, cell, x)):
                return True
        return False

    rec(funcs)
    return res


# ---------------------------------------------------------------------------
# branching into the affine sl_2 of the root
# ---------------------------------------------------------------------------

_SL2 = {}


def su2_refined(k, lam, n):
    """
    The graded weight multiplicities of the affine sl_2 module L(k, lam): [{H eigenvalue: multiplicity}] for the grades
    0, ..., n-1 above its top space.  Weyl-Kac: with a_t = 2 (k+2) t + lam + 1,
        ch = sum_{t in Z} q^((k+2) t^2 + (lam+1) t) (y^a_t - y^-a_t)
             / ((y - 1/y) prod_{m>=1} (1 - q^m)(1 - q^m y^2)(1 - q^m y^-2)).
    Computed with integer coefficients; the division by y - 1/y is checked to be exact.
    """
    # numerator / (y - 1/y): (y^a - y^-a)/(y - 1/y) = y^(a-1) + y^(a-3) + ... + y^(1-a)  (sign of a)
    ser = [dict() for _ in range(n)]
    for t in range(-n - 1, n + 2):
        p = (k + 2) * t * t + (lam + 1) * t
        if 0 <= p < n:
            a = 2 * (k + 2) * t + lam + 1
            sign, aa = (1, a) if a > 0 else (-1, -a)
            row = ser[p]
            for e in range(1 - aa, aa, 2):
                row[e] = row.get(e, 0) + sign
    # times 1 / prod (1 - q^m)(1 - q^m y^2)(1 - q^m y^-2): in place, one factor at a time
    for m in range(1, n):
        for e in (0, 2, -2):
            for i in range(m, n):                       # ser[i] += y^e ser[i - m]  (ascending i: geometric series)
                src = ser[i - m]
                if not src:
                    continue
                dst = ser[i]
                for x, c in src.items():
                    dst[x + e] = dst.get(x + e, 0) + c
    out = [{e: c for e, c in f.items() if c} for f in ser]
    for f in out:
        if any(c < 0 for c in f.values()) or any(f.get(-e, 0) != c for e, c in f.items()):
            raise ArithmeticError("the graded weight multiplicities are not those of sl_2-modules")
    return out


def sl2_module_moments(k, lam, n):
    """([(dim, sum m^2, sum m^4)] of the grades 0, ..., n-1 of L(k, lam), h_lam = lam (lam + 2) / (4 (k + 2)))."""
    key = (k, lam, n)
    if key not in _SL2:
        lv = su2_refined(k, lam, n)
        _SL2[key] = ([(sum(c for c in L.values()), sum(e * e * c for e, c in L.items()),
                       sum(e ** 4 * c for e, c in L.items())) for L in lv], F(lam * (lam + 2), 4 * (k + 2)))
    return _SL2[key]


def _decompositions(rem, lams, use4, limit, max_nodes=20000):
    """All non-negative integer x with sum_l x_l (l + 1, p2(l)[, p4(l)]) = rem over the highest weights `lams` (which contain
    0); None when there are more than `limit` or the enumeration takes more than max_nodes steps."""
    r0, r2 = rem[0], rem[1]
    r4 = rem[2] if use4 else None
    if r0 < 0 or r2 < 0 or (use4 and r4 < 0):
        return []
    big = sorted((l for l in lams if l >= 2), reverse=True)
    has1 = 1 in lams
    rest = big + ([1] if has1 else [])
    r2max = [max([F(p2(l), l + 1) for l in rest[i:]] + [F(0)]) for i in range(len(big) + 1)]
    r4max = [max([F(p4(l), p2(l)) for l in rest[i:]] + [F(1)]) for i in range(len(big) + 1)]
    out = []
    nodes = [0]

    class _Stop(Exception):
        pass

    def rec(i, a0, a2, a4, x):
        nodes[0] += 1
        if len(out) > limit or nodes[0] > max_nodes:
            raise _Stop
        R0, R2 = r0 - a0, r2 - a2
        if R2 > r2max[i] * R0:
            return
        if use4:
            R4 = r4 - a4
            if R4 < R2 or R4 > r4max[i] * R2:
                return
        if i == len(big):
            if R2 % 2:                              # doublets and singlets are determined: p2(1) = p4(1) = 2
                return
            x1 = R2 // 2
            if use4 and R4 != R2:
                return
            if x1 and not has1:
                return
            x0 = R0 - 2 * x1
            if x0 < 0:
                return
            out.append({**x, 1: x1, 0: x0})
            return
        l = big[i]
        e, u, v = l + 1, p2(l), p4(l)
        top = min(R0 // e, R2 // u, (R4 // v) if use4 else R0)
        for t in range(top, -1, -1):
            rec(i + 1, a0 + t * e, a2 + t * u, a4 + t * v, {**x, l: t})
    try:
        rec(0, 0, 0, 0, {})
    except _Stop:
        return None
    return out


def row_branching(target, h_row, k, budget=20000, limit=200):
    """
    Is the row (target[n] = (dim, Tr H^2[, Tr H^4]) of the spaces of weight h_row + n) a sum over lambda of L(k, lambda) (x)
    B_lambda with B_lambda graded by weights w >= 0 and non-negative integer multiplicities?  A state of B_lambda of weight
    w = h_row + n - h_lambda contributes the grades of L(k, lambda) from level n on.  True / False (proved: the integer search
    is complete, or the linear relaxation is infeasible with an exact certificate) / None (budget).
    """
    nl = len(target)
    width = len(target[0])
    use4 = width > 2
    h_row = F(h_row)
    lam_max = 0
    while lam_max + 1 <= k and F((lam_max + 1) * (lam_max + 3), 4 * (k + 2)) <= h_row + nl - 1:
        lam_max += 1
    mods = {l: sl2_module_moments(k, l, nl) for l in range(lam_max + 1)}
    allowed = [[l for l in range(lam_max + 1) if mods[l][1] <= h_row + n] for n in range(nl)]
    if any(F(x).denominator != 1 for t in target for x in t):
        return False
    tgt = [tuple(int(x) for x in t) for t in target]
    nodes = [0]
    over = [False]

    def rec(n, acc):
        nodes[0] += 1
        if nodes[0] > budget:
            over[0] = True
            return False
        if n == nl:
            return True
        rem = tuple(tgt[n][p] - acc[n][p] for p in range(width))
        decs = _decompositions(rem, allowed[n], use4, limit)
        if decs is None:
            over[0] = True
            return False
        for x in decs:
            new = [list(a) for a in acc]
            for l, t in x.items():
                if not t:
                    continue
                m = mods[l][0]
                for j in range(1, nl - n):
                    mj, row = m[j], new[n + j]
                    for p in range(width):
                        row[p] += t * mj[p]
            if rec(n + 1, new):
                return True
            if over[0]:
                return False
        return False
    if rec(0, [[0] * width for _ in range(nl)]):
        return True
    if not over[0]:
        return False
    # the integer search did not finish: the linear relaxation (real multiplicities >= 0), with an exact certificate
    var = [(l, n) for n in range(nl) for l in allowed[n]]
    Aeq, beq = [], []
    for n2 in range(nl):
        for p in range(width):
            Aeq.append([F(mods[l][0][n2 - n][p]) if n2 >= n else F(0) for l, n in var])
            beq.append(F(tgt[n2][p]))
    A = [[F(-1) if i == j else F(0) for j in range(len(var))] for i in range(len(var))]
    lp = exact_lp([F(0)] * len(var), A, [F(0)] * len(var), Aeq, beq)
    return False if lp["status"] == "infeasible" else None


def table_branching(rows, T2, T4, h_rows, k, nl):
    """`row_branching` for every row; False when one row is proved impossible, None when one is undecided."""
    verdict = True
    for r in range(len(rows)):
        tgt = [(rows[r][n], T2[r][n]) + ((T4[r][n],) if T4 is not None else ()) for n in range(nl)]
        v = row_branching(tgt, h_rows[r], k)
        if v is False:
            return False
        if v is None:
            verdict = None
    return verdict


# ---------------------------------------------------------------------------
# the test of a simple ideal
# ---------------------------------------------------------------------------

H_DUAL = {"G2": 4, "F4": 9, "E6": 12, "E7": 18, "E8": 30}


def h_dual_of(name):
    """The dual Coxeter number of 'A4', 'B2', 'G2', ..."""
    if name in H_DUAL:
        return H_DUAL[name]
    s, n = name[0], int(name[1:])
    return {"A": n + 1, "B": 2 * n - 1, "C": n + 1, "D": 2 * n - 2}[s]


def factor_test(basis2, basis4, rows, h_rows, h_dual, k, n_levels, max_t2=3000, max_nodes=200000, branching=True):
    """
    Can a simple ideal with dual Coxeter number h_dual at level k sit in V_1?  The conditions of the module docstring for the
    coroot H of a long root, on the first n_levels levels of every row.
    {"status": "ok" | "excluded" | "untested", "why", "stage": "second moment" | "fourth moment" (which table does not
     exist, when excluded), "evidence"}.
    """
    nl = n_levels
    cut = [list(r[:nl]) for r in rows]
    R = len(cut)
    cells = [(r, n) for r in range(R) for n in range(nl)]
    D = {(r, n): F(h_rows[r]) + n for r, n in cells}
    dim = {(r, n): int(cut[r][n]) for r, n in cells}
    smax = {c: spin_bound(k, D[c], dim[c]) for c in cells}
    ex = e2_times(cut, nl)
    ex2 = e2_times(ex, nl)
    # ---- second moments: T_2 = sum alpha_a B_a + (k/6) E_2 chi
    f2 = {(r, n): (F(k, 6) * ex[r][n], [F(B[r][n]) for B in basis2]) for r, n in cells}
    eq2 = {(0, 0): F(0), (0, 1): F(4 * h_dual)}
    for c in cells:
        if dim[c] == 0:
            eq2[c] = F(0)
    f2 = _apply_equations(f2, eq2)
    ev = {"levels": nl, "h_dual": h_dual, "k": k}
    if f2 is None:
        return {"status": "excluded", "stage": "second moment", "evidence": ev,
                "why": "second moment: the values on V_1 and the empty levels are incompatible with the weight-2 space"}

    def check2(c, v):
        return pair_status(v, None, dim[c], smax[c])

    def options2(c):
        hi = dim[c] * smax[c] ** 2
        if hi // 2 > 5000:
            return None
        return [t for t in range(0, hi + 1, 2) if check2(c, t) is not False]

    def bounds2(c):
        return (0, dim[c] * smax[c] ** 2)

    def leaf2(sol):
        T2 = [[sol[(r, n)] for n in range(nl)] for r in range(R)]
        return table_branching(cut, T2, None, h_rows, k, nl) if branching else True

    s2 = search(f2, check2, options2, bounds2, max_nodes=max_nodes, max_solutions=max_t2, leaf_check=leaf2)
    ev.update(t2_solutions=len(s2.solutions), t2_nodes=s2.nodes, t2_fails=s2.fails,
              t2_failed_cells=[{"row": c[0], "level": c[1], "dim": dim[c], "max_spin": smax[c], "TrH2": str(v)}
                               for c, v in s2.failed_cells])
    if not s2.solutions:
        if s2.complete:
            return {"status": "excluded", "stage": "second moment", "evidence": ev,
                    "why": "second moment with the unitarity bounds on the sl2 spins" +
                           (" and the affine sl2 branching" if branching else "") + ": no admissible Tr H^2 table"}
        return {"status": "untested", "why": f"second moment: search incomplete ({s2.note})", "evidence": ev}
    t2_complete = s2.complete and len(s2.solutions) < max_t2
    # ---- fourth moments, for every T_2:  T_4 = sum beta_a B4_a + k E_2 T_2 - (k^2/12) E_2^2 chi
    n_undecided, fails4, nodes4, cells4 = 0, {}, 0, []
    for sol in s2.solutions:
        T2 = [[sol[(r, n)] for n in range(nl)] for r in range(R)]
        e2t2 = e2_times(T2, nl)
        f4 = {(r, n): (k * F(e2t2[r][n]) - F(k * k, 12) * F(ex2[r][n]), [F(B[r][n]) for B in basis4])
              for r, n in cells}
        eq4 = {(0, 0): F(0), (0, 1): F(4 * h_dual + 24)}
        for c in cells:
            if dim[c] == 0 or T2[c[0]][c[1]] == 0:
                eq4[c] = F(0)
        f4 = _apply_equations(f4, eq4)
        if f4 is None:
            fails4["equations"] = fails4.get("equations", 0) + 1
            continue

        def check4(c, v, T2=T2):
            return pair_status(T2[c[0]][c[1]], v, dim[c], smax[c])

        def bounds4(c, T2=T2):
            m2 = int(T2[c[0]][c[1]])
            return (moment4_lower(m2, dim[c]), smax[c] ** 2 * m2)

        def options4(c, T2=T2):
            m2 = int(T2[c[0]][c[1]])
            lo, hi = bounds4(c)
            lo = lo + ((m2 - lo) % 24)                       # m4 = m2 mod 24
            if (hi - lo) // 24 > 2000:
                return None
            return [t for t in range(lo, hi + 1, 24) if check4(c, t) is not False]

        def leaf4(sol4, T2=T2):
            T4 = [[sol4[(r, n)] for n in range(nl)] for r in range(R)]
            return table_branching(cut, T2, T4, h_rows, k, nl) if branching else True

        s4 = search(f4, check4, options4, bounds4, max_nodes=max_nodes, max_solutions=1, leaf_check=leaf4)
        nodes4 += s4.nodes
        cells4 += [{"row": c[0], "level": c[1], "dim": dim[c], "max_spin": smax[c], "TrH2": str(T2[c[0]][c[1]]), "TrH4": str(v)}
                   for c, v in s4.failed_cells][:max(0, 12 - len(cells4))]
        for kk, vv in s4.fails.items():
            fails4[kk] = fails4.get(kk, 0) + vv
        if s4.solutions:
            ev.update(t4_nodes=nodes4, branching_undecided=s4.undecided_leaves)
            return {"status": "ok", "why": "", "evidence": ev,
                    "T2": T2, "T4": [[s4.solutions[0][(r, n)] for n in range(nl)] for r in range(R)]}
        if not s4.complete:
            n_undecided += 1
    ev.update(t4_nodes=nodes4, t4_fails=fails4, t4_undecided=n_undecided, t4_failed_cells=cells4)
    if n_undecided or not t2_complete:
        why = []
        if n_undecided:
            why.append(f"fourth moment: {n_undecided} of {len(s2.solutions)} second-moment tables undecided")
        if not t2_complete:
            why.append("second-moment enumeration incomplete")
        return {"status": "untested", "why": "; ".join(why), "evidence": ev}
    return {"status": "excluded", "stage": "fourth moment", "evidence": ev,
            "why": f"fourth moment: none of the {len(s2.solutions)} admissible Tr H^2 tables extends to an admissible "
                   f"Tr H^4 table (sl2 moment pairs with the unitarity bounds on the spins" +
                   (", affine sl2 branching of (chi, Tr H^2, Tr H^4)" if branching else "") + ")"}


def fourth_moment_test(basis2, basis4, rows, h_rows, algebras, n_levels):
    """
    `factor_test` for the simple ideals of each algebra (a list like ["A1,8", "u(1)^4"]):
    [{"algebra", "status": "ok" | "excluded" | "untested", "factor", "stage", "why", "evidence"}].
    An algebra is excluded when one of its simple ideals is; an algebra with only u(1) factors is untested.
    """
    memo, out = {}, []
    for alg in algebras:
        facs = sorted({tuple(p.split(",")) for p in alg if not p.startswith("u(1)^")})
        if not facs:
            out.append({"algebra": list(alg), "status": "untested", "factor": None, "why": "only abelian factors",
                        "evidence": {}})
            continue
        results = []
        for name, k in facs:
            key = (h_dual_of(name), int(k))
            if key not in memo:
                memo[key] = factor_test(basis2, basis4, rows, h_rows, key[0], key[1], n_levels)
            results.append((f"{name},{k}", memo[key]))
        bad = next(((f, r) for f, r in results if r["status"] == "excluded"), None)
        und = next(((f, r) for f, r in results if r["status"] == "untested"), None)
        if bad:
            out.append({"algebra": list(alg), "status": "excluded", "factor": bad[0], "stage": bad[1]["stage"],
                        "why": bad[1]["why"], "evidence": bad[1]["evidence"]})
        elif und:
            out.append({"algebra": list(alg), "status": "untested", "factor": und[0], "why": und[1]["why"],
                        "evidence": und[1]["evidence"]})
        else:
            out.append({"algebra": list(alg), "status": "ok", "factor": None, "why": "",
                        "evidence": {f: r["evidence"] for f, r in results}})
    return out
