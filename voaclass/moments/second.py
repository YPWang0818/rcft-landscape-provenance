"""The second-moment test for the weight-one currents of a character vector.

Let V be a unitary strongly rational VOA with modules M_i and characters chi_i, and J an element of a Cartan subalgebra of the
reductive Lie algebra V_1, J(z) J(w) ~ k (z - w)^-2, k > 0.  The flavoured characters Tr_{M_i} y^{J_0} q^{L_0 - c/24} form a
vector-valued Jacobi form of weight 0 and index k/2 for the representation rho of the characters, so (second derivative at z = 0)

    F_i(tau) = Tr_{M_i} J_0^2 q^{L_0 - c/24}  -  (k/12) E_2(tau) chi_i(tau)

is a vector-valued modular form of weight 2 for rho with the exponents of chi.  Such forms are a finite-dimensional space M_2
(voaclass.vvmf.api.forms(atlas_id, c, 2)).  In the normalisation k = 12, with T_{i,n} = Tr J_0^2 on the space of M_i of weight
h_i + n (of dimension d_{i,n}): for some F in M_2

    T = F + E_2 chi,      0 <= T_{i,n} <= 24 (h_i + n) d_{i,n},      T_{0,0} = 0,                                   (*)

the upper bound because a state of weight D and charge q has D >= q^2 / (2k) (Sugawara vector of the Heisenberg algebra of J).

  (a) If (*) has no solution, V_1 = 0.
  (b) t_1 = T_{0,1} = Tr_{V_1} J_0^2 is the Killing form of J: 24 h^vee_j / k_j for J in a simple ideal g_j of level k_j
      (normalised to k = 12), and 0 for J central.  So the feasible interval of t_1 limits (g_j, k_j), and a central current
      needs t_1 = 0 feasible.
  (c) For J = H the coroot of a long root of g_j (k = 2 k_j, integer eigenvalues): T^H = (k_j / 6) T has T^H_{0,1} = 4 h^vee_j
      and every T^H_{i,n} is the second moment sum m^2 of the weights of an sl_2-module of dimension d_{i,n}: an even integer
      of the form sum_s m_s s (s+1) (s+2) / 3 with sum_s m_s (s + 1) = d.  The bound T^H <= d (d^2 - 1) / 3 also bounds k_j.
  (d) V_1 is a sum of simple ideals that pass (c) and of a centre (only when (b) allows a central current), of total dimension
      n_1, rank <= c and Sugawara central charge <= c.

Rows are indexed by the reduced rows of the datum (conjugate modules share a row), in the convention of the forms: row r is
q^(h_r - c/24) sum_n rows[r][n] q^n with h_r in [0, 1) (a module of lowest weight h_r + s has s leading zeros).

Soundness.  Every conclusion that removes something is proved in rational arithmetic: an infeasibility by a Farkas vector, a
bound on t_1 or on the level by a dual-feasible vector (voaclass.moments.lp), the sl_2 conditions by exact linear algebra and
enumeration.  Where a floating-point answer could not be made exact the weakest alternative is taken (feasible; 0 <= t_1 <=
24 n_1; no level bound; a central current allowed), and undecided enumerations keep the ideal.  The input M_2 is a rational
basis recognised from a numerical computation (voaclass.moments.tables.forms states what is checked about it).

Slack.  Every function below takes an optional `slack`: slack[r][n] >= 0 (Fractions) bounds |F_{r,n} - (basis alpha)_{r,n}| for
the true form F and some alpha, when the basis is only known to approximate M_2 (stage A: certified enclosures,
voaclass.stage_a.certified).  Every equation of (*) and of the tests then holds up to the slack of its cell, every inequality
is loosened by it, and a removal is made only when it survives these errors: the conclusions stay proved.  slack = None is the
exact case (no change).  `record` (a list) receives the proofs of the removals: Farkas and dual vectors, sl_2 witnesses.
"""
import itertools
from fractions import Fraction as F

from .lp import exact_lp, exact_range, solve_affine
from .series import e2_times


def _sl(slack, r, n):
    """The slack of cell (r, n) (0 in the exact case)."""
    if slack is None or r >= len(slack) or n >= len(slack[r]):
        return F(0)
    return F(slack[r][n])


def constraints(basis, rows, h_rows, n_levels, slack=None):
    """The inequalities A alpha <= b of (*) in the coordinates alpha of F = sum_a alpha_a basis[a]: for every (row, level) both
    T >= 0 and T <= 24 (h + n) d (the pair at (0, 0) is T_{0,0} = 0), each loosened by the slack of its cell.  Returns (A, b,
    tags), exact; tags[m] = (row, level, 'lo' | 'hi')."""
    ex = e2_times(rows, n_levels)
    A, b, tags = [], [], []
    for r, row in enumerate(rows):
        nmax = min([n_levels, len(row), len(ex[r])] + [len(B[r]) for B in basis])
        for n in range(nmax):
            coef = [F(B[r][n]) for B in basis]
            base = F(ex[r][n])
            top = 24 * (F(h_rows[r]) + n) * row[n]
            s = _sl(slack, r, n)
            A.append([-x for x in coef]); b.append(base + s); tags.append((r, n, "lo"))      # -F <= E_2 chi
            A.append(list(coef)); b.append(top - base + s); tags.append((r, n, "hi"))        #  F <= top - E_2 chi
    return A, b, tags


def feasible(basis, rows, h_rows, n_levels=10, slack=None, record=None):
    """
    Is (*) solvable?  {"feasible": True | False | None, "t1": proved outer bounds (lo, hi) of T_{0,1}, "certificate": the exact
    Farkas vector {constraint index: Fraction} when infeasible, "tags"}.  False is proved; None means that the solver claims
    infeasibility without a proof, and the vector is then treated as feasible.
    """
    A, b, tags = constraints(basis, rows, h_rows, n_levels, slack)
    dim = len(basis)
    n1 = rows[0][1] if len(rows[0]) > 1 else 0
    trivial = (F(0), F(24 * n1))
    ex = e2_times(rows, n_levels)
    s01 = _sl(slack, 0, 1)
    if dim == 0:
        bad = [m for m in range(len(b)) if b[m] < 0]
        t1 = F(ex[0][1]) if len(ex[0]) > 1 else F(0)
        if record is not None:
            record.append({"what": "(*) with M_2 = 0", "violated": [list(tags[m]) for m in bad[:1]]})
        return {"feasible": not bad, "certificate": ({bad[0]: F(1)} if bad else None), "tags": tags,
                "t1": None if bad else (t1 - s01, t1 + s01)}
    r = exact_lp([F(0)] * dim, A, b)
    if r["status"] == "infeasible":
        if record is not None:
            record.append({"what": "(*) infeasible", "farkas": _tagged(r["certificate"][0], tags)})
        return {"feasible": False, "certificate": r["certificate"][0], "tags": tags, "t1": None, "system": (A, b)}
    base = F(ex[0][1])
    certs = {} if record is not None else None
    rng = exact_range([F(B[0][1]) for B in basis], A, b, (trivial[0] - base, trivial[1] - base), certs=certs)
    if rng is None:                                            # proved empty by the second solve
        if record is not None:
            record.append({"what": "(*) infeasible", "farkas": _tagged(certs.get("empty", {}), tags)})
        return {"feasible": False, "certificate": None, "tags": tags, "t1": None}
    t1 = (rng[0] + base - s01, rng[1] + base + s01)
    if record is not None:
        record.append({"what": "t1 range", "t1": [str(t1[0]), str(t1[1])],
                       **{k: _tagged(v, tags) for k, v in certs.items()}})
    return {"feasible": True if r["status"] == "bounded" else None, "tags": tags, "t1": t1, "certificate": None}


def _tagged(y, tags):
    """A dual vector {constraint index: Fraction} as [[row, level, 'lo' | 'hi', value], ...] (JSON)."""
    return [list(tags[m]) + [str(v)] for m, v in sorted(y.items())]


# ---------------------------------------------------------------------------
# second moments of sl_2-modules
# ---------------------------------------------------------------------------

EXACT_DIM = 14          # above this dimension sl2_moment_ok tests parity and range only (necessary conditions)
_MOM = {}


def _moments(d):
    """reachable[t]: is t = sum m^2 over the weights of an sl_2-module of dimension d?  (An irreducible of dimension s + 1
    has moment s (s+1) (s+2) / 3.)"""
    if d not in _MOM:
        top = d * (d * d - 1) // 3
        reach = [set() for _ in range(d + 1)]
        reach[0].add(0)
        for size in range(1, d + 1):
            for s1 in range(1, size + 1):
                m = (s1 - 1) * s1 * (s1 + 1) // 3
                for t in reach[size - s1]:
                    reach[size].add(t + m)
        ok = [False] * (top + 1)
        for t in reach[d]:
            ok[t] = True
        _MOM[d] = ok
    return _MOM[d]


def sl2_moment_ok(t, d):
    """Is t the second moment sum m^2 of the weights of an sl_2-module of dimension d?  Exact for d <= EXACT_DIM; for larger d
    only the necessary conditions t even, 0 <= t <= d (d^2 - 1) / 3 are tested (so True may be wrong, False never)."""
    t = F(t)
    if t.denominator != 1 or t < 0 or t % 2:
        return False
    if d > EXACT_DIM:
        return t <= d * (d * d - 1) // 3
    return _moments(d)[int(t)] if int(t) < len(_moments(d)) else False


# ---------------------------------------------------------------------------
# simple ideals
# ---------------------------------------------------------------------------

def simple_algebras(max_dim, max_rank):
    """[(name, dim, rank, dual Coxeter number)] of the simple Lie algebras with dim <= max_dim and rank <= max_rank, each
    isomorphism class once (A_n, B_n for n >= 2, C_n for n >= 3, D_n for n >= 4, G2, F4, E6, E7, E8)."""
    out = []
    for n in range(1, max_rank + 1):
        out.append((f"A{n}", n * (n + 2), n, n + 1))
        if n >= 2:
            out.append((f"B{n}", n * (2 * n + 1), n, 2 * n - 1))
        if n >= 3:
            out.append((f"C{n}", n * (2 * n + 1), n, n + 1))
        if n >= 4:
            out.append((f"D{n}", n * (2 * n - 1), n, 2 * n - 2))
    out += [("G2", 14, 2, 4), ("F4", 52, 4, 9), ("E6", 78, 6, 12), ("E7", 133, 7, 18), ("E8", 248, 8, 30)]
    return [a for a in out if a[1] <= max_dim and a[2] <= max_rank]


def _values(basis, ex, alpha):
    """T_{r,n} = sum_a alpha_a basis[a][r][n] + (E_2 chi)[r][n]  (normalisation k = 12)."""
    return [[sum(alpha[a] * F(basis[a][r][n]) for a in range(len(basis))) + ex[r][n]
             for n in range(len(ex[r]))] for r in range(len(ex))]


def sl2_test(basis, rows, h_rows, h_dual, k, n_levels=10, max_enum=3000, max_solutions=20, slack=None):
    """
    Condition (c): can V_1 contain a simple ideal with dual Coxeter number h_dual at level k?  For the coroot H of a long root,
    T^H = (k/6) T with T_{0,1} = 24 h_dual / k and T = 0 wherever d = 0; every T^H_{r,n} must be the second moment of an
    sl_2-module of dimension d_{r,n}.  The linear equations are solved exactly; if they leave F free, the freedom is fixed by
    enumerating the admissible moments of the smallest non-empty spaces, and every assignment is checked at all cells.

    Returns {"ok": True | False | None, "why", "moments": the table T^H of one solution, "all_moments": every solution found,
    "unique": True when the solution is proved to be the only one}.  False is proved; None = undecided (a free space of
    dimension > EXACT_DIM, or more than max_enum cases).  With `slack`: _sl2_test_slack (False only when it survives the errors).
    """
    if slack is not None:
        return _sl2_test_slack(basis, rows, h_dual, k, n_levels, slack, max_enum)
    dim = len(basis)
    nl = min([n_levels] + [len(r) for r in rows] + [len(s) for B in basis for s in B])
    cut = [r[:nl] for r in rows]
    ex = [[F(x) for x in r] for r in e2_times(cut, nl)]
    eqs = [([F(B[0][1]) for B in basis], F(24 * h_dual, k) - ex[0][1])]
    for r in range(len(cut)):
        for n in range(nl):
            if cut[r][n] == 0 or (r == 0 and n == 0):
                eqs.append(([F(B[r][n]) for B in basis], -ex[r][n]))
    sol = solve_affine(eqs, dim)
    if sol is None:
        return {"ok": False, "why": "the vacuum value 24 h/k and the empty levels are incompatible with the weight-2 space"}
    part, null = sol

    order = sorted(((r, n) for r in range(len(cut)) for n in range(nl)), key=lambda c: (c[1], c[0]))
    k6 = F(k, 6)

    def check(alpha):                              # the first cell that is no sl_2 second moment (low levels first)
        for r, n in order:
            t = k6 * (sum(al * B[r][n] for al, B in zip(alpha, basis) if al) + ex[r][n])
            if not sl2_moment_ok(t, cut[r][n]):
                return (r, n, t)
        return None

    def table(alpha):
        return [[F(k, 6) * x for x in row] for row in _values(basis, ex, alpha)]
    if not null:
        bad = check(part)
        if bad is None:
            T = table(part)
            return {"ok": True, "why": "", "moments": T, "all_moments": [T], "unique": True}
        return {"ok": False, "why": f"row {bad[0]} level {bad[1]}: Tr H^2 = {bad[2]} on {cut[bad[0]][bad[1]]} states is no "
                                    f"sl2 second moment"}
    # free directions: fix them by the admissible moments of the smallest cells
    cells = sorted(((cut[r][n], r, n) for r in range(len(cut)) for n in range(nl) if cut[r][n] > 0 and not (r == 0 and n <= 1)))
    chosen, cur_null = [], [list(v) for v in null]
    for d, r, n in cells:
        coef = [sum(v[a] * F(basis[a][r][n]) for a in range(dim)) for v in cur_null]
        if any(coef):
            chosen.append((d, r, n))
            p = next(i for i, x in enumerate(coef) if x)                    # reduce to the kernel of this functional
            cur_null = [[x - coef[i] / coef[p] * y for x, y in zip(v, cur_null[p])] for i, v in enumerate(cur_null) if i != p]
        if not cur_null:
            break
    if cur_null:
        return {"ok": None, "why": "the free directions are not fixed by the cells of the table"}
    if any(d > EXACT_DIM for d, _, _ in chosen):
        return {"ok": None, "why": "free levels of large dimension"}
    options = [[t for t in range(0, d * (d * d - 1) // 3 + 1, 2) if sl2_moment_ok(t, d)] for d, _, _ in chosen]
    total = 1
    for o in options:
        total *= len(o)
    if total > max_enum:
        return {"ok": None, "why": f"{total} cases to enumerate"}
    sols = []
    for combo in itertools.product(*options):
        eq2 = list(eqs)
        for (d, r, n), m in zip(chosen, combo):
            eq2.append(([F(B[r][n]) for B in basis], F(6 * m, k) - ex[r][n]))
        s2 = solve_affine(eq2, dim)
        if s2 is None or s2[1]:
            continue
        if check(s2[0]) is None:
            sols.append(table(s2[0]))
            if len(sols) >= max_solutions:
                break
    if sols:
        return {"ok": True, "why": "", "moments": sols[0], "all_moments": sols, "unique": len(sols) == 1}
    return {"ok": False, "why": "no assignment of sl2 moments to the free levels extends to all levels"}


def _moment_in(lo, hi, d):
    """Is some sl_2 second moment of an sl_2-module of dimension d (sl2_moment_ok) in the interval [lo, hi]?"""
    import math
    a, b = max(0, math.ceil(lo)), min(math.floor(hi), d * (d * d - 1) // 3)
    return any(sl2_moment_ok(t, d) for t in range(a, b + 1))


def _inverse(M):
    """The exact inverse of a square matrix of Fractions (None if singular)."""
    n = len(M)
    sol = [solve_affine([(row, F(1 if i == j else 0)) for i, row in enumerate(M)], n) for j in range(n)]
    if any(x is None or x[1] for x in sol):
        return None
    return [[sol[j][0][i] for j in range(n)] for i in range(n)]


def _robust_solve(eqs, dim):
    """eqs: [(coefficients, rhs, slack)] with |coefficients . alpha - rhs| <= slack for the true alpha.  Returns
    ("solved", alpha0, delta) with |alpha_a - alpha0_a| <= delta_a for every such alpha, ("infeasible", index) when equation
    `index` cannot hold within its slack, or ("underdetermined",) when the coefficients have rank < dim."""
    piv, basis_rows, reduced = [], [], []          # reduced: (pivot column, row) in echelon form
    for i, (co, _, _) in enumerate(eqs):
        v = [F(x) for x in co]
        for col, row in reduced:
            if v[col]:
                f = v[col] / row[col]
                v = [x - f * y for x, y in zip(v, row)]
        col = next((j for j, x in enumerate(v) if x), None)
        if col is not None:
            reduced.append((col, v))
            piv.append(i)
            basis_rows.append([F(x) for x in co])
            if len(piv) == dim:
                break
    if len(piv) < dim:
        return ("underdetermined",)
    inv = _inverse(basis_rows)
    rhs = [F(eqs[i][1]) for i in piv]
    alpha0 = [sum(inv[a][j] * rhs[j] for j in range(dim)) for a in range(dim)]
    delta = [sum(abs(inv[a][j]) * F(eqs[piv[j]][2]) for j in range(dim)) for a in range(dim)]
    for i, (co, r, sl) in enumerate(eqs):
        if i in piv:
            continue
        val = sum(F(x) * y for x, y in zip(co, alpha0)) - F(r)
        if abs(val) > F(sl) + sum(abs(F(x)) * y for x, y in zip(co, delta)):
            return ("infeasible", i)
    return ("solved", alpha0, delta)


def _sl2_test_slack(basis, rows, h_dual, k, n_levels, slack, max_enum):
    """sl2_test when the basis approximates M_2 up to `slack`: every equation holds up to the slack of its cell, every value
    T^H is known in an interval, and a level is rejected only when no sl_2 second moment fits an interval (or the equations
    cannot hold) for every assignment of the free cells.  Returns {"ok": True | False | None, "why"}."""
    dim = len(basis)
    nl = min([n_levels] + [len(r) for r in rows] + [len(s_) for B in basis for s_ in B])
    cut = [r[:nl] for r in rows]
    ex = [[F(x) for x in r] for r in e2_times(cut, nl)]
    eqs = [([F(B[0][1]) for B in basis], F(24 * h_dual, k) - ex[0][1], _sl(slack, 0, 1))]
    for r in range(len(cut)):
        for n in range(nl):
            if cut[r][n] == 0 or (r == 0 and n == 0):
                eqs.append(([F(B[r][n]) for B in basis], -ex[r][n], _sl(slack, r, n)))
    order = sorted(((r, n) for r in range(len(cut)) for n in range(nl)), key=lambda c: (c[1], c[0]))
    k6 = F(k, 6)

    def bad_cell(alpha0, delta):
        for r, n in order:
            co = [F(B[r][n]) for B in basis]
            t0 = k6 * (sum(x * y for x, y in zip(co, alpha0)) + ex[r][n])
            w = k6 * (sum(abs(x) * y for x, y in zip(co, delta)) + _sl(slack, r, n))
            if not _moment_in(t0 - w, t0 + w, cut[r][n]):
                return f"row {r} level {n}: Tr H^2 in [{t0 - w}, {t0 + w}] on {cut[r][n]} states contains no sl2 second moment"
        return None
    st = _robust_solve(eqs, dim)
    if st[0] == "infeasible":
        return {"ok": False, "why": "the vacuum value 24 h/k and the empty levels are incompatible with the weight-2 space "
                                    "(within the errors)"}
    if st[0] == "solved":
        why = bad_cell(st[1], st[2])
        return {"ok": False, "why": why} if why else {"ok": True, "why": ""}
    # free directions: the null space of the coefficients, fixed by the admissible moments of the smallest cells
    A_ = [[F(x) for x in co] for co, _, _ in eqs]
    sol = solve_affine([(row, F(0)) for row in A_], dim)
    cur_null = [list(v) for v in sol[1]]
    cells = sorted(((cut[r][n], r, n) for r in range(len(cut)) for n in range(nl) if cut[r][n] > 0 and not (r == 0 and n <= 1)))
    chosen = []
    for d, r, n in cells:
        coef = [sum(v[a] * F(basis[a][r][n]) for a in range(dim)) for v in cur_null]
        if any(coef):
            chosen.append((d, r, n))
            p = next(i for i, x in enumerate(coef) if x)
            cur_null = [[x - coef[i] / coef[p] * y for x, y in zip(v, cur_null[p])] for i, v in enumerate(cur_null) if i != p]
        if not cur_null:
            break
    if cur_null:
        return {"ok": None, "why": "the free directions are not fixed by the cells of the table"}
    if any(d > EXACT_DIM for d, _, _ in chosen):
        return {"ok": None, "why": "free levels of large dimension"}
    options = [[t for t in range(0, d * (d * d - 1) // 3 + 1, 2) if sl2_moment_ok(t, d)] for d, _, _ in chosen]
    total = 1
    for o in options:
        total *= len(o)
    if total > max_enum:
        return {"ok": None, "why": f"{total} cases to enumerate"}
    for combo in itertools.product(*options):
        eq2 = list(eqs) + [([F(basis[a][r][n]) for a in range(dim)], F(6 * m, k) - ex[r][n], _sl(slack, r, n))
                           for (d, r, n), m in zip(chosen, combo)]
        st = _robust_solve(eq2, dim)
        if st[0] == "infeasible":
            continue
        if st[0] == "underdetermined":
            return {"ok": None, "why": "an assignment leaves free directions"}
        if bad_cell(st[1], st[2]) is None:
            return {"ok": True, "why": ""}
    return {"ok": False, "why": "no assignment of sl2 moments to the free levels extends to all levels (within the errors)"}


def level_one_branching(rows, moments, h_rows):
    """
    The branching of a character vector under su(2) at level 1.  If V_1 contains an sl_2 of level 1, it generates the lattice
    VOA L(0) of sqrt(2) Z, and every module is M_i = L(0) (x) B_{i,0} + L(1) (x) B_{i,1} with modules B_{i,l} of the commutant
    (central charge c - 1).  L(l) has the states of charge m = l mod 2 (eigenvalue of the coroot H) at the weights
    m^2/4 + j with multiplicity p(j), so the two series

        chi_i = sum_l ch L(l) b_{i,l},        Tr_{M_i} H_0^2 q^{L_0} = sum_l (Tr_{L(l)} H_0^2 q^{L_0}) b_{i,l}

    determine the characters b_{i,0}, b_{i,1}: the system is triangular in the grading (at the weight w the new unknowns are
    b_{i,0} at w, paired with the charge 0, and b_{i,1} at w - 1/4, paired with the charges +-1), solved exactly.

    rows[r], moments[r]: the dimensions and Tr H^2 of the spaces of weight h_rows[r] + n.  Returns [(b0, b1)] per row as
    {weight in the commutant: multiplicity}, or {"bad": (row, weight, value, l)} for the first multiplicity that is not a
    non-negative integer.
    """
    out = []
    for r, (row, mom) in enumerate(zip(rows, moments)):
        n = min(len(row), len(mom))
        h0 = F(h_rows[r])
        part = [1] + [0] * (n + 2)
        for k in range(1, n + 3):
            for i in range(k, n + 3):
                part[i] += part[i - k]
        b = ({}, {})
        for i in range(n):
            w = h0 + i
            rem_chi, rem_tr = F(row[i]), F(mom[i])
            for l in (0, 1):                               # the states of the modules that started at lower weights
                for x, mult in b[l].items():
                    m = l
                    while F(m * m, 4) + x <= w:
                        j = w - x - F(m * m, 4)
                        if j.denominator == 1:
                            cnt = part[int(j)] * mult * (1 if m == 0 else 2)
                            rem_chi -= cnt
                            rem_tr -= cnt * m * m
                        m += 2
            n1_ = rem_tr / 2                               # new pairs of charge +-1: b_1 at w - 1/4
            n0_ = rem_chi - 2 * n1_                        # new states of charge 0: b_0 at w
            for val, l, x in ((n1_, 1, w - F(1, 4)), (n0_, 0, w)):
                if val.denominator != 1 or val < 0:
                    return {"bad": (r, str(x), str(val), l)}
                if val:
                    b[l][x] = int(val)
        out.append(b)
    return out


def max_level(basis, rows, h_rows, h_dual, n_levels=10, slack=None, record=None):
    """
    A proved upper bound on the level k of a simple ideal with dual Coxeter number h_dual.  With eps = 1/k, condition (c) gives
    0 <= T_{r,n} <= 2 d (d^2 - 1) eps and T_{0,1} = 24 h_dual eps, a linear program in (F, eps); a proved lower bound eps_min > 0
    of its minimum gives k <= 1 / eps_min.  Returns None (no bound proved), 0 (no level at all: infeasible, proved) or the bound.
    With slack every inequality is loosened and the equation becomes two inequalities.
    """
    dim = len(basis)
    nl = min([n_levels] + [len(r) for r in rows] + [len(s) for B in basis for s in B])
    ex = e2_times([r[:nl] for r in rows], nl)
    A, b = [], []
    for r, row in enumerate(rows):
        for n in range(nl):
            d = row[n]
            coef = [F(B[r][n]) for B in basis]
            sl = _sl(slack, r, n)
            A.append([-x for x in coef] + [F(0)]); b.append(F(ex[r][n]) + sl)
            A.append(list(coef) + [F(-2 * d * (d * d - 1))]); b.append(-F(ex[r][n]) + sl)
    A.append([F(0)] * dim + [F(-1)]); b.append(F(0))                                   # eps >= 0
    Aeq = [[F(B[0][1]) for B in basis] + [F(-24 * h_dual)]]
    beq = [-F(ex[0][1])]
    if slack is not None:
        s01 = _sl(slack, 0, 1)
        A += [Aeq[0], [-x for x in Aeq[0]]]
        b += [beq[0] + s01, -beq[0] + s01]
        Aeq, beq = [], []
    res = exact_lp([F(0)] * dim + [F(1)], A, b, Aeq, beq)
    if res["status"] == "infeasible":
        if record is not None and res.get("certificate"):
            record.append({"what": f"level bound h = {h_dual}", "infeasible": True,
                           "farkas": [[m, str(v)] for m, v in sorted(res["certificate"][0].items())]})
        return 0
    if res["status"] != "bounded" or res["lower"] is None or res["lower"] <= 0:
        return None
    if record is not None:
        record.append({"what": f"level bound h = {h_dual}", "eps_min": str(res["lower"]),
                       "dual": [[m, str(v)] for m, v in sorted(res["certificate"][0].items())]})
    return int(1 / res["lower"])


def allowed_factors(basis, rows, h_rows, c, n_levels=10, lp=None, level_cap=200, log=None, slack=None, record=None):
    """[(name, dim, level, ok)] of the simple ideals V_1 can contain: rank <= c, Sugawara central charge <= c, level up to the
    bound of `max_level` (when none is proved: up to level_cap, and one more entry with level level_cap + 1 and ok = None stands
    for the untested levels above), 24 h^vee / k inside the proved interval of t_1, and `sl2_test` not False.
    `log` (a list) receives one record per simple type: {"name", "level_bound" (None: none proved; 0: no level at all),
    "passed", "undecided", "rejected": the levels inside the interval of t_1 by the outcome of `sl2_test`, "example": the reason
    of the first rejection}."""
    n1 = rows[0][1]
    lp = lp or feasible(basis, rows, h_rows, n_levels, slack)
    if lp["feasible"] is False:
        return []
    lo, hi = lp["t1"]
    out = []
    kmax_of, tested = {}, {}
    for name, dim, rank, hd in simple_algebras(n1, int(F(c))):
        if hd not in kmax_of:
            kmax_of[hd] = max_level(basis, rows, h_rows, hd, n_levels, slack, record)
        kmax = kmax_of[hd]
        entry = {"name": name, "level_bound": kmax, "passed": [], "undecided": [], "rejected": []}
        if kmax is None:
            out.append((name, dim, level_cap + 1, None))
            kmax = level_cap
        k = 1
        while k <= kmax and F(k * dim, k + hd) <= F(c):
            if lo <= F(24 * hd, k) <= hi:
                if (hd, k) not in tested:
                    tested[(hd, k)] = sl2_test(basis, rows, h_rows, hd, k, n_levels, slack=slack)
                res = tested[(hd, k)]
                entry["passed" if res["ok"] else "rejected" if res["ok"] is False else "undecided"].append(k)
                if res["ok"] is False:
                    entry.setdefault("example", f"level {k}: {res['why']}")
                    if record is not None:
                        record.append({"what": "sl2", "ideal": name, "level": k, "why": res["why"]})
                if res["ok"] is not False:
                    out.append((name, dim, k, res["ok"]))
            k += 1
        if log is not None:
            log.append(entry)
    return out


def abelian_allowed(basis, rows, h_rows, n_levels=10, slack=None, record=None):
    """Can V_1 have a central element?  (*) with the extra equation T_{0,1} = 0 (with slack: |T_{0,1}| <= its slack); False
    only when the infeasibility is proved."""
    A, b, tags = constraints(basis, rows, h_rows, n_levels, slack)
    dim = len(basis)
    ex = e2_times(rows, n_levels)
    if dim == 0:
        return abs(F(ex[0][1])) <= _sl(slack, 0, 1) and all(x >= 0 for x in b)
    row, rhs = [F(B[0][1]) for B in basis], -F(ex[0][1])
    if slack is None:
        res = exact_lp([F(0)] * dim, A, b, [row], [rhs])
    else:
        s01 = _sl(slack, 0, 1)
        res = exact_lp([F(0)] * dim, A + [row, [-x for x in row]], b + [rhs + s01, -rhs + s01])
    if res["status"] == "infeasible" and record is not None and res.get("certificate"):
        record.append({"what": "no central current", "farkas": [[m, str(v)] for m, v in sorted(res["certificate"][0].items())]})
    return res["status"] != "infeasible"


def current_algebras(basis, rows, h_rows, c, n_levels=10, max_list=50, log=None, slack=None, record=None):
    """
    The reductive Lie algebras with levels that conditions (a)-(d) leave for V_1: multisets of allowed simple ideals plus
    u(1)^r (r > 0 only if a central current is allowed) of total dimension n_1 = rows[0][1], rank <= c and Sugawara central
    charge <= c.  An algebra is a list like ["A1,8", "A1,8", "u(1)^1"] (name, level).

    Returns {"algebras", "factors": [(name, dim, level, ok)], "abelian", "feasible", "t1": proved bounds of T_{0,1},
    "certificate" + "tags": the Farkas vector of (*) when it is infeasible, "truncated": True when the list was cut at max_list}.
    An empty list with truncated = False and n_1 > 0 is a proof that the character vector belongs to no VOA.
    """
    c = F(c)
    n1 = rows[0][1]
    lp = feasible(basis, rows, h_rows, n_levels, slack, record)
    facs = allowed_factors(basis, rows, h_rows, c, n_levels, lp, log=log, slack=slack, record=record)
    ab = abelian_allowed(basis, rows, h_rows, n_levels, slack, record) if (n1 and lp["feasible"] is not False) else False
    info = {a[0]: (a[1], a[2], a[3]) for a in simple_algebras(max(n1, 3), 8)}
    algebras = []

    def rec(i, dim_left, rank_left, c_left, chosen):
        if len(algebras) >= max_list:
            return
        if dim_left == 0 or (ab and dim_left <= rank_left and dim_left <= c_left):
            algebras.append(list(chosen) + ([f"u(1)^{dim_left}"] if dim_left else []))
        for j in range(i, len(facs)):
            name, dim, k, _ = facs[j]
            _, rank, h = info[name]
            cs = F(k * dim, k + h)
            if dim <= dim_left and rank <= rank_left and cs <= c_left:
                rec(j, dim_left - dim, rank_left - rank, c_left - cs, chosen + [f"{name},{k}"])
    if n1:
        rec(0, n1, int(c), c, [])
    return {"factors": facs, "abelian": ab, "algebras": algebras, "feasible": lp["feasible"], "t1": lp["t1"],
            "certificate": lp.get("certificate"), "tags": lp.get("tags"), "truncated": len(algebras) >= max_list}
