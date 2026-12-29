"""Linear programs whose negative conclusions are proved in rational arithmetic.

A linear program with rational data is solved in floating point (HiGHS through scipy) and the answer is then turned into an
exact statement by its dual solution:

    infeasibility of {A x <= b, Aeq x = beq}   a rational Farkas vector (y, z), y >= 0, with y^T A + z^T Aeq = 0 and
                                               y^T b + z^T beq < 0;
    a lower bound of min cost.x                a rational dual-feasible vector (y, z), y >= 0, y^T A + z^T Aeq = -cost, which
                                               gives cost.x >= -(y^T b + z^T beq) for every feasible x (weak duality).

The exact vector is found by solving the dual equations in rational arithmetic on the support of the floating-point dual
solution, and it is checked exactly.  When that fails the result is "unknown" (or a bound of None): a numerical failure never
produces an infeasibility or a bound.  A claim of feasibility is not proved, and no caller draws a negative conclusion from it.
"""
from fractions import Fraction as F

import numpy as np


def solve_affine(eqs, dim):
    """The exact solutions of the linear system [(coefficients, right-hand side), ...] in `dim` unknowns:
    (a particular solution, a basis of the homogeneous solutions), or None when the system is inconsistent."""
    rows = [[F(x) for x in co] + [F(r)] for co, r in eqs]
    piv_cols = []
    k = 0
    for col in range(dim):
        p = next((i for i in range(k, len(rows)) if rows[i][col] != 0), None)
        if p is None:
            continue
        rows[k], rows[p] = rows[p], rows[k]
        lead = rows[k][col]
        if lead != 1:
            rows[k] = [x / lead for x in rows[k]]
        pivot = rows[k]
        for i in range(len(rows)):
            if i != k and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [x - f * y if y else x for x, y in zip(rows[i], pivot)]
        piv_cols.append(col)
        k += 1
    if any(r[dim] != 0 for r in rows[k:]):
        return None
    part = [F(0)] * dim
    for i, col in enumerate(piv_cols):
        part[col] = rows[i][dim]
    null = []
    pivset = set(piv_cols)
    for free in (c for c in range(dim) if c not in pivset):
        v = [F(0)] * dim
        v[free] = F(1)
        for i, col in enumerate(piv_cols):
            v[col] = -rows[i][free]
        null.append(v)
    return part, null


def _pow2(x):
    """A power of two within a factor 2 of |x| (1 for x = 0): an exact row scale."""
    x = abs(F(x))
    if x == 0:
        return F(1)
    return F(2) ** (x.numerator.bit_length() - x.denominator.bit_length())


_UNKNOWN = {"status": "unknown", "lower": None, "value": None, "x": None, "certificate": None}


def exact_lp(cost, A, b, Aeq=(), beq=()):
    """
    minimize cost.x subject to A x <= b and Aeq x = beq, x free; all data rational.

    Returns {"status": "infeasible" | "bounded" | "unbounded" | "unknown",
             "lower":  a proved lower bound of the minimum (status "bounded"; None when the dual solution could not be made
                       exact),
             "value", "x": the floating-point optimum and minimizer,
             "certificate": (y, z), dicts {row: Fraction} on the inequalities (y >= 0) and the equations, with
                       y^T A + z^T Aeq = 0 and y^T b + z^T beq < 0   (status "infeasible"), or
                       y^T A + z^T Aeq = -cost and lower = -(y^T b + z^T beq)   (status "bounded")}.
    "infeasible" and "lower" are proved by the certificate, which is verified here in rational arithmetic; "unbounded" and
    the feasibility implied by "bounded" are floating-point statements.
    """
    from scipy.optimize import linprog
    dim = len(cost)
    cost = [F(x) for x in cost]
    A = [[F(x) for x in r] for r in A]
    b = [F(x) for x in b]
    Aeq = [[F(x) for x in r] for r in Aeq]
    beq = [F(x) for x in beq]
    m, me = len(A), len(Aeq)
    sc = [_pow2(max([abs(x) for x in A[i]] + [abs(b[i])])) for i in range(m)]
    sce = [_pow2(max([abs(x) for x in Aeq[i]] + [abs(beq[i])])) for i in range(me)]
    Af = np.array([[float(x / sc[i]) for x in A[i]] for i in range(m)], dtype=float).reshape(m, dim)
    bf = np.array([float(b[i] / sc[i]) for i in range(m)])
    Ae = np.array([[float(x / sce[i]) for x in Aeq[i]] for i in range(me)], dtype=float).reshape(me, dim)
    be = np.array([float(beq[i] / sce[i]) for i in range(me)])

    def exactify(yf, zf, rhs, homogeneous):
        """A rational (y, z) near the floating-point duals with y >= 0 and y^T A + z^T Aeq = rhs, or None."""
        big = float(np.max(np.abs(yf))) if len(yf) else 0.0
        order = [int(i) for i in np.argsort(-np.abs(yf)) if abs(yf[i]) > 1e-11 * max(1.0, big)]
        sizes = sorted({min(len(order), s) for s in (dim - me, dim - me + 1, dim + 1, dim + 2, dim + 4, 2 * dim + 4, len(order))
                        if s > 0})
        for size in sizes:
            sup = order[:size]
            if homogeneous:                      # the scale is free: the largest y is 1
                lead, rest = sup[0], sup[1:]
                eqs = [([A[i][j] / sc[i] for i in rest] + [Aeq[e][j] / sce[e] for e in range(me)],
                        rhs[j] - A[lead][j] / sc[lead]) for j in range(dim)]
                sol = solve_affine(eqs, len(rest) + me)
                if sol is None:
                    continue
                vals, z = [F(1)] + sol[0][:len(rest)], sol[0][len(rest):]
            else:
                eqs = [([A[i][j] / sc[i] for i in sup] + [Aeq[e][j] / sce[e] for e in range(me)], rhs[j]) for j in range(dim)]
                sol = solve_affine(eqs, len(sup) + me)
                if sol is None:
                    continue
                vals, z = sol[0][:len(sup)], sol[0][len(sup):]
            if any(v < 0 for v in vals):
                continue
            y = {i: v / sc[i] for i, v in zip(sup, vals) if v}
            zz = {e: v / sce[e] for e, v in enumerate(z) if v}
            if verify_dual(A, Aeq, y, zz, rhs):
                return y, zz
        return None

    def pairing(y, z):
        return sum(v * b[i] for i, v in y.items()) + sum(v * beq[e] for e, v in z.items())

    # phase 1: minimize s >= 0 with A x - s <= b (rows scaled), the equations kept
    c1 = np.zeros(dim + 1)
    c1[-1] = 1
    A1 = np.hstack([Af, -np.ones((m, 1))])
    kw1 = dict(A_eq=np.hstack([Ae, np.zeros((me, 1))]), b_eq=be) if me else {}
    r1 = linprog(c1, A_ub=A1, b_ub=bf, bounds=[(None, None)] * dim + [(0, None)], method="highs", **kw1)
    if r1.status == 2 and me:
        if solve_affine([(Aeq[e], beq[e]) for e in range(me)], dim) is None:          # exact
            return {"status": "infeasible", "lower": None, "value": None, "x": None, "certificate": None,
                    "why": "the equations are inconsistent"}
        return dict(_UNKNOWN)
    if r1.status != 0:
        return dict(_UNKNOWN)
    if r1.x[-1] > 1e-9:
        yf = -np.asarray(r1.ineqlin.marginals)
        zf = -np.asarray(r1.eqlin.marginals) if me else np.zeros(0)
        got = exactify(yf, zf, [F(0)] * dim, True)
        if got is not None and pairing(*got) < 0:
            return {"status": "infeasible", "lower": None, "value": None, "x": None, "certificate": got}
        return dict(_UNKNOWN)
    if not any(cost):
        return {"status": "bounded", "lower": F(0), "value": 0.0, "x": [float(v) for v in r1.x[:dim]], "certificate": ({}, {})}
    cf = np.array([float(x) for x in cost])
    kw = dict(A_eq=Ae, b_eq=be) if me else {}
    r2 = linprog(cf, A_ub=Af, b_ub=bf + 1e-9, bounds=[(None, None)] * dim, method="highs", **kw)
    if r2.status == 3:
        return {"status": "unbounded", "lower": None, "value": None, "x": None, "certificate": None}
    if r2.status != 0:
        return {"status": "bounded", "lower": None, "value": None, "x": [float(v) for v in r1.x[:dim]], "certificate": None}
    yf = -np.asarray(r2.ineqlin.marginals)
    zf = -np.asarray(r2.eqlin.marginals) if me else np.zeros(0)
    got = exactify(yf, zf, [-x for x in cost], False)
    lower = -pairing(*got) if got is not None else None
    return {"status": "bounded", "lower": lower, "value": float(r2.fun), "x": [float(v) for v in r2.x], "certificate": got}


def verify_dual(A, Aeq, y, z, rhs):
    """Exact check of a dual vector: y >= 0 and sum_i y_i A_i + sum_e z_e Aeq_e = rhs (y, z: dicts {row: Fraction})."""
    if any(v < 0 for v in y.values()):
        return False
    dim = len(rhs)
    tot = [F(0)] * dim
    for i, v in y.items():
        row = A[i]
        for j in range(dim):
            if row[j]:
                tot[j] += v * row[j]
    for e, v in z.items():
        row = Aeq[e]
        for j in range(dim):
            if row[j]:
                tot[j] += v * row[j]
    return all(tot[j] == F(rhs[j]) for j in range(dim))


def verify_farkas(A, b, y, Aeq=(), beq=(), z=None):
    """Exact check of an infeasibility certificate of {A x <= b, Aeq x = beq}: y >= 0, y^T A + z^T Aeq = 0,
    y^T b + z^T beq < 0."""
    z = z or {}
    dim = len(A[0]) if A else (len(Aeq[0]) if Aeq else 0)
    if not verify_dual(A, Aeq, y, z, [F(0)] * dim):
        return False
    return sum(v * F(b[i]) for i, v in y.items()) + sum(v * F(beq[e]) for e, v in z.items()) < 0


def exact_range(func, A, b, trivial, certs=None):
    """Proved outer bounds (lo, hi) of func.x on {A x <= b}; `trivial` = bounds known a priori, kept where a dual solution
    could not be made exact.  None when the set is proved empty.  `certs` (a dict) receives the proofs: "lo" / "hi" -> the
    dual vector y (func.x >= -y.b, resp. -func.x >= -y.b), "empty" -> the Farkas vector."""
    lo, hi = trivial
    r = exact_lp(func, A, b)
    if r["status"] == "infeasible":
        if certs is not None and r["certificate"]:
            certs["empty"] = r["certificate"][0]
        return None
    if r["status"] == "bounded" and r["lower"] is not None:
        if r["lower"] > lo and certs is not None:
            certs["lo"] = r["certificate"][0]
        lo = max(lo, r["lower"])
    r = exact_lp([-x for x in func], A, b)
    if r["status"] == "bounded" and r["lower"] is not None:
        if -r["lower"] < hi and certs is not None:
            certs["hi"] = r["certificate"][0]
        hi = min(hi, -r["lower"])
    return lo, hi
