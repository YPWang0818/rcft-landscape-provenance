"""Stage A from certified enclosures: steps 2, 3 and 5 without the fundamental matrices (doc/stage-a.md, "Certified
enclosures").

The fundamental matrices Xi (characters) and Xi' (weight-two forms) of step 1 satisfy the Riemann-Hilbert equations
exactly, but their transformation law under S is only checked numerically.  Here they are used as *proposals* only: every
conclusion is proved from the transformation law of the unknown character vector itself, by the certified bounds of
voaclass.vvmf.certify.

Weight 0.  V_0 = { F holomorphic : F(-1/tau) = S' F(tau), F_j = sum_m a_{j,m} q^(Delta_j + m) } (reduced rows).  A character
vector lies in V_0 with a_{0,0} = 1.  The proposal is the space Xi P of step 1 without the normalisation of the vacuum
(`homogeneous_space`): its dimension k, k free principal positions Phi (the vacuum first when it can be one) and a basis
G_t (t in Phi) with value 1 at t and 0 at the other free positions.  certify.dimension_bound proves that F -> (a_{t,0})_{t in
Phi} is injective on V_0 (so dim V_0 <= k), and certify.enclose gives, for every F in V_0 with free values f,

    | a_{j,n}(F) - sum_t f_t G_{t,j,n} |  <=  sum_t |f_t| eps_{t,j,n}          (n <= DEPTH_ROWS),

with eps_{t,j,n} = |enclosure of the unit vector t - G_{t,j,n}| (upper bound).  Nothing about the proposal is assumed: a wrong
proposal only makes eps large.  The principal coordinates are coefficients, so f >= 0, and the Virasoro multiplicities
m_{j,n} (row times prod (1 - q^n), + 1 at the vacuum level 1) are affine in the free coordinates up to an error affine in
them.  From this:

  box        for each coordinate, its minimum and maximum over { m_{j,n} + err_{j,n} >= 0, n <= DEPTH; the vacuum condition
             |1 - a_{0,0}| <= err when the vacuum is not free }, proved by exact rational dual vectors (moments.lp);
  selection  every integer point of the box of the free coordinates: rejected when some multiplicity, dependent coordinate
             or the vacuum condition has no admissible integer within its error, accepted when every centre is an
             admissible integer and every error is below 1/2 (the coefficients through DEPTH_ROWS are then the integers);
             anything else is a failure of the run;
  empty      a datum whose polytope is proved empty has no character vector (k = 0: V_0 = 0 itself).

Weight 2.  The second-moment test (exclude.second_moment) needs the space M_2 of weight-two forms.  The proposal is the exact
basis of weight2.space; certify.dimension_bound (weight 2) proves dim M_2 <= d with d free cells, and the enclosures give the
error of the proposal at every cell.  For a vector, |f_t| <= |E_2 chi| + 24 (h + n) d at the free cell (0 <= T <= 24 (h + n) d),
so the slack of cell (r, n) is sum_t |f_t|_max eps_{t,r,n}, and moments.second runs with it (every equation up to its slack,
every removal proved within the errors).

    process(atlas_id) -> the record of one datum (compared with data/stage_a/selection.json)
    python -m voaclass.stage_a.certified [--jobs N] [ATLAS_ID ...]  ->  data/stage_a/certified.json (cache logs/stage_a/)
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from fractions import Fraction
from types import SimpleNamespace

from ..moments import lp as exact
from ..moments import second
from ..moments.series import e2_times
from ..vvmf import certify
from . import atlas, exclude, partners, run, select, spaces, symmetry, weight2, xi

ROOT = atlas.ROOT
DEPTH = run.DEPTH                 # levels of the multiplicities (30)
DEPTH_ROWS = DEPTH + 2            # levels of the rows that are certified as integers (the gluing and the characters use them)
WEIGHT0 = ((40, 384), (44, 448))  # (N, bits) tried in this order
WEIGHT2 = ((20, 320), (24, 384))
W2_LEVELS = exclude.LEVELS + 2
OUT = os.path.join(ROOT, "data", "stage_a", "certified.json")
CERTS = os.path.join(ROOT, "data", "stage_a", "certificates.json")
CACHE = os.path.join(ROOT, "logs", "stage_a", "certified.jsonl")


class Failure(Exception):
    """The certification could not decide something: reported, never turned into a verdict."""


# --- numbers ---------------------------------------------------------------------------------------------------------------

def up(x):
    """A small dyadic Fraction >= the real ball x (>= 0 expected): 8 significant bits, rounded up."""
    if x.upper() <= 0:                                           # an exact zero (the free positions) stays zero
        return Fraction(0)
    v = certify._up(x)
    if not math.isfinite(v):
        raise Failure("an error bound is not finite")
    m, e = math.frexp(v)
    return Fraction(math.ceil(m * 256), 256) * Fraction(2) ** e


def _acb(q):
    from flint import acb, fmpq
    q = Fraction(q)
    return acb(fmpq(q.numerator, q.denominator))


def _inverse(M):
    inv = second._inverse(M)
    if inv is None:
        raise Failure("a free-position minor of the proposal is singular")
    return inv


def _independent(rows, order, k):
    """The first k indices in `order` whose rows are linearly independent (exact), or None."""
    chosen, reduced = [], []
    for i in order:
        v = list(rows[i])
        for col, r in reduced:
            if v[col]:
                f = v[col] / r[col]
                v = [x - f * y for x, y in zip(v, r)]
        col = next((j for j, x in enumerate(v) if x), None)
        if col is not None:
            reduced.append((col, v))
            chosen.append(i)
            if len(chosen) == k:
                return chosen
    return chosen if len(chosen) == k else None


# --- weight 0: the proposal and its certificate ---------------------------------------------------------------------------

def homogeneous_space(R, fm, depth=DEPTH_ROWS):
    """The proposal for V_0 from the fundamental matrix: {"coords", "positions" ([0] + coords), "k", "free" (rows t in Phi),
    "G": {t: rows}} with rows[j][n] the coefficient of q^(Delta_j + n), n <= depth (Fractions)."""
    d, s = R.d, fm.s
    coords = [t for t in range(1, d) if R.Delta[t] <= 0]
    positions = [0] + coords
    X = fm.series(max(s) + depth + 1)
    freeP = [j for j in range(d) if s[j] == 0]

    def row_of(n, j):
        return [xi._F(X[n][j, kk]) for kk in freeP]
    E = [row_of(n, j) for j in range(d) for n in range(1, s[j])]
    if E:
        _, Nb = xi._affine_solution(E, [Fraction(0)] * len(E), len(freeP))
    else:
        Nb = [[Fraction(int(i == j)) for j in range(len(freeP))] for i in range(len(freeP))]
    k = len(Nb[0]) if Nb and Nb[0] else 0
    out = {"coords": coords, "positions": positions, "k": k, "free": [], "G": {}}
    if k == 0:
        return out
    A = [row_of(s[t], t) for t in positions]
    AN = [[sum(A[p][i] * Nb[i][c] for i in range(len(freeP))) for c in range(k)] for p in range(len(positions))]
    pick = _independent(AN, range(len(positions)), k)
    if pick is None:
        raise Failure("the principal part does not determine the proposal")
    inv = _inverse([AN[p] for p in pick])
    U = [[sum(Nb[i][c] * inv[c][t] for c in range(k)) for t in range(k)] for i in range(len(freeP))]
    for t_idx, p in enumerate(pick):
        P = [Fraction(0)] * d
        for i, j in enumerate(freeP):
            P[j] = U[i][t_idx]
        Pq = [xi._q(x) for x in P]
        rows = []
        for j in range(d):
            rows.append([xi._F(sum((X[s[j] + n][j, kk] * Pq[kk] for kk in range(d) if P[kk] != 0), xi.fmpq(0)))
                         for n in range(depth + 1)])
        out["G"][positions[p]] = rows
    out["free"] = [positions[p] for p in pick]
    return out


def certify_space(R, exps, cells, settings, weight):
    """certify.dimension_bound for the reduced representation S' with the given free cells, trying `settings` in turn."""
    from flint import acb
    S = [[acb(R.Sp[i, j]) for j in range(R.d)] for i in range(R.d)]
    last = None
    for N, prec in settings:
        res = certify.dimension_bound(S, exps, list(range(R.d)), len(cells), free=[tuple(c) for c in cells] or None,
                                      N=N, prec=prec, weight=weight)
        if res["certified"]:
            return res
        last = res
    raise Failure(f"weight {weight}: dim <= {len(cells)} not certified ({last.get('reason')}, kappa 10^{last.get('kappa_log10')})")


def errors(res, cells, proposal, levels):
    """eps[t][j][n] = |enclosure of the unit vector at free cell t - proposal[t][j][n]| (Fraction upper bounds), n < levels."""
    from flint import ctx
    out = []
    with ctx.workprec(res["prec"] + 64):                     # the proposal enters exactly enough (its integers are large)
        for t, cell in enumerate(cells):
            ball = certify.enclose(res, {tuple(c): (1 if u == t else 0) for u, c in enumerate(cells)})
            G = proposal[t]
            out.append([[up((ball[(j, n)] - _acb(G[j][n])).abs_upper()) for n in range(levels)] for j in range(len(G))])
    return out


# --- weight 0: box and selection -------------------------------------------------------------------------------------------

class Model:
    """Coefficients and multiplicities as affine functions of the free coordinates x (the free positions other than the
    vacuum), each with an error bound affine in x (x >= 0): value = c0 + c.x, error <= e0 + e.x."""

    def __init__(self, hs, eps, d):
        self.free = hs["free"]
        self.vac_free = bool(self.free) and self.free[0] == 0
        self.xfree = [t for t in self.free if t != 0]
        self.dep = [t for t in hs["coords"] if t not in self.free]
        self.coords = hs["coords"]
        self.d = d
        L = DEPTH_ROWS + 1
        G = hs["G"]
        idx = {t: i for i, t in enumerate(self.free)}
        z = [[Fraction(0)] * L for _ in range(d)]
        self.c0 = G[0] if self.vac_free else z
        self.e0 = eps[idx[0]] if self.vac_free else z
        self.c = [G[t] for t in self.xfree]
        self.e = [eps[idx[t]] for t in self.xfree]
        phi = xi.euler_phi(DEPTH)
        self.cells = [(j, n) for j in range(d) for n in range(DEPTH + 1)]

        def mult(rows, absval, const):
            return [[sum((abs(phi[i]) if absval else phi[i]) * rows[j][n - i] for i in range(n + 1))
                     + (1 if (const and j == 0 and n == 1) else 0) for n in range(DEPTH + 1)] for j in range(d)]
        self.m0, self.me0 = mult(self.c0, False, True), mult(self.e0, True, False)
        self.m = [mult(r, False, False) for r in self.c]
        self.me = [mult(r, True, False) for r in self.e]

    def lp_rows(self):
        """(A0, b, dA, impossible): every x >= 0 of the polytope { m + err >= 0 at every cell; the vacuum condition } satisfies
        A0 x <= b + dA x, with A0 the rows of the exact proposal and dA >= 0 the error terms; impossible = a constant cell
        that is negative even with its error.  (A cell: -m.x <= m0 + me0 + me.x.)"""
        A, b, dA = [], [], []
        k = len(self.xfree)
        for j, n in self.cells:
            row = [-self.m[t][j][n] for t in range(k)]
            err = [self.me[t][j][n] for t in range(k)]
            const = self.m0[j][n] + self.me0[j][n]
            if any(row) or any(err):
                A.append(row)
                b.append(const)
                dA.append(err)
            elif const < 0:
                return A, b, dA, True
        if not self.vac_free:                       # |1 - a_00| <= err:  c.x <= 1 + e.x  and  -c.x <= -1 + e.x
            c = [self.c[t][0][0] for t in range(k)]
            e = [self.e[t][0][0] for t in range(k)]
            A += [c, [-x for x in c]]
            b += [Fraction(1), Fraction(-1)]
            dA += [e, e]
        return A, b, dA, False

    def coord_forms(self, t):
        """(lower form, upper form) of coordinate t: (const, vector) with lower <= a_t <= upper on the model."""
        if t in self.xfree:
            v = [Fraction(int(u == t)) for u in self.xfree]
            return (Fraction(0), v), (Fraction(0), v)
        lo = (self.c0[t][0] - self.e0[t][0], [self.c[u][t][0] - self.e[u][t][0] for u in range(len(self.xfree))])
        hi = (self.c0[t][0] + self.e0[t][0], [self.c[u][t][0] + self.e[u][t][0] for u in range(len(self.xfree))])
        return lo, hi


def lp_box(model):
    """("empty", proof) or (box over all coordinates [[lo, hi]], proofs).

    Every x >= 0 of the polytope satisfies A0 x <= b + dA x (Model.lp_rows).  A rational y >= 0 with y^T A0 = -v, found for
    the exact rows A0 (moments.lp), gives v.x >= -y.b - delta(y) U with delta(y) = max_t (y^T dA)_t and U >= sum_t x_t.
    U comes from the same argument for v = -(1, ..., 1) on the multiplicity rows: sum x <= y.b / (1 - delta) (delta < 1).
    A Farkas vector y (y^T A0 = 0, y.b < 0) of the whole system proves it empty when y.b + delta(y) U < 0."""
    k = len(model.xfree)
    A, b, dA, impossible = model.lp_rows()
    if impossible:
        return "empty", {"constant cell": True}
    if k == 0:
        if any(x < 0 for x in b):
            return "empty", {"constant cell": True}
        return [[math.ceil(model.c0[t][0] - model.e0[t][0]), math.floor(model.c0[t][0] + model.e0[t][0])]
                for t in model.coords], {}
    n_main = len(A) - (0 if model.vac_free else 2)          # the multiplicity rows (the vacuum rows come last)
    proofs = {}

    def slope(y):
        return max(sum(v * dA[i][t] for i, v in y.items()) for t in range(k))

    def pairing(y):
        return sum(v * b[i] for i, v in y.items())

    def dual(vec, rows, what):
        Ar, br = A[:rows], b[:rows]
        r = exact.exact_lp(vec, Ar, br)
        if r["status"] == "infeasible":
            return "infeasible", r["certificate"][0]
        if r["status"] != "bounded":
            raise Failure(f"no proved bound for {what} ({r['status']})")
        y = r["certificate"][0] if r["lower"] is not None else _active_dual(vec, Ar, br, None)
        if y is None:
            raise Failure(f"no proved bound for {what}")
        return "bounded", y
    st, y = dual([Fraction(-1)] * k, n_main, "the sum of the coordinates")
    if st == "infeasible":
        if all(sum(v * dA[i][t] for i, v in y.items()) == 0 for t in range(k)):
            return "empty", {"farkas": _dual(y)}
        # the polytope is exactly {(A0 - dA) x <= b, x >= 0}: a Farkas vector of that rational system
        Ap = [[a - e for a, e in zip(A[i], dA[i])] for i in range(n_main)]
        Ap += [[Fraction(-int(u == t)) for u in range(k)] for t in range(k)]
        bp = b[:n_main] + [Fraction(0)] * k
        r = exact.exact_lp([Fraction(0)] * k, Ap, bp)
        if r["status"] == "infeasible" and r["certificate"]:
            return "empty", {"farkas_with_errors": _dual(r["certificate"][0])}
        raise Failure("the multiplicity rows are infeasible only up to the errors")
    delta = slope(y)
    if delta >= 1:
        raise Failure("the errors are too large to bound the coordinates")
    U = max(Fraction(0), pairing(y) / (1 - delta))
    proofs["sum"] = {"dual": _dual(y), "delta": str(delta), "bound": str(U)}
    if pairing(y) < 0:
        return "empty", {"sum": proofs["sum"]}
    if n_main < len(A):                                      # the vacuum condition
        r = exact.exact_lp([Fraction(0)] * k, A, b)
        if r["status"] == "infeasible":
            y = r["certificate"][0]
            if pairing(y) + slope(y) * U < 0:
                return "empty", {"sum": proofs["sum"], "farkas": _dual(y), "delta": str(slope(y))}
            raise Failure("the vacuum condition fails only up to the errors")

    def bound(vec, t, side):
        if not any(vec):
            return Fraction(0)
        st, y = dual(vec, len(A), f"coordinate {t} ({side})")
        if st == "infeasible":
            if pairing(y) + slope(y) * U < 0:
                raise _Empty(_dual(y))
            raise Failure(f"coordinate {t}: infeasible only up to the errors")
        proofs[f"{t}/{side}"] = {"dual": _dual(y), "delta": str(slope(y))}
        return -pairing(y) - slope(y) * U
    try:
        xbox = {}
        for t in model.xfree:                                    # the free coordinates first
            v = [Fraction(int(u == t)) for u in model.xfree]
            xbox[t] = (math.ceil(bound(v, t, "lo")), math.floor(-bound([-x for x in v], t, "hi")))
        out = []
        for t in model.coords:
            if t in xbox:
                out.append(list(xbox[t]))
                continue
            # a dependent coordinate: c0 + c.x with |error| <= e0 + e.x; the exact part by the LP, the error on the box
            c = [model.c[u][t][0] for u in range(k)]
            err = model.e0[t][0] + sum(model.e[u][t][0] * max(0, xbox[x][1]) for u, x in enumerate(model.xfree))
            lo = model.c0[t][0] + bound(c, t, "lo") - err
            hi = model.c0[t][0] - bound([-x for x in c], t, "hi") + err
            out.append([math.ceil(lo), math.floor(hi)])
    except _Empty as e:
        return "empty", {"farkas": e.args[0]}
    if any(lo > hi for lo, hi in out):
        return "empty", {"box": out}
    return out, proofs


class _Empty(Exception):
    pass


def _active_dual(cost, A, b, x, tol=1e-7, max_subsets=20000):
    """A dual vector y >= 0 with y^T A = -cost exactly, on a subset of at most dim of the constraints active at the
    floating-point minimiser x (for degenerate optima, where moments.lp's exactification can fail); None if none is found.
    Then cost.x >= -y.b on the polytope (weak duality)."""
    import itertools
    import numpy as np
    from scipy.optimize import linprog
    dim = len(cost)
    norm = [max([abs(float(v)) for v in A[i]] + [1e-300]) for i in range(len(A))]
    Af = np.array([[float(v) / norm[i] for v in A[i]] for i in range(len(A))])
    bf = np.array([float(b[i]) / norm[i] for i in range(len(A))])
    r = linprog([float(c) for c in cost], A_ub=Af, b_ub=bf, bounds=[(None, None)] * dim, method="highs")
    if r.status == 0:
        x = list(r.x)
    if x is None:
        return None
    act = [i for i in range(len(A)) if abs(float(Af[i] @ np.array(x)) - bf[i]) <= tol * (1 + abs(bf[i]))]
    act.sort(key=lambda i: sum(1 for v in A[i] if v))            # sparse rows (such as x_t >= 0) first
    tried = 0
    for size in range(1, dim + 1):
        for sub in itertools.combinations(act, size):
            tried += 1
            if tried > max_subsets:
                return None
            eqs = [([A[i][j] for i in sub], -cost[j]) for j in range(dim)]
            sol = exact.solve_affine(eqs, size)
            if sol is None or sol[1]:
                continue
            y = {i: v for i, v in zip(sub, sol[0]) if v}
            if exact.verify_dual(A, [], y, {}, [-c for c in cost]):
                return y
    return None


def _dual(y):
    return [[i, str(v)] for i, v in sorted(y.items())]


def _admits(c, r, allow_negative=False):
    """Is there an integer (>= 0 unless allow_negative) in [c - r, c + r]?"""
    lo, hi = math.ceil(c - r), math.floor(c + r)
    if not allow_negative:
        lo = max(lo, 0)
    return lo <= hi


def select_points(model, box):
    """(accepted points over all coordinates, number of rejected points); raises Failure on an undecided point."""
    if box == "empty":
        return [], 0
    pos = {t: i for i, t in enumerate(model.coords)}
    ranges = [range(box[pos[t]][0], box[pos[t]][1] + 1) for t in model.xfree]
    if any(len(r) == 0 for r in ranges):
        return [], 0
    accepted, rejected = [], 0
    import itertools
    for x in itertools.product(*ranges):
        verdict = _decide(model, x)
        if verdict is None:
            rejected += 1
            continue
        if verdict == "undecided":
            raise Failure(f"point {x}: an error bound reaches 1/2")
        a = []
        for t in model.coords:
            a.append(x[model.xfree.index(t)] if t in model.xfree else verdict[t])
        accepted.append(tuple(a))
    return accepted, rejected


def _decide(model, x):
    """None (rejected, proved), "undecided", or {dependent coordinate: its integer value} (accepted)."""
    k = len(x)

    def val(c0, c, j, n):
        return c0[j][n] + sum(x[t] * c[t][j][n] for t in range(k))
    dep_vals = {}
    undecided = False
    if not model.vac_free:
        v, r = val(model.c0, model.c, 0, 0), val(model.e0, model.e, 0, 0)
        if abs(v - 1) > r:
            return None
        if v != 1 or r >= Fraction(1, 2):
            undecided = True
    for t in model.dep:
        v, r = val(model.c0, model.c, t, 0), val(model.e0, model.e, t, 0)
        if not _admits(v, r):
            return None
        if v.denominator != 1 or r >= Fraction(1, 2):
            undecided = True
        dep_vals[t] = int(v) if v.denominator == 1 else None
    for j, n in model.cells:
        v = val(model.m0, model.m, j, n)
        if v.denominator == 1 and v >= 0:
            continue
        r = val(model.me0, model.me, j, n)
        if not _admits(v, r):
            return None
        undecided = True
    if undecided:
        return "undecided"
    for j, n in model.cells:                                    # every error below 1/2 at an accepted point
        if val(model.me0, model.me, j, n) >= Fraction(1, 2):
            return "undecided"
    return dep_vals


def certified_rows(model, a):
    """The coefficients through DEPTH_ROWS of the character vector with coordinates a (integers; every error < 1/2)."""
    x = [a[model.coords.index(t)] for t in model.xfree]
    rows = []
    worst = Fraction(0)
    for j in range(model.d):
        row = []
        for n in range(DEPTH_ROWS + 1):
            v = model.c0[j][n] + sum(x[t] * model.c[t][j][n] for t in range(len(x)))
            r = model.e0[j][n] + sum(x[t] * model.e[t][j][n] for t in range(len(x)))
            if v.denominator != 1 or r >= Fraction(1, 2) or v < 0:
                raise Failure(f"a = {a}: row {j} level {n} is not certified as an integer")
            worst = max(worst, r)
            row.append(int(v))
        rows.append(row)
    return rows, worst


# --- weight 2 ---------------------------------------------------------------------------------------------------------------

def weight2_certificate(R, fm2):
    """{"basis", "dim", "free", "eps", "summary"}: the proposal of weight2.space, its free cells and its errors."""
    sp = weight2.space(R, W2_LEVELS, fm=fm2)
    basis, dim = sp["basis"], sp["dim"]
    exps = [x % 1 - R.c / 24 for x in R.h]
    if dim == 0:
        res = certify_space(R, exps, [], WEIGHT2, 2)
        return {"basis": basis, "dim": 0, "free": [], "eps": [], "summary": _summary(res)}
    cells = sorted(((r, n) for r in range(R.d) for n in range(W2_LEVELS)), key=lambda c: (c[1], c[0]))
    mat = {c: [b[c[0]][c[1]] for b in basis] for c in cells}
    pick = _independent([mat[c] for c in cells], range(len(cells)), dim)
    if pick is None:
        raise Failure("weight 2: the proposal has no invertible minor")
    free = [cells[i] for i in pick]
    inv = _inverse([mat[c] for c in free])                       # basis in free coordinates: B~_t = sum_a inv[a][t] basis_a
    tilde = [[[sum(inv[a][t] * basis[a][r][n] for a in range(dim)) for n in range(W2_LEVELS)] for r in range(R.d)]
             for t in range(dim)]
    res = certify_space(R, exps, free, WEIGHT2, 2)
    eps = errors(res, free, tilde, W2_LEVELS)
    return {"basis": basis, "dim": dim, "free": free, "eps": eps, "summary": _summary(res)}


def slack_for(w2, h_grid, g):
    """The slack table (exclude.LEVELS levels) of the second-moment test of a vector with grid rows g."""
    L = exclude.LEVELS
    if w2["dim"] == 0:
        return [[Fraction(0)] * L for _ in g]
    ex = e2_times(g, L)
    fmax = []
    for r, n in w2["free"]:
        top = 24 * (Fraction(h_grid[r]) + n) * (g[r][n] if n < len(g[r]) else 0)
        fmax.append(abs(Fraction(ex[r][n])) + top)
    return [[sum((fmax[t] * w2["eps"][t][r][n] for t in range(w2["dim"])), Fraction(0)) for n in range(L)]
            for r in range(len(g))]


def _summary(res):
    return {k: res[k] for k in ("N", "J", "y0", "prec", "d", "unknowns", "kappa_log10", "inv_norm", "B", "eta", "free")
            if k in res}


# --- one datum ---------------------------------------------------------------------------------------------------------------

def _reference():
    with open(run.SELECTION) as f:
        return {r["atlas_id"]: r for r in json.load(f)["data"]}


def process(atlas_id, reference=None):
    t0 = time.perf_counter()
    d = atlas.window()[atlas_id]
    R = xi.Reduced(d, prec=max(p for _, p in WEIGHT0) + 64)
    fm, fm2 = spaces.load(atlas_id, R)
    hs = homogeneous_space(R, fm)
    cells = [(t, 0) for t in hs["free"]]
    res = certify_space(R, R.Delta, cells, WEIGHT0, 0)
    rec = {"atlas_id": atlas_id, "c": str(d.c), "rank": d.rank, "rows": R.d, "coordinates": hs["coords"],
           "weight0": {"dim_bound": hs["k"], "free": [list(c) for c in cells], **_summary(res)}}
    certs = {"atlas_id": atlas_id}
    if hs["k"] == 0:                                             # V_0 = 0: no character vector
        box, proofs, model = "empty", {"V_0": "zero"}, None
    else:
        eps = errors(res, cells, [hs["G"][t] for t in hs["free"]], DEPTH_ROWS + 1)
        model = Model(hs, eps, R.d)
        box, proofs = lp_box(model)
    rec["box"] = box
    certs["box"] = proofs
    points, rejected = select_points(model, box) if model is not None and box != "empty" else ([], 0)
    rec["points"], rec["rejected"] = len(points), rejected
    auts = symmetry.automorphisms(d)
    rec["automorphisms"] = len(auts)
    perms = symmetry.coordinate_permutations(SimpleNamespace(coords=hs["coords"], R=R), auts) if points else []
    plist = run.partner_records().get(atlas_id, [])
    kept, dropped, worst = [], [], Fraction(0)
    w2 = None
    for a, size in select.orbits(points, perms):
        rows, err = certified_rows(model, a)
        worst = max(worst, err)
        fail = None
        for p in plist:
            status, details = partners.glue(d, R, rows, p, auts)
            if status == "untested":
                raise Failure(f"the gluing with {' x '.join(p['names'])} could not be tested")
            if status == "not modular":
                fail = {"a": list(a), "orbit": size, "n1": rows[0][1], "partner": " x ".join(p["names"]),
                        "N": sorted({x["glued"][1] for x in details})}
                break
        # the tests on V_1 run on every vector: they remove all but four of those that the gluing test drops
        v = fail or {"a": list(a), "orbit": size, "n1": rows[0][1]}
        if w2 is None:
            w2 = weight2_certificate(R, fm2)
            rec["weight2"] = {"dim": w2["dim"], "free": [list(c) for c in w2["free"]], **w2["summary"]}
        h_grid, g = exclude.grid(R, rows)
        slack = slack_for(w2, h_grid, g)
        record = []
        ver = exclude.verdict(d, R, rows, w2["basis"], slack=slack, record=record)
        v["verdict"] = ver["verdict"]
        if "left" in ver:
            v["left"] = ver["left"]
        v["max_slack"] = float(max(max(r) for r in slack))
        if ver["verdict"] == "excluded":
            v["test"], v["reason"] = ver["test"], ver["reason"]
            cert = dict(ver["certificate"])
            if ver["test"] == "second moment":
                cert["proofs"] = record
                cert["slack"] = [[str(x) for x in r] for r in slack]
            certs.setdefault("excluded", []).append({"a": list(a), "test": ver["test"], "certificate": cert,
                                                     **({"does_not_glue": True} if fail else {})})
        (dropped if fail else kept).append(v)
    rec.update({"vectors": kept, "dropped": dropped, "max_error_rows": float(worst)})
    rec["comparison"] = compare(rec, (reference or _reference())[atlas_id])
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return rec, certs


def compare(rec, ref):
    """Agreement with the record of data/stage_a/selection.json: box, number of points, the orbits kept and dropped, the
    verdicts and tests, and the current algebras left (from which the exclusions and the classification start)."""
    out = {"box": rec["box"] == ref["box"], "points": rec["points"] == ref["points"]}
    mine = {tuple(v["a"]): (v["verdict"], v.get("test")) for v in rec["vectors"]}
    theirs = {tuple(v["a"]): (v["verdict"], v.get("test")) for v in ref["vectors"]}
    out["vectors"] = mine == theirs
    lists = lambda r: {tuple(v["a"]): sorted(v["left"]) if v.get("left") is not None else None for v in r["vectors"]}   # noqa: E731
    out["left"] = lists(rec) == lists(ref)
    out["dropped"] = sorted(tuple(v["a"]) for v in rec["dropped"]) == sorted(tuple(v["a"]) for v in ref["dropped"])
    out["all"] = all(out.values())
    if not out["all"]:
        out["reference"] = {"box": ref["box"], "points": ref["points"], "vectors": {str(k): v for k, v in theirs.items()}}
    return out


def _one(args):
    atlas_id, reference = args
    try:
        return process(atlas_id, reference)
    except Exception as e:                                      # reported, never hidden
        return {"atlas_id": atlas_id, "failure": f"{type(e).__name__}: {e}"}, None


def summary(recs):
    good = [r for r in recs if not r.get("failure")]
    vec = [v for r in good for v in r["vectors"]]
    by = {}
    for v in vec:
        key = v["verdict"] if v["verdict"] == "consistent" else v["test"]
        by[key] = by.get(key, 0) + 1
    return {"data": len(recs), "failures": len(recs) - len(good),
            "agree": sum(1 for r in good if r["comparison"]["all"]),
            "empty": sum(1 for r in good if r["box"] == "empty"),
            "data_with_admissible_point": sum(1 for r in good if r["points"]),
            "admissible_points": sum(r["points"] for r in good),
            "dropped_by_gluing": sum(len(r["dropped"]) for r in good),
            "dropped_by_gluing_and_consistent": sum(v["verdict"] == "consistent" for r in good for v in r["dropped"]),
            "selected_vectors": len(vec), "by_verdict": dict(sorted(by.items())),
            "candidates": by.get("consistent", 0),
            "max_kappa_log10_weight0": max((r["weight0"]["kappa_log10"] for r in good), default=None),
            "max_kappa_log10_weight2": max((r["weight2"]["kappa_log10"] for r in good if "weight2" in r), default=None),
            "max_error_rows": max((r["max_error_rows"] for r in good), default=None),
            "max_slack": max((v["max_slack"] for v in vec), default=None)}


def main(argv):
    ap = argparse.ArgumentParser(prog="python -m voaclass.stage_a.certified")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args(argv)
    ids = args.ids or list(atlas.window())
    reference = _reference()
    spaces.records()
    run.partner_records()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    done, dcerts = {}, {}
    certs_cache = CACHE.replace(".jsonl", "-certificates.jsonl")
    if os.path.exists(CACHE) and not args.fresh:
        with open(CACHE) as f:
            for line in f:
                r = json.loads(line)
                if not r.get("failure"):
                    done[r["atlas_id"]] = r
        if os.path.exists(certs_cache):
            with open(certs_cache) as f:
                for line in f:
                    c = json.loads(line)
                    dcerts[c["atlas_id"]] = c
    todo = [i for i in ids if i not in done]
    todo.sort(key=lambda i: -atlas.window()[i].rank)             # the slow ones first
    print(f"{len(ids)} data, {len(ids) - len(todo)} already done", flush=True)
    t0 = time.time()
    with open(CACHE, "w" if args.fresh else "a") as cache, open(certs_cache, "w" if args.fresh else "a") as cc:
        def take(pair):
            r, c = pair
            cache.write(json.dumps(r) + "\n")
            cache.flush()
            if c is not None:
                cc.write(json.dumps(c) + "\n")
                cc.flush()
                dcerts[r["atlas_id"]] = c
            done[r["atlas_id"]] = r
            if r.get("failure"):
                print("  FAILED", r["atlas_id"], r["failure"], flush=True)
            elif not r["comparison"]["all"]:
                print("  DIFFERS", r["atlas_id"], json.dumps(r["comparison"])[:300], flush=True)
            if len(done) % 25 == 0:
                print(f"  {len(done)} done ({time.time() - t0:.0f} s)", flush=True)
        work = [(i, {i: reference[i]}) for i in todo]
        if args.jobs > 1 and work:
            with multiprocessing.Pool(args.jobs, maxtasksperchild=20) as pool:
                for pair in pool.imap_unordered(_one, work, chunksize=1):
                    take(pair)
        else:
            for w in work:
                take(_one(w))
    recs = [done[i] for i in ids if i in done]
    s = summary(recs)
    print(json.dumps(s, indent=1))
    bad = [r for r in recs if r.get("failure") or not r["comparison"]["all"]]
    if not args.ids and not bad:
        for r in recs:
            r.pop("seconds", None)
        with open(OUT, "w") as f:
            f.write('{"description": "Stage A from certified enclosures (voaclass.stage_a.certified): for every datum of the window '
                    'the certified bound on the space of weight-0 functions (and of weight-2 forms where the second-moment '
                    'test runs), the box, the admissible points and the verdicts, each compared with selection.json.",\n'
                    ' "depth": %d,\n "summary": %s,\n "data": [\n' % (DEPTH, json.dumps(s)))
            f.write(",\n".join("  " + json.dumps(r) for r in recs))
            f.write("\n ]\n}\n")
        excl = [dict(e, atlas_id=c["atlas_id"]) for i in ids if i in dcerts for c in [dcerts[i]] for e in c.get("excluded", [])]
        with open(CERTS, "w") as f:
            f.write('{"description": "The proofs behind stage A (voaclass.stage_a.certified): for each excluded vector the full '
                    'certificate of its test (current algebra: n_1, n_2 and the algebras with c\' >= 0 and '
                    'need2 <= n_2 that only the condition on the coset removes; second moment: the Farkas and dual vectors '
                    'and the sl2 witnesses, valid with the slack of the certified weight-two space).",\n "excluded": [\n')
            f.write(",\n".join("  " + json.dumps(e) for e in excl))
            f.write("\n ]\n}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
