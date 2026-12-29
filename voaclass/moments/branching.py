"""The branching test: can a character vector carry the affine VOA of a given current algebra?

Let V be a unitary VOA whose weight-one space is the reductive Lie algebra g = (+) g_j (+) u(1)^r with levels k_j.  V contains

    L_g(k) (x) Heis^r (x) Com,         c' = c - sum_j k_j dim g_j / (k_j + h^vee_j) - r >= 0,

the affine VOA of the semisimple part, the Heisenberg VOA of the centre and their commutant Com of central charge c', which
contains a unitary Virasoro VOA of that central charge.  Every module of V is a direct sum of products of irreducible modules of
the three, so every character is

    chi_i = sum_lambda ch L(k, lambda) * B_{i,lambda}

over the integrable weights lambda of level k, with B a character of Heis^r (x) Com.  What that says depends on c':

    c' = 0, r = 0     Com is trivial: chi_i is a non-negative integer combination of the characters ch L(k, lambda) with
                      h_lambda = h_i mod 1.
    0 < c' < 1        c' = 1 - 6/(m(m+1)), m >= 3 (unitary series), and chi_i is such a combination of the products
                      ch L(k, lambda) * ch L(c', h_{r,s}) with irreducible characters of the minimal model.
    c' > 1            Virasoro modules of weight x > 0 are Verma modules q^x / phi(q), the vacuum is (1 - q)/phi(q); the
                      offsets x >= 0 are free.
    c' = 1            B is relaxed to any non-negative series.
    r > 0             Fock modules q^x / phi(q)^r of free weight x multiply the Virasoro part, so the offsets are free; for
                      c' > 1 a weight x > 0 can also come from the charge alone, with the Virasoro vacuum.

Tests, each of which can only exclude:
    central charge   c' < 0, or 0 < c' < 1 outside the unitary series                                      (exact)
    vacuum           the vacuum row dominates ch L(k, 0) * 1/phi^r * (Virasoro vacuum of c') at every level   (exact)
    top space        the lowest space of a row is a sum of top spaces of blocks that can sit there            (exact)
    branching        the decomposition above as a linear feasibility problem, row by row.  It is solved in floating point
                     (with half a unit of slack, so that rounding cannot make a decomposable row infeasible) and an
                     infeasibility is accepted only with a rational Farkas vector y, verified exactly: y . block <= 0 for
                     every free block and y . (row - forced blocks) > 0.  Without such a vector the algebra is "untested".
The first two cases of the list are decided completely by these tests up to the level of the truncation; in the other cases
the test is a necessary condition.

An algebra is a list like ["A1,8", "G2,1", "u(1)^2"]; rows are in the convention of voaclass.moments.tables.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product as _iproduct

import numpy as np

from .. import affine
from .series import inv_phi_power, minimal_characters, minimal_series_index, mul, partitions, shifted


def parse_algebra(algebra):
    """([(series, n, level)], number of u(1) factors) of a list like ["A1,16", "G2,1", "u(1)^2"]."""
    factors, n_u1 = [], 0
    for part in algebra:
        if part.startswith("u(1)^"):
            n_u1 += int(part[5:])
            continue
        name, k = part.split(",")
        if name in ("G2", "F4", "E6", "E7", "E8"):
            factors.append((name, None, int(k)))
        else:
            factors.append((name[0], int(name[1:]), int(k)))
    return factors, n_u1


def sugawara(algebra):
    """The Sugawara central charge sum_j k_j dim g_j / (k_j + h^vee_j) + r."""
    factors, n_u1 = parse_algebra(algebra)
    return sum((affine.central_charge(affine.root_data(s, n), k) for s, n, k in factors), F(0)) + n_u1


def algebra_rank(algebra):
    """The rank of the reductive Lie algebra."""
    factors, n_u1 = parse_algebra(algebra)
    return sum(affine.root_data(s, n).rank for s, n, _ in factors) + n_u1


def algebra_dim(algebra):
    """The dimension of the reductive Lie algebra."""
    factors, n_u1 = parse_algebra(algebra)
    return sum(affine.root_data(s, n).dim for s, n, _ in factors) + n_u1


def commutant_kind(c_prime):
    """How the Virasoro part of the commutant is constrained: ("none", None) for c' = 0, ("minimal", m) for
    c' = 1 - 6/(m(m+1)), ("free", None) for c' = 1, ("verma", None) for c' > 1; None when c' is impossible."""
    c_prime = F(c_prime)
    if c_prime < 0:
        return None
    if c_prime == 0:
        return ("none", None)
    if c_prime == 1:
        return ("free", None)
    if c_prime > 1:
        return ("verma", None)
    m = minimal_series_index(c_prime)
    return None if m is None else ("minimal", m)


@lru_cache(maxsize=None)
def _factor_modules(series, n, k, N):
    """((h, dim of the top space, states through q^N), ...) for every integrable weight of the simple factor at level k."""
    rd = affine.root_data(series, n)
    return tuple((affine.conformal_weight(rd, lab, k), affine.weyl_dimension(rd, lab),
                  tuple(affine.wzw_qseries(series, n, lab, k, N))) for lab in affine.level_weights(rd, k))


def count_modules(factors):
    """The number of irreducible modules of the affine VOA: the product of the numbers of integrable weights."""
    total = 1
    for s, n, k in factors:
        total *= len(affine.level_weights(affine.root_data(s, n), k))
    return total


def affine_modules(factors, N):
    """[(h, top dimension, states)] of the irreducible modules of the affine VOA of the semisimple part."""
    out = []
    for combo in _iproduct(*[_factor_modules(s, n, k, N) for s, n, k in factors]):
        h, dim, ser = F(0), 1, [1] + [0] * N
        for hj, dj, sj in combo:
            h, dim, ser = h + hj, dim * dj, mul(ser, sj, N)
        out.append((h, dim, ser))
    return out


def affine_vacuum(factors, N):
    """The vacuum character of the affine VOA through q^N."""
    ser = [1] + [0] * N
    for s, n, k in factors:
        rd = affine.root_data(s, n)
        ser = mul(ser, affine.wzw_qseries(s, n, (0,) * rd.rank, k, N), N)
    return ser


def commutant_vacuum(kind, N):
    """The forced part of the vacuum module of the commutant: its Virasoro vacuum module."""
    name, m = kind
    if name in ("none", "free"):
        return [1] + [0] * N
    if name == "verma":
        return partitions(N, 2)
    return list(next(s for h, s in minimal_characters(m, N) if h == 0))


def prepare_blocks(modules, kind, n_u1, N):
    """For each (affine module, commutant module): (h0, label, base, base * Verma, base * Virasoro vacuum) through q^N, with
    base = ch L(k, lambda) * (minimal-model character) * 1/phi^r; the last two equal `base` unless c' > 1."""
    name, m = kind
    heis = inv_phi_power(n_u1, N)
    com = [(h, list(s)) for h, s in minimal_characters(m, N)] if name == "minimal" else [(F(0), [1] + [0] * N)]
    verma, vir_vac = partitions(N), partitions(N, 2)
    out = []
    for h_lam, _, ser in modules:
        for h_com, com_ser in com:
            base = mul(mul(list(ser), com_ser, N), heis, N)
            if name == "verma":
                with_verma, with_vac = mul(base, verma, N), mul(base, vir_vac, N)
            else:
                with_verma = with_vac = base
            out.append((h_lam + h_com, f"[{h_lam}|{h_com}]", base, with_verma, with_vac))
    return out


def blocks_of_row(prepared, h_row, N, kind, n_u1, is_vacuum):
    """[(label, offset, states, forced)]: the blocks that may occur in the row of spin h_row; `forced` marks the block of
    multiplicity one (the vacuum of everything, in the vacuum row).  A label is the label of `prepare_blocks`, with the free
    weight x = num / q as (label, num, q) when the offsets are free."""
    name = kind[0]
    free_offsets = n_u1 > 0 or name in ("verma", "free")
    blocks = []
    for h0, label, base, with_verma, with_vac in prepared:
        if not free_offsets:                         # the weight is pinned
            d = h0 - h_row
            if d.denominator == 1 and 0 <= d <= N:
                blocks.append((label, int(d), shifted(base[:N + 1], int(d), N), is_vacuum and h0 == 0))
            continue
        d = h_row - h0                               # the free part carries the weight x = d + off >= 0
        p, q = d.numerator, d.denominator
        for off in range(0 if p >= 0 else -(p // q), N + 1):
            num = p + off * q
            ser_x = with_vac if num == 0 else with_verma
            blocks.append(((label, num, q), off, shifted(ser_x[:N + 1], off, N), is_vacuum and off == 0 and h0 == 0))
            if num != 0 and name == "verma" and n_u1 > 0:
                # x > 0 from the u(1) charge alone, the commutant in its vacuum module: (1 - q) q^x / phi^(r+1)
                blocks.append(((label, num, q, "vac"), off, shifted(with_vac[:N + 1], off, N), False))
    return blocks


def vacuum_test(states, need):
    """The first level where the vacuum row has fewer states than `need`, as (level, have, need), or None."""
    for n, (have, nd) in enumerate(zip(states, need)):
        if have < nd:
            return n, have, nd
    return None


def _representable(t, coins, cap=2_000_000):
    """Is t a non-negative integer combination of `coins`?  None when too large to decide."""
    coins = sorted(set(c for c in coins if c > 0))
    if not coins:
        return t == 0
    if 1 in coins or t == 0:
        return True
    if t > cap:
        return None
    ok = bytearray(t + 1)
    ok[0] = 1
    for c in coins:
        for v in range(c, t + 1):
            if ok[v - c]:
                ok[v] = 1
    return bool(ok[t])


def top_space_test(states, blocks):
    """A complaint when the lowest space of the row is not a sum of the top spaces of the blocks that start there."""
    n0 = next((n for n, v in enumerate(states) if v), None)
    if n0 is None:
        return None
    leads = [b[2][n0] for b in blocks if b[1] == n0]
    if not leads:
        return f"no block can start at level {n0}"
    if _representable(states[n0], leads) is False:
        return f"the lowest space of dimension {states[n0]} is not a sum of the allowed dimensions {sorted(set(leads))}"
    return None


def branching_test(states, blocks):
    """'ok' | 'infeasible' | 'untested': the floating-point feasibility of states = sum_j beta_j block_j, beta >= 0
    (beta = 1 for the forced block), with |residual| <= 1/2 per level."""
    from scipy.optimize import linprog
    N = len(states) - 1
    if not blocks:
        return "ok" if not any(states) else "infeasible"
    A = np.array([[float(b[2][n]) for b in blocks] for n in range(N + 1)])
    d = np.array([float(v) for v in states])
    bounds = [(1, 1) if b[3] else (0, None) for b in blocks]
    res = linprog(np.zeros(len(blocks)), A_ub=np.vstack([A, -A]), b_ub=np.concatenate([d + 0.5, -(d - 0.5)]),
                  bounds=bounds, method="highs")
    return {0: "ok", 2: "infeasible"}.get(res.status, "untested")


def _reduced(states, blocks):
    N = len(states)
    free = [[int(x) for x in b[2][:N]] for b in blocks if not b[3]]
    d = [int(x) for x in states]
    for b in blocks:
        if b[3]:
            d = [x - int(y) for x, y in zip(d, b[2][:N])]
    return free, d


def verify_branching_certificate(states, blocks, y):
    """The exact check of a certificate: y . block <= 0 for every free block and y . (states - forced blocks) > 0, which
    proves that the row is no combination of the blocks with non-negative coefficients (and coefficient 1 on the forced one)."""
    free, d = _reduced(states, blocks)
    y = [F(v) for v in y]
    return all(sum(v * a for v, a in zip(y, blk) if a) <= 0 for blk in free) and sum(v * x for v, x in zip(y, d)) > 0


def branching_certificate(states, blocks):
    """
    A rational Farkas vector for the infeasibility of states = sum_j beta_j block_j (see `verify_branching_certificate`), or
    None.  Three attempts, each verified exactly before it is returned:
      1. the lowest level at which the remainder is negative after subtracting the blocks whose multiplicities are forced by
         the levels below (when at most one free block starts at each level the multiplicities are determined level by level
         by an exact triangular solve, and y is a row of the inverse);
      2. the point of largest margin of the cone {y . block <= 0, y . d >= t} in floating point, converted to rationals;
      3. the dual solution of the linear program in rational arithmetic (voaclass.moments.lp).
    """
    N = len(states)
    free, d = _reduced(states, blocks)
    if not free:
        if any(d):
            n = next(i for i, x in enumerate(d) if x)
            y = [F(0)] * N
            y[n] = F(1) if d[n] > 0 else F(-1)
            return y
        return None
    y = _triangular_certificate(free, d)
    if y is not None and verify_branching_certificate(states, blocks, y):
        return y
    from scipy.optimize import linprog
    scale = [max([abs(a[n]) for a in free] + [abs(d[n]), 1]) for n in range(N)]
    sc2 = [F(2) ** (x.bit_length() - 1) for x in scale]                      # exact powers of two
    Af = np.array([[float(F(a[n]) / sc2[n]) for n in range(N)] for a in free])
    df = np.array([float(F(d[n]) / sc2[n]) for n in range(N)])
    norms = np.maximum(np.linalg.norm(Af, axis=1), 1e-300)
    dn = max(np.linalg.norm(df), 1e-300)
    # variables (u_0..u_{N-1}, t): maximize t with  a_j.u / |a_j| + t <= 0,  -d.u / |d| + t <= 0,  |u| <= 1
    A_ub = np.vstack([np.hstack([Af / norms[:, None], np.ones((len(free), 1))]),
                      np.hstack([-df[None, :] / dn, np.ones((1, 1))])])
    cost = np.zeros(N + 1)
    cost[-1] = -1
    res = linprog(cost, A_ub=A_ub, b_ub=np.zeros(len(free) + 1), bounds=[(-1, 1)] * N + [(None, 1)], method="highs")
    if res.status == 0 and res.x[-1] > 1e-12:
        y = [F(float(res.x[n])) / sc2[n] for n in range(N)]
        if verify_branching_certificate(states, blocks, y):
            return y
    from .lp import exact_lp
    nb = len(free)
    lp = exact_lp([0] * nb, [[-int(i == j) for j in range(nb)] for i in range(nb)], [0] * nb,
                  [[a[n] for a in free] for n in range(N)], d)
    if lp["status"] == "infeasible" and lp.get("certificate"):
        z = lp["certificate"][1]
        y = [-z.get(n, F(0)) for n in range(N)]
        if verify_branching_certificate(states, blocks, y):
            return y
    return None


def _triangular_certificate(free, d):
    """When the free blocks start at distinct levels (block j: zero below its first level s_j), the equations of the levels
    s_j determine the multiplicities one after the other.  If a level that is not a starting level leaves a non-zero
    remainder, or a multiplicity comes out negative, the functional that reads this number off the row is a Farkas vector
    (up to sign); it is built exactly by back-substitution.  None when the structure does not apply or nothing fails."""
    N = len(d)
    starts = []
    for a in free:
        s = next((n for n, x in enumerate(a) if x), None)
        if s is None:
            continue
        starts.append(s)
    if len(set(starts)) != len(starts) or len(starts) != len(free):
        return None
    by_start = {s: a for s, a in zip(starts, free)}
    # functionals L_n with L_n . row = the remainder of level n after the blocks started below (unit lower triangular)
    funcs = []
    beta_func = {}
    for n in range(N):
        f = [F(0)] * N
        f[n] = F(1)
        for s, bf in beta_func.items():
            coef = by_start[s][n]
            if coef:
                f = [x - coef * y for x, y in zip(f, bf)]
        funcs.append(f)
        val = sum(x * v for x, v in zip(f, d))
        if n in by_start:
            lead = by_start[n][n]
            bf = [x / lead for x in f]
            if val / lead < 0:
                return bf if _is_cert(free, d, bf) else ([-x for x in bf] if _is_cert(free, d, [-x for x in bf]) else None)
            beta_func[n] = bf
        elif val != 0:
            for y in (f, [-x for x in f]):
                if _is_cert(free, d, y):
                    return y
            return None
    return None


def _is_cert(free, d, y):
    return all(sum(v * a for v, a in zip(y, blk) if a) <= 0 for blk in free) and sum(v * x for v, x in zip(y, d)) > 0


def branch_algebra(c, h_rows, rows, algebra, max_modules=400):
    """
    The tests of the module docstring for one algebra against a character vector (rows, spins h_rows, central charge c):
    {"algebra", "c_prime", "status": "ok" | "untested" | "excluded", "reason": "central-charge" | "vacuum" | "top" |
     "branching" | text, "row", "detail", "certificate" (the Farkas vector of the row, as strings)}.
    "excluded" is proved in exact arithmetic.
    """
    c = F(c)
    factors, n_u1 = parse_algebra(algebra)
    c_prime = c - sugawara(algebra)
    out = {"algebra": list(algebra), "c_prime": str(c_prime)}
    kind = commutant_kind(c_prime)
    if kind is None:
        return {**out, "status": "excluded", "reason": "central-charge",
                "detail": "the central charge of the commutant is negative, or below 1 and not in the unitary series"}
    weights = [F(h) % 1 for h in h_rows]
    i_vac = weights.index(0)
    N = min(len(r) for r in rows) - 1
    rows = [list(r[:N + 1]) for r in rows]
    need = mul(mul(affine_vacuum(factors, N), inv_phi_power(n_u1, N), N), commutant_vacuum(kind, N), N)
    bad = vacuum_test(rows[i_vac], need)
    if bad:
        return {**out, "status": "excluded", "reason": "vacuum",
                "detail": f"level {bad[0]} has {bad[1]} states, the algebra and the Virasoro vacuum need {bad[2]}"}
    if count_modules(factors) > max_modules:
        return {**out, "status": "untested", "reason": "too many integrable weights"}
    prepared = prepare_blocks(affine_modules(factors, N), kind, n_u1, N)
    status, reason = "ok", ""
    for i, (h, row) in enumerate(zip(weights, rows)):
        blocks = blocks_of_row(prepared, h, N, kind, n_u1, is_vacuum=(i == i_vac))
        msg = top_space_test(row, blocks)
        if msg:
            return {**out, "status": "excluded", "reason": "top", "row": i, "detail": msg}
        res = branching_test(row, blocks)
        if res == "infeasible":
            y = branching_certificate(row, blocks)
            if y is not None:
                return {**out, "status": "excluded", "reason": "branching", "row": i, "certificate": [str(v) for v in y],
                        "detail": f"row {i} (h = {h}) is no non-negative combination of the characters of the algebra and "
                                  f"its commutant"}
            status, reason = "untested", f"row {i}: infeasible in floating point, no exact certificate"
        elif res == "untested" and status == "ok":
            status, reason = "untested", f"row {i}: the solver gave no verdict"
    return {**out, "status": status, "reason": reason}


def branch_table(c, h_rows, rows, algebras):
    """`branch_algebra` for every algebra: {"levels", "algebras": [...], "excluded": True when every algebra is excluded}."""
    res = [branch_algebra(c, h_rows, rows, a) for a in algebras]
    return {"levels": min(len(r) for r in rows), "algebras": res,
            "excluded": bool(res) and all(r["status"] == "excluded" for r in res)}


def lattice_rank_excludes(algebra, c, pointed):
    """Dong-Mason: for a strongly rational VOA with effective central charge c (as for a unitary one), rank V_1 <= c, with
    equality only for a lattice VOA V_L -- and every irreducible module of V_L is a simple current, so its modular datum is
    pointed.  True when the algebra has rank c on a datum that is not pointed."""
    c = F(c)
    return c.denominator == 1 and algebra_rank(algebra) == c and not pointed
