"""The integer-index test (condition 6 of the tests from the currents; doc/stage-b-viable.md).

For a simple ideal g of V_1 at level k <= 60 let H be the coroot of a long root and I_{r,n} = tr H_0^2 / 2 on the states of
weight h_r + n of row r.  The states of each level form multiplets of the sl_2 of that root, a multiplet of dimension m
contributing m (m^2 - 1)/6, so every I_{r,n} is a non-negative integer.  By Zhu's recursion (J[-1]J = J_{-1}J - (k/12) 1)
I - (k/12) E_2 chi is a vector-valued modular form of weight two for the representation of chi: I is in the affine space
(k/12) E_2 chi + M_2.  Conditions on the cells n <= LEVELS:

    I_{0,0} = 0, I_{0,1} = 2 h^vee                                               (the vacuum and the adjoint)
    0 <= I_{r,n} <= floor(2 (k + h) / dim [ (h_r + n) a_{r,n} - c_g sum_{m >= 1} sigma_1(m) a_{r,n-m} ])
                                                     (L_0 >= Sugawara L_0; the oscillator part of its trace is exactly
                                                      c_g sum sigma_1(m) a_{n-m}, again by Zhu's recursion)
    lowest level of a row (a <= DIM_MAX, bound <= INDEX_MAX): I is the sum of the indices of integrable modules L(lambda) at
         level k with conformal weight <= h_r + n0 whose dimensions add up to at most a (singlets fill the rest)
    other levels (same limits): I = sum m_s (m_s^2 - 1)/6 with sum m_s = a

The pivot cells (the first cells, by level, on which M_2 is injective) carry the unknowns; every other cell is an affine
function of them.  The integer points of the box of the pivots are searched exhaustively: interval propagation through
every cell, then bisection of the widest coordinate.  The search is deterministic, and it is its own certificate (a re-run
gives the same verdict and node count).  "cut" (no exclusion) when NODES_MAX boxes do not suffice.
"""
from fractions import Fraction as F
from math import floor, lcm

from . import lie

DIM_MAX, INDEX_MAX = 3000, 20000
NODES_MAX = 10 ** 6


def sigma_sums(rows, N):
    """s[r][n] = sum_{m=1}^n sigma_1(m) a_{r,n-m}."""
    sig = [0] + [sum(d for d in range(1, m + 1) if m % d == 0) for m in range(1, N + 1)]
    return [[sum(sig[m] * row[n - m] for m in range(1, n + 1)) for n in range(N + 1)] for row in rows]


def e2chi(rows, N):
    e2 = [1] + [-24 * sum(d for d in range(1, m + 1) if m % d == 0) for m in range(1, N + 1)]
    return [[sum(e2[m] * row[n - m] for m in range(n + 1)) for n in range(N + 1)] for row in rows]


def _least(items, top):
    """least[s] = the least total dimension of a multiset of `items` [(dim, index)] with total index s (s <= top)."""
    INF = 1 << 60
    best = [INF] * (top + 1)
    best[0] = 0
    for dim, ind in items:
        if ind <= 0:
            continue
        for s in range(ind, top + 1):
            if best[s - ind] + dim < best[s]:
                best[s] = best[s - ind] + dim
    return best


def pivots(basis, cells):
    """The first cells (in the given order) on which the basis of M_2 is injective, and the matrix expressing every cell
    in terms of the values at the pivots: value(cell) = sum_j M[cell][j] value(pivot_j) for every form."""
    m = len(basis)
    piv, red = [], []                                     # red: echelon rows (pivot column, row)
    for cell in cells:
        v = [F(B[cell[0]][cell[1]]) for B in basis]
        for p, row in red:
            if v[p]:
                f = v[p]
                v = [x - f * y for x, y in zip(v, row)]
        q = next((j for j, x in enumerate(v) if x), None)
        if q is None:
            continue
        red.append((q, [x / v[q] for x in v]))
        piv.append(cell)
        if len(piv) == m:
            break
    if len(piv) < m:
        raise ValueError("M_2 is not determined by the cells used")
    # P[j][t] = basis[t] at pivot j; value(cell) = B_cell . alpha, alpha = P^-1 value(piv)
    import flint
    Pm = flint.fmpq_mat(m, m, [flint.fmpq(F(basis[t][c[0]][c[1]]).numerator, F(basis[t][c[0]][c[1]]).denominator)
                               for c in piv for t in range(m)])
    Pinv = Pm.inv()
    M = {}
    for cell in cells:
        Bc = [F(basis[t][cell[0]][cell[1]]) for t in range(m)]
        M[cell] = [sum((Bc[t] * F(int(Pinv[t, j].p), int(Pinv[t, j].q)) for t in range(m)), F(0)) for j in range(m)]
    return piv, M


def domains(vec, name, k, N):
    """{cell: ("set", sorted values) | ("range", lo, hi) | None (impossible)} for the cells n <= N."""
    dim, h = lie.info(name)
    cg = lie.c_sug(dim, h, k)
    rows, hr = vec["rows"], vec["h"]
    s = sigma_sums(rows, N)
    out = {}
    split_cache = {}
    for r, row in enumerate(rows):
        n0 = next((n for n in range(N + 1) if row[n]), None)
        for n in range(N + 1):
            a = row[n]
            if r == 0 and n <= 1:
                out[(r, n)] = ("set", [0] if n == 0 else [2 * h])
                continue
            if a == 0:
                out[(r, n)] = ("set", [0])
                continue
            ub = F(2 * (k + h), dim) * ((F(hr[r]) + n) * a - cg * s[r][n])
            U = floor(ub)
            if U < 0:
                out[(r, n)] = None
                continue
            if a <= DIM_MAX and U <= INDEX_MAX:
                if r != 0 and n == n0:
                    w = F(hr[r]) + n
                    mods = [(p.dim, p.index) for p in lie.irreps(name, a) if p.level <= k and lie.weight(p, h, k) <= w]
                    best = _least(mods, U)
                else:
                    if a not in split_cache:
                        split_cache[a] = None
                    mult = [(mm, mm * (mm * mm - 1) // 6) for mm in range(2, a + 1) if mm * (mm * mm - 1) // 6 <= U]
                    best = _least(mult, U)
                vals = [x for x in range(U + 1) if best[x] <= a]
                out[(r, n)] = ("set", vals) if vals else None
            else:
                out[(r, n)] = ("range", 0, U)
    return out


def search(vec, name, k, N=8):
    """'possible' | 'impossible' | 'cut', and the number of boxes visited."""
    dim, h = lie.info(name)
    rows, basis = vec["rows"], vec["basis"]
    e = e2chi(rows, N)
    cells = [(r, n) for n in range(N + 1) for r in range(len(rows))]
    dom = domains(vec, name, k, N)
    if any(v is None for v in dom.values()):
        return "impossible", 0
    m = len(basis)
    if m == 0:
        for cell in cells:                               # I = (k/12) e exactly
            v = F(k, 12) * e[cell[0]][cell[1]]
            if not _member(dom[cell], v):
                return "impossible", 0
        return "possible", 0
    piv, M = pivots(basis, cells)
    # I(cell) = (k/12) (e_cell - M_cell . e_piv) + M_cell . I_piv  =  (off + sum mm_j x_j) / den
    rel = []
    for cell in cells:
        if cell in piv:
            continue
        Mc = M[cell]
        o = F(k, 12) * (e[cell[0]][cell[1]] - sum(Mc[j] * e[p[0]][p[1]] for j, p in enumerate(piv)))
        den = lcm(o.denominator, *(x.denominator for x in Mc))
        rel.append((cell, int(o * den), [int(x * den) for x in Mc], den))

    def first(d):
        return d[1][0] if d[0] == "set" else d[1]

    def last(d):
        return d[1][-1] if d[0] == "set" else d[2]
    box = [[first(dom[p]), last(dom[p])] for p in piv]
    lims = [(cell, o, mm, den, den * first(dom[cell]) - o, den * last(dom[cell]) - o) for cell, o, mm, den in rel]

    def inside(j, x, y):
        d = dom[piv[j]]
        if d[0] == "range":
            p, q = max(x, d[1]), min(y, d[2])
            return (p, q) if p <= q else None
        vals = [v for v in d[1] if x <= v <= y]
        return (vals[0], vals[-1]) if vals else None

    def propagate(b):
        while True:
            change = False
            for cell, o, mm, den, lo, hi in lims:
                smin = sum(c * (b[j][0] if c > 0 else b[j][1]) for j, c in enumerate(mm))
                smax = sum(c * (b[j][1] if c > 0 else b[j][0]) for j, c in enumerate(mm))
                if smax < lo or smin > hi:
                    return False
                for j, c in enumerate(mm):
                    if not c:
                        continue
                    if c > 0:
                        up = b[j][0] + (hi - smin) // c
                        down = b[j][1] - (smax - lo) // c
                    else:
                        up = b[j][0] + (smax - lo) // (-c)
                        down = b[j][1] - (hi - smin) // (-c)
                    x, y = max(b[j][0], down), min(b[j][1], up)
                    if (x, y) != tuple(b[j]):
                        got = inside(j, x, y)
                        if got is None:
                            return False
                        b[j] = list(got)
                        change = True
            if not change:
                return True
    stack, nodes = [box], 0
    while stack:
        nodes += 1
        if nodes > NODES_MAX:
            return "cut", nodes
        b = stack.pop()
        if not propagate(b):
            continue
        if all(x == y for x, y in b):
            x = [p for p, _ in b]
            if all(_member(dom[cell], F(o + sum(c * v for c, v in zip(mm, x)), den)) for cell, o, mm, den, _, _ in lims):
                return "possible", nodes
            continue
        j = max(range(len(b)), key=lambda t: b[t][1] - b[t][0])
        mid = b[j][0] + (b[j][1] - b[j][0]) // 2
        for x, y in ((mid + 1, b[j][1]), (b[j][0], mid)):
            got = inside(j, x, y)
            if got is not None:
                c = [list(t) for t in b]
                c[j] = list(got)
                stack.append(c)
    return "impossible", nodes


def _member(d, v):
    if v.denominator != 1:
        return False
    v = int(v)
    if d[0] == "range":
        return d[1] <= v <= d[2]
    return v in d[1]
