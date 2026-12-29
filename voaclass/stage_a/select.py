"""Steps 2 and 3 of stage A: a certified box for the principal coordinates, and the exact selection (doc/stage-a.md).

Every character vector of a datum is Z(a) = Xi P(a) for an integer vector a of principal coefficients (xi.CharacterSpace).
The Virasoro multiplicities m_{j,n}(a) of Z(a) (c > 1) are affine functions of a with rational coefficients (Affine), and for
the character vector of a VOA they are non-negative integers at every level.

  * The box (lp_box).  For each coordinate the minimum and the maximum of a_t over the polytope
        { a : m_{j,n}(a) >= 0 for all rows j and levels n <= depth,  C a + c0 = 0 }
    are bounded by linear programs whose bounds are PROVED by exact rational dual vectors (voaclass.moments.lp).  Every
    character vector lies in the box, because it satisfies every one of the inequalities.  A coordinate without a proved
    bound is reported (None).
  * The selection (select).  Every integer point of the box with C a + c0 = 0 whose multiplicities are non-negative integers
    through `depth`, kept when it passes the gluing tests of partners.py.  The enumeration is lexicographic; a prefix is
    cut only by an exact argument: interval arithmetic over the box shows that some multiplicity is negative for every
    completion (prune_exact), or the proved LP range of the next coordinate is empty.  Floating point only orders the work.
  * Orbits.  Vectors related by an automorphism of the datum describe the same VOA; the representative of an orbit is its
    lexicographically smallest vector, and only representatives are kept, each with its orbit size.
"""
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

from ..moments import lp as exact
from . import symmetry, xi


class Affine:
    """m(a) = base + sum_t a_t dirs[t]: the Virasoro multiplicities of Z(a), flattened over (row, level <= depth), as integers
    after multiplication by the common denominator `den`; rows_base / rows_dirs the same for the state counts (not flattened)."""

    def __init__(self, space, depth):
        self.space, self.depth = space, depth
        k = len(space.coords)
        self.k = k
        zero = [0] * k
        base = space.rows(zero, depth)
        dirs = []
        for t in range(k):
            e = list(zero)
            e[t] = 1
            r = space.rows(e, depth)
            dirs.append([[x - y for x, y in zip(rr, bb)] for rr, bb in zip(r, base)])
        self.rows_base, self.rows_dirs = base, dirs
        phi = xi.euler_phi(depth)
        vb = [xi._mul(list(r), phi, depth) for r in base]
        vb[0][1] += 1                                       # the vacuum module of the Virasoro algebra
        vd = [[xi._mul(list(r), phi, depth) for r in d] for d in dirs]
        self.index = [(j, n) for j in range(len(base)) for n in range(depth + 1)]
        fb = [Fraction(vb[j][n]) for j, n in self.index]
        fd = [[Fraction(vd[t][j][n]) for j, n in self.index] for t in range(k)]
        den = 1
        for x in fb:
            den = math.lcm(den, x.denominator)
        for col in fd:
            for x in col:
                den = math.lcm(den, x.denominator)
        self.den = den
        self.base = [int(x * den) for x in fb]
        self.dirs = [[int(x * den) for x in col] for col in fd]

    def multiplicities(self, a):
        """den * m(a) (integers), in the order of self.index."""
        out = list(self.base)
        for t, v in enumerate(a):
            if v:
                col = self.dirs[t]
                out = [x + v * y for x, y in zip(out, col)]
        return out

    def admissible(self, a):
        """Every multiplicity through the depth is a non-negative integer."""
        den = self.den
        return all(x >= 0 and x % den == 0 for x in self.multiplicities(a))

    def lp_rows(self):
        """(A, b) with A a <= b equivalent to m(a) >= 0; rows that do not depend on a are left out (checked on the base)."""
        A, b = [], []
        for i in range(len(self.base)):
            row = [-self.dirs[t][i] for t in range(self.k)]
            if any(row):
                A.append(row)
                b.append(self.base[i])
        return A, b


def lp_box(space, aff):
    """[(lo, hi)] per coordinate: proved bounds of a_t on the polytope (None where no bound was proved), or "empty" when the
    polytope is proved empty (or the base point already has a negative constant multiplicity)."""
    k = aff.k
    if any(x < 0 for i, x in enumerate(aff.base) if not any(aff.dirs[t][i] for t in range(k))):
        return "empty"
    A, b = aff.lp_rows()
    Aeq = [list(r) for r in space.C]
    beq = [-x for x in space.c0]
    box = []
    for t in range(k):
        cost = [0] * k
        cost[t] = 1
        r = exact.exact_lp(cost, A, b, Aeq, beq)
        if r["status"] == "infeasible":
            return "empty"
        lo = math.ceil(r["lower"]) if r["status"] == "bounded" and r["lower"] is not None else None
        cost[t] = -1
        r = exact.exact_lp(cost, A, b, Aeq, beq)
        if r["status"] == "infeasible":
            return "empty"
        hi = math.floor(-r["lower"]) if r["status"] == "bounded" and r["lower"] is not None else None
        box.append((lo, hi))
    return box


@dataclass
class Selection:
    points: list = field(default_factory=list)      # admissible integer points (tuples), before gluing and orbits
    nodes: int = 0
    seconds: float = 0.0
    complete: bool = True


def select(space, aff, box, limit=5_000_000):
    """Every integer point a of the box with C a + c0 = 0 whose multiplicities through aff.depth are non-negative integers."""
    t0 = time.perf_counter()
    k = aff.k
    sel = Selection()
    if box == "empty":
        sel.seconds = time.perf_counter() - t0
        return sel
    if k == 0:
        if aff.admissible(()):
            sel.points.append(())
        sel.seconds = time.perf_counter() - t0
        return sel
    if any(lo is None or hi is None for lo, hi in box):
        raise ValueError(f"{space.R.atlas_id}: a coordinate has no proved bound")
    lo = [b[0] for b in box]
    hi = [b[1] for b in box]
    base, dirs, den = aff.base, aff.dirs, aff.den
    nrow = len(base)
    # for the interval bound: the largest value of dirs[t][i] * a_t over the box, per later coordinate
    best = [[max(dirs[t][i] * lo[t], dirs[t][i] * hi[t]) for i in range(nrow)] for t in range(k)]
    tail = [[0] * nrow for _ in range(k + 1)]             # tail[t][i] = sum_{u >= t} best[u][i]
    for t in range(k - 1, -1, -1):
        tail[t] = [x + y for x, y in zip(best[t], tail[t + 1])]
    C, c0 = space.C, space.c0

    def rec(t, cur, prefix):
        sel.nodes += 1
        if sel.nodes > limit:
            sel.complete = False
            return
        if t == k:
            if all(x >= 0 and x % den == 0 for x in cur) and \
                    all(sum(r[u] * prefix[u] for u in range(k)) + c == 0 for r, c in zip(C, c0)):
                sel.points.append(tuple(prefix))
            return
        col, rest = dirs[t], tail[t + 1]
        if t == k - 1:
            # the last coordinate: its exact range from every inequality cur_i + v col_i >= 0
            l, h = lo[t], hi[t]
            for i in range(nrow):
                ci, x = col[i], cur[i]
                if ci > 0:
                    v = -(x // ci)                         # ceil(-x / ci)
                    if v > l:
                        l = v
                elif ci < 0:
                    v = x // (-ci)                         # floor(x / -ci)
                    if v < h:
                        h = v
                elif x < 0:
                    return
                if l > h:
                    return
            for v in range(l, h + 1):
                nxt = [x + v * y for x, y in zip(cur, col)] if v else cur
                rec(t + 1, nxt, prefix + [v])
            return
        for v in range(lo[t], hi[t] + 1):
            nxt = [x + v * y for x, y in zip(cur, col)] if v else cur
            # exact pruning: for every completion inside the box, multiplicity i is at most nxt_i + rest_i
            if any(x + r < 0 for x, r in zip(nxt, rest)):
                continue
            rec(t + 1, nxt, prefix + [v])

    rec(0, list(base), [])
    sel.seconds = time.perf_counter() - t0
    return sel


def orbits(points, perms):
    """[(representative, orbit size)] of the orbits of `points` under the coordinate permutations, sorted."""
    seen, out = set(), []
    for a in sorted(points):
        if a in seen:
            continue
        orb = symmetry.orbit(a, perms)
        seen.update(orb)
        out.append((orb[0], len(orb)))
    return out
