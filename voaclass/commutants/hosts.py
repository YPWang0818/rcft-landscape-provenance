"""Multiplicity spaces of the holomorphic lattice vertex operator algebras under an affine subalgebra.

Every host H here is the vertex operator algebra of an even unimodular lattice: E8, E8 + E8, D16+, and the Niemeier
lattice with root system D10 E7^2.  A semisimple subalgebra g = g_1 + ... + g_m of H_1 with Dynkin indices k_1..k_m
generates the affine vertex operator algebra L_{g_1}(k_1) (x) ... (x) L_{g_m}(k_m), and

    H = sum_lambda L(lambda) (x) B_lambda,        B_lambda[n] = [q^n x^lambda] theta_H(q, x) D(q, x) / phi(q)^rank,

where theta_H is the theta series of the lattice refined by the images of the simple coroots of g (the "Cartan
datum" of the embedding: nothing else of the embedding enters) and D the product of the Weyl-Kac denominators
(`voaclass.gluing.branching`).  The functions of this module return {flat Dynkin labels: [B[0], ..., B[N]]}, B[n]
counting the g^-highest-weight vectors of L_0 = n in H.

The series are those of `voaclass.gluing.series`; what this module adds is the order of the operations, which keeps
them small:

  * a simply-laced factor X of rank >= 4 at level one in a copy of E8 is not divided out: by the Frenkel-Kac
    construction the lattice decomposes over the cosets of X + X^perp and the factor is replaced by its level-one
    modules (`sublattice.frenkel_kac_series`);
  * any other factor of rank >= 4 that lies in one copy (F4, B4) is split off with its own sublattice and reduced
    before the rest of the lattice is multiplied in (`sublattice.split_series`);
  * in D16+ the 16 coordinates fall into groups on which disjoint sets of factors act; each group is reduced
    separately in the four sectors (integral / half-integral coordinates, with and without the sign) and only the
    reduced series are multiplied; inside a group a factor of rank >= 4 is split off in the same way;
  * for the Niemeier lattice N(D10 E7^2) = union over the glue code of (D10 + d) x (E7 + a) x (E7 + b), a factor
    E7 at level one filling one of the two E7 is replaced by its two level-one modules (Frenkel-Kac), the theta
    series of the cosets of E7 are read off from E8 = union of (E7 + a) x (A1 + a), and a factor that is diagonal
    in D10 and E7 is branched without forming the product of the two theta series (`reduction.diagonal_reduce`);
  * in E8 + E8, a single factor diagonal in the two copies is branched in the same way (the diagonal f4 of candidate
    39: 0.4 s instead of 22 s for the product of the two theta series).

Denominators are applied by `reduction.reduce` (folding into the alcove for rank >= 3).
"""
from math import lcm

import numpy as np

from .. import affine
from ..gluing import branching as br
from ..gluing import e8
from ..gluing import series as sr
from . import reduction, sublattice

BIG_RANK = 4          # factors of this rank or more in one copy / one group of coordinates are split off


def columns(targets):
    """([weight columns of each factor], total number of columns) for targets = [(series, n, level)]."""
    out, o = [], 0
    for s, n, _ in targets:
        r = affine.root_data(s, n).rank
        out.append(list(range(o, o + r)))
        o += r
    return out, o


def coroot_gram(series, n):
    """The Gram matrix ((alpha_i^vee, alpha_j^vee)) of the simple coroots, long roots of norm 2 (integers)."""
    rd = affine.root_data(series, n)
    return [[int(4 * rd.gram[i][j] / (rd.gram[i][i] * rd.gram[j][j])) for j in range(rd.rank)]
            for i in range(rd.rank)]


def dynkin_index(series, n, coroots2):
    """The Dynkin index of an embedding from the images of the simple coroots (rows, doubled coordinates): the
    integer k with (h_i, h_j) = k (alpha_i^vee, alpha_j^vee); 0 when all images vanish.  ValueError when the Gram
    matrix is not a multiple of that of the coroots."""
    H = np.asarray(coroots2, dtype=np.int64)
    G = H @ H.T
    C = np.array(coroot_gram(series, n), dtype=np.int64)
    k4 = int(G[0, 0]) // int(C[0, 0])
    if not np.array_equal(G, k4 * C) or k4 % 4:
        raise ValueError(f"not the Cartan datum of an embedding of {series}{n or ''}")
    return k4 // 4


def _simply_laced(series, n):
    rd = affine.root_data(series, n)
    return all(rd.gram[i][i] == 2 for i in range(rd.rank))


# ---------------------------------------------------------------------------
# E8 and E8 + E8
# ---------------------------------------------------------------------------

def copy_series(targets, pieces, own, N):
    """One copy of E8 under the pieces it holds: (Sparse, p) with the refined series of V_E8 times phi^8, reduced by
    the denominators of the factors in `own` (those lying entirely in this copy), and the power p of 1/phi still to
    be applied.  pieces = {factor number: (index, coroots as rows of doubled coordinates)}."""
    cols, R = columns(targets)
    H2 = np.zeros((R, 8), dtype=np.int64)
    for f, (_, cr) in pieces.items():
        H2[cols[f]] = cr
    power, done = 8, set()
    big = sorted((f for f in pieces if f in own and len(cols[f]) >= BIG_RANK), key=lambda f: -len(cols[f]))
    frenkel_kac = [f for f in big if pieces[f][0] == 1 and _simply_laced(*targets[f][:2])]
    if frenkel_kac:
        f = frenkel_kac[0]
        theta, rank = sublattice.frenkel_kac_series(e8.SIMPLE2, H2, cols[f], targets[f][0], targets[f][1], N)
        power -= rank
        done.add(f)
    elif big:
        f = big[0]
        theta = sublattice.split_series(e8.SIMPLE2, [np.zeros(8, dtype=np.int64)], H2, cols[f],
                                        (targets[f][0], targets[f][1], pieces[f][0]), N)[0]
        done.add(f)
    else:
        theta = sr.theta_Dplus(H2, N)
    for f in sorted(own):
        if f in pieces and f not in done:
            theta = reduction.reduce(theta, cols[f], targets[f][0], targets[f][1], pieces[f][0], N)
    return theta, power


def e8_spaces(targets, coroots, N):
    """The multiplicity spaces of V_E8 (coroots of 8 doubled coordinates) or V_{E8+E8} (16 coordinates, the first 8
    in the first copy): {flat labels: [B[0..N]]}.  A factor may have a piece in each copy (a diagonal subalgebra);
    the Dynkin indices of the pieces must add up to the level."""
    cols, R = columns(targets)
    coroots = [np.asarray(c, dtype=np.int64) for c in coroots]
    ncopies = coroots[0].shape[1] // 8
    pieces = [dict() for _ in range(ncopies)]
    for f, (s, n, k) in enumerate(targets):
        tot = 0
        for c in range(ncopies):
            part = coroots[f][:, 8 * c:8 * c + 8]
            idx = dynkin_index(s, n, part)
            if idx:
                pieces[c][f] = (idx, part)
                tot += idx
        if tot != k:
            raise ValueError(f"the factor {s}{n or ''} has Dynkin index {tot}, not {k}")
    where = [sum(1 for c in range(ncopies) if f in pieces[c]) for f in range(len(targets))]
    diag = [f for f in range(len(targets)) if where[f] > 1]
    if len(diag) == 1:
        # one diagonal factor: its part in the first copy is reduced at its index there, and the second copy is
        # branched against it without forming the product of the two theta series (`reduction.diagonal_reduce`)
        f = diag[0]
        s, n, k = targets[f]
        th1, p1 = copy_series(targets, pieces[0], {g for g in pieces[0] if where[g] == 1}, N)
        th2, p2 = copy_series(targets, pieces[1], {g for g in pieces[1] if where[g] == 1}, N)
        left = reduction.reduce(th1, cols[f], s, n, pieces[0][f][0], N)
        theta = reduction.diagonal_reduce(left, th2, cols[f], s, n, pieces[0][f][0], k, N)
        return br.read(theta, N, p1 + p2)
    theta, power = None, 0
    for c in range(ncopies):
        th, p = copy_series(targets, pieces[c], {f for f in pieces[c] if where[f] == 1}, N)
        power += p
        if theta is None:
            theta = th
        else:
            unit = lcm(theta.unit, th.unit)
            theta = sr.product(theta.with_unit(unit), th.with_unit(unit), N * unit)
    for f, (s, n, k) in enumerate(targets):
        if where[f] > 1:
            theta = reduction.reduce(theta, cols[f], s, n, k, N)
    return br.read(theta, N, power)


# ---------------------------------------------------------------------------
# D16+
# ---------------------------------------------------------------------------

SECTORS = ((False, False), (False, True), (True, False), (True, True))     # (half-integral, signed)


def _dn_basis(m):
    """A basis of D_m in doubled coordinates (m >= 2) and the shifts of its four cosets O, V, S, C."""
    B = np.zeros((m, m), dtype=np.int64)
    for i in range(m - 1):
        B[i, i], B[i, i + 1] = 2, -2
    B[m - 1, m - 2], B[m - 1, m - 1] = 2, 2
    o = np.zeros(m, dtype=np.int64)
    v = o.copy()
    v[0] = 2
    s = np.ones(m, dtype=np.int64)
    c = s.copy()
    c[0] = -1
    return B, [o, v, s, c]


def _group_sectors(targets, H2, facs, coords, N):
    """The four sector series (order of SECTORS) of the fermions on the coordinates `coords`, reduced by the
    denominators of the factors `facs` (which act on these coordinates only): Sparse series whose weight columns
    hold the labels of the factors."""
    cols, R = columns(targets)
    gmax = 8 * N
    Hg = H2[:, coords]
    done = set()
    big = None
    for f in sorted(facs, key=lambda f: -len(cols[f])):
        sup = [i for i in range(len(coords)) if np.any(Hg[cols[f], i])]
        if len(cols[f]) >= BIG_RANK and len(sup) - len(cols[f]) <= 6:
            big = f
            break
    if big is not None:
        # the factor is split off on the coordinates it acts on: there the fermions form the four cosets of D_m,
        # whose sums and differences are the four sectors; the remaining coordinates are multiplied in afterwards
        f = big
        rest = [i for i in range(len(coords)) if i not in sup]
        basis, shifts = _dn_basis(len(sup))
        O, V, S, C = sublattice.split_series(basis, shifts, Hg[:, sup], cols[f], targets[f], N)
        out = [_chain(st, Hg[:, rest], N, half, signed) for st, (half, signed) in
               zip([sr.add(O, V), sr.add(O, V.scaled(-1)), sr.add(S, C), sr.add(S, C.scaled(-1))], SECTORS)]
        done.add(f)
    else:
        one = sr.Sparse.one(R)
        out = [sr.coordinate_chain(one, Hg, gmax, half, signed) for half, signed in SECTORS]
    for f in sorted(facs):
        if f not in done:
            out = [reduction.reduce(t, cols[f], targets[f][0], targets[f][1], targets[f][2], N) for t in out]
    return out


def _chain(start, H, N, half, signed):
    """start times the one-variable factors of the coordinates (the columns of H: twice the coordinates of the
    fugacity vectors), through q^N.  The factor of a coordinate is the sum over the even (half = False) or odd
    integers m of (+-1) q^(m^2 / 8) x^(m H[., i] / 4), the lattice coordinate being m / 2 and the sign
    (-1)^(m/2) resp. (-1)^((m-1)/2) when `signed` (the conventions of `voaclass.gluing.series`).  The grade unit of
    `start` must be a multiple of 8."""
    k = start.unit // 8
    top = int(np.floor(np.sqrt(8 * N)))
    ms = [m for m in range(-top, top + 1) if (m % 2 == 1) == half]
    dg = [m * m * k for m in ms]
    dc = [(-1) ** ((m - 1) // 2 if half else m // 2) if signed else 1 for m in ms]
    cur = start
    for i in range(H.shape[1]):
        dw = [[m * int(x) for x in H[:, i]] for m in ms]
        cur = sr.multiply(cur, dg, dw, dc, N * start.unit)
    return cur


def d16_spaces(targets, H2, chirality, N):
    """The multiplicity spaces of V_{D16+} under the affine algebra whose simple coroots have the doubled orthonormal
    coordinates H2 (R x 16): {flat labels: [B[0..N]]}.  chirality = +-1 selects the spinor coset (it is immaterial
    when some coordinate carries no weight)."""
    cols, R = columns(targets)
    H2 = np.asarray(H2, dtype=np.int64)
    sup = [set(np.flatnonzero(np.any(H2[cols[f]], axis=0)).tolist()) for f in range(len(targets))]
    groups = []                                                    # (factors, coordinates), connected components
    for f in range(len(targets)):
        fs, cs = {f}, set(sup[f])
        for g in [g for g in groups if g[1] & cs]:
            fs |= g[0]
            cs |= g[1]
            groups.remove(g)
        groups.append((fs, cs))
    idle = 16 - sum(len(cs) for _, cs in groups)
    total = None
    for fs, cs in sorted(groups, key=lambda g: min(g[0])):
        part = _group_sectors(targets, H2, sorted(fs), sorted(cs), N)
        if total is None:
            total = part
        else:
            unit = lcm(total[0].unit, part[0].unit)
            total = [sr.product(a.with_unit(unit), b.with_unit(unit), N * unit) for a, b in zip(total, part)]
    if total is None:
        total = [sr.Sparse.one(R)] * 4
    if idle:
        total = [_chain(t, np.zeros((R, idle), dtype=np.int64), N, half, signed)
                 for t, (half, signed) in zip(total, SECTORS)]
    theta = sr.add(total[0], total[1], total[2], total[3].scaled(chirality)).halved()
    return br.read(theta, N, 16)


# ---------------------------------------------------------------------------
# the Niemeier lattice N(D10 E7^2)
# ---------------------------------------------------------------------------

E8_THETA = np.array([2, 3, 4, 6, 5, 4, 3, 2], dtype=np.int64)      # the highest root of E8 in the simple roots

# coordinates of N(D10 E7^2): 10 for D10, then two blocks of 8 in which E7 is the orthogonal complement of the
# highest root of E8
NIEMEIER_BLOCKS = {"D10": slice(0, 10), "E7a": slice(10, 18), "E7b": slice(18, 26)}


def _e7_cosets(H2, N):
    """The refined theta series of E7 and of E7 + w (w a minuscule weight) through q^N, for fugacity vectors in the
    span of E7 inside E8 (rows of H2, doubled coordinates of E8).  With r the highest root of E8, E7 = r^perp and
    E8 is the union of E7 + m r (m in Z) and (E7 + w) + (m + 1/2) r, so the vectors v of E8 with (v, r) = 0 are those
    of E7 and the vectors with (v, r) = 1 are u + r / 2 with u in E7 + w, of norm |u|^2 + 1/2."""
    r2 = e8.from_root_coordinates(E8_THETA)
    if np.any(np.asarray(H2) @ r2):
        raise ArithmeticError("a fugacity vector is not in the span of E7")
    th = sr.theta_Dplus(np.concatenate([H2, r2[None, :]]), N + 1)
    out = []
    for val, shift in ((0, 0), (4, -2)):
        keep = th.w[:, -1] == val
        out.append(sr.Sparse(th.g[keep] + shift, th.w[keep][:, :-1], th.c[keep], th.unit, th.wscale).truncated(8 * N))
    return out


def _d_cosets(H2, N):
    """The refined theta series of D_n and of its cosets D_n + v, + s, + c through q^N (H2: R x n)."""
    one = sr.Sparse.one(H2.shape[0])
    nu, ns, ru, rs = [sr.coordinate_chain(one, H2, 8 * N, half, signed) for half, signed in SECTORS]
    return {"0": sr.add(nu, ns).halved(), "v": sr.add(nu, ns.scaled(-1)).halved(),
            "s": sr.add(ru, rs).halved(), "c": sr.add(ru, rs.scaled(-1)).halved()}


def niemeier_d10e7e7_spaces(targets, coroots, N):
    """The multiplicity spaces of the vertex operator algebra of the Niemeier lattice with root system D10 E7^2,

        N = union of (D10 + d) x (E7 + a) x (E7 + b),   (d, a, b) in {(0, 0, 0), (s, 1, 0), (c, 0, 1), (v, 1, 1)}

    (Conway-Sloane, Chapter 16, Table 16.1: glue vectors [s 1 0], [c 0 1]), under an affine algebra one of whose
    factors is E7 at level one equal to one of the two E7 (it must be the last target), the others lying in
    D10 + the other E7.  Coroots: rows of 26 doubled coordinates (NIEMEIER_BLOCKS).  Returns {flat labels: [...]}.

    V_{E7 + b} is the level-one module of E7 with highest weight 0 or omega_7 (Frenkel-Kac), so that the last
    seven labels of a row are those of b and the remaining factors are branched from (D10 + d) x (E7 + a)."""
    cols, R = columns(targets)
    coroots = [np.asarray(c, dtype=np.int64) for c in coroots]
    s, n, k = targets[-1]
    full = coroots[-1]
    blocks = [b for b in ("E7a", "E7b") if np.any(full[:, NIEMEIER_BLOCKS[b]])]
    if (s, k) != ("E7", 1) or len(blocks) != 1 or np.any(full[:, NIEMEIER_BLOCKS["D10"]]):
        raise NotImplementedError("N(D10 E7^2): the last factor must be one of the two E7 at level one")
    if dynkin_index("E7", None, full[:, NIEMEIER_BLOCKS[blocks[0]]]) != 1:
        raise ValueError("not an E7 of Dynkin index one")
    other = "E7a" if blocks[0] == "E7b" else "E7b"
    rest = len(targets) - 1
    H = np.zeros((R, 26), dtype=np.int64)
    index = []                                                     # (index in D10, index in the branched E7)
    for f in range(rest):
        if np.any(coroots[f][:, NIEMEIER_BLOCKS[blocks[0]]]):
            raise NotImplementedError("N(D10 E7^2): a factor meets the E7 that is taken as a whole")
        H[cols[f]] = coroots[f]
        kd = dynkin_index(targets[f][0], targets[f][1], coroots[f][:, NIEMEIER_BLOCKS["D10"]])
        ke = dynkin_index(targets[f][0], targets[f][1], coroots[f][:, NIEMEIER_BLOCKS[other]])
        if kd + ke != targets[f][2]:
            raise ValueError("the Dynkin indices of a factor do not add up to its level")
        index.append((kd, ke))
    D = _d_cosets(H[:, NIEMEIER_BLOCKS["D10"]], N)
    E = _e7_cosets(H[:, NIEMEIER_BLOCKS[other]], N)
    diagonal = [f for f in range(rest) if index[f][0] and index[f][1]]
    for f in range(rest):                                          # the factors that lie in one of the two parts
        s_, n_, _ = targets[f]
        if f in diagonal[:1]:
            # the first diagonal factor: its part in D10 is reduced at its level there (`diagonal_reduce`)
            D = {d: reduction.reduce(t, cols[f], s_, n_, index[f][0], N) for d, t in D.items()}
        elif index[f][0] and not index[f][1]:
            D = {d: reduction.reduce(t, cols[f], s_, n_, index[f][0], N) for d, t in D.items()}
        elif index[f][1] and not index[f][0]:
            E = [reduction.reduce(t, cols[f], s_, n_, index[f][1], N) for t in E]
    label = {0: (0,) * 7, 1: (0, 0, 0, 0, 0, 0, 1)}
    hE7 = {0: 0, 1: 6}                                             # 8 h of the level-one modules of E7
    # the glue code, written (d, class in the E7 that is branched, class in the E7 that is taken as a whole)
    glue = [("0", 0, 0), ("s", 1, 0), ("c", 0, 1), ("v", 1, 1)] if other == "E7a" else \
           [("0", 0, 0), ("s", 0, 1), ("c", 1, 0), ("v", 1, 1)]
    parts = []
    for d, a, b in glue:
        if diagonal:
            f = diagonal[0]
            th = reduction.diagonal_reduce(D[d], E[a], cols[f], targets[f][0], targets[f][1], index[f][0],
                                           targets[f][2], N)
        else:
            th = sr.product(D[d], E[a], 8 * N)
        th = th.shifted(hE7[b] * (th.unit // 8)).truncated(N * th.unit)
        w = th.w.copy()
        w[:, cols[-1]] = np.array(label[b], dtype=np.int64) * th.wscale
        parts.append(sr.Sparse(th.g, w, th.c, th.unit, th.wscale))
    theta = sr.add(*parts)
    for f in diagonal[1:]:
        theta = reduction.reduce(theta, cols[f], targets[f][0], targets[f][1], targets[f][2], N)
    return br.read(theta, N, 17)
