"""The modular datum of a simple-current extension (without fixed points, or one of order 2 with one), from its building blocks.

For V = Ex_H(A), A a tensor product of affine, lattice and Virasoro vertex operator algebras and H a group of simple currents of
integral weight that fixes no module of trivial monodromy, the simple modules are the H-orbits [x] of trivial monodromy and

    S_V([x], [y]) = |H| S_A(x, y),        S_A the product of the matrices of the blocks:
        affine      Kac-Peterson: the sum over the Weyl group (voaclass.residue.blocks), or a closed form that equals it:
                    e^(-2 pi i (lambda, mu)) / sqrt|P/Q| at level 1 for types A, D, E; for C_n at level k the determinant of
                    the matrix sin(pi l_i m_j / (n + k + 1)), l = lambda + rho in orthogonal coordinates
        lattice     e^(-2 pi i (x, y)) / sqrt(det L)
        Virasoro    2 sqrt(2 / (p p')) (-1)^(1 + s r' + r s') sin(pi (p/p') r r') sin(pi (p'/p) s s')
        parafermion 2 S_{j j'} e^(2 pi i m m' / 2k) / sqrt(2k), S the matrix of A1,k: compare the coefficients of the theta functions
                    in the transformation of L(k, j) = sum_m M^{j,m} (x) V_{sqrt(2k) Z + m / sqrt(2k)}
        W(4/5), W(6/7)   S_{Z_3} (x) S_D: the two modules over the fixed point of weight 2/3 (4/3) have dimension 1, so with W they are the
                    group Z_3 with a non-degenerate form, a tensor factor; D, its centralizer, consists of the modules (a, 0), and
                    S_D = sqrt(3) S_W there, S_W = 2 S on orbits without fixed point

H splits over the connected components of the blocks its generators move, and S_V is the product over the components.  A component on
which H acts through a group of order 2 with exactly one fixed orbit f of trivial monodromy is covered as well (paper, "The matrix on
a fixed point"): S_V is S_A between f_+- and an orbit without fixed point, and (S_ff + e e' y) / 2 between f_e and f_e', with y = t^-3,
t = e^(2 pi i (h_f - c / 24)), c the central charge of the component.

in ball arithmetic.  The fusion coefficients follow by the Verlinde formula and are integers, each the only one in its ball.  `match`
looks for a bijection of the modules with the simple objects of the candidate's datum that preserves the twists and all fusion
coefficients, and under which the characters are those of the candidate.  Fusion rules and twists determine the S-matrix of a modular
category (the balancing equation), so V lies on the datum with this labelling.  No list of modular data is used.

    datum(keys, generators)   -> {"h": weights, "fusion": N[i][j][k], "orbits"} or None (fixed points, or a block not covered)
    applies(spec)             -> does this argument cover the specification?
    match(index)              -> the bijection (list: module -> simple object), or None when `datum` does not apply
    record_bijection(V, id)   -> a bijection of the modules of V with the simple objects of an Atlas record preserving twists and
                                 fusion rules only (no characters), or None
    on_record(keys, generators, id, c)   -> the same for Ex(keys, generators), after checking its central charge; used for an
                                 orbifold U // G by inner automorphisms, which has the category of U but other characters
    reversed_datum(V)         -> {"h", "fusion"} of the braid-reversed category: the same fusion rules, the twists conjugated
                                 (weights negated); the category of a commutant in a dual pair is that of its partner, reversed
    deligne(A, B)             -> {"h", "fusion"} of the Deligne product: objects (a, b) in the order a * rank(B) + b, twists
                                 multiplied (weights added), fusion coefficients multiplied
"""
import functools
import itertools
from fractions import Fraction as F

from .. import data
from . import blocks as B
from .extension import characters, extension

PREC = 256


def _affine_closed_form(key, labs, e):
    from flint import arb, arb_mat, acb
    from .. import affine
    name, k = key.replace(" ", "").split(",")
    k = int(k)
    rd = affine.root_data(name, None) if name in ("G2", "F4", "E6", "E7", "E8") else affine.root_data(name[0], int(name[1:]))
    r = rd.rank
    if k == 1 and name[0] in "ADE":
        W = [[rd.inner(rd.fund_weights[i], rd.fund_weights[j]) for j in range(r)] for i in range(r)]
        ip = lambda x, y: sum(x[i] * W[i][j] * y[j] for i in range(r) for j in range(r))                         # noqa: E731
        root = arb(len(labs)).sqrt()
        return {(x, y): e(-ip(x, y)) / root for x in labs for y in labs}
    if name[0] == "C":
        n, m = r, r + k + 1
        co = lambda x: [sum(x[i:]) + n - i for i in range(n)]                                                  # noqa: E731
        sg, c = (-1) ** (n * (n - 1) // 2), (arb(2) / m).sqrt() ** n
        return {(x, y): acb(sg * c * arb_mat([[(arb(a * b) / m).sin_pi() for b in co(y)] for a in co(x)]).det())
                for x in labs for y in labs}
    return None


@functools.lru_cache(maxsize=None)
def block_S(key):
    """{(x, y): acb} for the labels x, y of a block, or None when the block is not covered."""
    from flint import acb, arb, ctx, fmpq
    b = B.block(key)
    old = ctx.prec
    ctx.prec = PREC
    try:
        q = lambda x: arb(fmpq(F(x).numerator, F(x).denominator))                                              # noqa: E731
        e = lambda x: acb.exp_pi_i(acb(q(2 * (F(x) % 1))))                                                     # noqa: E731
        labs = b.labels()
        if isinstance(b, B.Affine):
            closed = _affine_closed_form(key, labs, e)
            if closed is not None:
                return closed
            from ..residue import blocks as R
            a = R.block(key)
            pos = {tuple(x): i for i, x in enumerate(a.labels)}
            S = a.S(PREC)
            return {(x, y): S[pos[tuple(x)]][pos[tuple(y)]] for x in labs for y in labs}
        if isinstance(b, B.U1):
            root = arb(2 * b.N).sqrt()
            return {(x, y): e(F(-x * y, 2 * b.N)) / root for x in labs for y in labs}
        if isinstance(b, B.Lattice):
            root = arb(len(labs)).sqrt()
            ip = lambda x, y: sum(b._classes[x][i] * b.G[i][j] * b._classes[y][j]                                # noqa: E731
                                  for i in range(b.r) for j in range(b.r))
            return {(x, y): e(-ip(x, y)) / root for x in labs for y in labs}
        if isinstance(b, B.Minimal):
            p, pp = b.p, b.pp
            c = 2 * (arb(2) / (p * pp)).sqrt()
            return {(x, y): acb(c * (-1) ** (1 + x[1] * y[0] + x[0] * y[1]) * q(F(p * x[0] * y[0], pp)).sin_pi()
                                * q(F(pp * x[1] * y[1], p)).sin_pi()) for x in labs for y in labs}
        if isinstance(b, B.Parafermion):
            A, root = block_S(f"A1,{b.k}"), arb(2 * b.k).sqrt()
            return {(x, y): 2 * A[((x[0],), (y[0],))] * e(F(x[1] * y[1], 2 * b.k)) / root for x in labs for y in labs}
        if isinstance(b, B.Potts):
            A, h = block_S(b.min.key), b.h((0, 1))
            for a in range(len(b.orbits)):                    # the twists of the Z_3-orbit of (a, 0): the two others are equal, and
                if (b.h((a, 1)) - b.h((a, 0)) - h) % 1 or not 3 * h % 1 == 0 != h % 1:        # differ from it by the twist of J
                    raise ArithmeticError(f"{key}: (a, 0) is not in the centralizer of Z_3")
            z = lambda i, j: e(-i * j * (b.h((0, 2)) - 2 * h))                                              # noqa: E731
            m = lambda a: b.min.canonical(b.orbits[a][0][0])                                               # noqa: E731
            return {(x, y): z(x[1], y[1]) * 2 * A[(m(x[0]), m(y[0]))] for x in labs for y in labs}
        return None
    finally:
        ctx.prec = old


def components(keys, generators=()):
    """[(block positions, generators restricted to them)]: the finest splitting of the blocks over which the generators split."""
    vac = [B.block(k).vacuum() for k in keys]
    gens = [[B.block(k).canonical(B.label(x)) for k, x in zip(keys, g)] for g in generators]
    parts = [{i} for i in range(len(keys))]
    for g in gens:
        moved = {i for i, x in enumerate(g) if x != vac[i]}
        hit = [p for p in parts if p & moved]
        parts = [p for p in parts if not p & moved] + ([set().union(*hit)] if hit else [])
    out = []
    for p in sorted(sorted(p) for p in parts):
        out.append((p, [tuple(g[i] for i in p) for g in gens if any(g[i] != vac[i] for i in p)]))
    return out


def _covered(keys, generators):
    """The components with their group orders and fixed orbits, or None when one of them has fixed points outside the case
    described above."""
    out = []
    for pos, gens in components(keys, generators):
        mods = extension([keys[i] for i in pos], gens)
        order = max(len(m["orbit"]) * m["stabiliser"] for m in mods)
        fixed = [m for m in mods if m["stabiliser"] > 1 and m["copy"] == 0]
        if fixed and (order != 2 or len(fixed) != 1):
            return None
        out.append((pos, order, fixed[0]["h"] if fixed else None))
    return out


def datum(keys, generators=()):
    from flint import acb, arb, ctx, fmpq
    S = [block_S(k) for k in keys]
    parts = None if any(s is None for s in S) else _covered(keys, generators)
    if parts is None:
        return None
    mods = extension(keys, generators)
    reps = [m["orbit"][0] for m in mods]
    n = len(reps)
    vac = tuple(B.block(k).vacuum() for k in keys)
    v0 = next(i for i, m in enumerate(mods) if vac in m["orbit"])
    old = ctx.prec
    ctx.prec = PREC
    try:
        M = [[acb(1) for _ in range(n)] for _ in range(n)]
        for pos, order, hf in parts:
            fix = [order == 2 and len({tuple(x[a] for a in pos) for x in m["orbit"]}) == 1 for m in mods]
            if hf is not None:
                t = -3 * (hf - sum(F(B.block(keys[a]).c) for a in pos) / 24)
                y = acb.exp_pi_i(acb(arb(fmpq((2 * t).numerator, (2 * t).denominator))))
            for i in range(n):
                for j in range(n):
                    z = acb(1)
                    for a in pos:
                        z *= S[a][(reps[i][a], reps[j][a])]
                    if fix[i] and fix[j]:
                        z = (z + (-1) ** (mods[i]["copy"] + mods[j]["copy"]) * y) / 2
                    elif not fix[i] and not fix[j]:
                        z *= order
                    M[i][j] *= z
        for i in range(n):                                    # unitary: the normalisation and the count of modules are right
            for j in range(n):
                t = sum((M[i][k] * M[j][k].conjugate() for k in range(n)), acb(0)) - (1 if i == j else 0)
                if not t.contains(0) or not t.abs_upper() < 1e-20:
                    raise ArithmeticError(f"S of {keys} is not unitary")
        c = sum(F(B.block(k).c) for k in keys)                # (S T)^3 = S^2: the conventions of the blocks agree
        th = [acb.exp_pi_i(acb(arb(fmpq((2 * x).numerator, (2 * x).denominator)))) for x in (m["h"] - c / 24 for m in mods)]
        for i in range(n):                                    # in the form S T S = T^-1 S T^-1 (S unitary and symmetric)
            for j in range(n):
                t = sum((M[i][k] * th[k] * M[k][j] for k in range(n)), acb(0)) - M[i][j] / (th[i] * th[j])
                if not t.contains(0) or not t.abs_upper() < 1e-20:
                    raise ArithmeticError(f"(S T)^3 = S^2 fails for {keys}")
        N = verlinde(M, v0, keys)
    finally:
        ctx.prec = old
    return {"h": [m["h"] for m in mods], "fusion": N, "vacuum": v0, "modules": mods}


def verlinde(M, v0, name=""):
    """The fusion coefficients of a unitary matrix M of balls (vacuum v0): each ball contains one integer, which is >= 0."""
    from flint import acb
    n = len(M)
    N = [[[None] * n for _ in range(n)] for _ in range(n)]
    for i, j in itertools.combinations_with_replacement(range(n), 2):
        for k in range(n):
            z = sum((M[i][x] * M[j][x] * M[k][x].conjugate() / M[v0][x] for x in range(n)), acb(0))
            u = z.real.unique_fmpz()
            if u is None or int(u) < 0 or not z.imag.contains(0):
                raise ArithmeticError(f"a fusion coefficient of {name} is not a non-negative integer")
            N[i][j][k] = N[j][i][k] = int(u)
    return N


def bijection(V, chars, cand):
    """pi with h_V(i) = h_cand(pi i), equal characters and equal fusion coefficients (backtracking), or None."""
    X = data.datum(cand["atlas_id"])
    NX, n = data.fusion_tensor(X), len(V["h"])
    if n != cand["rank"] or any((F(h) - F(s)) % 1 for h, s in zip(cand["h"], X["spins"])):
        return None
    opts = [[j for j in range(n) if F(cand["h"][j]) == V["h"][i] and list(cand["characters"][j][:len(chars[i])]) == chars[i]]
            for i in range(n)]
    order = sorted(range(n), key=lambda i: len(opts[i]))
    pi = {}

    def ok(i):
        done = list(pi)
        return all(V["fusion"][a][b][c] == NX[pi[a]][pi[b]][pi[c]] for a in done for b in done for c in done if i in (a, b, c))

    def search(t):
        if t == n:
            return True
        i = order[t]
        for j in opts[i]:
            if j not in pi.values():
                pi[i] = j
                if ok(i) and search(t + 1):
                    return True
                del pi[i]
        return False
    return [pi[i] for i in range(n)] if search(0) else None


def record_bijection(V, atlas_id):
    """pi: modules of V -> simple objects of an Atlas record with e^(2 pi i h_V(i)) the twist of pi(i) and every fusion coefficient
    preserved (backtracking), or None.  Characters and lowest weights beyond their class modulo 1 are not used: this places a
    vertex operator algebra with the category of V, but other characters, on the record (fusion rules and twists determine S)."""
    X = data.datum(atlas_id)
    NX, n = data.fusion_tensor(X), len(V["h"])
    if n != int(X["rank"]):
        return None
    spins = [F(s) % 1 for s in X["spins"]]
    opts = [[j for j in range(n) if F(V["h"][i]) % 1 == spins[j]] for i in range(n)]
    order = sorted(range(n), key=lambda i: len(opts[i]))
    pi = {}

    def ok(i):
        done = list(pi)
        return all(V["fusion"][a][b][c] == NX[pi[a]][pi[b]][pi[c]] for a in done for b in done for c in done if i in (a, b, c))

    def search(t):
        if t == n:
            return True
        i = order[t]
        for j in opts[i]:
            if j not in pi.values():
                pi[i] = j
                if ok(i) and search(t + 1):
                    return True
                del pi[i]
        return False
    return [pi[i] for i in range(n)] if search(0) else None


def reversed_datum(V):
    """The datum of the braid-reversed category of V ({"h", "fusion"}, e.g. from `datum`): fusion rules kept, twists conjugated."""
    return {"h": [-F(x) for x in V["h"]], "fusion": V["fusion"]}


def deligne(A, B):
    """The datum of the Deligne product of two data {"h", "fusion"}: the object (a, b) is number a * rank(B) + b, its weight
    h_A(a) + h_B(b), and N_(a,b)(a',b')^(a'',b'') = N_aa'^a'' N_bb'^b''."""
    ra, rb = len(A["h"]), len(B["h"])
    objs = [(a, b) for a in range(ra) for b in range(rb)]
    NA, NB = A["fusion"], B["fusion"]
    return {"h": [F(A["h"][a]) + F(B["h"][b]) for a, b in objs],
            "fusion": [[[NA[a][a2][a3] * NB[b][b2][b3] for (a3, b3) in objs] for (a2, b2) in objs] for (a, b) in objs]}


def on_record(keys, generators, atlas_id, c):
    """Does Ex(keys, generators) have central charge c and the datum of the Atlas record (computed here, matched by fusion rules and
    twists only: `record_bijection`)?  -> the bijection, or None (not covered by `datum`, other central charge, other datum)."""
    if _covered(keys, generators) is None or sum(F(B.block(k).c) for k in keys) != F(c):
        return None
    V = datum(keys, generators)
    return None if V is None else record_bijection(V, atlas_id)


def presentation(spec):
    """(blocks, generators) of a specification of kind "catalogue" or "sce" (the product of the models), or None."""
    if spec["kind"] == "sce":
        return list(spec["blocks"]), [tuple(B.label(x) for x in g) for g in spec.get("generators", [])]
    if spec["kind"] == "catalogue":
        from .catalogue import model
        parts = [model(m) for m in spec["models"]]
        keys = [k for ks, _ in parts for k in ks]
        gens, at = [], 0
        for ks, gs in parts:
            for g in gs:
                full = [B.block(k).vacuum() for k in keys]
                full[at:at + len(ks)] = [B.label(x) for x in g]
                gens.append(tuple(full))
            at += len(ks)
        return keys, gens
    return None


def applies(spec):
    """Is the specification covered: a product or extension of blocks, with no fixed point outside the case above?  (Fast: no
    S-matrix is computed.)"""
    p = presentation(spec)
    return p is not None and _covered(*p) is not None


@functools.lru_cache(maxsize=None)
def match(index, n=16):
    from .. import identify
    e = identify.identification(index)
    p = e and presentation(e["spec"])
    if not p:
        return None
    V = datum(*p)
    if V is None:
        return None
    if sum(F(B.block(k).c) for k in p[0]) != F(data.candidate(index)["c"]):
        raise ArithmeticError(f"candidate {index}: the central charges differ")
    chars = [[int(x) for x in ch] for _, ch in characters(p[0], V["modules"], n)]
    pi = bijection(V, chars, data.candidate(index))
    if pi is None:
        raise ArithmeticError(f"candidate {index}: the construction is not on its datum")
    return tuple(pi)
