"""The modular datum of the VOA that a reduction attaches to a candidate (paper, Section "Reduction to a classified candidate",
"The datum of the target"), without the completeness of the Atlas.

    check(index) -> {"ok", "method", ...}      for the 28 reductions whose datum is not a tensor factor of the candidate's

    fusion     the matrix S of the condensation, in balls: on the orbits of the group B = {1, J} of order 2 it is 2 S between orbits
               without fixed point, S between such an orbit and a module over a fixed point, and (S_ff +- y)/2 with y = t^-3 on the
               two modules over the only fixed point (standard/modular.py, "The matrix on a fixed point").  Verlinde's formula
               gives one integer in each ball; a bijection to the target's datum preserves the fusion rules and the twists, and for
               the ascents the rows (lowest weight, 16 coefficients).
    fermion    B = <psi x v> and the fermion psi has a centralizer K whose category the datum determines: a product of an sVec with
               prime factors, or the type "even" of gluing/category.py.  The datum of V and the target's have the same K (fusion
               rules and twists), and both categories are minimal modular extensions of K, which are determined by the central
               charge modulo 8 (Lemma "fermion" of the paper).
    split      the datum is Fib x D; J lies in D, and the condensation of D is pointed of odd prime order, determined by its twists.
    lattice    Nos. 302, 494, 495, 496: the objects of twist 1 form a Tannakian subcategory Rep(G) of dimension |G| = 3 or 6, and the
               condensation by all of it has dimension 4 and three twists -1; at c = 4 this is the VOA of the lattice D4, so V is
               the fixed-point algebra of G in it and the target's VOA that of an element of order 3 (No. 302: V itself).
"""
from fractions import Fraction as F

from .. import data
from ..gluing import category
from ..standard import modular
from . import reduction as R

TWO_FIXED = {i: "fermion" for i in (231, 234, 263, 232, 235)}
METHOD = {**TWO_FIXED, **{i: "split" for i in (257, 258, 492, 493)}, **{i: "lattice" for i in (494, 495, 496, 302)}}


def _fermions(n, reverse):
    """S and spins of Rep F_n, F_n = so(n) at level 1."""
    from flint import acb, arb
    half = arb(1) / 2
    if n % 2:
        q = arb(2).sqrt()
        S = [[1, 1, q], [1, 1, -q], [q, -q, 0]]
    else:
        w = acb.exp_pi_i(acb(-n) / 4)
        S = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, w, -w], [1, -1, -w, w]]
    S = [[acb(x) * half for x in row] for row in S]
    return [[z.conjugate() for z in row] for row in S] if reverse else S


def _semion():
    from flint import acb, arb
    s = 1 / arb(2).sqrt()
    return [[acb(s), acb(s)], [acb(s), acb(-s)]]


def _condensed(SV, cat, J):
    """(representatives with multiplicity, S, orbits) of the condensation of `cat` (matrix SV) by the current J of order 2."""
    from flint import acb
    p = cat.currents[J]
    r = len(cat.h)
    if cat.h[p[0]].denominator != 1 or any(p[p[x]] != x for x in range(r)):
        raise ValueError("J is not a boson of order 2")
    objs, seen = [], set()
    for x in range(r):
        if (cat.h[p[x]] - cat.h[x]) % 1 or x in seen:
            continue
        seen |= {x, p[x]}
        objs += [(x, 0)] if p[x] != x else [(x, 1), (x, -1)]
    fixed = {x for x, e in objs if e}
    if len(fixed) > 1:
        raise ValueError(f"{len(fixed)} fixed points")

    def entry(a, b):
        (x, e), (y, f) = a, b
        if not e and not f:
            return 2 * SV(x, y)
        if not e or not f:
            return SV(x, y)
        t = 2 * (cat.h[x] - cat.c / 24)
        y3 = acb.exp_pi_i(acb(-3 * t.numerator) / t.denominator)
        return (SV(x, x) + e * f * y3) / 2
    return objs, [[entry(a, b) for b in objs] for a in objs]


def _fusion(index, target, desc):
    from flint import ctx
    V, T = R.candidate_cat(index), R.candidate_cat(target)
    kind = R.REDUCTIONS[index]
    old, ctx.prec = ctx.prec, 256
    try:
        S1 = data.modular_S(data.datum(data.candidate(index)["atlas_id"]))
        if kind == "boson":
            jobs = [(V, lambda x, y: S1[x][y], [J for J in V.currents if J != 0 and V.h[J].denominator == 1])]
        else:
            if kind == "semion_a":
                b = R.blocks.block("A1,1")
                B = R.Cat([(0,), (1,)], [b.h((0,)), b.h((1,))], [b.series((0,), 16), b.series((1,), 16)], b.c, {"L1": [1, 0]})
                S2, Js = _semion(), [(x, "L1") for x in V.currents if x != 0 and V.h[x] % 1 == F(3, 4)]
            else:
                n = int(2 * abs(T.c - V.c))
                B, S2 = R.fermion_cat(n, reverse=desc), _fermions(n, desc)
                Js = [(x, "v") for x in R.half_currents(V)]
            P, m = R.product(V, B), len(B.h)
            jobs = [(P, lambda x, y: S1[x // m][y // m] * S2[x % m][y % m], Js)]
        td = data.datum(data.candidate(target)["atlas_id"])
        NT, r = data.fusion_tensor(td), td["rank"]
        for cat, SV, Js in jobs:
            for J in Js:
                if cat.h[cat.currents[J][0]].denominator != 1:
                    continue
                objs, S = _condensed(SV, cat, J)
                if len(objs) != r:
                    continue
                N = modular.verlinde(S, 0, f"the condensation for No. {index}")
                C = R.condense(cat, [J])[0]
                rows = [(C.h[i], tuple(C.series[i][:16])) for i in range(r)]
                if [lab[0][0] for lab in C.labels] != [min(x, cat.currents[J][x]) for x, _ in objs]:
                    raise ArithmeticError("two enumerations of the orbits differ")
                goal = [(T.h[i], tuple(T.series[i][:16])) for i in range(r)]
                for p in category.isomorphisms(N, NT):
                    if all((C.h[i] - F(td["spins"][p[i]])) % 1 == 0 for i in range(r)) \
                            and (desc or all(rows[i] == goal[p[i]] for i in range(r))):
                        return {"ok": True, "J": str(J), "bijection": p}
        return {"ok": False}
    finally:
        ctx.prec = old


def _sub(D, K):
    return [[[D.N[a][b][c] for c in K] for b in K] for a in K], [D.h[a] % 1 for a in K]


def _same(A, B):
    """Is there a bijection of two (fusion rules, twists)?"""
    return len(A[1]) == len(B[1]) and any(all(A[1][i] == B[1][p[i]] for i in range(len(p))) for p in category.isomorphisms(A[0], B[0]))


def _fermion(index, target, desc):
    DV, DT = (category._record(data.candidate(i)["atlas_id"]) for i in (index, target))
    out = []
    for D in (DV, DT):
        ks = []
        for f in D.invertible():
            if f and D.h[f] % 1 == F(1, 2) and D.N[f][f][0]:
                K = D.centralizer(D.generated([f]))
                ks.append((f, sorted(K)))
        out.append(ks)
    pairs = [(f, g) for f, K in out[0] for g, L in out[1] if _same(_sub(DV, K), _sub(DT, L))]
    # the category of K: the part without the fermion is a product of determined prime factors, or the type "even"
    types = [x["type"] for x in category.certificate(data.candidate(index)["atlas_id"])["factors"]]
    known = category.certificate(data.candidate(index)["atlas_id"])["ok"] and category.certificate(
        data.candidate(target)["atlas_id"])["ok"] and set(types) in ({"ising", "odd"}, {"even"})
    return {"ok": bool(pairs) and known, "fermions": pairs, "types": types}


def _split(index, target, desc):
    DV, DT = (category._record(data.candidate(i)["atlas_id"]) for i in (index, target))
    J = [a for a in DV.invertible() if a and DV.h[a] % 1 == 0]
    fv, ft = category.factors(DV), category.factors(DT)
    fib = lambda D, fs: [f for f in fs if len(f) == 2 and D.N[f[1]][f[1]][f[1]] == 1]                             # noqa: E731
    A, B = fib(DV, fv), fib(DT, ft)
    if len(J) != 1 or len(A) != 1 or len(B) != 1 or not _same(_sub(DV, A[0]), _sub(DT, B[0])):
        return {"ok": False}
    D = next(f for f in fv if f != A[0])
    n = len(DT.centralizer(DT.generated(B[0][1:])))
    P = sorted(DT.centralizer(DT.generated(B[0][1:])))
    # local objects of D: {1, J} gives the unit, each fixed object two invertible ones: x^2 = 1 + J + y with y fixed, so with one or two
    # fixed objects d(x)^2 = 2 + d(y) forces all their dimensions to be 2
    perm = {x: next(y for y in range(DV.r) if DV.N[J[0]][x][y]) for x in D}
    fixed = [x for x in D if perm[x] == x]
    local = [x for x in D if (DV.h[perm[x]] - DV.h[x]) % 1 == 0]
    tw = sorted([F(0)] + [DV.h[x] % 1 for x in fixed for _ in range(2)])
    ok = (J[0] in D and sorted(local) == sorted(fixed + [0, J[0]]) and all(sum(DV.N[x][x]) == 3 and DV.N[x][x][0] == DV.N[x][x][J[0]] == 1
                  and sum(DV.N[x][x][y] for y in fixed) == 1 for x in fixed)
          and n == len(tw) and n in (3, 5) and all(x in DT.invertible() for x in P) and sorted(DT.h[x] % 1 for x in P) == tw)
    return {"ok": ok, "fibonacci": A[0], "order": n, "twists": [str(x) for x in tw]}


def _lattice(index, target, desc):
    """The boson group B and, over it, the objects of dimension 1 of the condensation, for c = 4.  With E the fusion subcategory of
    the objects of twist 1 generated by the invertible bosons and the objects over which they lie: its dimension is 6 (3 for
    No. 302), its category is Tannakian (dimension-2 object fixed by B, twist 1), and the condensation by all of it has the
    dimension D^2/36 (D^2/9) = 4 and the twists of its local objects."""
    D = category._record(data.candidate(index)["atlas_id"])
    c = F(data.candidate(index)["c"])
    dims = [x for x in data.quantum_dimensions(data.datum(data.candidate(index)["atlas_id"]))]
    E = [a for a in range(D.r) if D.h[a] % 1 == 0]
    dE, D2 = sum(dims[a] ** 2 for a in E), sum(x * x for x in dims)
    closed = all(z in E for x in E for y in E for z in range(D.r) if D.N[x][y][z])
    loc = [a for a in D.centralizer(E) if a not in E]
    n = dE.unique_fmpz()
    quot = (D2 / dE / dE).unique_fmpz()
    ok = closed and set(E) <= set(D.centralizer(E)) and n in (3, 6) and quot == 4 and c == 4 and all(D.h[a] % 1 == F(1, 2) for a in loc)
    return {"ok": bool(ok), "E": E, "dim_E": int(n or 0), "dimension": int(quot or 0), "local": loc}


def _target(index):
    from .. import classify
    return classify.TARGET[index]


def check(index):
    """The datum of the target's VOA, exactly (module docstring)."""
    from flint import ctx
    old, ctx.prec = ctx.prec, 256
    try:
        return _check(index)
    finally:
        ctx.prec = old


def _check(index):
    kind, target = R.REDUCTIONS[index], _target(index)
    if kind == "semion_c":
        return {"ok": True, "method": "factor"}               # D' is a tensor factor of the datum: reduction._semion_c compares it
    m = METHOD.get(index, "fusion")
    f = {"fusion": _fusion, "fermion": _fermion, "split": _split, "lattice": _lattice}[m]
    return {"method": m, "target": target, **f(index, target, kind == "descent")}
