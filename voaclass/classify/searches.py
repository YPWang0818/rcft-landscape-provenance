"""The searches for the Virasoro vectors e, b and a of Nos. 198, 368 and 369 (paper, Section "Classification"): every VOA on
these candidates is Com_U(e) in a fixed VOA U, with forced spectra (spectra), and e is unique up to automorphisms of U.

Nothing is taken from a record: the torus classes are enumerated (tori), the polynomial systems are built in lattice VOAs
(cutspace), and every system is decided exactly over Q (ideals.decide).  Only necessary conditions are used, so an empty system
excludes its case.  Known solutions are found, not assumed.

  No. 198, V_1 = A2,1 + u(1)^3   `u1cubed`: 19 torus classes, no consistent spectral assignment.
  No. 198, V_1 = A2,1 + A1,12    `a112`: with the forced spectrum the system has exactly 12 solutions, and a group S3 x Z2 of
                                 automorphisms of U fixing V_1 permutes them freely.
  No. 369, V_1 = u(1)^2          `e369`: 41 torus classes; one assignment of one class is not empty, and its torus
                                 normalization is a single rational point.
  No. 368, V_1 = 0               `b368`: 41 torus classes for b; one assignment of one class is not empty; its solutions form one
                                 orbit of the centralizer of the torus (`one_orbit`).
                                 `a368`: for this b, the vector a = e - b is unique up to the torus fixing b.

    run(name, jobs)       -> the result of one search
    record(name)          -> the shipped result, data/classify/structure/searches.json
    python -m voaclass.classify.searches [name ...] [--jobs N] [--ship]      recompute and compare with (or write) the record

Full cost, one process: u1cubed 1 min, a112 1 min, b368 3 min, a368 8 min, e369 about an hour with 3 (one class with 58217 assignments).
"""
import argparse
import itertools
import json
import multiprocessing
import os
import time
from collections import Counter
from fractions import Fraction as F
from math import isqrt

import flint

from .. import data
from . import cutspace, ideals, spectra, tori, weight2
from .assignments import assignment_system, flag_gauge, spectral_assignments, trace_polynomials

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECORD = os.path.join(ROOT, "data", "classify", "structure", "searches.json")
TABLES = {"e198": ("u1cubed", 198, "e"), "b368": ("g2a4", 368, "b"), "e369": ("g2a4", 369, "e")}


def decide(polys, n):
    return ideals.decide(polys, n, max_degree=4)


def _clean(p):
    return {m: c for m, c in p.items() if c}


def _values(g):
    """the equations x_k = v."""
    return [{(k,): F(1), **({(): -v} if v else {})} for k, v in g.items()]


def _solved(r):
    """a Result as a list of equations."""
    return [{(k,): F(-1), **e} for k, e in r.subst.items()] + list(r.rows or [])


# ------------------------------------------------------------------------------------------------ torus classes
def spectrum_of(table):
    """(forms, spectrum on the vectors of U_1 used by the system, dimension of the torus)."""
    name, n, which = TABLES[table]
    f = spectra.forms(n, which)
    s = dict(f["spectrum"])
    if name == "u1cubed":
        s[F(0)] -= 8                                        # the A2 of V_1
    return f, s, 3 if name == "u1cubed" else 2


def surviving(table):
    """[(key, basis)] of the torus classes left by the lattice condition."""
    name, out = TABLES[table][0], []
    for key, basis in tori.classes(name).items():
        inside, free, _ = tori.lattice(name, tori.torus(name, basis))
        if inside and free:
            out.append((key, basis))
    return out


def base_system(table, basis):
    """(system of a class, assignments, trace polynomials, search nodes)."""
    f, s, dim = spectrum_of(table)
    S = cutspace.equations(cutspace.system(TABLES[table][0], basis), f)
    bound = None                                            # x = e: s lies in V_1, and the modules of V are unitary
    if table == "b368":
        T = tori.torus("g2a4", basis)
        tori.lattice("g2a4", T)
        bound = tori.flow_bound("g2a4", T, S["charges"])
    asg, Z, pairs, nodes = spectral_assignments(S, s, torus=dim, bound=bound)
    return S, asg, trace_polynomials(S, Z, pairs), nodes


def _decide_class(args):
    table, key, basis = args
    S, asg, tr, nodes = base_system(table, basis)
    still = []
    if asg:
        r0 = ideals.propagate(S["eqs"], S["d"])
        solved = [] if r0.status == "empty" else _solved(r0)
        for i, a in enumerate(asg if solved else []):
            if decide(assignment_system({**S, "eqs": solved}, tr, a), S["d"]).status != "empty":
                still.append(i)
    return {"table": table, "key": key, "basis": basis, "d": S["d"], "assignments": len(asg), "nodes": nodes, "open": still}


class _Serial:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @staticmethod
    def imap_unordered(fn, todo, chunksize=1):
        return map(fn, todo)


def torus_search(table, jobs=1, classes=None, log=None):
    """every surviving class decided: [{"table", "key", "basis", "d", "assignments", "nodes", "open": [indices]}]."""
    todo = [(table, k, b) for k, b in (classes or surviving(table))]
    out = []
    with multiprocessing.Pool(jobs, maxtasksperchild=4) if jobs > 1 else _Serial() as pool:
        for r in pool.imap_unordered(_decide_class, todo, chunksize=1):
            out.append(r)
            if log:
                log(f"  {r['table']} d={r['d']} assignments={r['assignments']} open={r['open']}")
    return sorted(out, key=lambda r: r["key"])


def _summary(rs):
    return {"classes": len(rs), "assignments": sum(r["assignments"] for r in rs),
            "list": sorted([r["table"], r["d"], r["assignments"], len(r["open"])] for r in rs)}


def u1cubed(jobs=1, log=None):
    r = _summary(torus_search("e198", jobs, log=log))
    return {**r, "ok": r["assignments"] == 0}


def _the_open_case(rs):
    op = [(r, i) for r in rs for i in r["open"]]
    if len(op) != 1:
        raise ArithmeticError(f"{len(op)} open assignments")
    return op[0]


def _gauge(S, E):
    """the torus normalizations of a system E: the one that is not empty and its point."""
    d, sols = S["d"], []
    for combo, g in flag_gauge(S["weights"], S["charged"]):
        r = decide(ideals.substitute_values(E, g) + _values(g), d)
        if r.status != "empty":
            sols.append((combo, r))
    if len(sols) != 1 or sols[0][1].status != "point":
        raise ArithmeticError([(c, r.status) for c, r in sols])
    pt = ideals.point_of(sols[0][1], d)
    assert all(ideals.evaluate(p, pt) == 0 for p in E)
    return sols[0][0], pt


def e369(jobs=1, log=None):
    rs = torus_search("e369", jobs, log=log)
    r, i = _the_open_case(rs)
    S, asg, tr, _ = base_system(r["table"], r["basis"])
    combo, pt = _gauge(S, assignment_system(S, tr, asg[i]))
    return {**_summary(rs), "normalized": combo, "point": [str(x) for x in pt], "ok": True}


# ------------------------------------------------------------------------------------------------ No. 368: b
def one_orbit(table, basis, assignment):
    """The solutions of one assignment form one orbit of the centralizer of s in the automorphism group of U.

    The two roots +-alpha of U_1 of s-charge 0 generate an SL2.  A coordinate l_- of weight -alpha and its images l_0, l_+
    under the raising operator (functionals on the cut space) form an adjoint triple.  The system fixes its invariant
    quadratic form to a constant that is a non-zero square, so every solution is conjugate under SL2 to one with
    l_- = l_+ = 0 and l_0 = a fixed root (the Weyl element changes the sign).  Then the torus of h normalizes the rest."""
    M = cutspace.model(TABLES[table][0])
    V = M.V
    S, asg, tr, _ = base_system(table, basis)
    d, E = S["d"], assignment_system(S, tr, asg[assignment])
    zero = tuple(F(0) for _ in S["charges"][0])
    neutral = [(w, v) for (w, v), c in zip(M.U1, S["charges"]) if c == zero and any(w)]
    assert len(neutral) == 2                                # one pair of roots
    (_, e), (w2, f) = neutral
    h = V.prod(e, 0, f)
    c = weight2.span_coords([e], V.prod(h, 0, e))[0]
    f = {k: 2 * v / c for k, v in f.items()}                # now (e, h, f) is an sl2-triple
    h = V.prod(e, 0, f)
    W = [v for _, v in S["vectors"]]
    B = weight2.Basis(W)

    def functional(l, x):                                   # v -> l(x_(0) v)
        out = []
        for w in W:
            im = V.prod(x, 0, w)
            out.append(sum((a * b for a, b in zip(B.coords(im), l) if b), F(0)) if im else F(0))
        return out
    r = decide(E, d)
    assert r.status == "open"
    for i in (i for i, (w, _) in enumerate(S["vectors"]) if tuple(w) == tuple(w2)):
        lm = [F(int(j == i)) for j in range(d)]
        l0 = functional(lm, f)
        lp = functional(l0, f)
        if not any(l0) or not any(lp) or any(functional(lp, f)) or any(functional(lm, e)):
            continue                                        # not the adjoint representation
        form = _clean(_quadratic(l0, l0, F(1), lm, lp, F(-2)))
        assert _invariant(form, lm, l0, lp, functional, e, f)
        const = _constant_mod(ideals_apply(form, r.subst), r.rows)
        if const:
            break
    else:
        raise ArithmeticError("no adjoint triple with a constant form")
    lin = lambda l, c: {**{(i,): x for i, x in enumerate(l) if x}, **({(): -c} if c else {})}                    # noqa: E731
    E2 = E + [lin(lm, F(0)), lin(lp, F(0)), lin(l0, _sqrt(const))]
    combo, pt = _gauge(S, E2)
    return {"form": str(const), "normalized": combo, "point": [str(x) for x in pt]}, \
        weight2.add(*[(x, v) for x, v in zip(pt, W) if x])


def _invariant(form, lm, l0, lp, functional, e, f):
    """l_0^2 - 2 l_- l_+ is annihilated by the derivations of e and f."""
    for x in (e, f):
        a, b, c = functional(lm, x), functional(l0, x), functional(lp, x)
        t = _quadratic(b, l0, F(2), a, lp, F(-2))
        for m, y in _quadratic(lm, c, F(-2), lm, lm, F(0)).items():
            t[m] = t.get(m, F(0)) + y
        if _clean(t):
            return False
    return bool(form)


def _quadratic(a, b, x, c, d, y):
    """x a b + y c d for linear forms a, b, c, d."""
    p = {}
    for u, v, s in ((a, b, x), (c, d, y)):
        for i, ui in enumerate(u):
            for j, vj in enumerate(v):
                if s and ui and vj:
                    m = (min(i, j), max(i, j))
                    p[m] = p.get(m, F(0)) + s * ui * vj
    return p


def ideals_apply(p, subst):
    for k, e in subst.items():
        p = ideals.substitute(p, k, e)
    return p


def _constant_mod(p, rows):
    """the constant c with p - c in the span of rows, or None."""
    mons = sorted({m for q in list(rows) + [p] for m in q if m}, key=lambda m: (-len(m), m)) + [()]
    R, rk = flint.fmpq_mat(len(rows), len(mons), [weight2._fq(q.get(m, 0)) for q in rows for m in mons]).rref()
    v = [F(p.get(m, 0)) for m in mons]
    for i in range(rk):
        j = next(j for j in range(len(mons)) if R[i, j] != 0)
        if v[j]:
            c = v[j]
            v = [a - c * weight2._tf(R[i, k]) for k, a in enumerate(v)]
    return v[-1] if not any(v[:-1]) else None


def _sqrt(x):
    n, d = isqrt(x.numerator), isqrt(x.denominator)
    assert n * n == x.numerator and d * d == x.denominator
    return F(n, d)


def _b373(jobs=1, log=None):
    rs = torus_search("b368", jobs, log=log)
    r, i = _the_open_case(rs)
    out, b = one_orbit("b368", r["basis"], i)
    return {**_summary(rs), **out, "ok": True}, r["basis"], b


def b368(jobs=1, log=None):
    return _b373(jobs, log)[0]


# ------------------------------------------------------------------------------------------------ No. 368: a
def joint_spectrum(n, level):
    """the joint spectrum of (a_(1), b_(1)) on U_level (level 1 or 2)."""
    c, out = data.candidate(n), Counter()
    for i, R in enumerate(spectra.multiplicity_spaces(c["atlas_id"])):
        for w, m in R.items():
            k = level - sum(w) - F(c["h"][i])
            if k >= 0 and k.denominator == 1 and c["characters"][i][int(k)]:
                out[w] += m * c["characters"][i][int(k)]
    return out


def _kernel(V, vs, ops):
    """the subspace of the span of vs killed by the operators."""
    rows = []
    for op in ops:
        im = [op(v) for v in vs]
        for k in {k for x in im for k in x}:
            rows.append({j: x[k] for j, x in enumerate(im) if k in x})
    return [weight2.add(*[(x, v) for x, v in zip(z, vs) if x]) for z in weight2.kernel(rows, len(vs))]


def _collect(terms):
    """[(monomial, state)] -> one polynomial per coordinate of the states."""
    p = {}
    for m, x in terms:
        for k, c in x.items():
            q = p.setdefault(k, {})
            q[m] = q.get(m, F(0)) + c
    return [q for q in map(_clean, p.values()) if q]


def _virasoro_equations(V, W):
    """x_(1) x = 2 x for x in the span of W."""
    n = range(len(W))
    return _collect([((min(i, j), max(i, j)), V.prod(W[i], 1, W[j])) for i in n for j in n]
                    + [((i,), {k: -2 * c for k, c in W[i].items()}) for i in n])


def _polynomial_equations(V, W, vs, roots):
    """prod (x_(1) - r) v = 0 for v in vs, one or two roots r."""
    out = []
    for v in vs:
        first = [V.prod(x, 1, v) for x in W]
        if len(roots) == 1:
            t = [((i,), y) for i, y in enumerate(first)] + [((), {k: -roots[0] * c for k, c in v.items()})]
        else:
            s, p = sum(roots), roots[0] * roots[1]
            t = [((i,), {k: -s * c for k, c in y.items()}) for i, y in enumerate(first)]
            t += [((min(i, j), max(i, j)), V.prod(x, 1, y)) for i, y in enumerate(first) if y for j, x in enumerate(W)]
            t.append(((), {k: p * c for k, c in v.items()}))
        out += _collect(t)
    return out


def _trace_equations(V, W, basis, values):
    """tr x_(1) and tr x_(1)^2 on the span of basis (invariant), with the given eigenvalues."""
    B, n, d = weight2.Basis(basis), len(basis), len(W)
    A = []
    for x in W:
        a = {}
        for col, u in enumerate(basis):
            im = V.prod(x, 1, u)
            for row, c in enumerate(B.coords(im) if im else ()):
                if c:
                    a[row, col] = c
        A.append(a)
    t1 = {(i,): sum((a.get((k, k), F(0)) for k in range(n)), F(0)) for i, a in enumerate(A)}
    t2 = {(i, j): sum((c * A[j].get((q, p), F(0)) for (p, q), c in A[i].items()), F(0)) * (1 if i == j else 2)
          for i in range(d) for j in range(i, d)}
    return [ideals.add_constant(_clean(t1), -sum(values)), ideals.add_constant(_clean(t2), -sum(v * v for v in values))]


def a_system(basis, b):
    """the quasi-primary part of Com_U(b)_2 and the conditions on a: (weights under the torus of b, equations)."""
    M = cutspace.model("g2a4")
    V, A = M.V, M.A
    T = tori.torus("g2a4", basis)
    charge = lambda w: tuple(sum(F(w[i]) * A.gram[i][j] * t[j] for i in range(M.n) for j in range(M.n)) for t in T.basis)   # noqa: E731
    parts = {}
    for i, (w, x) in enumerate(M.U1):
        parts.setdefault(charge(w), []).append(V.prod(x, -2, V.vacuum()))
        for v, y in M.U1[i:]:
            parts.setdefault(charge(tuple(p + q for p, q in zip(w, v))), []).append(V.prod(x, -1, y))
    U2 = {c: cutspace._independent([p for p in ps if p]) for c, ps in parts.items()}
    W = [(c, v) for c, vs in sorted(U2.items())
         for v in _kernel(V, vs, [lambda v: V.prod(b, 0, v), lambda v: V.prod(M.omega, 2, v)])]
    wt, W = [c for c, _ in W], [v for _, v in W]
    d = len(W)
    form = {(i, j): V.vac(V.prod(W[i], 3, W[j])) * (1 if i == j else 2) for i in range(d) for j in range(i, d)}
    eqs = _virasoro_equations(V, W) + [ideals.add_constant(_clean(form), F(-243, 275))]
    levels = {1: {(): [v for _, v in M.U1]}, 2: U2}
    dims = {}
    for level, graded in levels.items():
        by = {}
        for (x, y), m in joint_spectrum(368, level).items():
            by.setdefault(y, {})[x] = m
        dims[level] = (sum(map(len, graded.values())), sum(sum(v.values()) for v in by.values()))
        assert dims[level][0] == dims[level][1]
        for beta, sa in sorted(by.items()):
            low = level == 2 and max(sa) < 1 and beta > 0       # then a_(2) lowers the a-weight below 0
            if not (level == 1 or len(sa) <= 2 or low):
                continue
            E = [v for vs in graded.values()
                 for v in _kernel(V, vs, [lambda v: weight2.add((F(1), V.prod(b, 1, v)), (-beta, v))])]
            assert len(E) == sum(sa.values())
            if len(sa) <= 2:
                eqs += _polynomial_equations(V, W, E, sorted(sa))
            if level == 1:
                eqs += _trace_equations(V, W, E, [x for x, m in sa.items() for _ in range(m)])
            if low:
                for v in E:
                    eqs += _collect([((i,), V.prod(x, 2, v)) for i, x in enumerate(W)])
    return wt, cutspace._reduced([q for q in eqs if q]), {"dims": dims, "unknowns": d}


def _with_squares(polys, d, log=None):
    """ideals.decide in degree 3, then 4, adding the linear form l whenever a multiple of l^2, l = x_i + c, is a row: the
    solution set does not change."""
    deg = 3
    while True:
        r = ideals.decide(polys, d, max_degree=deg, max_columns=5000, groebner_fallback=False)
        sq = []
        for p in r.rows or []:
            v = {i for m in p for i in m}
            if len(v) == 1:
                (i,) = v
                a, x, c = p.get((i, i), F(0)), p.get((i,), F(0)), p.get((), F(0))
                if a and x * x == 4 * a * c:
                    sq.append(_clean({(i,): F(1), (): x / (2 * a)}))
        if log:
            log(f"  degree {deg}: {r.status}, {len(r.subst)} determined, {len(r.rows or [])} left, {len(sq)} squares")
        if r.status != "open" or not r.rows or (not sq and deg == 4):
            return r
        deg = 3 if sq else 4
        polys = _solved(r) + sq


def _index(wt, small, large):
    """the index of the lattice spanned by the weights `small` in that spanned by `large` (rank 2)."""
    D = 1
    for w in wt:
        for x in w:
            D = D * x.denominator // flint.fmpz(D).gcd(x.denominator)

    def det(ix):
        H = flint.fmpz_mat([[int(int(D) * x) for x in wt[k]] for k in ix]).hnf()
        return int(H[0, 0] * H[1, 1])
    q = F(det(small), det(large))
    assert q.denominator == 1
    return int(q)


def a_step(basis, b, log=None):
    """a is unique up to the torus t fixing b.  V_1 = 0, so no subtorus of t fixes a: the weights of its non-zero coordinates
    span the dual of t, and the gauge cases of full rank cover every solution."""
    wt, E, info = a_system(basis, b)
    d = len(wt)
    r0 = ideals.propagate(E, d)
    base = _solved(r0)
    charged = [i for i, w in enumerate(wt) if any(w)]
    cases, open_ = flag_gauge(wt, charged), []
    for combo, g in cases:
        r = ideals.decide(ideals.substitute_values(base, g) + _values(g), d, max_degree=3, max_columns=1500, groebner_fallback=False)
        if r.status != "empty":
            open_.append((combo, r))
    if log:
        log(f"  {len(cases)} normalizations, not empty by propagation: {[c for c, _ in open_]}")
    left = []
    for combo, r in open_:
        r = _with_squares(_solved(r), d, log)
        if r.status != "empty":
            left.append((combo, r))
    if len(left) != 1:
        raise ArithmeticError(f"{len(left)} normalizations left")
    combo, r = left[0]
    # one free coordinate x_f with x_f^2 = q; every other coordinate is constant or a multiple of x_f
    (row,), (f,) = r.rows, [k for k in range(d) if k not in r.subst]
    assert set(row) == {(f, f), ()}
    const = [k for k, e in r.subst.items() if set(e) == {()} and any(wt[k])]
    mult = [f] + [k for k, e in r.subst.items() if set(e) == {(f,)}]
    assert all(set(e) in (set(), {()}, {(f,)}) for e in r.subst.values()) and all(any(wt[k]) for k in mult)
    # the character of the weight lattice that is 1 on `const` and -1 on `mult` exchanges the two solutions
    index = _index(wt, const, const + mult)
    twice = _index(wt, const, const + [k for k in const])
    diff = all(_index(wt, const, const + [k]) == 2 for k in mult)
    return {**info, "normalizations": len(cases), "left_after_propagation": len(open_), "normalized": combo,
            "square": str(-row[()] / row[f, f]), "solutions": 2, "ok": index == 2 and twice == 1 and diff}


def a368(jobs=1, log=None):
    _, basis, b = _b373(jobs)
    out = a_step(basis, b, log)
    return {**out, "dims": {str(k): v[0] for k, v in out["dims"].items()}}


# ------------------------------------------------------------------------------------------------ No. 198, A2,1 + A1,12
def _chevalley(M):
    """(e_i, f_i) of the two A2 and of the long A2 of G2 in the commutant A2 + A2 + G2 of the A2 of V_1 (six pairs)."""
    V, byw = M.V, {w: v for w, v in M.gens if any(w)}
    simple = [tuple(map(F, w)) for w in ((1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0), (0, 0, 0, 1, 0, 0),
                                        (0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 3, 1))]
    e, f = [byw[w] for w in simple], []
    for w, x in zip(simple, e):
        y = byw[tuple(-t for t in w)]
        c = weight2.span_coords([x], V.prod(V.prod(x, 0, y), 0, x))[0]
        f.append({k: 2 * v / c for k, v in y.items()})
    return e, f


def _automorphism(M, pairs):
    """the automorphism of A2 + A2 + G2 with the given values on generators, as the images of M.gens (checked)."""
    V, gens = M.V, [v for _, v in M.gens]
    B, n = weight2.Basis(gens), len(gens)
    X, Y, todo = [], [], list(pairs)
    while todo:
        x, y = todo.pop()
        if x and flint.fmpq_mat([[weight2._fq(t) for t in r] for r in X + [B.coords(x)]]).rank() > len(X):
            X.append(B.coords(x))
            Y.append(B.coords(y))
            todo += [(V.prod(x, 0, p), V.prod(y, 0, q)) for p, q in pairs]
    assert len(X) == n
    mat = lambda R: flint.fmpq_mat([[weight2._fq(t) for t in r] for r in R])                                    # noqa: E731
    T = mat(X).inv() * mat(Y)
    img = [weight2.add(*[(weight2._tf(T[i, j]), gens[j]) for j in range(n) if T[i, j] != 0]) for i in range(n)]
    app = lambda x: weight2.add(*[(a, img[i]) for i, a in enumerate(B.coords(x)) if a]) if x else {}            # noqa: E731
    assert all(app(V.prod(gens[i], 0, gens[j])) == V.prod(img[i], 0, img[j]) for i in range(n) for j in range(i))
    return img


def a112(jobs=1, log=None):
    M = cutspace.model("u1cubed")
    V, gens = M.V, [v for _, v in M.gens]
    e, f = _chevalley(M)
    h = [V.prod(x, 0, y) for x, y in zip(e, f)]
    comb = lambda xs, c: weight2.add(*[(F(c), x) for x in xs])                                                  # noqa: E731
    sl2 = comb(e, 1), comb(h, 2), comb(f, 2)                # principal in each A2: index 4 + 4 + 4
    index = V.vac(V.prod(sl2[1], 1, sl2[1])) / 2
    neutral = lambda x: V.prod(sl2[1], 0, x) == {}                                                             # noqa: E731
    states = [x for x in [V.prod(x, -2, V.vacuum()) for x in gens]
              + [V.prod(x, -1, y) for i, x in enumerate(gens) for y in gens[i:]] if x]
    D = _kernel(V, cutspace._independent([x for x in states if neutral(x)]),
                [lambda v, x=x, n=n: V.prod(x, n, v) for x in sl2 for n in (0, 1)] + [lambda v: V.prod(M.omega, 2, v)])
    d = len(D)
    # highest-weight vectors of the sl2 in the A2-invariant and the charged part of U_1
    inner = {w for w, _ in M.gens}
    hw = lambda vs, m: _kernel(V, vs, [lambda v: V.prod(sl2[0], 0, v),                                         # noqa: E731
                                       lambda v: weight2.add((F(1), V.prod(sl2[1], 0, v)), (F(-m), v))])
    N = {m: hw(gens, m) for m in (0, 2, 4)}
    C = {m: hw([v for w, v in M.U1 if w not in inner], m) for m in (0, 2, 4)}
    mult = {"neutral": [len(N[m]) for m in (0, 2, 4)], "charged": [len(C[m]) for m in (0, 2, 4)]}
    assert mult == {"neutral": [0, 5, 3], "charged": [6, 6, 6]}
    # e_(1) is one scalar on each charged type (they occur once in (3, .) and once in the dual); the spectrum 0^11, (1/8)^64,
    # (1/2)^14, (2/3)^3 without the zeros of V_1 is distributed over 6 V0 + 6 V2 + 6 V4 (charged) and 4 V2 + 3 V4 (neutral)
    spec = Counter(spectra.forms(198)["spectrum"])
    spec[F(0)] -= 11
    spec = +spec
    vals = sorted(spec)
    splits = []
    for c in itertools.product(vals, repeat=3):
        rest = Counter(spec)
        for v, k in zip(c, (6, 18, 30)):
            rest[v] -= k
        if min(rest.values()) < 0:
            continue
        for four in itertools.combinations_with_replacement(vals, 3):
            r2 = Counter(rest)
            for v in four:
                r2[v] -= 5
            if min(r2.values()) >= 0 and all(x % 3 == 0 for x in r2.values()):
                splits.append((c, four, [v for v in vals for _ in range(r2[v] // 3)]))
    q = spectra.forms(198)["forms"]
    base = _virasoro_equations(V, D)
    for om, c in zip(M.sug, q):
        base.append(ideals.add_constant(_clean({(i,): V.vac(V.prod(x, 3, om)) for i, x in enumerate(D)}), -c))
    base = cutspace._reduced(base)
    found = []
    for c, four, two in splits:
        E = list(base)
        for v, m in zip(c, (0, 2, 4)):
            E += _polynomial_equations(V, D, C[m], [v])
        E += _trace_equations(V, D, N[4], four) + _trace_equations(V, D, N[2], two + [F(0)])
        if len(set(four)) <= 2:
            E += _polynomial_equations(V, D, N[4], sorted(set(four)))
        E = [p for p in E if p]
        r = decide(E, d)
        if r.status != "empty":
            found.append(((c, four, two), E, r))
    if len(found) != 1:
        raise ArithmeticError(f"{len(found)} distributions of the spectrum left")
    split, E, r = found[0]
    G, _ = ideals.groebner(_solved(r), d, prime=None)
    points = ideals.trace_form_rank(G, d)[1]
    # sigma: the diagram automorphism of the extended diagram of E6 that fixes the A2 of V_1; tau: in G2, the outer automorphism
    # of its long A2; rho: the centre of that A2, of order 3
    byw = {w: v for w, v in M.gens if any(w)}
    v1, v2 = byw[tuple(map(F, (0, 0, 0, 0, 1, 1)))], byw[tuple(map(F, (0, 0, 0, 0, 2, 1)))]     # highest weights of 3, 3*
    if not V.prod(f[4], 0, v1):
        v1, v2 = v2, v1
    k1 = weight2.span_coords([v2], V.prod(v1, 0, V.prod(f[4], 0, v1)))[0]
    k2 = weight2.span_coords([v1], V.prod(v2, 0, V.prod(f[5], 0, v2)))[0]
    assert k1 == -k2                                        # then v1 -> -v2, v2 -> -v1 extends
    minus = lambda x: {k: -c for k, c in x.items()}                                                            # noqa: E731
    perm = lambda p: [(x[i], x[j]) for x in (e, f) for i, j in enumerate(p)]                                   # noqa: E731
    sigma = _automorphism(M, perm([2, 3, 0, 1, 4, 5]) + [(v1, v1), (v2, v2)])
    tau = _automorphism(M, perm([0, 1, 2, 3, 5, 4]) + [(v1, minus(v2)), (v2, minus(v1))])
    sq = lambda g: [V.prod(x, -2, V.vacuum()) for x in g] + [V.prod(g[i], -1, g[j]) for i in range(30) for j in range(i, 30)]    # noqa: E731
    source = sq(gens)
    lift = [weight2.span_coords(source, x) for x in D]

    def matrix(g):
        im = sq(g)
        rows = [weight2.span_coords(D, weight2.add(*[(a, y) for a, y in zip(z, im) if a])) for z in lift]
        return [[rows[j][i] for j in range(d)] for i in range(d)]                                              # x -> T x
    grade = [{int(M.weight(b)[4]) % 3 for b, _ in x} for x in D]
    assert all(len(g) == 1 for g in grade)
    Ts, Tt = matrix(sigma), matrix(tau)
    mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(d)) for j in range(d)] for i in range(d)]        # noqa: E731
    moved = {}
    for name, T in (("sigma", Ts), ("tau", Tt), ("sigma tau", mul(Ts, Tt))):
        fix = [_clean({(i,): T[j][i] - (i == j) for i in range(d)}) for j in range(d)]
        moved[name] = decide(E + [p for p in fix if p], d).status == "empty"
    moved["rho"] = decide(E + [{(i,): F(1)} for i in range(d) if grade[i] != {0}], d).status == "empty"
    # the group: tau inverts rho, sigma commutes with both and is an involution, so every element other than 1 has a power
    # conjugate to one of rho, tau, sigma, sigma tau
    one = [[F(int(i == j)) for j in range(d)] for i in range(d)]
    g = [next(iter(x)) for x in grade]
    ok = (mul(Ts, Ts) == one and mul(Tt, Tt) == one and mul(Ts, Tt) == mul(Tt, Ts)
          and all(not Ts[i][j] or g[i] == g[j] for i in range(d) for j in range(d))
          and all(not Tt[i][j] or (g[i] + g[j]) % 3 == 0 for i in range(d) for j in range(d)))
    return {"index": str(index), "unknowns": d, "multiplicities": mult, "distributions": len(splits),
            "distribution": [[str(x) for x in t] for t in split], "solutions": points, "moved": moved, "group": 12,
            "ok": bool(ok and index == 12 and points == 12 and all(moved.values()))}


# ------------------------------------------------------------------------------------------------ driver
RUNS = {"u1cubed": u1cubed, "a112": a112, "b368": b368, "a368": a368, "e369": e369}
OF = {198: ("u1cubed", "a112"), 368: ("b368", "a368"), 369: ("e369",)}


def run(name, jobs=1, log=None):
    return json.loads(json.dumps(RUNS[name](jobs, log)))


def record(name):
    with open(RECORD) as f:
        return json.load(f)[name]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m voaclass.classify.searches")
    p.add_argument("names", nargs="*", help=" ".join(RUNS))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--ship", action="store_true")
    a = p.parse_args(argv)
    bad = 0
    for name in a.names or RUNS:
        t = time.time()
        r = run(name, a.jobs, lambda s: print(s, flush=True))
        if a.ship:
            full = {}
            if os.path.exists(RECORD):
                with open(RECORD) as f:
                    full = json.load(f)
            full[name] = r
            with open(RECORD, "w") as f:
                json.dump(full, f, indent=1, sort_keys=True)
                f.write("\n")
        same = r == record(name)
        bad += not (same and r["ok"])
        print(name, "ok" if r["ok"] else "FAILED", "equal to the record" if same else "DIFFERENT", f"{time.time() - t:.0f} s", flush=True)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
