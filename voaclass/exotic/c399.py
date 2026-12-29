"""
No. 399 (Part III, Section "No. 399: a twisted Haagerup centre inside V_{D7+Zg}"): U = <h, Y> inside V_Lambda, Lambda = D7 + Z g
((g, g) = 4, det 9), h = A1,4 + A1,3 + A1,1 (Dynkin indices 4, 3, 1), K = Q(sqrt -39).  Data: data/exotic/399/construction.json.

    verify(mode="mock") -> {"candidate": 399, "statements": [...], "seconds": ...}
    python -m voaclass.exotic.c399 [--mode mock|smoke|full]

Light stages: lattice, construction, unitarity, virasoro, singular (Step 4), moment, polar, category.  Heavy: certificate
(Step 1), bound, certificate_extra, tops (Proposition ex399-tops: record tops.json; full run 10 min, 1.6 GB).
The polar stage also serves No. 400.
"""
import argparse
import functools
import math
import sys
import time
from fractions import Fraction as F

from . import certificate, glued, singular, stage
from .c163 import _how, _ok, _st

CANDIDATE = 399
ATLAS = "B12-00281"
DIM_U = [1, 9, 144, 1007, 6157, 29878]
P0 = 2097133
TYPES_Y = sorted([(0, 0, 0), (0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 2, 1), (2, 1, 1), (2, 2, 0), (3, 1, 0), (4, 3, 1)])
TOPS = ["0", "2/9", "5/13", "6/13", "7/13", "5/9", "8/13", "11/13", "8/9", "1", "15/13", "11/9"]


@functools.lru_cache(maxsize=None)
def construction():
    return glued.Construction(CANDIDATE)


def stage_lattice(_):
    """Lambda = D7 + Zg: det 9, cyclic discriminant group, the lowest weights of the cosets, (V_Lambda)_1; the subgroup of order 3
    is isotropic, and Lambda + its cosets of order 3 is even unimodular of rank 8 (so E8, Lambda of index 3); the coroots of h."""
    C = construction()
    G = C.G
    det, gen, nrm = glued.discriminant_group(G)
    mins = {str(k): str(glued.coset_minimum(G, [k * x for x in gen])) for k in range(1, 5)}
    _, dims = glued.vertex_dims(G, 2)
    q = {str(k): str((k * k * nrm / 2) % 1) for k in range(1, 9)}
    # the overlattice Lambda + Z (3 gen): Gram matrix in a basis (HNF of the generators), determinant and parity
    import flint
    den = 1
    for x in gen:
        den = math.lcm(den, x.denominator)
    rows = [[den * int(i == j) for j in range(C.r)] for i in range(C.r)] + [[int(3 * x * den) for x in gen]]
    H = flint.fmpz_mat(rows).hnf()
    basis = [[F(int(H[i, j]), den) for j in range(C.r)] for i in range(H.nrows()) if any(H[i, j] for j in range(C.r))]
    GO = [[C.ip(a, b) for b in basis] for a in basis]
    integral = all(x.denominator == 1 for row in GO for x in row)
    even = integral and all(GO[i][i] % 2 == 0 for i in range(len(GO)))
    detO = flint.fmpq_mat(len(GO), len(GO), [glued._fq(x) for row in GO for x in row]).det()
    return {"det": det, "cyclic": gen is not None, "q": q, "coset_lowest_weights": mins, "dim_V1": dims[1],
            "overlattice_rank": len(basis), "overlattice_even": even, "overlattice_det": str(detO),
            "coroot_norms": [str(C.ip(c, c)) for c in C.forms], "coroots_integral": all(x.denominator == 1 for c in C.forms for x in c)}


def stage_construction(_):
    C = construction()
    rec = C.check_y()
    # the stored weights of the highest-weight vectors are their h-weights (Dynkin labels)
    ok = all(all(C.hweight(k) == w for k in v.co) for w, v in C.Y_hw())
    rec["hw_types"] = sorted([tuple(int(x) for x in w) for w, _ in C.Y_hw()])
    rec["hw_weights_verified"] = ok
    return rec


def stage_unitarity(_):
    return construction().unitarity()


def stage_virasoro(_):
    """As for No. 163, and the invariants omega', u of the frame: u o u = 25935/8 omega' + u, (u, u) = 5187/2, the idempotents of
    span(omega', u) and their central charges."""
    C = construction()
    rec = C.virasoro()
    fr = [C._vec(f) for f in C.data["virasoro"]["frame"]]
    om_c, u = fr[3], fr[4]
    A = C.A
    uu = A.prod(u, 1, u)
    rel = (uu - om_c.scale(F(25935, 8)) - u).iszero()
    nu = A.vacuum(A.prod(u, 3, u))
    oo = A.vacuum(A.prod(om_c, 3, om_c))
    rec["u_relations"] = {"u o u = 25935/8 omega' + u": rel, "(u, u)": [str(x) for x in nu], "(omega', omega')": [str(x) for x in oo],
                          "c'": str(2 * oo[0])}
    # e = a omega' + b u idempotent: e o e = 2e  <=>  2a^2 + (25935/8) b^2 = 2a, 4ab + b^2 = 2b; with b != 0: b = 2 - 4a, then a
    # solves 2a^2 + (25935/8)(2 - 4a)^2 = 2a.  c = 2 (e, e) = 2 (a^2 (omega', omega') + b^2 (u, u)).
    import sympy as sp
    a = sp.Symbol("a")
    sols = sp.solve(2 * a ** 2 + sp.Rational(25935, 8) * (2 - 4 * a) ** 2 - 2 * a, a)
    cs = [sp.nsimplify(sp.simplify(2 * (s ** 2 * sp.Rational(str(oo[0])) + (2 - 4 * s) ** 2 * sp.Rational(str(nu[0]))))) for s in sols]
    target = {sp.simplify(sp.Rational(8, 5) * (1 + sg / (4 * sp.sqrt(1621)))) for sg in (1, -1)}
    rec["idempotent_central_charges"] = [str(c) for c in cs]
    rec["idempotents_match"] = {sp.simplify(c) for c in cs} == target or all(any(sp.simplify(c - t) == 0 for t in target) for c in cs)
    return rec


def stage_moment(_):
    C = construction()
    psi = [F(x) for x in C.data["moment"]["psi"]]
    return glued.moment_certificate(C.G, DIM_U[:5], [0, 1, 2], [0, 3, 4], F(2, 13), [F(1, 10), F(1, 9)], psi, N=60)


def stage_polar(params):
    """Lemma ex-line for B12-00281 at c = 8 (also used by No. 400): the weight-0 functions with lower bounds the smallest positive
    representatives of the spins (1 for the two objects of spin 0 other than the unit), certified (voaclass.exotic.vvspace, ball
    arithmetic): dim <= 2 with the constant terms of the vacuum row and of the row of spin 2/13 (object 1) chosen.  The balls for
    the chosen values (1, 0) and (0, 1) (conditional: they enclose an element with these values if there is one), their radii (all
    rows, all levels < N), every stored coefficient of No. 399 the only integer in ball(1, 0) and of No. 400 the only integer in
    ball(1, 0) + ball(0, 1), and the currents 9, 22 (vvspace.line).  The vacuum row and the polar terms of the (0, 1) balls are
    kept for information."""
    from ..vvmf import certify
    from . import vvspace
    h = glued.lowest_weight_bounds(ATLAS)
    sp = vvspace.space(ATLAS, 8, h, [0, 1], N=params.get("N", 20), prec=params.get("prec", 256))
    rec = {"source": "computed", "h": [str(x) for x in h], "certified": sp["public"], "dim": 2 if sp["certified"] else None}
    if sp["certified"]:
        ln, _, B01 = vvspace.line(sp, 1, 399, 400)
        rec.update(ln)
        rec.update({"B01_vacuum": [None if x is None else str(x) for x in (vvspace.integer_of(B01[(0, t)]) for t in range(4))],
                    "B01_q1_excludes_0": bool(certify.excludes(B01[(0, 1)], 0)),
                    "B01_polar": [str(vvspace.integer_of(B01[(i, 0)])) for i in range(12)]})
    return rec


def stage_category(_):
    s2 = {k: F(k * k, 9 * k * k + 4) for k in range(1, 50)}
    xi = (F(9, 2), F(3, 2))                                 # (9 + 3 sqrt13)/2 solves x^2 = 9x + 9

    def qmul(x, y):
        return (x[0] * y[0] + 13 * x[1] * y[1], x[0] * y[1] + x[1] * y[0])
    xi_ok = qmul(xi, xi) == (9 * xi[0] + 9, 9 * xi[1])
    dN = (1 + xi[0], xi[1])
    a = (1 + dN[0], dN[1])
    dimC = tuple(9 * x for x in qmul(a, a))
    from flint import arb
    from .. import data
    n, hits = glued.datum_search(lambda: arb(dimC[0].numerator) / dimC[0].denominator
                                 + arb(dimC[1].numerator) / dimC[1].denominator * arb(13).sqrt())
    spins = {}
    for hit in hits:
        dd = data.datum_rank12(hit["atlas_id"])
        ds = data.quantum_dimensions(dd, 128)
        t = arb(a[0].numerator) / a[0].denominator + arb(a[1].numerator) / a[1].denominator * arb(13).sqrt()
        spins[hit["atlas_id"]] = sorted({dd["spins"][i] for i in range(dd["rank"]) if ds[i].overlaps(t)})
    return {"sigma2_k1": str(s2[1]), "sigma2_k_ge_2_min": str(min(s2[k] for k in range(2, 50))),
            "sigma2_k_ge_2_below_1_9": all(s2[k] < F(1, 9) for k in range(2, 50)), "dim_Xi_equation": xi_ok,
            "d_N": [str(x) for x in dN], "dim_Rep_U": [str(x) for x in dimC], "n_data": n, "hits": [x["atlas_id"] for x in hits],
            "spins_of_objects_of_dimension_1_plus_d_N": spins}


# ------------------------------------------------------------------------------------------------ heavy stages
def _letters():
    C = construction()
    return [({k: tuple(int(x) for x in co) for k, co in v.co.items()}, g)
            for v, g in [(x, 1) for x in C.h()] + [(y, 2) for y in C.Y_reduced()]]


def engine(wmax):
    C = construction()
    return certificate.Engine(C.G, C.K, _letters(), wmax, forms=C.forms)


def _certificate_primes(params):
    """The full parameters of the certificate: the 62-bit primes needed for the bound B of the shipped bound record (prod p > 2B)."""
    if params.get("primes") is not None:
        return params
    b = stage.Stage(CANDIDATE, "bound", None).shipped()["log10_B"]
    return dict(params, primes=certificate.primes_needed(b, construction().K)[0])


# the extra source x0 = n_(1) (y_a (0) y_b) of R_2 (indices in the integral basis of h-perp and the reduced basis of Y): R_2 of
# h-perp alone is one short in the torus-neutral block at weight 2; x0 completes it (stage extra_source)
X0_SPEC = {"n": 21, "word": [["Y", 55, 0], ["Y", 36, -1]]}   # the smallest |x0|_1 (9.76e10) among the words y_(0) y'
EXTRA_PRIMES_21 = []   # none: the primes of the certificate exceed 2B (stage certificate_extra: record 'not needed')
BOUND_STATED = 106.96  # the paper's B (log10, rounded up): the record bound.json, 10^106.952


def stage_extra_source(_):
    """At p0: R_2 (raising words on h-perp) in the torus-neutral block of weight 2 with and without x0 (light)."""
    return glued.extra_source_ranks(construction(), engine(2), X0_SPEC, P0, (921358,))


def check_extra_source(rec):
    glued.check_extra_source(rec)


def stage_bound(params):
    """The a priori bound B of Proposition ex-strong (glued.run_bound: sources h-perp and x0; letters zeta y_(1), x_(0))."""
    return glued.run_bound(construction(), params, X0_SPEC)


def check_bound(rec):
    glued.check_bound(construction(), rec, X0_SPEC)


def compare_bound(smoke, full):
    glued.compare_bound(smoke, full)


def stage_certificate_extra(params):
    """The closure of the certificate at the prime ideals added for the corrected bound (21-bit primes below those of the shipped
    record, both ideals each); no complement, no bound."""
    return glued.run_certificate(construction(), dict(params, complement=None, bound=False), P0, 921358)


def check_certificate_extra(rec):
    glued.check_certificate_extra(construction(), rec, DIM_U)


def stage_certificate(params):
    return glued.run_certificate(construction(), params, P0, 921358)


def check_certificate(rec):
    """The certificate record (glued.check_certificate), its product of primes compared with 2B, B from the shipped bound record."""
    b = stage.Stage(CANDIDATE, "bound", None).shipped()["log10_B"] if rec.get("wmax") == 5 else None
    glued.check_certificate(construction(), rec, DIM_U, log10_B=b)


def compare_certificate(smoke, full):
    glued.compare_certificate(smoke, full)


THIRD_ROOT = "1718771/1474200"       # the spurious root of the leaf (3,0,1)
TOPS_FULL = {"refine": [[3, 0, 1]], "pairs": [[2, 1, 1]]}
TOPS_SMOKE = {"refine": [[3, 0, 1]], "pairs": [[2, 1, 1]], "only": [[3, 0, 1]]}
# Proposition ex399-tops, the counts: nu = (2,1,1) by its 11 pairs, the refinement of nu = (3,0,1) by its 22 nu' (16 exclude nu',
# the other 6 -- nu' = 011, 020, 110, 121, 130, 220 -- give polynomials not vanishing at the third root)
TOPS_OUTCOMES = {"211": {"pairs": 11, "excluded": 10, "excluded_on_T_nu": 3, "excluded_only_on_T_nu2": 7,
                         "not_excluded": {"220": {"on_T_nu": ["11/13"], "on_T_nu2": ["11/13"]}}},
                 "301": {"compatible": 22, "excluded": 16, "polynomials": 6, "vanish_at_third_root": 0,
                         "refined_values": ["1", "11/9"]}}


def stage_tops(params):
    """Proposition ex399-tops: the decision tree modulo P0 (over 2097133, sqrt(-39) -> 921358), the refinement of (3,0,1), both
    systems of every pair of (2,1,1), every system made exact (voaclass.exotic.zhu_cartan); "outcomes": the counts per nu'
    (tops_outcomes).  Heavy since 2026-12-27: full run about 10 minutes and 1.6 GB (one ZhuCartan engine at a time)."""
    from . import zhu_cartan
    only = [tuple(x) for x in params["only"]] if params.get("only") else None
    rec = zhu_cartan.tops(construction(), P0, 921358, [4, 3, 1], refine_nu=[tuple(x) for x in params.get("refine", [])],
                          pair_nu=[tuple(x) for x in params.get("pairs", [])], only=only)
    rec["source"] = "computed"
    rec["params"] = dict(params)
    rec["outcomes"] = tops_outcomes(rec)
    return rec


def _excluded(x):
    return bool(x["one_in_ideal"])


def _vals(x):
    return set() if (x["one_in_ideal"] or not x["roots"]) else set(x["roots"])


def _vanishes(x, value):
    """Does the exact polynomial of a system vanish at the rational `value` (sympy, exact)?"""
    import sympy as sp
    if x["one_in_ideal"]:
        return False
    if x["polynomial"] is None:
        return True                                          # no condition on h
    h = sp.Symbol("h")
    return sp.simplify(sp.sympify(x["polynomial"], locals={"h": h}).subs(h, sp.Rational(value))) == 0


def tops_outcomes(rec):
    """Per nu' the outcome of the systems: for each pair (nu, nu') of rec["pairs"] which systems exclude it (on T[nu] with nu'
    imposed, on T[nu'] with nu imposed) and the values of the others; for each refined leaf the systems on T[nu'] with nu imposed
    that exclude nu' or give a polynomial, whether that polynomial vanishes at the roots of the leaf, and the refined values."""
    out = {}
    for key, rows in rec.get("pairs", {}).items():
        per = []
        for r in rows:
            a, b = r["on_T_nu"], r["on_T_nu2"]
            by = [n for n, x in (("on_T_nu", a), ("on_T_nu2", b)) if _excluded(x)]
            per.append({"nu2": r["nu2"], "excluded_by": by,
                        "values": None if by else {"on_T_nu": sorted(_vals(a)) if a["roots"] is not None else None,
                                                   "on_T_nu2": sorted(_vals(b)) if b["roots"] is not None else None,
                                                   "pair": sorted(_vals(a) & _vals(b)) if a["roots"] is not None and b["roots"] is not None
                                                   else sorted(_vals(a) if a["roots"] is not None else _vals(b))}})
        out[key] = {"pairs": len(per), "excluded": sum(1 for x in per if x["excluded_by"]),
                    "excluded_on_T_nu": sum(1 for x in per if "on_T_nu" in x["excluded_by"]),
                    "excluded_only_on_T_nu2": sum(1 for x in per if x["excluded_by"] == ["on_T_nu2"]),
                    "not_excluded": {"".join(map(str, x["nu2"])): {k: x["values"][k] for k in ("on_T_nu", "on_T_nu2")}
                                     for x in per if not x["excluded_by"]},
                    "per_nu2": per}
    first = {"".join(map(str, x["nu"])): x for x in rec["leaves"] if not x["imposed"]}
    for key, systems in rec.get("refinements", {}).items():
        leaf = first[key]
        roots = sorted(_vals(leaf))
        on2 = [x for x in systems if x["imposed"] and "".join(map(str, x["imposed"][0]["nu"])) == key and x["order"] != leaf["order"]]
        per, refined = [], set()
        for x in on2:
            ex = _excluded(x)
            per.append({"nu2": x["nu"], "excluded": ex, "roots": None if ex else x["roots"],
                        "vanishes_at": {} if ex else {r: _vanishes(x, r) for r in roots}})
        for v in _pairs_of(systems).values():
            refined |= v & set(roots)
        out[key] = {"compatible": len(per), "excluded": sum(1 for x in per if x["excluded"]),
                    "polynomials": sum(1 for x in per if not x["excluded"] and x["roots"] is not None),
                    "leaf_roots": roots, "vanish_at_third_root": sum(1 for x in per if x["vanishes_at"].get(THIRD_ROOT)),
                    "refined_values": sorted(refined), "systems_on_T_nu": len(systems) - len(on2), "per_nu2": per}
    return out


def _pairs_of(systems):
    """The values of each pair (nu, nu') of a list of systems: the intersection of the values of its systems."""
    acc = {}
    for x in systems:
        if x["order"] == "021":
            key = (tuple(x["nu"]), tuple(x["imposed"][0]["nu"]))
        else:
            key = (tuple(x["imposed"][0]["nu"]), tuple(x["nu"]))
        acc[key] = _vals(x) if key not in acc else acc[key] & _vals(x)
    return acc


def _tops_values(rec):
    """The lowest weights the exact leaves allow: the roots of the first-order leaves, those of the pairs of the second order
    (the values of a pair: the intersection of its systems; both systems of rec["pairs"] where they are recorded), and for a
    refined leaf the union over its pairs of the intersection with its roots."""
    first = [x for x in rec["leaves"] if not x["imposed"]]
    second = [x for x in rec["leaves"] if x["imposed"]] + [r[k] for v in rec.get("pairs", {}).values() for r in v
                                                          for k in ("on_T_nu", "on_T_nu2")]
    refined = {k: v for k, v in rec.get("refinements", {}).items()}
    values = set()
    for x in first:
        key = "".join(map(str, x["nu"]))
        if key in refined:
            r = set()
            for v in _pairs_of(refined[key]).values():
                r |= v & _vals(x)
            values |= r
        else:
            values |= _vals(x)
    for v in _pairs_of(second).values():
        values |= v
    return values


def _strip(o):
    """The outcome counts without the per-nu' lists (compared with TOPS_OUTCOMES)."""
    return {k: {kk: vv for kk, vv in v.items() if kk not in ("per_nu2", "leaf_roots", "systems_on_T_nu")} for k, v in o.items()}


def _check_tops_parts(rec, keys):
    """The pairs of (2,1,1) and the refinement of (3,0,1) (those of `keys` present): every system exact (excluded or a
    polynomial, or no condition on h for a system on T[nu] of a pair), the outcomes recomputed from the systems equal to the
    stored ones and to the counts of the text."""
    o = tops_outcomes(rec)
    if rec.get("outcomes") is not None and _strip(rec["outcomes"]) != _strip(o):
        raise AssertionError("the stored outcomes are not those of the systems")
    for k in keys:
        if k not in o:
            raise AssertionError(f"no outcomes for {k}")
        if _strip({k: o[k]})[k] != TOPS_OUTCOMES[k]:
            raise AssertionError(f"outcomes of {k}: {_strip({k: o[k]})[k]}")
    if "211" in keys:
        if rec["pair_nodes"]["211"]["h"] is not None or rec["pair_nodes"]["211"]["one_in_ideal"]:
            raise AssertionError("(2,1,1) decides by the first order alone")
        for r in rec["pairs"]["211"]:
            if r["on_T_nu2"]["roots"] is None and not r["on_T_nu2"]["one_in_ideal"]:
                raise AssertionError(f"pair {r['nu2']}: the system on T[nu'] is undetermined")
            if r["on_T_nu"]["roots"] is None and not r["on_T_nu"]["one_in_ideal"] and not r["on_T_nu2"]["one_in_ideal"]:
                raise AssertionError(f"pair {r['nu2']}: undetermined")
    if "301" in keys:
        if o["301"]["leaf_roots"] != sorted(["1", "11/9", THIRD_ROOT]) or o["301"]["systems_on_T_nu"] != 0:
            raise AssertionError("the leaf (3,0,1)")
        if any(not x["excluded"] and x["roots"] is None for x in o["301"]["per_nu2"]):
            raise AssertionError("a refining system without a condition")


def check_tops(rec):
    """Every exact leaf: 1 in I(nu) or a polynomial; (2,1,1) only through second-order systems; the values are the table; the
    pairs of (2,1,1) and the refinement of (3,0,1) with the counts of the text (TOPS_OUTCOMES); every second-order leaf of the
    tree for (2,1,1) is one of the two systems of its pair."""
    first = [x for x in rec["leaves"] if not x["imposed"]]
    if len(first) != 39 or any(x["nu"] == [2, 1, 1] for x in first):
        raise AssertionError("first-order leaves")
    if len(rec["leaves"]) != 50:
        raise AssertionError("50 leaves")
    if any(not x["one_in_ideal"] and x["roots"] is None for x in rec["leaves"]):
        raise AssertionError("an undetermined leaf")
    if "301" not in rec.get("refinements", {}) or "211" not in rec.get("pairs", {}):
        raise AssertionError("the refinement of (3,0,1), the pairs of (2,1,1)")
    _check_tops_parts(rec, ("211", "301"))
    sys211 = {(x["order"], str(x["nu"]), str(x["imposed"])): x for r in rec["pairs"]["211"] for x in (r["on_T_nu"], r["on_T_nu2"])}
    for x in rec["leaves"]:
        if x["imposed"]:
            y = sys211.get((x["order"], str(x["nu"]), str(x["imposed"])))
            if y is None or (x["one_in_ideal"], x["roots"]) != (y["one_in_ideal"], y["roots"]):
                raise AssertionError(f"tree leaf {x['nu']} {x['imposed']} is not a system of its pair")
    if _tops_values(rec) != set(TOPS):
        raise AssertionError(f"lowest weights {sorted(_tops_values(rec))}")


def check_tops_smoke(rec):
    """A reduced run by itself (before the record is shipped): the pairs of (2,1,1) and the refinement of (3,0,1)."""
    _check_tops_parts(rec, ("211", "301"))


def compare_tops(smoke, full):
    """The exact systems of a reduced run (its leaves, refinements and pairs) agree with those of the record."""
    def systems(r):
        out = [x for x in r["leaves"]] + [x for v in r.get("refinements", {}).values() for x in v]
        out += [row[k] for v in r.get("pairs", {}).values() for row in v for k in ("on_T_nu", "on_T_nu2")]
        return out
    ref = {(x["order"], str(x["nu"]), str(x["imposed"])): x for x in systems(full)}
    n = 0
    for x in systems(smoke):
        y = ref.get((x["order"], str(x["nu"]), str(x["imposed"])))
        if y is None or (x["one_in_ideal"], x["roots"], x["dim_E_mod_I"], x["polynomial"]) != \
                (y["one_in_ideal"], y["roots"], y["dim_E_mod_I"], y["polynomial"]):
            raise AssertionError(f"system {x['order']} {x['nu']} {x['imposed']}: {x} against {y}")
        n += 1
    if n == 0:
        raise AssertionError("nothing compared")
    _check_tops_parts(smoke, [k for k in ("211", "301") if k in smoke.get("pairs", {}) or k in smoke.get("refinements", {})])


def stage_singular(params):
    """Step 4: the common kernels of the lowering letters up to 11/9 at p0."""
    return singular.stage(construction(), P0, (921358,), "11/9")


def check_singular(rec):
    singular.check(rec, {"0": 1, "1": 83}, {F(2, 9): 1, F(5, 9): 14, F(8, 9): 65, F(1): 78})


def _record_only(name, check):
    def compute(params):
        rec = stage.Stage(CANDIDATE, name, None).shipped()
        check(rec)
        return rec | {"smoke": "record only (no reduced run of this stage)"}
    return compute


_STAGES = {
    "lattice": stage.Stage(CANDIDATE, "lattice", stage_lattice),
    "genus": stage.Stage(CANDIDATE, "genus", lambda _: glued.genus(construction().G)),
    "construction": stage.Stage(CANDIDATE, "construction", stage_construction),
    "unitarity": stage.Stage(CANDIDATE, "unitarity", stage_unitarity),
    "virasoro": stage.Stage(CANDIDATE, "virasoro", stage_virasoro),
    "certificate": stage.Stage(CANDIDATE, "certificate", stage_certificate, full={"wmax": 5, "primes": None, "ideals": 2, "complement": 5},
                               smoke={"wmax": 3, "primes": [P0], "ideals": 1, "complement": 3}, heavy=True, check=check_certificate,
                               compare=compare_certificate, prepare=_certificate_primes,
                               plan=lambda prm: glued.plan_certificate(_certificate_primes(prm))),
    "extra_source": stage.Stage(CANDIDATE, "extra_source", stage_extra_source, check=check_extra_source),
    "bound": stage.Stage(CANDIDATE, "bound", stage_bound, full={"wmax": 5}, smoke={"wmax": 3}, heavy=True, check=check_bound,
                         compare=compare_bound),
    "certificate_extra": stage.Stage(CANDIDATE, "certificate_extra", stage_certificate_extra,
                                     full={"wmax": 5, "primes": EXTRA_PRIMES_21, "ideals": 2},
                                     smoke={"wmax": 3, "primes": [P0], "ideals": 1}, heavy=True, check=check_certificate_extra,
                                     compare=lambda s, f: None,
                                     plan=lambda prm: glued.plan_certificate(dict(prm, complement=None, bound=False))),
    "tops": stage.Stage(CANDIDATE, "tops", stage_tops, full=TOPS_FULL, smoke=TOPS_SMOKE, heavy=True, check=check_tops,
                        compare=compare_tops, pending=check_tops_smoke),
    "singular": stage.Stage(CANDIDATE, "singular", stage_singular),
    "moment": stage.Stage(CANDIDATE, "moment", stage_moment),
    "polar": stage.Stage(CANDIDATE, "polar", stage_polar, full={"prec": 256, "N": 20}),
    "category": stage.Stage(CANDIDATE, "category", stage_category),
}
STAGES = _STAGES
ORDER = tuple(_STAGES)


GENUS_ORDER = 645120          # |O(Lambda)|; the genus of Lambda has one class, with mass 1/|O(Lambda)| (B12-00281)


def statements(R, mode):
    out = []
    la = R["lattice"]
    ge = R["genus"]
    out.append(_st("sec:ex399-thm (genus)", "the genus of Lambda = D7 + Zg (rank 8, det {}) has one class: its discriminant form is the only one with "
                   "its values, the {}-neighbours give no other class, and the mass of the genus equals 1/|O(Lambda)|, "
                   "|O(Lambda)| = 645120".format(ge["det"], ge["neighbour_prime"]), ge,
                   "exact (Kneser neighbours, automorphism group); mass in ball arithmetic (Minkowski-Siegel), compared with the "
                   "exact 1/|O(Lambda)|", glued.check_genus(ge, GENUS_ORDER)))
    out.append(_st("sec:ex399-thm (lattice)", "Lambda = D7 + Zg: det 9, Lambda*/Lambda = Z9, coset lowest weights 2/9, 5/9, 8/9, 1 (minimal "
                   "norms 4/9, 10/9, 16/9, 2), dim (V_Lambda)_1 = 92; q = 0 on the subgroup of order 3, and Lambda with those cosets is "
                   "even unimodular of rank 8 (E8, index 3); the coroots of h lie in Lambda with norms 8, 6, 2 (Dynkin indices 4, 3, 1)",
                   la, "exact", la["det"] == 9 and la["cyclic"] and sorted(la["coset_lowest_weights"].values()) == ["1", "2/9", "5/9", "8/9"]
                   and la["dim_V1"] == 92 and la["q"]["3"] == "0" and la["q"]["6"] == "0" and la["overlattice_even"]
                   and la["overlattice_det"] == "1" and la["overlattice_rank"] == 8 and la["coroot_norms"] == ["8", "6", "2"]
                   and la["coroots_integral"]))
    co = R["construction"]
    out.append(_st("sec:ex399-thm (construction)", "Y: 95-dimensional with 10 highest-weight vectors of the types 2(0,0,0), (0,1,1), "
                   "(1,0,1), (1,1,0), (1,2,1), (2,1,1), (2,2,0), (3,1,0), (4,3,1); U_2 = L(h)_2 + Y of dimension 49 + 95 = 144; U_1 = 9",
                   co, "exact (ranks over K)", co["dim_Y"] == 95 and co["reduced_basis_spans_Y"] and co["highest_weight_vectors_in_Y"]
                   and co["hw_weights_verified"] and [tuple(t) for t in co["hw_types"]] == TYPES_Y and co["dim_affine_part"] == 49
                   and co["dim_U2"] == 144 and co["dim_U1"] == 9))
    un = R["unitarity"]
    out.append(_st("sec:ex399-strong (Step 2)", "U_1 and U_2 are stable under phi' = r phi_Lambda (rho = 693/36980 on the generating "
                   "difference of the torus); phi_Lambda has a positive form on V_1", un, "exact",
                   un["U1"]["stable"] and un["U2"]["stable"] and un["rho"]["positive"] and un["V1_form_positive"]))
    vi = R["virasoro"]
    vecs = vi["vectors"]
    out.append(_st("sec:ex399-strong (Step 3)", "e'_9, e'_30 in U_2 over K of central charges 14/15, 154/155, phi'(e') = varrho e'; "
                   "averages (1/70, 41/2520, 7/120, 143/560, -1/196) and (233/2170, 481/5208, 91/1240, 585/3472, 81/30380); "
                   "omega_U = 145/234, 935/1404, 307/468 (affine) + 45/26 ebar_9 + 775/234 ebar_30; u o u = 25935/8 omega' + u, "
                   "(u, u) = 5187/2",
                   {"vectors": [{k: v[k] for k in ("m", "c", "in_U2", "relations", "hermitian_twist_positive_character", "average")}
                                for v in vecs], "decomposition": vi["decomposition"], "u": vi["u_relations"]}, "exact",
                   all(v["c"] == v["c_expected"] and v["in_U2"] and all(v["relations"].values()) and v["hermitian_twist_positive_character"]
                       and v["average"] == v["average_expected"] for v in vecs) and [v["c"] for v in vecs] == ["14/15", "154/155"]
                   and vi["dim_invariants_U2"] == 5 == vi["frame_rank"] and vi["frame_h_invariant"] and vi["frame_in_U2"]
                   and vi["omega_is_the_frame_combination"] and vi["decomposition"]["equals_omega"]
                   and {k: c["c"] for k, c in vi["conformal_vectors_of_h"].items()} == {"A1,4": "2", "A1,3": "9/5", "A1,1": "1"}
                   and all(c["virasoro"] for c in vi["conformal_vectors_of_h"].values())
                   and vi["u_relations"]["u o u = 25935/8 omega' + u"] and vi["u_relations"]["(u, u)"] == ["5187/2", "0"]))
    out.append(_st("sec:ex399-obs (commutant)", "the idempotents of span(omega', u) have central charges 8/5 (1 +- 1/(4 sqrt 1621))",
                   vi["idempotent_central_charges"], "exact (sympy)", vi["idempotents_match"]))
    ct = R["certificate"]
    base = "modulo primes (Proposition 'strong generation, exactly')"
    if ct.get("wmax") == 5:
        p0 = ct["p0"]
        nI, nP = len(ct["ideals"]), len(ct["primes"])
        nz = sorted({i["nonzero_images"] for i in ct["ideals"]})
        out.append(_st("sec:ex399-strong (Step 1)", f"modulo the {nI} prime ideals above {nP} split primes in [{min(ct['primes'])}, "
                       f"{max(ct['primes'])}]: rank W_w = 1, 9, 144, 1007, 6157, 29878 and closure ({nz[0]} non-zero images per ideal, "
                       "none outside)",
                       {"ideals": len(ct["ideals"]), "primes": [min(ct["primes"]), max(ct["primes"])],
                        "images": sorted({i["nonzero_images"] for i in ct["ideals"]})}, _how(ct, mode, base),
                       (mode != "mock" or _ok(check_certificate, ct)) and len({i["nonzero_images"] for i in ct["ideals"]}) == 1
                       and (mode != "mock" or ct.get("source") == "computed" or (len(ct["ideals"]) == 36 and len(ct["primes"]) == 18
                                                                                 and {i["nonzero_images"] for i in ct["ideals"]} == {25772}))
                       and all(i["rank_W"] == DIM_U and i["failures"] == 0 and i.get("Y_spanned_by_lowering_words", True)
                               and i.get("Y_orthogonal_to_affine_part", True) for i in ct["ideals"])))
        bd, ce = R["bound"], R["certificate_extra"]
        bv = glued.bound_statement(construction(), ct, ce, bd, None)
        out.append(_st("sec:ex399-strong (Step 1, bound)", f"B < 10^{BOUND_STATED} (raising letters on both sides, letters zeta y_(1) "
                       "and x_(0); sources: the integral basis of h-perp and x0; Gram entries), and the product of the complete primes of "
                       "the certificate and of the added ideals exceeds 2B", bv, _how(bd, mode, "floating point, 1% margin per table"),
                       (mode != "mock" or _ok(check_bound, bd)) and bd["log10_B"] < BOUND_STATED and (bv["exceeds_2B"] or mode == "smoke"),
                       pending=None if bv["exceeds_2B"] else "the ideal runs at the added primes (stage certificate_extra)"))
        xs = R["extra_source"]
        out.append(_st("sec:ex399-strong (Step 1, p0)", "at p0 over 2097133: rank W_w + rank R_w = dim V_w (9+83, 144+1274, 1007+10681, "
                       "6157+65189, 29878+323334), R_2 completed by x0 (1273 + 1 in the torus-neutral block); rank D'_w = 860, 6147, 29878",
                       {"p0": p0, "extra_source": xs}, _how(ct, mode, "one prime ideal (lower bounds)"),
                       p0["rank_R_without_lowered"] == [83, 1273, 10681, 65189, 323334] and _ok(check_extra_source, xs)
                       and all(a + b == c for a, b, c in zip(p0["rank_W"][1:], [83, 1274, 10681, 65189, 323334], p0["dim_V"]))
                       and p0["rank_Dprime"] == {"3": 860, "4": 6147, "5": 29878}))
    else:
        out.append(_st("sec:ex399-strong (Step 1, smoke)", "rank W_w = 1, 9, 144, 1007 and closure at p0 (w_max = 3)", ct["ideals"],
                       f"computed ({mode}); one prime ideal", all(i["rank_W"] == DIM_U[:ct["wmax"] + 1] and not i["failures"] for i in ct["ideals"])))
    to = R["tops"]
    oc = _strip(to.get("outcomes") or tops_outcomes(to))
    if mode != "smoke":
        out.append(_st("prop:ex399-tops", "the decision tree (39 first-order leaves, the second order for (2,1,1), the refinement of "
                       "(3,0,1) by pairs) gives exactly the lowest weights " + ", ".join(TOPS) + "; (2,1,1): of its 11 pairs 10 are "
                       "excluded (3 by the system on T[nu], 7 only by the one on T[nu']), both systems of (2,2,0) give 11/13; (3,0,1): "
                       "of its 22 systems on T[nu'] 16 exclude nu', 6 give polynomials not vanishing at " + THIRD_ROOT
                       + ", refined values 1, 11/9",
                       {"leaves": len(to["leaves"]), "refinements": {k: len(v) for k, v in to["refinements"].items()},
                        "values": sorted(_tops_values(to)), "outcomes": oc},
                       _how(to, mode, "exact: bases and generators as explicit words, the entries of each system recovered from "
                            "residues at 8 prime ideals under an a priori bound, exact rational solves"),
                       _ok(check_tops, to)))
    else:
        out.append(_st("prop:ex399-tops (smoke)", "the leaf (3,0,1) and its 22 refining systems, the 11 pairs of (2,1,1), exact, "
                       "with the counts of the text", {"outcomes": oc}, f"computed ({mode})", _ok(check_tops_smoke, to)))
    sg = R["singular"]
    out.append(_st("sec:ex399-split (Step 4)", "common kernel of the lowering letters: V_Lambda 1, 83 at weights 0, 1; the cosets their "
                   "tops only (1, 14, 65, 78 at 2/9, 5/9, 8/9, 1), nothing at 11/9; one-dimensional commutants",
                   {k: v["kernel_by_level"] for k, v in sg["sectors"].items()} | ({"V_L_without_U3": sg["V_L_without_U3"]} if "V_L_without_U3" in sg else {}),
                   "computed; one prime ideal p0 (kernels: upper bounds)", _ok(check_singular, sg)))
    mo = R["moment"]
    out.append(_st("sec:ex399-split (Step 6)", "upper bounds for 2 alpha(Pi) at sigma^2 = 1/10, 1/9 are negative (<= -2.645e-4, "
                   "<= -4.306e-4), h_min = 2/13", {"bounds": [e["upper_bound"] for e in mo["ends"]], "tail": mo["ends"][0]["tail"]}, "ball arithmetic",
                   all(e["negative"] for e in mo["ends"]) and mo["dim_V"] == [1, 92, 1418, 11688, 71346, 353212]))
    ca = R["category"]
    out.append(_st("sec:ex399-split (Steps 5, 7)", "sigma^2 = 1/13 for k = 1, in [1/10, 1/9) for k >= 2; dim Rep(U) = (1287+351 sqrt13)/2; "
                   "the 614 unitary data of rank <= 12 (Anyon Atlas) with this global dimension: B12-00071, B12-00281, B12-00282 (the fourth of the "
                   "paper is the datum of no fusion category, not in the Atlas); only B12-00281 has the "
                   "spins 2/9, 5/9, 8/9 on the objects of dimension 1 + d_N", ca, "exact; ball arithmetic (quantum dimensions)",
                   ca["sigma2_k1"] == "1/13" and ca["sigma2_k_ge_2_min"] == "1/10" and ca["sigma2_k_ge_2_below_1_9"] and ca["dim_Xi_equation"]
                   and ca["dim_Rep_U"] == ["1287/2", "351/2"] and ca["n_data"] == 614
                   and sorted(ca["hits"]) == ["B12-00071", "B12-00281", "B12-00282"]
                   and [a for a, s in ca["spins_of_objects_of_dimension_1_plus_d_N"].items() if {"2/9", "5/9", "8/9"} <= set(s)] == [ATLAS]))
    from . import principal
    out.append(principal.line_statement("sec:ex399-characters", R["polar"], 399, 400, DIM_U[1], ATLAS, "2/13"))
    return out


def verify(mode="mock", log=print, stages=ORDER):
    t0 = time.time()
    R = {}
    for name in stages:
        st = _STAGES[name]
        if mode == "full" and st.prepare:
            st.full = st.prepare(st.full)
        R[name] = stage.run(st, mode, log=log)
    sts = statements(R, mode) if set(stages) == set(ORDER) else []
    return {"candidate": CANDIDATE, "mode": mode, "statements": sts, "ok": all(s["ok"] for s in sts),
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m voaclass.exotic.c399")
    ap.add_argument("--mode", default="mock", choices=stage.MODES)
    a = ap.parse_args(argv)
    res = verify(a.mode)
    for s in res["statements"]:
        print(f"  {'OK    ' if s['ok'] else 'FAILED'} {s['label']:44s} [{s['how']}]")
    print(f"No. {CANDIDATE}: {'all' if res['ok'] else 'NOT all'} {len(res['statements'])} statements ({a.mode}, {res['seconds']} s)")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
