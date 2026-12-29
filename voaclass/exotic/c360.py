"""
No. 360 (Part III, Section "No. 360"): U = Com(P, H), H = V_{E8} (x) V_{E8}, P the algebra of No. 359 (voaclass.exotic.c359).

The identification is conditional: on Hypothesis commutant of the paper (for W = P, with the unitary structure phi' of step (0)
of No. 359: Com_H(P) = U is C2-cofinite), and on Hypothesis ex359 through Theorem ex359 (P strongly rational with the datum
B12-00057 and exactly twelve simple modules, all occurring in H).  Hypothesis ex359 concerns only the randomized kernels of No. 359
modulo the prime ideal above 2097097 (the large blocks of V_{Gamma_P}, the large sector spaces); no kernel on H_n is part of it,
and nothing computed here uses it.  This module computes what the section adds to No. 359:

    u1      dim U_1 = 37: W_1 (so(9) + C J_1, 37 linearly independent generators of W) lies in U_1, and U_1 lies in the kernel of
            L_0^W - 1 on H_1 (omega_U = omega_W), whose dimension modulo a prime ideal of K is 37 -- an upper bound over K
            (Lemma ex-modp(b)); so U_1 = W_1 = B_{4,1} + u(1)
    polar   the characters of the twelve multiplicity spaces N_i = Hom_P(P_i, H): (ch N_i) is a weight-zero vector-valued
            modular function for B12-00061 whose non-vacuum components start at the smallest positive exponents allowed by the
            spins (Krauel-Miyamoto; the lowest weights of N_i, i != 0, are positive).  The space of these has dimension <= 3,
            with the vacuum coefficients of q^0, q^1, q^2 free (certified in ball arithmetic, voaclass.vvmf.certify).  With
            ch N_0 = 1 + 37 q + b q^2 + ..., b an integer, every coefficient is affine in b; the coefficients are non-negative
            integers: the lowest coefficient of N_5 (class 1/7) is (b - 284)/28 >= 0, that of N_10 (class 2/7) is
            3 - (b - 284)/14 >= 0, and that of N_7 (class 1/9) is 1 - (b - 284)/108, an integer -- only b = 284 remains (checked
            by enclosing every coefficient of the levels used, for every integer b in the interval the two inequalities
            leave).  Then the element with vacuum coefficients 1, 37, 284 is enclosed with a second certificate (20 levels) and
            every stored coefficient of No. 360 is the only integer in its ball.
    cond    the statements (Proposition ex360-cond)
    u4      (heavy; record data/exotic/records/359/u4_360.json) the six highest-weight vectors of the 66 states of U_4 outside W_4
            (data/exotic/359/tops4.json.gz, converted from the original computation, whose kernels modulo p were randomised; the
            vectors are checked exactly here, so the lower bound needs no hypothesis): (L_0^W - 4) v = 0 exactly over K (the exact products of V_{E8+E8}), v != 0 of weight 4, J_(0) v = q v; smoke: spinor_3

    verify(mode="mock") -> {"candidate": 360, "mode", "statements": [...], "ok", "seconds"}
"""
import math
import time
from fractions import Fraction as F

from . import c359, condensable
from . import c359_alg as alg
from . import modp
from . import vvspace
from .c359_id import _smallest_positive

CANDIDATE = 360
ATLAS = "B12-00061"
P0 = 2097097


def st_u1(params=None):
    """dim P_1 = 16 and dim U_1 = 37 (Lemma ex360-one): the kernels of L_0^U and of L_0^U - 1 on H_1 (omega_U = omega_W), by
    elimination modulo EACH prime ideal above p (eight above 2097097), upper bounds over K by Lemma ex-modp(b); the coordinates of
    omega_U are integral there (else reduce raises).  W_1 independent of dimension 37 at each ideal."""
    import numpy as np
    from .sector import lattice_vectors
    t0 = time.time()
    p = (params or {}).get("p", P0)
    con = alg.load()
    G16 = alg.gram16(con)
    M = alg.MSpace(G16)
    oW = alg.kvec(con["omega_W"])
    roots = [tuple(int(x) for x in v) for v, q in lattice_vectors(G16, None, 2) if q == 2]
    keys = [(b, ()) for b in roots] + [((0,) * 16, ((1, i),)) for i in range(16)]
    pos = {k: t for t, k in enumerate(keys)}
    n = len(keys)
    images = []
    for j, k in enumerate(keys):
        img = M.prod(oW, 1, alg.rat_vec({k: 1}))
        for kk in img.co:
            if kk not in pos:
                raise ArithmeticError("omega_W(1) leaves H_1")
        images.append(img)
    gens, _, _ = alg.generators()
    W1 = [v for lab, wt, v in gens if wt == 1]
    wkeys = sorted({k for v in W1 for k in v.co})
    wp = {k: t for t, k in enumerate(wkeys)}
    per_ideal = []
    for r in alg.FIELD.ideals(p):
        A = np.zeros((n, n), dtype=np.int64)
        for j, img in enumerate(images):
            for kk, val in img.co.items():
                A[pos[kk], j] = alg.FIELD.reduce(tuple(F(x, img.den) for x in val), r, p)
        null0 = n - len(modp.rref(np.ascontiguousarray(A % p), p)[1])
        null1 = n - len(modp.rref(np.ascontiguousarray((A - np.eye(n, dtype=np.int64)) % p), p)[1])
        Wm = np.zeros((len(W1), len(wkeys)), dtype=np.int64)
        for i, v in enumerate(W1):
            for k, val in v.co.items():
                Wm[i, wp[k]] = alg.FIELD.reduce(tuple(F(x, v.den) for x in val), r, p)
        wrank = len(modp.rref(np.ascontiguousarray(Wm % p), p)[1])
        per_ideal.append({"ideal": [int(x) for x in r] if isinstance(r, (tuple, list)) else int(r),
                          "nullity_L0U": null0, "nullity_L0U_minus_1": null1, "W1_rank_mod_p": wrank})
    first = per_ideal[0]
    return {"source": "computed", "p": p, "H1": n, "roots": len(roots), "ideals": per_ideal,
            "nullity_mod_p": first["nullity_L0U_minus_1"], "W1": len(W1), "W1_rank_mod_p": first["W1_rank_mod_p"],
            "seconds": round(time.time() - t0, 1)}


def check_u1(r):
    assert r["H1"] == 496 and r["roots"] == 480 and r["W1"] == 37
    ideals = r["ideals"]
    assert len(ideals) == 8, "every prime ideal above p"
    for e in ideals:
        assert e["nullity_L0U"] == 16 and e["nullity_L0U_minus_1"] == 37 and e["W1_rank_mod_p"] == 37
    return True


def _setup(prec):
    from .. import data
    from ..vvmf import api
    d = data.datum_rank12(ATLAS)
    c = F(d["c"])
    h = [F(0)] + [_smallest_positive(s) for s in d["spins"][1:]]
    row_of, _ = api.reduced_rows(d)
    exps = [x - c / 24 for x in h]
    return d, h, row_of, exps, data.modular_S(d, prec)


def st_polar(params):
    """The certified space and the integer b = dim U_2 forced by positivity and integrality; the enclosure of No. 360."""
    from .. import data
    from ..vvmf import certify
    t0 = time.time()
    N, prec, encN = params.get("cert_N", 16), params.get("cert_prec", 256), params.get("enc_N", 20)
    a1 = params.get("dim_U1", 37)
    d, h, row_of, exps, S = _setup(prec)
    r0 = row_of[0]
    free = [(r0, m) for m in range(3)]
    res = certify.dimension_bound(S, exps, row_of, 3, free=free, N=N, prec=prec)
    out = {"datum": ATLAS, "exponents_h": [str(x) for x in h], "certified": {k: v for k, v in certify.public(res).items()
                                                                             if k in ("certified", "d", "N", "prec", "kappa_log10")}}
    if not res["certified"]:
        return out
    lev = params.get("levels", 6)
    base = certify.enclose(res, {(r0, 0): 1, (r0, 1): a1, (r0, 2): 0})
    G = certify.enclose(res, {(r0, 0): 0, (r0, 1): 0, (r0, 2): 1})
    # the two inequalities on the lowest coefficients (classes 1/7 and 2/7) bound b; the class of 1/9 then fixes it
    lo_hi = []
    for i in range(1, d["rank"]):
        c0, g = base[(row_of[i], 0)].real, G[(row_of[i], 0)].real
        if g > 0:                                       # c0 + (b - 0) g >= 0  =>  b >= -c0/g: a rigorous lower bound is its lower end
            lo_hi.append(("lower", i, (-c0 / g).lower()))
        elif g < 0:                                     # b <= -c0/g: a rigorous upper bound is its upper end
            lo_hi.append(("upper", i, (-c0 / g).upper()))
    lower = max(float(x[2]) for x in lo_hi if x[0] == "lower")
    upper = min(float(x[2]) for x in lo_hi if x[0] == "upper")
    survivors, rmax = [], 0.0
    for b in range(math.floor(lower), math.ceil(upper) + 1):
        ok = True
        for i in range(d["rank"]):
            for t in range(lev):
                z = base[(row_of[i], t)].real + b * G[(row_of[i], t)].real
                rmax = max(rmax, float(z.rad()))
                k = round(float(z.mid()))
                if not (k >= 0 and certify.integer_in(base[(row_of[i], t)] + b * G[(row_of[i], t)], k)):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            survivors.append(b)
    if rmax >= 0.25:
        raise ArithmeticError("a ball is too wide to decide integrality")      # rejection through integer_in needs radii < 1/2
    out.update({"dim_U1": a1, "b_lower": lower, "b_upper": upper, "levels_checked": lev, "b_survivors": survivors, "max_radius_search": rmax,
                "bounds_from": [(x[0], x[1]) for x in lo_hi if (x[0] == "lower" and float(x[2]) == lower)
                                or (x[0] == "upper" and float(x[2]) == upper)]})
    if survivors != [284]:
        return out
    # the enclosure of the element with vacuum coefficients 1, 37, 284 at enc_N levels, against the stored rows of No. 360
    res2 = certify.dimension_bound(S, exps, row_of, 3, free=free, N=encN, prec=prec)
    out["enclosure"] = {k: v for k, v in certify.public(res2).items() if k in ("certified", "d", "N", "prec", "kappa_log10")}
    if not res2["certified"]:
        return out
    enc = certify.enclose(res2, {(r0, 0): 1, (r0, 1): a1, (r0, 2): 284})
    cand = data.candidate(CANDIDATE)
    ok, checked, radius = True, 0, 0.0
    for i in range(d["rank"]):
        shift = vvspace.row_shift(cand["h"][i], h[i])          # a fractional or negative shift: the row is not in the space
        if shift is None:
            ok = False
            continue
        ch = [0] * shift + [int(x) for x in cand["characters"][i]]
        if len(ch) > encN:
            ok = False
            continue
        for t in range(len(ch)):
            z = enc[(row_of[i], t)]
            radius = max(radius, float(z.real.rad()), float(z.imag.rad()))
            ok = ok and certify.integer_in(z, ch[t])
            checked += t >= shift
    out["enclosure"].update(stored_coefficients=checked, max_radius=radius,
                            lowest_weight_class_1_7=str(cand["h"][[i for i in range(d["rank"]) if F(d["spins"][i]) == F(1, 7)][0]]))
    out["rows_are_No_360"] = ok and checked == sum(len(x) for x in cand["characters"])
    out["seconds"] = round(time.time() - t0, 1)
    return out


def check_polar(r):
    assert r["certified"]["certified"] and r["certified"]["d"] == 3
    assert r["b_survivors"] == [284] and r["dim_U1"] == 37 and r["max_radius_search"] < 0.25
    assert r["enclosure"]["certified"] and r["rows_are_No_360"] and r["enclosure"]["stored_coefficients"] == 192
    return True


def conjugate_datum():
    """B12-00061 is the complex conjugate of B12-00057: a permutation of the simple objects maps the fusion rules to the fusion
    rules and the spins to their negatives modulo 1 (exact)."""
    import itertools
    from .. import data
    a, b = data.datum_rank12("B12-00057"), data.datum_rank12(ATLAS)
    sa, sb = [F(x) for x in a["spins"]], [F(x) for x in b["spins"]]
    n = a["rank"]
    cands = [[j for j in range(n) if (sb[j] + sa[i]) % 1 == 0] for i in range(n)]
    Na, Nb = data.fusion_tensor(a), data.fusion_tensor(b)          # N[i][j][k] (the stored entries are expanded by symmetry)
    for perm in itertools.product(*cands):
        if len(set(perm)) != n:
            continue
        if all(Na[i][j][k] == Nb[perm[i]][perm[j]][perm[k]] for i in range(n) for j in range(n) for k in range(n)):
            return {"permutation": list(perm), "conjugate": True, "c": [a["c"], b["c"]]}
    return {"conjugate": False}


from . import stage                                   # noqa: E402

U4_LABELS = ("spinor_3", "spinor_-3", "spinor_1", "spinor_-1", "singlet_2", "singlet_-2")


def load_tops4():
    """data/exotic/359/tops4.json.gz: the six highest-weight vectors of the 66 states of U_4 outside W_4 (converted)."""
    import gzip
    import json
    import os
    with gzip.open(os.path.join(alg.DATA, "tops4.json.gz"), "rt") as f:
        return json.load(f)


def u4_vector(label, chunk=2000):
    """One of the six vectors, exactly over K: (L_0^W - 4) v = omega_W(1) v - 4 v = 0 (the exact products of V_{E8+E8}), v != 0,
    every state of weight 4, and J_(0) v = q v (its charge)."""
    t0 = time.time()
    con = alg.load()
    V = alg.kvec(load_tops4()["vectors"][label])
    M = alg.MSpace(alg.gram16(con))
    oW = alg.kvec(con["omega_W"])
    from .exact import KVec
    keys = list(V.co)
    res, Jv = None, None
    J = {lab: v for lab, _, v in alg.generators()[0]}["J"]
    for c0 in range(0, len(keys), chunk):                  # the products are linear in v: by chunks of its terms (memory)
        part = KVec(V.K, {k: V.co[k] for k in keys[c0:c0 + chunk]}, V.den)
        a, b = M.prod(oW, 1, part), M.prod(J, 0, part)
        res = a if res is None else res + a
        Jv = b if Jv is None else Jv + b
    res = res - V.scale(4)
    k = next(iter(V.co))
    s_ = next(i for i, x in enumerate(V.co[k]) if x)
    q = F(Jv.coeff(k)[s_]) / F(V.coeff(k)[s_])
    return {"terms": len(V.co), "nonzero": not V.iszero(), "weight_four": all(M.weight(key) == 4 for key in V.co),
            "residual_zero": res.iszero(), "charge": str(q), "charge_eigenvector": (Jv - V.scale(q)).iszero(),
            "seconds": round(time.time() - t0, 1)}


def st_u4(params, log=print):
    """Proposition ex360-dims, the lower bound: the six vectors (or params["labels"]) are exact eigenvectors of L_0^W of eigenvalue 4."""
    out = {"source": "computed", "vectors": {}}
    for lab in params.get("labels") or U4_LABELS:
        out["vectors"][lab] = stage.unit(lab, lambda lab=lab: u4_vector(lab))
        if log:
            log(f"    U_4 {lab}: {out['vectors'][lab]}")
    return out


def check_u4(r, full=True):
    v = r["vectors"]
    if full:
        assert set(v) == set(U4_LABELS), sorted(v)
    unit = None
    for lab, x in v.items():
        assert x["nonzero"] and x["weight_four"] and x["residual_zero"] and x["charge_eigenvector"], (lab, x)
        ratio = F(x["charge"]) / int(lab.split("_")[1])           # the charges are proportional to the labels +-1, +-2, +-3
        assert unit is None or ratio == unit, (lab, x["charge"])
        unit = ratio
    return True


def compare_u4(sm, rec):
    check_u4(sm, full=False)
    for lab, x in sm["vectors"].items():
        assert {k: v for k, v in x.items() if k != "seconds"} == {k: v for k, v in rec["vectors"][lab].items() if k != "seconds"}
    return True



STAGES = {
    "u1": stage.Stage(CANDIDATE, "u1", st_u1),
    "polar": stage.Stage(CANDIDATE, "polar", st_polar, full={"cert_N": 16, "cert_prec": 256, "enc_N": 20, "levels": 6, "dim_U1": 37}),
    "conjugate": stage.Stage(CANDIDATE, "conjugate", lambda prm: conjugate_datum()),
    "anisotropy": stage.Stage(CANDIDATE, "anisotropy", condensable.stage(CANDIDATE)),
    # the records of this stage are kept with those of No. 359 (data/exotic/records/359/u4_360.json): the vectors are data of the
    # construction of No. 359 (data/exotic/359/tops4.json.gz)
    "u4": stage.Stage(359, "u4_360", st_u4, heavy=True, full={}, smoke={"labels": ["spinor_3"]}, check=check_u4, compare=compare_u4),
}
ORDER = tuple(STAGES)


def _st(label, claim, value, how, ok):
    return {"label": label, "claim": claim, "value": value, "how": how, "ok": bool(ok)}


def statements(R, R362):
    out = []
    u1, po, cj = R["u1"], R["polar"], R["conjugate"]
    out.append(_st("prop:ex360-cond (U_1)", "U_1 = W_1 = B_{4,1} + u(1): W_1 (37 independent generators) lies in U_1, and U_1 lies in the "
                   "kernel of L_0^U - 1 on H_1 (496 states), of dimension 37 modulo each of the eight prime ideals above p; P_1 lies in the "
                   "kernel of L_0^U, of dimension 16 at each", {k: u1[k] for k in ("p", "H1", "W1", "ideals")},
                   "exact (W_1 in U = Com(P, H), omega_U = omega_W); nullities by elimination modulo each prime ideal: upper bounds over K "
                   "(Lemma ex-modp(b))", check_u1(u1)))
    out.append(_st("prop:ex360-cond(ii) (the datum)", "B12-00061 is the complex conjugate of B12-00057 (a permutation of the simple "
                   "objects maps the fusion rules to themselves and the spins to their negatives), both with c = 8", cj,
                   "exact (the fusion rules and spins of the Atlas records)", cj["conjugate"]))
    out.append(_st("prop:ex360-cond(iii) (the characters)", "the weight-zero vector-valued modular functions for B12-00061 with the smallest "
                   "positive exponents allowed by the spins form a space of dimension <= 3, with the vacuum coefficients of q^0, q^1, "
                   "q^2 free; with ch N_0 = 1 + 37 q + b q^2 + ..., non-negativity and integrality of the coefficients leave b = 284 "
                   "only (the lowest coefficients of the classes 1/7, 2/7 bound b, that of 1/9 fixes it); the element with vacuum "
                   "coefficients 1, 37, 284 has exactly the 192 stored coefficients of No. 360 in its balls (lowest weight 8/7 in the "
                   "class 1/7)", {k: po.get(k) for k in ("certified", "b_lower", "b_upper", "b_survivors", "bounds_from", "enclosure",
                                                          "rows_are_No_360")},
                   "ball arithmetic: certified non-singular minors of the Hejhal system (16 and 20 levels, 256 bits) with truncation "
                   "and aliasing errors bounded; the integers b checked exactly against the balls", check_polar(po)))
    out.append(condensable.statement(R["anisotropy"], ATLAS, "sec:ex-cat-data (anisotropic)"))
    u4 = R["u4"]
    try:
        ok4 = check_u4(u4)
    except (AssertionError, KeyError, TypeError):
        ok4 = False
    out.append(_st("prop:ex360-dims (U_4, lower bound)", "the six highest-weight vectors of the 66 states of U_4 outside W_4 (spinor charges "
                   "+-1, +-3; singlets +-2) satisfy (L_0^W - 4) v = 0 exactly over K",
                   {lab: {k: x[k] for k in ("terms", "residual_zero", "charge")} for lab, x in u4["vectors"].items()},
                   "exact over K (products of V_{E8+E8}; record in mock mode, one vector in smoke mode)", ok4))
    out.append(_st("thm:ex359 (the partner)", "P is strongly rational with the datum B12-00057 and exactly twelve simple modules, all "
                   "occurring in H; W, P, U are stable under phi' (step (0)); (U, P) are mutual commutants",
                   {"statements_ok": all(s["ok"] for s in R362["statements"])},
                   "Theorem ex359 (uses Hypothesis ex359: the randomized kernels modulo the prime ideal above 2097097 on the "
                   "large blocks of V_{Gamma_P} and the large sector spaces)", all(s["ok"] for s in R362["statements"])))
    out.append(_st("prop:ex360-cond (conditional)", "under Hypothesis commutant for W = P in H with phi = phi': U is C2-cofinite, hence "
                   "strongly rational (dual pair; McRae), every simple U-module is a submodule of H (unitary, positive lowest weight unless "
                   "U), Rep(U) is braid-reversed equivalent to Rep(P) (Creutzig-Kanade-McRae), with the datum B12-00061, and the "
                   "characters of its twelve simple modules are the rows of No. 360", None,
                   "Hypothesis commutant and Hypothesis ex359 (through Theorem ex359); no computation", True))
    return out


def verify(mode="mock", log=print, stages=None):
    t0 = time.time()
    names = stages or tuple(STAGES)
    R = {name: stage.statement_record(st, stage.run(st, mode, log=log), mode) for name, st in STAGES.items() if name in names}
    if stages and set(stages) != set(STAGES):                 # only these stages (python -m voaclass.exotic 360 --stages ...)
        return {"candidate": CANDIDATE, "mode": mode, "statements": [], "ok": True, "seconds": round(time.time() - t0, 1)}
    R362 = c359.verify(mode, log=log)
    st = statements(R, R362)
    return {"candidate": CANDIDATE, "mode": mode, "statements": st, "ok": all(s["ok"] for s in st), "seconds": round(time.time() - t0, 1)}
