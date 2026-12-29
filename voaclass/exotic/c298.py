"""
No. 298 (Part III, Section "No. 298"): U = <g2, omega', Y> inside V_{A6}, g2 of Dynkin index 2, omega' the conformal vector of the
commutant of L_{g2}(2), Y the seven-dimensional g2-module of a seed of weight three over F = Q(sqrt -11).
Data: data/exotic/298/construction.json, data/exotic/298/gap.json.

    verify(mode="mock") -> {"candidate": 298, "statements": [...], "seconds": ...}
    python -m voaclass.exotic 298 [--mode mock|smoke|full]

Stages (voaclass.exotic.stage): light -- construction, forced, unitarity, recoupling, ward, gap (the exact check of the gap, C),
dA, hbound, finite_check (the check over 1 <= n <= 46750 of the shipped elimination polynomials), category, datum, polar; heavy --
certificate, bound, ranks (C programs of c-src/c298; records converted from the original 21-bit run), zhu_h0 and finite_systems
(the C program c298_zhu and Singular, c298_split; records converted from the original run).
The computations: c298_alg (exact over F), c298_cert (the C drivers and the record checks), c298_bounds (balls, arithmetic),
c298_split (the Cartan quotients, the arrow and the loop model modulo p < 2^31, Groebner bases by Singular).
"""
import json
import os
import time

from . import c298_alg as alg
from . import c298_bounds as bnd
from . import c298_cert as crt
from . import c298_split as spl
from . import stage

CANDIDATE = 298
P0 = 2097143
DIM_U1 = 14                # U_1 = g2 (Section ex298-construction; W'_1 = 14 in the certificate)
GAP = os.path.join(stage.ROOT, "data", "exotic", "298", "gap.json")


def _G(lmax=4):
    return alg.G2A6(lmax=lmax)


def _shipped(name):
    return stage.Stage(CANDIDATE, name, None).shipped()


# ------------------------------------------------------------------------------------------------ light stages
def st_construction(_=None):
    return alg.construction(_G(3))


def st_forced(_=None):
    return alg.forced(_G(3), p=P0)


def st_unitarity(_=None):
    return alg.unitarity(_G(3))


def st_recoupling(_=None):
    return alg.recoupling()


def st_ward(_=None):
    return alg.ward_record()


def st_gap(_=None):
    rec = crt.run_gap(_G(3), json.load(open(GAP)))
    rec.pop("log_tail", None)
    rec["ok"] = bool(rec["invariant_projection_zero"]) and not rec["v_alone_zero"] and rec["relations"] == 36 \
        and rec["circ"] + rec["star"] == 36
    return rec


def st_dA(_=None):
    con = json.load(open(alg.CONSTRUCTION))
    return bnd.dA_bound(con["moment"]["W_in_s"])


def st_hbound(_=None):
    d = st_dA()
    return bnd.hbound(d["dA_max_upper"]) | {"dA_max_upper": d["dA_max_upper"]}


def st_finite_check(_=None):
    rec = _shipped("finite_systems")
    bnd.check_finite_check(rec)
    return bnd.finite_check(rec)


def st_category(_=None):
    d = st_dA()
    return bnd.near_group(d["dA_max_upper"])


def _spec300():
    from . import c297
    return dict(c297.SPEC)


def st_datum(_=None):
    from . import principal
    return principal.st_datum(_spec300())


def st_polar(params):
    from . import principal
    return principal.st_polar(_spec300(), params)


# ------------------------------------------------------------------------------------------------ heavy stages
def st_certificate(params):
    return crt.st_certificate(_G, params)


def st_bound(params):
    if params.get("record_only"):                 # smoke: the bound takes about 25 minutes; the record is checked
        rec = dict(_shipped("bound"))
        crt.check_bound(rec)
        rec["smoke"] = "no smoke run: the full bound is computed in full mode only; the shipped record is checked"
        return rec
    return crt.st_bound(_G, params)


def st_ranks(params):
    return crt.st_ranks(_G, params)


def st_zhu_h0(params):
    return spl.st_zhu_h0(lambda: _G(3), params)


def st_finite_systems(params):
    return spl.st_finite_systems(lambda: _G(3), params)


def S(name, compute, **kw):
    return stage.Stage(CANDIDATE, name, compute, **kw)


STAGES = {
    "construction": S("construction", st_construction),
    "forced": S("forced", st_forced),
    "unitarity": S("unitarity", st_unitarity),
    "recoupling": S("recoupling", st_recoupling),
    "ward": S("ward", st_ward),
    "certificate": S("certificate", st_certificate, heavy=True,
                     full={"wmax": 5, "t7": [1, 1], "ideals": 2}, smoke={"wmax": 4, "primes": 1, "ideals": 1, "log10_B": 147.233},
                     check=crt.check_certificate, compare=crt.compare_certificate, plan=crt.plan_certificate),
    "bound": S("bound", st_bound, heavy=True, full={}, smoke={"record_only": True},
               check=crt.check_bound, compare=lambda s, f: None),
    "ranks": S("ranks", st_ranks, heavy=True, full={"p0": P0, "top": 5, "t7": [1, 1], "allmodes": True, "raising6": True}, smoke={"p0": P0, "top": 4},
               check=crt.check_ranks, compare=crt.compare_ranks),
    "zhu_h0": S("zhu_h0", st_zhu_h0, heavy=True, full={"top": 6}, smoke={"top": 5},
                check=bnd.check_zhu_h0, compare=spl.compare_zhu_h0, merge=spl.merge_zhu_h0),
    "finite_systems": S("finite_systems", st_finite_systems, heavy=True, full={"top": 6, "primes": list(spl.PRIMES)},
                        smoke={"top": 5, "primes": [spl.P0]}, check=bnd.check_finite_check, compare=spl.compare_finite_systems),
    "gap": S("gap", st_gap),
    "dA": S("dA", st_dA),
    "hbound": S("hbound", st_hbound),
    "finite_check": S("finite_check", st_finite_check),
    "category": S("category", st_category),
    "datum": S("datum", st_datum),
    "polar": S("polar", st_polar, full={"prec": 256, "N": 20}),
}
ORDER = tuple(STAGES)


def _st(label, claim, value, how, ok):
    return {"label": label, "claim": claim, "value": value, "how": how, "ok": bool(ok)}


def _how(rec, mode, heavy=False):
    src = rec.get("source", "computed")
    if heavy and mode == "mock":
        return f"shipped record ({src.split(':')[0]})"
    if rec.get("smoke"):
        return "shipped record (no smoke run)"
    return f"computed ({mode})"


def statements(R, mode):
    out = []
    co, fo, un, rc, wd = R["construction"], R["forced"], R["unitarity"], R["recoupling"], R["ward"]
    out.append(_st("sec:ex298-construction", "g2 of Dynkin index 2 (omega_g2: c = 14/3, currents primary), omega' of c = 4/3 commuting "
                   "with g2, the seed a highest-weight vector of type 7, affine primary, quasi-primary, omega'-weight 8/3; dim Y = 7; "
                   "u_(3) u' in L(G_{2,2})_2 + C omega', u_(4) u' in g2, u_(5) u' in C 1; the pairing on Y non-degenerate; "
                   "[[J_a, J_-a], J_a] = -2 J_a for the simple roots (Lemma ex298-g2modp)",
                   {k: co[k] for k in ("c_g2", "c_prime", "dim_Y", "closure_3", "pairing_nondegenerate", "chevalley_simple")}, "exact over F", co["ok"]))
    out.append(_st("prop:ex298-forced (1)", "dim <p1, p2> = 2 (exact kernel in the block (3; omega_1) of 166 states); dim Z_3 >= 512 "
                   "modulo a prime (= 512 with dim U_3 = 519)", {"kernel": fo["kernel_dim"], "Z3": fo["Z3_rank_mod_p"]},
                   "exact over Q; one prime ideal", fo["kernel_dim"] == 2 and fo["Z3_rank_mod_p"] == 512))
    out.append(_st("prop:ex298-forced (2)", "the closure u_(3) u' in L(G_{2,2})_2 + C omega' for Y(a, b) is the quadric "
                   "a^2 - 885/2174 ab + 1863/17392 b^2 = 0; a/b = (885 + 336 sqrt(-11))/4348 is a root", fo["quadric"],
                   "exact over Q", fo["quadric_ok"] and fo["line_is_root"]))
    out.append(_st("prop:ex298-forced (3)", "Theta acts by -1 on the Cartan subalgebra of g2, preserves g2, fixes omega' and exchanges "
                   "the two lines; J = Theta o conj preserves g2, omega', Y", un, "exact over F", un["ok"]))
    ce, bd, rk = R["certificate"], R["bound"], R["ranks"]
    if mode == "smoke":
        out.append(_st("sec:ex298-strong Step 1", "smoke: W'_n = 1, 14, 120, 519, 2130 at one ideal over a 62-bit prime, no failure",
                       [r["W"] for r in ce["runs"]], "computed (smoke)", True))
    else:
        out.append(_st("sec:ex298-strong Step 1", "at both prime ideals over every prime: W'_n = 1, 14, 120, 519, 2130, 7318, the 13 "
                       "blocks (6; varpi + delta) together 4518, (7; varpi) 992, no failure",
                       {"ideals": len(ce["runs"]), "primes": len(ce["primes"]), "bits": ce.get("bits")}, _how(ce, mode, True),
                       True))
        need = float(bd["bound_log10"]) + 0.30103
        out.append(_st("sec:ex298-strong Step 2", "B = 10^147.223 (bound record, rigorous), the product of the primes exceeds 2B",
                       {"log10_B": bd["bound_log10"], "log10_prod": round(ce["log10_product"], 3)}, _how(bd, mode, True),
                       ce["log10_product"] > need))
    if mode == "smoke":
        out.append(_st("sec:ex298-strong Step 3", "smoke: rank W' + rank R' = dim V_n for n <= 4 at p_0", rk["p0"]["rankR"],
                       "computed (smoke)", True))
    else:
        out.append(_st("sec:ex298-strong Step 3", "at p_0: rank W' + rank R' = size in every block of weight <= 5 and in (7; varpi); "
                       "rank N'(S') = rank W'", {"rankR": rk["p0"]["rankR"][:5]}, _how(rk, mode, True), True))
    out.append(_st("sec:ex298-strong Step 4", "Psi_rc acts by 0, -2/3, 1/2 on the components 7, 27, 64 of 7 (x) 14", rc["psi"],
                   "exact over Q", rc["ok"]))
    if mode != "smoke":
        u6 = rk.get("raising_rank_weight6", {}).get("rank")
        out.append(_st("sec:ex298-strong Step 5", "dim U_6 >= 23412; in (6; 0) 1236 + 8188 = 9424; the commutant of g2 has dimension "
                       "<= 1, 1, 2, 2, 4 in weights 2..6", {"U6": u6, "C": [rk["C_nullity"][str(n)][1] for n in range(2, 7)]},
                       _how(rk, mode, True), u6 == 23412))
    out.append(_st("sec:ex298-strong Step 6", "Ward identities at c = 4/3, h = 8/3: 4 omega' (level 2), 2 Upsilon (level 4), "
                   "55/87 L_{-2}^3 1 (level 6); (v, v) != 0", {k: wd[k] for k in ("level2_omega", "level4_L2L2", "level6_L2L2L2")},
                   "exact", wd["ok"] and co["pairing_nondegenerate"]))
    zh = R["zhu_h0"]
    if mode == "smoke":
        out.append(_st("prop:ex298-lowest (a)", "smoke: the Cartan quotients at TOP = 5 (E = U[0]_{<=5}, 610-dimensional) for nu = 0, "
                       "omega_1, omega_2, 2 omega_1 have the dimensions of the record's TOP-5 run (3, 6, 4, 6); h is not determined at "
                       "TOP = 5", {"dim_E": zh["dim_E"], "dims": [zh["quotient_dim"]] + [o["dim"] for o in zh["other_nu"]]},
                       "computed (smoke)", True))
    else:
        at0 = [r for r in zh["roots"] if int(r["h"]) % int(zh["p"]) == 0]
        out.append(_st("prop:ex298-lowest (a)", "the Cartan quotient at nu = 0 (E = U[0]_{<=6}, 1846-dimensional) has at h = 0 a "
                       "one-dimensional space of admissible functionals modulo p_0", {"dim": zh["quotient_dim"], "roots":
                       sorted(r["h_rational"] for r in zh["roots"])}, _how(zh, mode, True),
                       zh["dim_E"] == 1846 and len(at0) == 1 and at0[0]["kernel"] == 1 and at0[0]["chi_one_nonzero"]))
    gp = R["gap"]
    out.append(_st("prop:ex298-gap", "the G2-invariant projection of v - sum c_j r_j is zero (36 certified relations, exactly over F); "
                   "that of v is not", {k: gp[k] for k in ("relations", "circ", "star", "invariant_projection_zero", "v_alone_zero")},
                   "exact over F (C)", gp["ok"]))
    dA = R["dA"]
    out.append(_st("prop:ex298-dA", "d_A <= 10.34 (the coefficients of dim U_n negative for 2 <= n <= 11; only 2..6 matter for validity)", dA["dA_max"],
                   "ball arithmetic, 400 bits", dA["dA_max_upper"] is not None and dA["dA_max_upper"] < 10.34 and dA["negative_2_to_11"]))
    hb = R["hbound"]
    out.append(_st("lem:ex298-hbound", "r <= 7 d_A^2 < 749 simple modules; lowest weights <= 46750", hb, "arithmetic", hb["ok"]))
    fs, fc = R["finite_systems"], R["finite_check"]
    out.append(_st("prop:ex298-check", "for every top type and 1 <= n <= 46750, E_{p,t}(3/7 + n) != 0 for one of the primes used",
                   {s["top_type"]: (len(s["primes"]), s["survivors"]) for s in fc["systems"]}, "computed from the elimination "
                   "polynomials (" + ("shipped record; the smoke run at TOP = 5 gives zero eliminants, as expected"
                                      if mode == "smoke" else _how(fs, mode, True)) + ")", fc["ok"]))
    ca = R["category"]
    out.append(_st("sec:ex298-id", "d_A = (11 + sqrt77)/2 = 9.887 for k = 1, >= 30.97 for k >= 2: k = 1; dim C = (693 + 77 sqrt77)/2",
                   ca, "arithmetic", ca["k_is_1"] and ca["global_dimension_check"]))
    da = R["datum"]
    out.append(_st("sec:ex298-id (datum)", "the data of rank <= 12 with positive dimensions and this global dimension are B10-00224 "
                   "(c = 6 mod 8) and B10-00227 (c = 2 mod 8); c = 6 selects B10-00224",
                   {"hits": [h["atlas_id"] for h in da["hits"]], "same_c": da["same_c"]}, "ball arithmetic",
                   sorted(h["atlas_id"] for h in da["hits"]) == ["B10-00224", "B10-00227"] and da["same_c"] == ["B10-00224"]))
    from . import principal
    out.append(principal.line_statement("sec:ex298-id (characters)", R["polar"], 297, 298, DIM_U1, "B10-00224", "1/11"))
    return out


def verify(mode="mock", log=print, stages=ORDER):
    t0 = time.time()
    R = {name: stage.run(STAGES[name], mode, log=log) for name in stages}
    sts = statements(R, mode) if set(stages) == set(ORDER) else []
    return {"candidate": CANDIDATE, "mode": mode, "statements": sts, "ok": all(s["ok"] for s in sts),
            "seconds": round(time.time() - t0, 1)}
