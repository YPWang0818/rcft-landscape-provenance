"""
No. 359 (Part III, Section "No. 359"): P = Com(W, H), H = V_{E8} (x) V_{E8}, W = <so(9), J_1, 9 (x) e^{+-beta/2}, Psi_+, Psi_->
over K = Q(sqrt2, sqrt7, sqrt-3).  Data: data/exotic/359/construction.json, data/exotic/359/tops3.json.gz; records of the heavy
stages: data/exotic/records/359/.

    verify(mode="mock") -> {"candidate": 359, "mode", "statements": [...], "ok", "seconds"}
    python -m voaclass.exotic 359 [--mode mock|smoke|full]

The identification rests on Hypothesis ex359 of the paper: modulo the prime ideal above p = 2097097 only, the kernels found by
the randomized method are the true kernels and the vectors found span them, on (1) the blocks of V_{Gamma_P} with more than 2000
states (weights 4 and 5: the weight-4 blocks of low_weights) and (2) the sector spaces with more than 3000 states (stages
sector_dims, ring, and the 21 sector levels of weight 7 in weight7); the statements that carry it say "probabilistic" in their
"how".  The runs at the second prime p' = 2097031 (stage tops) are not covered by Hypothesis ex359 (a check only); the Ising
vector is proved exactly (stage ising).  Unitarity is exact (stage unitary, step (0)).  The dimensions of the polar spaces (stage polar; formerly part (d)) are
certified upper bounds (ball arithmetic, voaclass.vvmf.certify).

Stages (computations in c359_alg, c359_comm, c359_unitary, c359_sector, c359_id):
    light: lattice, construction, unitary (step (0)), coset, ising (the Ising vector exactly; formerly Hypothesis ex359(b)), bound,
    recognition, datum, polar
    heavy, computed by this package: commutant (step (1')), sector_dims (step (2))
    heavy, computed on the blocks of V_{Gamma_P} (c359_p, c359_pstages): low_weights, generators, condb, weight6, weight7
    heavy, computed in V_{Gamma_7} and its modules (c359_ring): ring (Proposition ex359-ring), tops (the modules from above);
    their light parts (the ten pairs {a, -a}, the 91 candidate torus weights) are computed in every mode
    heavy, shipped: blocks -- for every block (n, w) of V_{Gamma_P},
    n <= 5 (4701 blocks; smoke n <= 3), the images of the sector bases under the tensor embedding are killed by T, independent, and
    as many as sum_m dim F_4[m] d(level) (totals 16, 89, 640, 3549, 17342); on the blocks of at most 3000 states (4331) also the
    dense nullity
"""
import time
from fractions import Fraction as F

from . import condensable, stage
from . import c359_alg as alg
from . import c359_comm as comm
from . import c359_id as ident
from . import c359_unitary as un
from . import c359_pairs as pr
from . import c359_sector as sec
from . import c359_pstages as pst
from . import c359_ring as rg

CANDIDATE = 359
_BOUND = {}
P_STAGES = ("low_weights", "generators", "condb", "weight6", "weight7", "ring", "tops")
PB = 2.0 * 2097097.0 ** -4          # the per-kernel failure bound of the randomized kernels (c359_sector.failure_bound)


def _bound_record(params=None):
    """The light stage bound, computed once per process (the check of the commutant record needs it as well)."""
    if "rec" not in _BOUND:
        _BOUND["rec"] = comm.st_bound()
    return _BOUND["rec"]


def _bound_value():
    return _bound_record()["log10_bound"]


# ------------------------------------------------------------------------------------------------ checks and comparisons of the heavy stages
def check_low_weights(r):
    if r.get("source") == "computed":
        n = r["nmax"]
        assert r["dims"] == [1, 16, 89, 640, 3549][:n + 1] and r["words"] == r["dims"] and r["blocks_mismatched"] == 0
        assert r["pull_back_checked"] and r["total_failure_bound"] < 1e-10
        return True
    assert r["dims"] == [1, 16, 89, 640, 3549] and r["upper"] == [1, 16, 89, 640]
    assert r["weight_3"]["exact_kernel_vectors_used"] == r["weight_3"]["of"] == 38
    return True


def compare_low_weights(s, f):
    assert s["dims"] == f["dims"][:len(s["dims"])] and s["words"] == s["dims"] and s["blocks_mismatched"] == 0
    return True


def compare_generators(s, f):
    for n, v in s["weights"].items():
        for k in ("generators_below", "neutral_below", "dim_C1", "g_n", "orbits"):
            assert v[k] == f["weights"][n][k], f"weight {n}: {k}"
    return True


def compare_condb(s, f):
    a, b = _condb_summary(s), _condb_summary(f)
    for D in a:
        assert a[D] == b[D], f"weight {D}"
    return True


def compare_weight(s, f):
    ref = f.get("ranks") or f["orbits"]
    for k, v in s["orbits"].items():
        e = ref[k]
        assert v["rank_C1"] == e["rank_C1"] and v["dim_P"] == e.get("dim_P6", e.get("dim_P7", e.get("dim_P"))) and v["size"] == e["size"], k
    return True


def check_generators(r):
    w = r["weights"]
    assert [w[str(n)]["g_n"] for n in (3, 4, 5)] == [171, 305, 25]
    assert w["5"]["generators_below"] == [16, 21, 171, 305] and w["5"]["neutral_below"] == [4, 1, 3, 5]
    for n in (3, 4, 5):
        assert w[str(n)]["a_n"] - w[str(n)]["dim_C1"] == w[str(n)]["g_n"]
    assert w["5"]["dim_C1"] == 17317 and w["5"]["a_n"] == 17342 and w["5"]["orbits"] == 237
    return True


def _condb_summary(r):
    out = {}
    for D, d in r["weights"].items():
        orbs = d["orbits"]
        fail2 = [o for o in orbs if o["rank_with_S2"] < o["dim_P"]]
        out[D] = {"generators": d["generators"], "orbits_with_generators": len(orbs),
                  "generators_from_orbits": sum(o["orbit"] * (o["dim_P"] - o["rank_C1"]) for o in orbs),
                  "orbits_failing_with_S2": len(fail2), "missing_with_S2": sum(o["orbit"] * (o["dim_P"] - o["rank_with_S2"]) for o in fail2),
                  "T3_letters": sum(o["orbit"] * (o["dim_P"] - o["rank_C1"]) for o in fail2),
                  "holds_with_S2_S3": all(o["rank_with_S2_S3"] == o["dim_P"] for o in orbs),
                  "holds_with_S2": not fail2}
    return out


def check_condb(r):
    s = _condb_summary(r)
    assert s["3"]["generators_from_orbits"] == 171 and s["3"]["orbits_with_generators"] == 31
    assert s["3"]["orbits_failing_with_S2"] == 16 and s["3"]["missing_with_S2"] == 70 and s["3"]["T3_letters"] == 120
    assert s["4"]["generators_from_orbits"] == 305 and s["4"]["orbits_with_generators"] == 37 and s["4"]["holds_with_S2"]
    assert s["5"]["generators_from_orbits"] == 25 and s["5"]["orbits_with_generators"] == 7 and s["5"]["holds_with_S2"]
    return True


def _w6_summary(r):
    if "ranks" not in r:
        o = r["orbits"]
        return {"orbits": len(o), "blocks": sum(v["orbit"] for v in o.values()), "dim_P6": sum(v["orbit"] * v["dim_P"] for v in o.values()),
                "all_equal": all(v["equal"] and v["rank_C1"] == v["dim_P"] for v in o.values()), "right_hand_sides_recomputed": True,
                "largest_block": max(v["size"] for v in o.values()), "total_failure_bound": r["total_failure_bound"]}
    o, k = r["orbits"], r["ranks"]
    return {"orbits": len(o), "blocks": sum(v["orbit"] for v in k.values()),
            "dim_P6": sum(v["orbit"] * v["dim_P6"] for v in k.values()),
            "all_equal": all(v["rank_C1"] == v["dim_P6"] for v in k.values()) and all(v["equal"] for v in o.values()),
            "right_hand_sides_recomputed": all(v["used"] == v["recomputed"] for v in o.values()),
            "largest_block": max(v["size"] for v in k.values())}


def check_weight6(r):
    s = _w6_summary(r)
    assert s["orbits"] == 317 and s["blocks"] == 3169 and s["dim_P6"] == 72999 and s["all_equal"] and s["right_hand_sides_recomputed"]
    assert s.get("total_failure_bound", 0) < 1e-10
    return True


def _w7_summary(r):
    if "top_level_kernels" not in r:
        o = r["orbits"]
        return {"orbits": len(o), "all_equal": all(v["equal"] and v["rank_C1"] == v["dim_P"] for v in o.values()),
                "zero_orbits": sum(1 for v in o.values() if v["dim_P"] == 0),
                "sizes": [min(v["size"] for v in o.values()), max(v["size"] for v in o.values())], "kernels": r["randomized_kernels"],
                "spares_ok": True, "total_failure_bound": r["total_failure_bound"]}
    o, k = r["orbits"], r["top_level_kernels"]
    return {"orbits": len(o), "all_equal": all(v["equal"] and v["rank_C1"] == v["dim_P7"] for v in o.values()),
            "zero_orbits": sum(1 for v in o.values() if v["dim_P7"] == 0),
            "sizes": [min(v["size"] for v in o.values()), max(v["size"] for v in o.values())],
            "kernels": len(k), "kernel_dims": [min(v["dim"] for v in k.values()), max(v["dim"] for v in k.values())],
            "kernel_states": [min(v["states"] for v in k.values()), max(v["states"] for v in k.values())],
            "spares_ok": all(v["drawn"] - v["dim"] >= 4 for v in k.values()),
            "core_hours": round(sum(v["seconds"] for v in k.values()) / 3600, 1),
            "per_kernel_bound": PB, "total_failure_bound": len(k) * PB}


def check_weight7(r):
    s = _w7_summary(r)
    assert s["orbits"] == 83 and s["all_equal"] and s["zero_orbits"] == 2 and s["spares_ok"] and s["total_failure_bound"] < 1e-10
    return True


def check_ring(r):
    """Proposition ex359-ring: R_n = 1,3,10,22 and B_n = 1,0,0,0 (n = 2..5), omega^2 in I'_4, the ten pairs, no product outside C;
    a computed record also needs its randomized kernels (C_4, C_5 and the module levels above 3000 states) below 1e-10."""
    assert r["R"] == {"2": 1, "3": 3, "4": 10, "5": 22} and r["B"] == {"2": 1, "3": 0, "4": 0, "5": 0}
    assert r["omega_power_in_ideal"]["4"] is True and len(r["pairs"]) == 10 and all(x["bad"] == 0 for x in r["pairs"])
    assert [x["nu"] for x in r["pairs"]] == [c["nu"] for c in rg.pairs()]
    if r.get("source") == "computed":
        assert r["kernels"]["total_failure_bound"] < 1e-10
    return True


def compare_ring(s, f):
    """A reduced run (weights <= nmax) against the record: R_n, B_n, the omega powers for n <= nmax, and the pairs with relations of
    weight <= nmax in the same order (their modules on the levels computed, their new relations, no product outside C)."""
    N = s["nmax"]
    for n in range(2, N + 1):
        assert s["R"][str(n)] == f["R"][str(n)] and s["B"][str(n)] == f["B"][str(n)], f"weight {n}"
    for n, v in s["omega_power_in_ideal"].items():
        assert f["omega_power_in_ideal"][n] == v, f"omega^{int(n) // 2}"
    used = [False] * len(f["pairs"])
    assert s["pairs"]
    for x in s["pairs"]:
        assert x["bad"] == 0
        j = next(j for j, y in enumerate(f["pairs"]) if not used[j] and y["nu"] == x["nu"])
        used[j] = True
        y = f["pairs"][j]
        assert all(a == b[:len(a)] for a, b in zip(x["modules"], y["modules"])), f"nu {x['nu']}: modules"
        assert all(x["new"][n] == y["new"][n] for n in x["new"]), f"nu {x['nu']}: new relations"
    return True


def st_ring(prm, log=print):
    R = rg.Coset4(prm.get("p", rg.P0), prm["nmax"], prm.get("dense_max", rg.DENSE_MAX), log=log)
    return rg.ring(R, prm["nmax"], log=log)


def plan_ring(prm):
    return {"units": [{"key": f"pair{i:02d}"} for i in range(len(rg.pairs()))]
            + [{"key": f"C_L{n}", "group": f"c359_kernels_p{prm.get('p', rg.P0)}_d{prm.get('dense_max', rg.DENSE_MAX)}"}
               for n in range(prm["nmax"] + 1)],
            "note": "one unit per pair {a, -a} (its record and the spans I_n after it); the kernels C_n and (C^(4))_a by level are "
                    "shared units of the group c359_kernels_p<p>_d<dense_max>"}


def _tops_summary(r):
    out = {}
    for p, d in r["runs"].items():
        hs = sorted({F(v["h"]) for res in d["maxnorm"]["results"] for v in res.get("values", [])})
        lex = [res["dim"] for res in d["lex"]["results"] if res["dim"]]
        out[p] = {"torus_weights": len(d["maxnorm"]["results"]), "lowest_weights": [str(x) for x in hs], "lex_counts": lex,
                  "complete": not any(res.get("incomplete") or any("factor_degree" in v for v in res.get("values", []))
                                      for o in ("maxnorm", "lex") for res in d[o]["results"]),
                  "values": {",".join(res["beta"]): sorted(v["h"] for v in res.get("values", [])) for res in d["maxnorm"]["results"]}}
    return out


def zhu_bound(r):
    """Step (9)(ii)-(iii) on the lexicographic quotients A_beta at p (and at p', not covered by Hypothesis ex359: a check only): non-zero for exactly four torus weights, of dimensions
    2, 3, 5, 2 (in the lexicographic order), spanned by classes of weight <= 3, with distinct eigenvalues of [omega_D] (simple
    roots modulo the prime, multiplicity one each)."""
    out = {}
    for p_, d in r["runs"].items():
        res = [x for x in d["lex"]["results"] if x["dim"]]
        res.sort(key=lambda x: tuple(F(v) for v in x["beta"]))
        out[p_] = {"nonzero": len(res), "dims": [x["dim"] for x in res],
                   "class_weights_le_3": all(max(x["weights_of_classes"]) <= 3 for x in res),
                   "distinct_roots": all(len(x["values"]) == x["dim"] and all(v["multiplicity"] == 1 for v in x["values"])
                                         and len({v["omega_C"] for v in x["values"]}) == x["dim"] for x in res),
                   "betas": [x["beta"] for x in res], "half_norms": [x["lattice_weight"] for x in res]}
    return out


def check_tops(r):
    """At p, and at p' (not covered by Hypothesis ex359: a check only): 91 torus weights, every quotient complete (its classes of weight <= N - 2, every eigenvalue rational), the
    eleven lowest weights of the list, the lexicographic count 2+3+5+2, and the same values at every torus weight."""
    s = _tops_summary(r)
    assert set(s) == {"2097097", "2097031"}
    for v in s.values():
        assert v["torus_weights"] == 91 and v["lowest_weights"] == [str(x) for x in sorted(ident.LIST)] and v["lex_counts"] == [2, 3, 5, 2]
        assert v["complete"]
    assert s["2097097"]["values"] == s["2097031"]["values"]
    if r.get("source") == "computed":
        assert r["kernels"]["total_failure_bound"] < 1e-10
    return True


def _res_key(res):
    return (res["dim"], res["weights_of_classes"], bool(res.get("incomplete")),
            sorted((v.get("h") or "", v.get("factor_degree") or 0, v["multiplicity"]) for v in res.get("values", [])))


def merge_tops(new, old):
    """promote: a full-run record keeps the smoke reference of the record it replaces (the original computation with the reduced
    parameters, which a full run does not produce) and says what it replaces."""
    out = dict(new)
    if "smoke_reference" in old and "smoke_reference" not in new:
        out["smoke_reference"] = old["smoke_reference"]
    out["replaces"] = old.get("source", "")
    return out


def compare_tops(s, f):
    """A reduced run against the record's smoke reference (the original computation with the same reduced parameters, at p): every
    torus weight with the same quotient dimension, the same weights of its classes and the same values; a run at another prime
    (p') is compared with the reference at p (the agreement of the two primes, at the reduced weight: not covered by Hypothesis
    ex359, a check only)."""
    ref = f["smoke_reference"]
    assert s["nmax"] == ref["nmax"]
    n = 0
    for p, d in s["runs"].items():
        for o, run in d.items():
            rr = ref["runs"].get(p) or next(iter(ref["runs"].values()))
            want = {",".join(x["beta"]): x for x in rr[o]["results"]}
            for res in run["results"]:
                b = ",".join(res["beta"])
                assert b in want, f"torus weight {b} not in the reference"
                assert _res_key(res) == _res_key(want[b]), f"p = {p}, {o}, beta = {b}: {res} against {want[b]}"
                n += 1
    assert n > 0
    return True


def st_tops(prm, log=print):
    runs, kernels = {}, []
    for p in prm["primes"]:
        R = rg.Coset4(p, prm["nmax"], prm.get("dense_max", rg.DENSE_MAX), log=log)
        Z = rg.Zhu(R, prm["nmax"], log=log, unit_prefix=f"p{p}_")
        kernels += Z.kernels
        runs[str(p)] = {o: stage.unit(f"p{p}_{o}", lambda o=o: Z.run(o, only=prm.get("only"))) for o in prm["orders"]}
    return {"source": "computed", "nmax": prm["nmax"], "runs": runs,
            "kernels": {"randomized": sum(1 for k in kernels if k.get("failure_bound")),
                        "total_failure_bound": float(sum(k.get("failure_bound", 0.0) for k in kernels))}}


def plan_tops(prm):
    units = []
    for p in prm["primes"]:
        units += [{"key": f"p{p}_class_" + rg.class_name(c).replace("/", "_").replace(",", ".")} for c in rg.classes()
                  if any(F(x) for x in c["a"])]
        units += [{"key": f"p{p}_{o}"} for o in prm["orders"]]
    return {"units": units, "note": "per prime: one unit per charged class (its modules and all products of weight <= N; classes "
                                    "without relations of weight <= N are skipped), one per order (the 91 quotients); the kernels "
                                    "are shared units of the group c359_kernels_p<p>_d<dense_max>"}


def tops_light(coset_rec, N=6):
    """The light part of the stage tops: the candidate torus weights (the minimal vectors of the 21 classes of Gamma_4^*/Gamma_4)."""
    Vor, _ = rg.torus_weights(rg.first_levels(coset_rec), N)
    return sorted(",".join(str(x) for x in v) for v in Vor)


# ------------------------------------------------------------------------------------------------ stages
def S(name, compute, **kw):
    return stage.Stage(CANDIDATE, name, compute, **kw)


W6_SMOKE = {"n": 6, "gmax": 3, "orbits": ["-22,-3,1,-2", "-22,-2,1,-3", "-7,0,0,0", "7,0,0,0", "-25,-3,0,0", "-24,-3,1,-2"]}
W7_SMOKE = {"n": 7, "gmax": 2, "orbits": ["-16,-1,1,-2", "-11,0,0,-1", "-14,-1,0,0", "-12,-1,1,-1"]}


def _w7_params(prm):
    """Full mode: T_3 and S_5 from the condition-(b) result of the full run (else the shipped record): the orbits of weight 3 where
    S_2(0) P_2 + D_3 != P_3, and the orbits of weight 5 with generators."""
    if prm.get("from") != "condb":
        return prm
    import json
    import os
    st = STAGES["condb"]
    path = st.result_path()
    rec = json.load(open(path)) if os.path.exists(path) else st.shipped()
    w = rec["weights"]
    t3 = [",".join(o["block"]) for o in w["3"]["orbits"] if o["rank_with_S2"] < o["dim_P"]]
    s5 = [",".join(o["block"]) for o in w["5"]["orbits"]]
    return {"gmax": prm["gmax"], "t3_orbits": t3, "s5_orbits": s5, "orbits": None}


def _plan_weight(n):
    """The work units of the stages weight6, weight7: one per orbit (sizes: the states of its block, from the shipped record)."""
    def plan(params):
        try:
            rec = STAGES[f"weight{n}"].shipped()
        except FileNotFoundError:
            return {"units": [], "note": "one unit per orbit"}
        src = rec.get("ranks") if n == 6 and "ranks" in rec else rec["orbits"]
        units = [{"key": f"w{n}_{k}", "size": v["size"]} for k, v in sorted(src.items(), key=lambda kv: (kv[1]["size"], kv[0]))]
        return {"units": units, "exponent": 1.5, "size_label": "states",
                "note": "one unit per orbit of W(A_3) (independent: several processes share them); the sector kernels of the "
                        "top levels are units of the group p359_sector_kernels, computed when an orbit first needs them"}
    return plan


TOPS_FULL = {"primes": [rg.P0, rg.P1], "orders": ["maxnorm", "lex"], "nmax": 6, "dense_max": rg.DENSE_MAX}
TOPS_SMOKE = {"primes": [rg.P0, rg.P1], "orders": ["maxnorm", "lex"], "nmax": 4, "dense_max": rg.DENSE_MAX}
SECTOR_FULL = {"vacuum_max": 6, "class_max_2": 5, "class_max_3": 4, "dense_max": 3000, "spares": 4}
SECTOR_SMOKE = {"vacuum_max": 4, "class_max_2": 3, "class_max_3": 2, "dense_max": 3000, "spares": 4, "max_states": 6000}

STAGES = {
    "lattice": S("lattice", alg.st_lattice),
    "construction": S("construction", alg.st_construction),
    "coset": S("coset", sec.st_coset, full={"nmax": 4, "lev_max": 2}),
    "ising": S("ising", sec.st_ising, check=sec.check_ising),
    "bound": S("bound", _bound_record),
    "commutant": S("commutant", lambda prm: comm.st_commutant(prm), full={"primes": "bound", "log10_bound": 77.77, "ideals": 8},
                   smoke={"primes": 1, "ideals": 1}, heavy=True,
                   check=lambda r: comm.check_commutant(r, _bound_value()), compare=comm.compare_commutant,
                   plan=comm.plan_commutant),
    "unitary": S("unitary", un.st_unitary),
    "low_weights": S("low_weights", lambda prm: pst.st_low_weights(prm), full={"nmax": 4}, smoke={"nmax": 3}, heavy=True,
                     check=check_low_weights, compare=compare_low_weights),
    "sector_dims": S("sector_dims", lambda prm: sec.st_sector_dims(prm), full=SECTOR_FULL, smoke=SECTOR_SMOKE, heavy=True,
                     check=sec.check_sector_dims, compare=sec.compare_sector_dims, plan=sec.plan_sector_dims),
    "generators": S("generators", lambda prm: {"source": "computed", "p": pst.P0, "weights": {str(n): pst.st_generators({"ntop": n})
                                                                                          for n in prm["ntops"]}},
                    full={"ntops": [3, 4, 5]}, smoke={"ntops": [3]}, heavy=True, check=check_generators, compare=compare_generators),
    "condb": S("condb", lambda prm: pst.st_condb(prm), full={"weights": [3, 4, 5]}, smoke={"weights": [3]}, heavy=True,
               check=check_condb, compare=compare_condb),
    "weight6": S("weight6", lambda prm: pst.st_weight(prm), full={"n": 6, "gmax": 5, "orbits": None}, smoke=W6_SMOKE, heavy=True,
                 check=check_weight6, compare=compare_weight, shared=True, plan=_plan_weight(6)),
    "weight7": S("weight7", lambda prm: pst.st_weight7(_w7_params(prm)), full={"gmax": 2, "from": "condb"}, smoke=W7_SMOKE, heavy=True,
                 check=check_weight7, compare=compare_weight, shared=True, plan=_plan_weight(7)),
    "ring": S("ring", lambda prm: st_ring(prm), full={"p": rg.P0, "nmax": 5, "dense_max": rg.DENSE_MAX},
              smoke={"p": rg.P0, "nmax": 4, "dense_max": rg.DENSE_MAX}, heavy=True, check=check_ring, compare=compare_ring,
              plan=plan_ring),
    "tops": S("tops", lambda prm: st_tops(prm), full=TOPS_FULL, smoke=TOPS_SMOKE, heavy=True, check=check_tops, compare=compare_tops,
              plan=plan_tops, merge=merge_tops),
    "pairs": S("pairs", lambda prm: pr.st_pairs(prm, tops_rec=STAGES["tops"].shipped()),
               full={"p": rg.P0, "lmax": 2}, smoke={"p": rg.P0, "lmax": 1, "gammas": 2}, heavy=True,
               check=pr.check_pairs, compare=pr.compare_pairs),
    "recognition": S("recognition", ident.st_recognition),
    "datum": S("datum", ident.st_datum),
    "anisotropy": S("anisotropy", condensable.stage(CANDIDATE)),
    "polar": S("polar", ident.st_polar, full={"prec": 640, "n_out": 8, "cert_N": 16, "cert_prec": 256, "enc_N": 20, "enc_prec": 256}),
    "blocks": S("blocks", lambda prm: pst.st_blocks(prm), full={"nmax": 5, "dense_max": 3000}, smoke={"nmax": 3, "dense_max": 3000},
                heavy=True, check=pst.check_blocks, compare=pst.compare_blocks, plan=pst.plan_blocks, pending=pst.check_blocks_smoke),
}
# stages whose full record is still to be shipped: run with --stages, not part of verify() (no statement reads them yet)
PENDING = ()
ORDER = tuple(k for k in STAGES if k not in PENDING)


def _st(label, claim, value, how, ok):
    return {"label": label, "claim": claim, "value": value, "how": how, "ok": bool(ok)}


def _shipped(mode, rec, extra=""):
    if mode == "mock" or rec.get("source", "computed") != "computed":
        return "shipped record (" + rec.get("source", "") + ")" + extra
    return f"computed ({mode})" + extra


def _safe_blocks(bk, mode):
    """check_blocks on the record (mock, full); a smoke run is checked by itself (n <= 3)."""
    try:
        return pst.check_blocks(bk) if bk.get("nmax") == 5 else pst.check_blocks_smoke(bk)
    except AssertionError:
        return False


def statements(R, mode):
    out = []
    la, co = R["lattice"], R["construction"]
    out.append(_st("sec:ex360-construction (lattices)", "beta = 2e + 2alpha of norm 12; beta_2 = 4(e + e') + v of norm 84, |v|^2 = 52, v "
                   "orthogonal to alpha and the sl_4; Gamma_P = (D4 + E8) cap beta-perp (rank 11, det 12), Gamma_U (rank 5, det 12), "
                   "Gamma_4 (rank 4, det 21, containing A_3 and beta_2), Gamma_7 (rank 7, det 252), glue Z_21; the charged classes have "
                   "nu_a in {4/21, 16/21, 6/7, 22/21, 4/3, 10/7, 12/7, 46/21}",
                   {k: la[k] for k in la if k != "classes"}, "exact (integer kernels by HNF, Fincke-Pohst)",
                   la["E8E8_unimodular_even"] and la["beta_is_2e6_plus_2alpha"] and la["beta_norm"] == 12 and la["beta2_norm"] == 84
                   and la["beta2_e_part_is_4(e7+e8)"] and la["beta2_v_norm"] == "52" and la["v_orthogonal_alpha_sl4"]
                   and la["Lambda_P"] == {"rank": 11, "det": 12, "basis_spans_beta_perp": True}
                   and la["Lambda_U"] == {"rank": 5, "det": 12} and la["Lambda_7"]["det"] == 252 and la["Lambda_7"]["basis_spans"]
                   and la["Lambda_4"]["det"] == 21 and la["Lambda_4"]["contains_A3_and_beta2"] and la["glue_order"] == 21
                   and la["charged_minimal_norms"] == ["4/21", "16/21", "6/7", "22/21", "4/3", "10/7", "12/7", "46/21"]))
    out.append(_st("sec:ex360-construction (the solution)", "Psi_+- (32, 36 coordinates in K) are J_1-primary of charge +-4, invariant "
                   "under so(9), the sl_4 and beta_2; <Psi_-, Psi_+> = 1, Psi_-(2) Psi_+ = -J_1/3, Psi_+(0) Psi_+ = Psi_-(0) Psi_- = 0, "
                   "omega_X(1) Psi = 2 Psi, omega_X(2) Psi = 0, omega_X is Virasoro of central charge 7/2",
                   {k: co[k] for k in ("Psi_terms", "norm", "moment_map", "omega_X_virasoro")}, "exact over K",
                   all(co["J0_Psi"]) and co["J_primary"] and co["so9_invariant"] and co["sl4_beta2_invariant"]
                   and co["norm"] == ["1"] + ["0"] * 7 and co["moment_map"] and co["Psi_plus_0_Psi_plus"] and co["Psi_minus_0_Psi_minus"]
                   and co["omega_X_on_Psi"] and co["omega_X_virasoro"]["(1)"] and co["omega_X_virasoro"]["(2)"]
                   and co["omega_X_virasoro"]["(3)"] == ["7/4"] + ["0"] * 7))
    out.append(_st("sec:ex360-construction (omega_W)", "omega_W = omega_B4 + omega_X (Sugawara of so(9) at level 1): a Virasoro vector "
                   "of central charge 8 acting on each of the 41 generators of W by its weight, primary, with omega_W(0) = L_-1; L_1 omega_W = 0 for the conformal vector omega_H of H (Virasoro, c = 16)",
                   {k: co[k] for k in ("generators", "so9", "omega_W_terms", "omega_W_virasoro", "omega_W_quasi_primary")}, "exact over K",
                   co["generators"] == 41 and co["omega_W_is_B4_plus_X"] and co["omega_W_virasoro"]["(1)"]
                   and co["omega_W_virasoro"]["(3)"] == ["4"] + ["0"] * 7 and co["omega_W_weight_on_generators"] and co["omega_W_L_minus_1"]
                   and co["omega_W_quasi_primary"] and co["omega_H_virasoro"]["(1)"] and co["omega_H_virasoro"]["(3)"] == ["8"] + ["0"] * 7))
    un_ = R["unitary"]
    out.append(_st("thm:ex359 step (0)", "Psi_- = N* D N phi(Psi_+) exactly over K, N = exp(v_1 E_1) exp(v_2 E_2) with E_i = e^{gamma_i}_(0), "
                   "F_i = E_i*, D = exp(t_(0)) with totally positive values on the states that occur; the E_i, F_i kill the generators "
                   "of W other than Psi_+-, the torus element exists with t acting on them through the Cartan subalgebra of "
                   "so(9) + C J_1, and phi maps W_1 + 9 (x) e^{+-beta/2} to itself: k = d^-1 (N*)^-1 makes kW phi-stable, so "
                   "phi' = k^-1 phi k is an anti-linear involution of H fixing W",
                   {"support": un_["support"], "states_in_N_phi_Psi_plus": un_["states_in_N_phi_Psi_plus"],
                    "structure": all(un_["structure"].values()), "positive": un_["positivity"].get("positive"),
                    "centraliser": un_["centraliser"], "phi": un_["phi"]},
                   "exact over K (the identity, the structure of E_i, F_i, the centraliser, phi-stability: rational or K arithmetic); "
                   "positivity of the totally real values in ball arithmetic (200 bits)",
                   un.check_unitary(un_)))
    cm, bd = R["commutant"], R["bound"]
    out.append(_st("thm:ex359 step (1') (bound)", "every coordinate of every product g_(n) v (41 generators, 62 base vectors, n >= 0) has "
                   "height below 10^77.8", {"log10_bound": round(bd["log10_bound"], 3), "attained_at": bd["attained_at"],
                                            "products": bd["products"]},
                   "exact structure constants, floating point with a 1% margin per row sum", bd["products"] == 8776
                   and bd["log10_bound"] < 77.8))
    nid = sum(len(r["ideals"]) for r in cm["runs"])
    out.append(_st("thm:ex359 step (1')", "the 16 currents, the 8 tops of weight 2 and the 38 of weight 3 are killed by g_(n), n >= 0, "
                   "for the 41 generators g of W: 8776 products, all zero at every ideal; prod p exceeds the bound: they lie in Com(W, H)",
                   {"primes": len(cm["runs"]), "ideals": nid, "bits": cm.get("bits"), "checks_per_ideal": cm["checks_per_ideal"],
                    "failures": cm["failures"], "log10_product": round(cm["log10_product"], 2)},
                   _shipped(mode, cm, "; multimodular with the bound (exact when prod p > bound)"),
                   cm["failures"] == 0 and cm["checks_per_ideal"] == 8776 and (mode == "smoke" or cm["log10_product"] > bd["log10_bound"])))
    lw = R["low_weights"]
    out.append(_st("prop:ex360-dims, thm:ex359 step (1)", "dim P_n = 1, 16, 89, 640, 3549 (n <= 4): the words in the exact base vectors "
                   "reach the kernel dimensions of T modulo p, so P_n = ker T_n, exactly", lw,
                   _shipped(mode, lw, "; ranks and kernel dimensions at one prime ideal (lower bound = upper bound); at weight 4 the kernels "
                            "of blocks above 2000 states probabilistic (Hypothesis ex359, item (1))"),
                   check_low_weights(lw)))
    bk = R["blocks"]
    out.append(_st("thm:ex359 step (1), the blocks", "in all 4701 blocks of V_{Gamma_P} of weight <= 5 the sector kernels map into the "
                   "kernel of T on the block, independently and with the dimension of the table (16, 89, 640, 3549, 17342); in the "
                   "4331 blocks of at most 3000 states the kernel is computed directly by elimination and equals it",
                   {k: bk.get(k) for k in ("p", "nmax", "dense_max", "totals", "block_counts", "dense_compared", "all_ok")},
                   _shipped(mode, bk, "; one prime ideal above 2097097; the sector kernels above 3000 states probabilistic (Hypothesis "
                            "ex359, item (2))"),
                   _safe_blocks(bk, mode)))
    cs = R["coset"]
    w2 = sorted({c["nu"] for c in cs["classes"] if c["lowest_weight_in_P"] == "2"}, key=F)
    out.append(_st("sec:ex359-construction (the coset)", "omega_C lies in V_{Gamma_7} (Virasoro, c = 5/2); the commutant of omega_C in "
                   "V_{Gamma_7,2} is spanned by the idempotents of c = 1/2 (Ising) and 4 (omega of C^(4)); dim C^(4)_n = 1,0,1,4,14 "
                   "(n <= 4); the summands of the charged classes start at weight 2 for nu_a in {4/21, 16/21, 4/3}, else at 3",
                   {"omega_C_virasoro": cs["omega_C_virasoro"], "central_charges": cs["central_charges"], "C4_dims": cs["C4_dims"],
                    "weight_2_classes": w2},
                   "exact (omega_C in V_{Gamma_7}); one prime ideal (the idempotents, dense kernels: upper bounds)",
                   cs["omega_C_virasoro"]["(3)"] == ["5/4"] + ["0"] * 7 and cs["commutant_dim"] == 2
                   and cs["central_charges"] == {"omega_C": "5/2", "omega_Ising": "1/2", "omega_C2": "4"}
                   and cs["C4_dims"] == [1, 0, 1, 4, 14] and w2 == ["4/21", "16/21", "4/3"]
                   and all(c["lowest_weight_in_P"] in ("2", "3") for c in cs["classes"])))
    isg = R["ising"]
    try:
        ok_isg = sec.check_ising(isg)
    except (AssertionError, KeyError, TypeError):
        ok_isg = False
    out.append(_st("sec:ex359-kernels (the Ising vector)", "the idempotent of c = 1/2 found modulo each of the eight prime ideals "
                   "above p and above p' is the reduction of omega_I = (1/16) b(-1)^2 1 + (1/4)(e^b - e^-b) (b the fourth basis vector "
                   "of Gamma_7, = 2 e_5, norm 4), a Virasoro vector of c = 1/2 over Q commuting with omega_C; omega_K - omega_C - "
                   "omega_I is Virasoro of c = 4 and reduces to the other idempotent; the kernel of omega_C(1) on V_{Gamma_7,2} has "
                   "dimension 2, so omega_I is its only Virasoro vector of c = 1/2 and is the Ising vector of the ninth fermion; the "
                   "competitor (1/16) b(-1)^2 1 - (1/4)(e^b - e^-b) is Virasoro of c = 1/2 but omega_C_(1) does not kill it",
                   {k: isg[k] for k in ("omega_I", "omega_4", "sign_patterns", "b_orthonormal", "reductions")},
                   "exact over K (products of V_{Gamma_7}); the kernel dimension modulo the 16 prime ideals (dense: an upper bound); "
                   "no hypothesis",
                   ok_isg))
    sd = R["sector_dims"]
    dims = sec.dims_of(sd)
    asm = sec.assemble(dims, 6)
    out.append(_st("thm:ex359 step (2), Hypothesis ex359", "dim P^p_n = 1, 16, 89, 640, 3549, 17342, 72999 (n <= 6) from the kernels of T on "
                   "the levels of the 21 sectors V_{Gamma_7 + mu_a} and the Fock spaces of Gamma_4",
                   {"assembled": asm, "levels": sum(len(d) for d in dims), "randomized_kernels": sec.randomized_summary(sd)[0],
                    "per_kernel_bound": sec.randomized_summary(sd)[1], "total_failure_bound": sec.randomized_summary(sd)[2]},
                   _shipped(mode, sd, "; kernel dimensions modulo one prime ideal: dense elimination up to 3000 states, probabilistic "
                            "(randomized Krylov kernel with 4 confirming vectors, Hypothesis ex359, item (2); failure probability <= 2 p^-4 per kernel, total below 1e-10) above; "
                            "the assembly is exact"),
                   ((asm == sec.VACUUM_ROW) if mode != "smoke" else (asm[:3] == sec.VACUUM_ROW[:3])) and sec.randomized_summary(sd)[2] < 1e-10))
    ge = R["generators"]["weights"]
    out.append(_st("sec:ex359 (strong generators by weight)", "g_1..g_5 = 16, 21, 171, 305, 25 (torus weight zero: 4, 1, 3, 5); "
                   "dim D_5 = 17317 of 17342 in 237 orbits",
                   {"g": ge["5"]["generators_below"] + [ge["5"]["g_n"]], "neutral": ge["5"]["neutral_below"], "dim_D5": ge["5"]["dim_C1"]},
                   _shipped(mode, R["generators"], "; ranks at one prime ideal against the kernel dimensions"),
                   check_generators(R["generators"])))
    cb = _condb_summary(R["condb"])
    out.append(_st("thm:ex359 step (3)", "P_d = D_d + S_2(0) P_{d-1} at d = 4 (37 orbits, 305 generators) and d = 5 (7 orbits, 25); at d = 3 "
                   "it fails in 16 of 31 orbits (70 generators); T_3 = 120 letters",
                   cb, _shipped(mode, R["condb"], "; ranks at one prime ideal (sketched: lower bounds) against dim P"),
                   check_condb(R["condb"])))
    w6 = _w6_summary(R["weight6"])
    out.append(_st("thm:ex359 step (4)", "rank D_6(w) = dim P^p_6(w) in all 317 orbits (3169 blocks, sum 72999): no generators of weight 6",
                   w6, _shipped(mode, R["weight6"], "; rank equalities at one prime ideal, right-hand sides from the span bases; "
""), check_weight6(R["weight6"])))
    w7 = _w7_summary(R["weight7"])
    out.append(_st("thm:ex359 step (5), Hypothesis ex359", "the brackets [T_3, S_5] lie in 83 orbits of weight 7 where rank D_7(w) = dim P^p_7(w) "
                   "already with the generators of weight <= 2; 21 top sector levels (84279..330601 states, kernels 91..240)",
                   w7, _shipped(mode, R["weight7"], "; rank equalities at one prime ideal; the 21 kernel dimensions probabilistic "
                                "(Hypothesis ex359, item (2), four spare vectors each)"), check_weight7(R["weight7"])))
    rr = R["ring"]
    light_pairs = [(c["nu"], c["top"], rg.s_of(c)) for c in rg.pairs()]
    out.append(_st("prop:ex359-ring", "dim (C^(4)/I')_n = 1,0,0,0 (n = 2..5) against dim (C^(4)/C_2)_n = 1,3,10,22, and omega^2 in I'_4; "
                   "I' from the intertwining operators of the ten pairs {a, -a} (computed here: nu_a, top_a, s_a = 2 top_a + nu_a)",
                   {"B": rr["B"], "R": rr["R"], "omega_power_in_ideal": rr["omega_power_in_ideal"], "pairs": len(rr["pairs"]),
                    "pairs_light": [[str(x) for x in t] for t in light_pairs]},
                   _shipped(mode, rr, "; one prime ideal (quotient dimensions: upper bounds); C^(4)_4, C^(4)_5 randomized kernels "
                            "(Hypothesis ex359, item (2)); the pairs {a, -a} and s_a exact"),
                   check_ring(rr) and [x["nu"] for x in rr["pairs"]] == [t[0] for t in light_pairs]
                   and [t[2] for t in light_pairs] == [2] * 8 + [4] * 2))
    tp = _tops_summary(R["tops"])
    tw = tops_light(R["coset"])
    rec_tw = {p_: sorted(",".join(x["beta"]) for x in d["maxnorm"]["results"]) for p_, d in R["tops"]["runs"].items()}
    out.append(_st("sec:ex359 (modules from above): the lowest weights", "at p, for each of the 91 candidate torus weights of a top (the minimal "
                   "vectors of the classes of Gamma_4^*/Gamma_4, computed here); the lowest weights of a module lie in {0, 2/9, 2/7, 3/7, 5/9, 4/7, 5/7, 6/7, 8/9, 1, 8/7}, without any spanning assumption",
                   {p_: {k: v for k, v in s_.items() if k not in ("values", "lex_counts")} for p_, s_ in tp.items()},
                   _shipped(mode, R["tops"], "; modulo p, relations of weight <= 6 (Proposition ex-tops(a): a necessary "
                            "condition, no spanning hypothesis); the torus weights exact; the same values at p' = 2097031: "
                            "not covered by Hypothesis ex359 (a check only)"),
                   check_tops(R["tops"]) and len(tw) == 91 and all(v == tw for v in rec_tw.values())))
    zb = zhu_bound(R["tops"])
    out.append(_st("thm:ex359 step (9)(ii)-(iii)", "A_beta = Z[0]/I_beta (lexicographic order) is non-zero for exactly four of the 91 torus "
                   "weights, with |beta|^2/2 = 0, 2/21, 8/21, 6/7; it is spanned by d_beta = 2, 3, 5, 2 classes of weight <= 3 (the image "
                   "of D_{<=3} contains the generators of A_beta and is closed under the product) and [omega_D] has d_beta distinct "
                   "eigenvalues: A_beta = K[omega_D], at most 12 pairs (beta, x)", zb,
                   _shipped(mode, R["tops"], "; relations of weight <= 6 modulo p (reductions of relations over K, step (1)): "
                            "quotient dimensions are upper bounds, a pivot minor found modulo p is a p-unit (Nakayama), distinct roots "
                            "modulo p are simple roots over K; the same at p' = 2097031: not covered by "
                            "Hypothesis ex359 (a check only)"),
                   all(v["nonzero"] == 4 and v["dims"] == [2, 3, 5, 2] and v["class_weights_le_3"] and v["distinct_roots"]
                       and v["half_norms"] == ["0", "2/21", "8/21", "6/7"] for v in zb.values())))
    pa = R["pairs"]
    out.append(_st("thm:ex359 step (9)(iv)-(vi)", "the twelve pairs occur on lowest spaces of P-submodules of the modules V_{Gamma_P + gamma} "
                   "of weight at most 35/24 (eleven directly, one under the highest weight); hence P = Q and P has exactly twelve "
                   "simple modules",
                   {k: pa[k] for k in ("sectors", "lowest_spaces", "not_split", "roots_from_above_realized", "roots_from_above",
                                       "largest_weight_of_a_realizing_space") if k in pa} | {"hidden": len(pa["hidden"])},
                   _shipped(mode, pa, "; characteristic polynomials of T modulo one prime ideal on the levels 0..2 of the 252 sectors "
                            "(reductions of the exact ones: an eigenvalue occurs only where its reduction does)"),
                   pr.check_pairs(pa) and (mode == "smoke" or pa["gammas"] == 12)))
    rc = R["recognition"]
    out.append(_st("thm:ex359 step (10) (recognition)", "lowest weights h <= 15 (Wronskian, d <= 12, alpha >= -1/3) with denominators <= 144 "
                   "(the spins of the 542 records, Hypothesis atlas); a lowest weight and a value of the list (denominators <= 9) with the "
                   "same residue modulo p are equal (15 * 144 * 9 < p)", rc, "exact",
                   rc["h_bound_le_15"] and rc["spin_denominator_max"] == 144 and rc["records"] == 542 and rc["numerator_bound_below_p"]))
    da = R["datum"]
    out.append(_st("sec:ex359 (identification): the data", "the data of rank <= 12 with positive quantum dimensions, c = 0 mod 8 and every "
                   "twist in the list: B01-00000, B09-00139, B09-00161, B12-00057",
                   {"n_data": da["n_data"], "hits": [h["atlas_id"] for h in da["hits"]]}, "exact (spins and c of the Atlas list)",
                   [h["atlas_id"] for h in da["hits"]] == ["B01-00000", "B09-00139", "B09-00161", "B12-00057"]))
    out.append(condensable.statement(R["anisotropy"], condensable.ANISOTROPIC[CANDIDATE], "sec:ex-cat-data (anisotropic)"))
    po = R["polar"]
    excl = {a: {"dim": v["dim"], "vacuum_row": v.get("vacuum_row"), "first_difference": v.get("first_difference"),
                "gap_orders": round(v["gap"]["smallest_nonnull_log10"] - v["gap"]["largest_null_log10"], 1)
                if v["gap"]["smallest_nonnull_log10"] is not None else None,
                "certified_bound": v["certified"]["d"] if v["certified"]["certified"] else None,
                "kappa_log10": v["certified"]["kappa_log10"], "first_excluded": v["certified"].get("first_excluded")}
            for a, v in po.items()}
    b57 = po["B12-00057"]
    hits = ("B01-00000", "B09-00139", "B09-00161", "B12-00057")
    cert = [po[a]["certified"] for a in hits] + [b57["list_exponents"]["certified"]]
    out.append(_st("sec:ex359 (identification): the polar spaces", "the spaces V: dim <= 1 (B01-00000, vacuum 1 + 248q), <= 1 "
                   "(B09-00139, 1 + 92q), <= 2 (B09-00161: 415 != 89 at q^2), <= 2 (B12-00057: X_0 + 2 X_1 has the vacuum row "
                   "1,16,89,640,3549 and the rows of No. 359); with the exponents of the list B12-00057 gives the line of No. 359; "
                   "the dimensions found numerically are these bounds; the balls of the element with vacuum coefficients 1, 16 "
                   "contain exactly the 192 stored coefficients of No. 359 (through q^15 above each lowest weight; N = 20)",
                   {"spaces": excl, "B12-00057_coefficients": b57.get("coefficients"), "rows_are_No_359": b57.get("rows_are_No_359"),
                    "list_exponents_dim": b57["list_exponents"]["dim"],
                    "list_exponents_kappa_log10": b57["list_exponents"]["certified"]["kappa_log10"],
                    "enclosure": b57["certified"].get("enclosure")},
                   "ball arithmetic, certified non-singular minor (the bounds dim V <= d, with the truncation and aliasing errors "
                   "of the Hejhal system bounded; the bound d - 1 is not certified); the exclusions are exact arithmetic on the "
                   "recognized rational series, and independently ball enclosures from the vacuum coefficients 1 (and 16); for "
                   "B12-00057 a second certified minor (N = 20) encloses every stored coefficient of No. 359",
                   [po[a]["dim"] for a in hits] == [1, 1, 2, 2]
                   and all(x["certified"] and x["smaller_bound_fails"] for x in cert)
                   and [x["d"] for x in cert] == [1, 1, 2, 2, 1]
                   and [po[a]["certified"]["first_excluded"] for a in hits] == [1, 1, 2, None]
                   and po["B12-00057"]["certified"]["rows_are_No_359"] and b57["list_exponents"]["certified"]["rows_are_No_359"]
                   and all(x["enclosure"]["certified"] and x["enclosure"]["stored_coefficients"] == 192
                           for x in (b57["certified"], b57["list_exponents"]["certified"]))
                   and po["B01-00000"]["first_difference"] == 1 and po["B09-00139"]["first_difference"] == 1
                   and po["B09-00161"]["first_difference"] == 2 and b57["matches"] and b57["coefficients"] == ["1", "2"]
                   and b57["rows_are_No_359"] and b57["list_exponents"]["dim"] == 1 and b57["list_exponents"]["matches"]))
    return out


def verify(mode="mock", log=print, stages=ORDER):
    t0 = time.time()
    R = {}
    for name in stages:
        R[name] = stage.run(STAGES[name], mode, log=log)
        if mode == "smoke" and name in P_STAGES:
            # the smoke run was compared with the shipped record (stage.run); the statements read the record
            R[name] = dict(STAGES[name].shipped(), smoke="reduced run compared with this record")
    sts = statements(R, mode) if set(stages) == set(ORDER) else []
    return {"candidate": CANDIDATE, "mode": mode, "statements": sts, "ok": all(s["ok"] for s in sts),
            "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    import sys
    from .__main__ import main
    sys.exit(main(["359"] + sys.argv[1:]))
