"""No. 269 (voaclass.exotic.c269): the light stages for real, the heavy stages from their shipped records (mock, with their consistency
checks) and with reduced parameters (smoke, compared with the records).  Smoke runs that take more than a minute are marked slow."""
import copy

import pytest

from voaclass.exotic import c269, stage


def _run(name, mode="mock"):
    return stage.run(c269.STAGES[name], mode, log=None)


def test_construction_exact():
    c = _run("construction")
    assert c["det"] == 4 and c["brackets_closed"] and c["rank_derived"] == 8 and c["centre_is_beta_delta"]
    assert c["roots_of_h_are_pm_alpha1_theta_theta_minus_alpha1"] and c["theta_is_highest_root"]
    assert c["types"] == 37 and c["type_kinds"] == {"singlet": 13, "triplet": 12, "antitriplet": 12, "other": 0}
    assert c["h0_Y_in_Y"] and c["Y_orthogonal_to_L(h)_2"] and c["dim_L(h)_2"] == 38 and c["Y_coordinates"] == 813


def test_unitarity_and_omega():
    u = _run("unitarity")
    assert u["s_phi_Y_equals_Y"] and u["partner_is_involution"] and u["phi_h_is_h"]
    o = _run("omega")
    assert o["rows_equal_to_omega_minus_omega_t"] == [6] and o["torus_weight"] == [0, 0, 0, 0]


def test_unitarity_needs_the_character():
    """With s = 1 (or s = 4/3 on alpha8) the vectors s phi(y) are not multiples of their partner rows."""
    from fractions import Fraction as F
    assert not c269.stage_unitarity(None, s_alpha8=F(1))["s_phi_Y_equals_Y"]
    assert not c269.stage_unitarity(None, s_alpha8=F(4, 3))["s_phi_Y_equals_Y"]


def test_lattice_and_letters():
    la = _run("lattice")
    assert la["det_A"] == 25 and la["discriminant_A"] == [5, 5] and la["det_C"] == 100 and la["Lambda_C_is_L3_plus_A1"]
    assert la["norm4_vectors"] == 1008 and la["norm4_in_t_h"] == 18 and la["generated_equals_Lambda_A"]
    assert la["minimal_vectors_by_norm"] == {"0": 1, "2/5": 6, "4/5": 18, "6/5": 24, "8/5": 42}
    assert la["norm4_blocks_are_lines"] and la["norm4_rows_pm_e_gamma"]
    le = _run("letters")
    assert le["X_equals_word"] and le["L1_X_nonzero_components"] == 20 and le["L1_Y_zero"]
    assert abs(le["sigma_X"] - 406258.98) < 0.01 and abs(le["sigma_Y"] - 4680.82) < 0.01


def test_raising3():
    r = _run("raising3")
    assert r["without_X"] == [1, 10, 123, 937] and r["with_X"] == [1, 10, 123, 938]


def test_shipped_records_are_consistent():
    ce = c269.STAGES["certificate"].shipped()
    c269.check_certificate(ce)
    if ce.get("source") == "computed":                            # the 62-bit run of this repository: 5 primes x 4 ideals
        assert len(ce["runs"]) == 20 and len(c269.complete_primes(ce)) == 5 and min(c269.complete_primes(ce)) > 2 ** 61
    else:                                                         # the converted 21-bit run
        assert len(ce["runs"]) == 56 and c269.complete_primes(ce) == sorted(c269.PRIMES_21)
    bad = copy.deepcopy(ce)
    bad["runs"][7]["rank_W"][5] = 27983
    with pytest.raises(AssertionError):
        c269.check_certificate(bad)
    bad = copy.deepcopy(ce)
    bad["runs"][0]["ideal"] = [1, 2]
    with pytest.raises(AssertionError):
        c269.check_certificate(bad)
    c269.check_ranks(c269.STAGES["ranks"].shipped())
    c269.check_weight6(c269.STAGES["weight6"].shipped())
    c269.check_coset_upper(c269.STAGES["coset_upper"].shipped())
    c269.check_coset_lower(c269.STAGES["coset_lower"].shipped())
    c269.check_c2ring(c269.STAGES["c2ring"].shipped())
    c269.check_zhu(c269.STAGES["zhu"].shipped())
    c269.check_xclose(c269.STAGES["xclose"].shipped())
    w6 = copy.deepcopy(c269.STAGES["weight6"].shipped())
    next(iter(w6["blocks"].values()))["equal"] = False
    with pytest.raises(AssertionError):
        c269.check_weight6(w6)


def test_bound_and_preserving():
    b = _run("bound")
    assert b["log10_B"] < c269.BOUND_STATED and b["primes_21_split"] and b["primes_21_are_the_largest"]
    assert round(b["log10_product_21"], 2) == 88.50
    assert b["primes_21_needed"] <= len(c269.PRIMES_21) + len(c269.EXTRA_PRIMES_21)
    assert b["extra_primes_21_needed"] == c269.EXTRA_PRIMES_21
    R = {k: _run(k) for k in ("certificate", "xclose", "ranks", "certificate_extra")}
    R["bound"] = b
    pr = c269.preserving(R)
    complete = b["log10_product_21_with_extra"] > b["log10_2B"] and R["certificate_extra"]["source"] != "pending"
    assert pr["Dprime5_equals_W5"] and pr["C_complete"] == pr["Y1_follows"] == (complete or not c269.EXTRA_PRIMES_21)
    if not pr["C_complete"]:                     # the added ideals are not run yet: test the argument with stand-in runs
        R["certificate_extra"] = {"source": "stand-in", "runs": [dict(R["certificate"]["runs"][0], p=p, ideal=list(i), failures=0,
                                  failures_X=0) for p in c269.EXTRA_PRIMES_21 for i in c269.K.ideals(p)]}
        pr = c269.preserving(R)
    assert pr["C_complete"] and pr["Y1_follows"]
    # the (E2) record of the working computation covers one prime ideal so far: X_(2) on W_5 is pending
    assert pr["X2_follows"] == pr["E2_complete"]
    full = copy.deepcopy(R)
    full["xclose"]["runs"] = [dict(full["xclose"]["runs"][0], p=r["p"], ideal=r["ideal"]) for r in R["certificate"]["runs"]]
    full["xclose"]["complete"] = True
    assert c269.preserving(full)["X2_follows"]
    bad = copy.deepcopy(R)
    bad["ranks"]["rank_Dprime"]["5"] = 27983
    assert not c269.preserving(bad)["Y1_follows"]


def test_pairs_and_coset_data():
    pa = _run("pairs")
    bn = pa["by_norm"]
    assert pa["h_a"] == ["6/5", "8/5", "9/5"] and pa["classes_with_charged_weight_two"] == 18
    assert bn["2/5"]["h"] == ["2/5"] and bn["4/5"]["h"] == ["3/5"] and bn["8/5"]["h"] == ["1"]
    assert bn["0"]["omega_C_eigenvalue"] == [] and bn["6/5"]["omega_C_eigenvalue"] == []
    cd = _run("coset_data")
    assert cd["homomorphism_failures"] == 0 and cd["omega_C_is_omega_K"] and cd["omega_K_is_the_row_of_Y"]
    assert all(cd["C2_C3_in_U_mod_P"].values())


@pytest.mark.slow
def test_coset_exact():
    """The stored C_[3] and C_[4] vectors lie in C exactly (projections of charge-zero products of U span C_[3], C_[4])."""
    ce = _run("coset_exact")
    assert ce["C3_in_C"] and ce["C4_extra_in_C"]
    assert ce["weight3"]["rank"] == 6 and ce["weight3"]["rank_with_stored"] == 6
    assert ce["weight4"]["rank_words"] == 17 and ce["weight4"]["rank"] == 21 and ce["weight4"]["rank_with_stored"] == 21


@pytest.mark.slow
def test_coset_exact_detects_a_vector_outside_C(monkeypatch):
    """A stored vector moved off C (a non-zero vector of V_K of weight 3 outside C_[3] added) is no longer in the span."""
    from voaclass.exotic import c269_coset as cc
    from voaclass.exotic.exact import KVec
    orig = cc.vectors

    def bad(name):
        vs = orig(name)
        if name == "C3":
            k = ((0, 0, 0, 0), ((3, 0),))                                   # k_0(-3) 1: weight 3, not in C_[3]
            vs = vs[:-1] + [vs[-1] + KVec(c269.K, {k: (1, 0, 0, 0)})]
        return vs
    monkeypatch.setattr(cc, "vectors", bad)
    ce = c269.stage_coset_exact(None)
    assert not ce["C3_in_C"]


def test_coset_lower_smoke():
    r = _run("coset_lower", "smoke")
    assert r["ranks"] == [1, 0, 1, 6, 21, 56, 151]
    assert r["new_strong_generators"] == {"2": 1, "3": 5, "4": 14, "5": 30, "6": 59}


def test_coset_lower_check_strong_generators():
    rec = c269.STAGES["coset_lower"].shipped()
    c269.check_coset_lower(rec)
    for bad in ({**rec["new_strong_generators"], "8": 14}, {k: v for k, v in rec["new_strong_generators"].items() if k != "8"}):
        with pytest.raises(AssertionError):
            c269.check_coset_lower(dict(rec, new_strong_generators=bad))


def test_datum():
    d = _run("datum")
    assert d["hits"] == ["B10-00112"] and "B10-00112" in {h["atlas_id"] for h in d["D2_hits"]}


def test_polar():
    """Certified: dim <= 1 (voaclass.vvmf.certify), the element with vacuum constant term 1 has the rows of No. 269."""
    p = _run("polar")
    assert p["dim"] == 1 and p["certified"]["certified"] and p["matches_candidate"] and p["matches"]["max_radius"] < 0.25


def test_certificate_and_xclose_smoke():
    """One prime ideal over a 62-bit prime, w_max = 3, all letters (h, Y and X): ranks 1, 10, 123, 938, no failure of any
    non-raising mode (X included)."""
    rec = _run("certificate", "smoke")
    assert rec["runs"][0]["rank_W"] == [1, 10, 123, 938] and rec["runs"][0]["failures"] == 0
    x = _run("xclose", "smoke")
    assert x["runs"][0]["failures"] == 0


def test_ranks_p0_record():
    """The ranks of the raising words at P_0 (the prime ideal of the weight-six record): 27984 = dim W_5; a record at another ideal,
    or with a lower rank, is refused."""
    rec = c269.STAGES["ranks_p0"].shipped()
    c269.check_ranks_p0(rec)
    assert rec["p"] == 2097091 and rec["ideal"] == [375455, 178091] and rec["rank_W"] == [1, 10, 123, 938, 5732, 27984]
    assert rec["p"] == c269.STAGES["weight6"].shipped()["p"]
    for key, val in (("ideal", [1721636, 178091]), ("p", 4611686018427387751)):
        bad = dict(rec, **{key: val})
        with pytest.raises(AssertionError):
            c269.check_ranks_p0(bad)
    bad = copy.deepcopy(rec)
    bad["rank_W"][5] = 27983
    with pytest.raises(AssertionError):
        c269.check_ranks_p0(bad)


def test_ranks_p0_smoke():
    """At P_0 with w_max = 3 (about 1 minute): rank W_w = 1, 10, 123, 938."""
    rec = _run("ranks_p0", "smoke")
    assert rec["rank_W"] == [1, 10, 123, 938] and rec["p"] == 2097091


@pytest.mark.slow
def test_ranks_smoke():
    rec = _run("ranks", "smoke")
    assert rec["rank_R"] == {"1": 126, "2": 1953, "3": 16534} and rec["rank_Dprime"] == {"3": 687}


@pytest.mark.slow
def test_norms_smoke():
    """The norm tables at w_max = 3 equal those of the record on their transitions (compare_norms)."""
    _run("norms", "smoke")


def test_coset_upper_smoke():
    """n <= 7 (40 s): rank QP(M)_n = 21, 79, 240, 658, 1653, 3907; dim C_[n] <= 1, 6, 21, 56, 151, 364."""
    rec = _run("coset_upper", "smoke")
    assert [rec["weights"][str(n)]["bound_dim_C"] for n in range(2, 8)] == [1, 6, 21, 56, 151, 364]
    assert rec["weights"]["6"]["rank_QP"] == 1653 and rec["weights"]["7"]["rank_QP"] == 3907


@pytest.mark.slow
def test_weight6_smoke():
    """S_3 = 251, S_4 = 180 and the smallest block of weight six (2498 states): nullity = rank N_6(S) = 108 (several minutes)."""
    rec = _run("weight6", "smoke")
    assert rec["generators"]["S3"] == 251 and rec["generators"]["S4"] == 180
    assert all(v["equal"] and v["rank_N6"] == 108 for v in rec["blocks"].values())


def test_import_xclose(tmp_path):
    """The loader of the final (E2) records: one file per prime ideal, ..._p<p>[c][d]_xclose.json; complete with all 56 ideals."""
    import json
    one = {"checks": {k: {"source_weight": int(k.split(",")[0]), "mode": int(k.split(",")[1]),
                          "target_weight": int(k.split(",")[0]) + 2 - int(k.split(",")[1]), "blocks": 1, "nonzero_images": 1,
                          "blocks_failing": 0} for k in c269.E2_PAIRS}}           # per-pair checks as in the files of the 21-bit run
    files = []
    for p in c269.PRIMES_21:
        for tag in ("", "c", "d", "cd"):
            f = tmp_path / f"x_p{p}{tag}_xclose.json"
            f.write_text(json.dumps({"p": p, "checks": one["checks"], "failures": 0}))
            files.append(str(f))
    rec = c269.import_xclose(files[:5], out=str(tmp_path / "part.json"))
    assert not rec["complete"] and len(rec["runs"]) == 5
    assert [r["ideal"] for r in rec["runs"] if r["p"] == 2097091][0] == [375455, 178091]
    rec = c269.import_xclose(files, out=str(tmp_path / "all.json"))
    assert rec["complete"] and len({(r["p"], tuple(r["ideal"])) for r in rec["runs"]}) == 56
    R = {k: _run(k) for k in ("certificate", "ranks")}
    R["xclose"], R["bound"] = rec, _run("bound")
    assert c269.preserving(R)["X2_follows"]
    bad = tmp_path / f"x_p{c269.PRIMES_21[0]}_xclose.json"
    bad.write_text(json.dumps({"p": c269.PRIMES_21[0], "checks": one["checks"], "failures": 1}))
    with pytest.raises(AssertionError):
        c269.import_xclose([str(bad)], out=str(tmp_path / "bad.json"))


@pytest.mark.slow
def test_zhu():
    """The Zhu quotients and the level-one relations, computed (about 80 s), equal to the record of the original computation."""
    z = _run("zhu")
    assert z["agrees_with_record"] and z["charged_sectors"] == 18
    c269.check_zhu(z)


@pytest.mark.slow
def test_c2ring_smoke():
    """The first class (q_K = 1/5): the singular line, modules 1, 2, 8, 24, 70, all products in C, B bounded by the record."""
    rec = _run("c2ring", "smoke")
    c = rec["classes"][0]
    assert c["singular_lines"] == [1, 1] and c["dims_plus"] == {"1": 1, "2": 2, "3": 8, "4": 24, "5": 70}
    assert not any(c["bad"].values())


def test_glue_classes():
    from fractions import Fraction as F
    from voaclass.exotic import c269_ring
    g = c269_ring.glue_classes()
    hs = sorted(str(c["h_C"]) for c in g["classes"])
    assert len(g["classes"]) == 24 and hs == sorted(["6/5"] * 6 + ["8/5"] * 6 + ["9/5"] * 6 + ["12/5"] * 6)
    assert all(c["h_C"] + c["nu_A"] / 2 == (2 if c["h_C"] != F(12, 5) else 3) for c in g["classes"])
