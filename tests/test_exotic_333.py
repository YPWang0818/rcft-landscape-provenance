"""No. 333 (voaclass.exotic.c333): the light stages for real, the heavy stages from their shipped records (mock) and with reduced
parameters (smoke), compared with the records."""
import copy
import json
import os

import pytest

from voaclass.exotic import c333, certificate, stage

REC = os.path.join(stage.RECORDS, "333")


def _run(name, mode="mock"):
    return stage.run(c333.STAGES[name], mode, log=None)


def test_group_and_orbit():
    g = _run("group")
    assert g["order"] == 120 and g["isomorphism_to_S5"] and g["irreducible"]
    assert g["centralizer_orbits"] == [[2, [2]], [4, [3]], [8, [5]]]
    o = _run("orbit")
    assert o["orbit_size"] == 15 and o["equals_stored_orbit"] and o["stabilizer_order"] == 8
    assert o["labels_are_the_double_transpositions"] and o["ising_vector_coordinates"] == 26


def test_relations():
    r = _run("relations")
    assert r["ising"] and all(r["omega"].values()) and r["hermitian"]
    assert r["inner_product_by_order_of_st"] == {"2": ["1/32"], "3": ["1/256"], "5": ["3/512"]}
    assert r["2A"]["triples_are_klein_groups"] and r["2A"]["bijection_with_points"] and r["2A"]["w_on_its_e"]
    assert r["U2"]["rank_mod_P"] == 20 and r["U2"]["orbit_and_products_in_U2"] and r["U2"]["closed_in_weight_two"]


def test_unitarity_and_arithmetic():
    u = _run("unitarity")
    assert u["theta_respects_products"] and u["V1"]["H_positive_definite"] and u["V2"]["H_positive_definite"]
    t = _run("two_a")
    assert t["h_upper"] == "5/2" and t["h_lower"] == "1/10"
    c = _run("category")
    assert c["rank_solutions"] == [[[0, 1], [1, 0], [1, 1], [1, 1], [1, 1]]] and c["dim_C"] == ["672", "384"]
    m = _run("moment")
    assert all(e["negative"] for e in m["main"] + m["variant_weight4_hmin_1_16"])
    d = _run("datum")
    assert d["c5"] == ["B11-00075", "B11-00079"] and len(d["hits"]) == 4


def test_polar():
    """Certified (voaclass.vvmf.certify): dim <= 1 for both data; B11-00079's vacuum q^1 coefficient is 8 (not 0); B11-00075 = No. 333."""
    p = _run("polar")
    assert c333.check_polar(p)
    assert p["B11-00079"]["vacuum_balls"][1].startswith("[8.000000000 +/-")
    bad = copy.deepcopy(p)
    bad["B11-00079"]["vacuum_q1_excludes_0"] = False
    with pytest.raises(AssertionError):
        c333.check_polar(bad)


def test_shipped_records_are_consistent():
    st = c333.STAGES["certificate"]
    rec = st.shipped()
    c333.check_certificate(rec)
    # the shipped record: the paper's 21-bit run (48 ideals) or this repository's full run on 62-bit primes (16 ideals)
    assert (len(rec["runs"]) == 48 and rec["source"] == "21-bit run") or (len(rec["runs"]) == 16 and rec.get("bits") == 62)
    bad = copy.deepcopy(rec)
    bad["runs"][3]["rank_W"][5] = 1100
    with pytest.raises(AssertionError):
        c333.check_certificate(bad)
    bad = copy.deepcopy(rec)
    bad["runs"][0]["p"] = 2097095
    with pytest.raises(AssertionError):
        c333.check_certificate(bad)


def test_certificate_smoke():
    """One prime ideal over a 62-bit prime, w_max = 4: ranks 1, 0, 20, 80, 335 and 160 non-zero images, as in the record."""
    rec = _run("certificate", "smoke")
    assert rec["runs"][0]["rank_W"] == [1, 0, 20, 80, 335] and rec["runs"][0]["failures"] == 0
    assert rec["runs"][0]["checked"] == 160


def test_bound_record():
    """The shipped bound: the complete norm table (every mode of the letters between weights <= 5), B = 10^63.618 recomputed from
    it, 63.62 its value rounded up, four 62-bit primes; a dropped table or a changed B is refused."""
    rec = c333.STAGES["bound"].shipped()
    c333.check_bound(rec)
    assert rec["wmax"] == 5 and abs(rec["log10_B"] - 63.618) < 0.001 and len(rec["primes_62bit"]) == 4
    assert rec.get("code_commit")
    bad = copy.deepcopy(rec)
    bad["entries"] = [e for e in bad["entries"] if not (e["k"] == 4 and e["kt"] == 5)]
    bad["log10_B"] = certificate.adjoint_bound_from_norms(bad["entries"], 5)["log10_B"]
    with pytest.raises(AssertionError):
        c333.check_bound(bad)
    bad = copy.deepcopy(rec)
    for e in bad["entries"]:                     # the raising table from weight 4 to 5 lies on the worst path
        if e["k"] == 4 and e["kt"] == 5:
            e["norm"] *= 10
    with pytest.raises(AssertionError):
        c333.check_bound(bad)
    # the weight-preserving letter at w_max is not used (y_(1) only below w_max): changing it leaves B unchanged
    ok = copy.deepcopy(rec)
    next(e for e in ok["entries"] if e["k"] == e["kt"] == 5)["norm"] *= 10
    c333.check_bound(ok)


@pytest.mark.slow
def test_bound_smoke():
    """w_max = 4: the norm tables agree with those of the record (compare_bound)."""
    rec = _run("bound", "smoke")
    assert rec["wmax"] == 4


def test_ranks_weight4():
    """The ranks stage (light, 3 minutes at w_max = 5) at w_max = 4."""
    rec = c333.stage_ranks({"wmax": 4})
    assert rec["rank_R"] == {"1": 35, "2": 240, "3": 1175, "4": 4575}
    assert rec["rank_Dprime"] == {"3": 20, "4": 285}


@pytest.mark.slow
def test_verify_mock():
    res = c333.verify("mock", log=None)
    assert res["ok"], [s["label"] for s in res["statements"] if not s["ok"]]
    json.dumps(res, default=str)
