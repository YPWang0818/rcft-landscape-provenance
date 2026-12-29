"""Stage B (voaclass.viable): the tests from the currents, the embeddings, the commutant test, the records and their check
(doc/stage-b-viable.md)."""
import copy
import json
import os
from fractions import Fraction as F

import pytest

from voaclass import data
from voaclass.viable import commutant, currents, embeddings, lie, nilpotent, partners, run, smallhosts, vectors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(ROOT, "data", "viable")


def _vector(number):
    cand = data.candidate(number)
    L = vectors.load(cand["atlas_id"])
    v = next(v for v in L["vectors"] if (v["number"] == number if isinstance(number, int)
                                         else v["number"] is None and v["stage_a"] == "consistent"
                                         and run._stage_a_name(v["key"]) == number))
    return L, v, currents.Vector(v["c"], v["h"], v["rows"], L["basis"])


# --- Lie algebras and embeddings ----------------------------------------------------------------------------------------

def test_irreps_index_and_level():
    for name in ("A2", "B3", "C3", "G2", "F4", "E8"):
        dim, h = lie.info(name)
        adj = next(p for p in lie.irreps(name, dim) if p.dim == dim and p.hw == embeddings.adjoint_hw(name))
        assert adj.index == 2 * h and adj.level == 2


def test_nilpotent_orbit_counts():
    assert [len(nilpotent.characteristics(g)) for g in ("E6", "E7", "E8")] == [20, 44, 69]


def test_e7_a1_in_e8():
    (opt,) = embeddings.options("E8", (("E7", 1), ("A1", 1)))
    assert opt.kind == "regular"
    assert dict(opt.irreps) == {(embeddings.adjoint_hw("E7"), None): 1, (None, (2,)): 1, ((0, 0, 0, 0, 0, 0, 1), (1,)): 1}


def test_classical_and_exceptional_g2():
    assert [o.kind for o in embeddings.options("D4", (("G2", 1),))] == ["classical"]
    assert len(embeddings.options("E8", (("G2", 1), ("F4", 1)))) == 1
    assert embeddings.options("E6", (("A1", 16),)) == ()          # no sl2 of index 16 in e6


def test_companion_example_currents():
    """Ex(C3,2 x D7,1) in the 69 algebras: the centralizers have dimensions 19, 20, 25, 27, 35, 39, 43, 55, 81."""
    res = commutant.attainable((("C3", 2), ("D7", 1)), None)
    assert sorted({k[0] for prof in res.values() for k in prof}) == [19, 20, 25, 27, 35, 39, 43, 55, 81]


# --- partners -----------------------------------------------------------------------------------------------------------

def test_partner_parsing():
    assert partners.factor("[SO(24)_1 x SO(3)_1]/Z_2") == [("D12", 1), ("A1", 2)]
    assert partners.factor("SU(2)_12 D") == [("A1", 12)]
    p = {"names": ["G2,1", "[SO(8)_1 x SO(8)_3]/Z_2^2"], "c": "242/15", "rows": [[1, 14 + 28 + 28]]}
    assert partners.algebra(p)[0] == [("D4", 1), ("D4", 3), ("G2", 1)]
    assert partners.algebra(dict(p, rows=[[1, 71]]))[0] is None                     # a new current


def test_conjugate_map_exact():
    assert smallhosts.conjugates("B09-00150")[0][0] == "B09-00149"


# --- the tests from the currents --------------------------------------------------------------------------------------

@pytest.mark.parametrize("number,verdict", [("B09-00082/3,4", "excluded"), (196, "candidate"), (1, "candidate")])
def test_currents(number, verdict):
    _, _, vec = _vector(number)
    res = currents.test(vec)
    assert res["verdict"] == verdict
    if verdict == "excluded":
        _, _, vec2 = _vector(number)
        assert currents.check(vec2, json.loads(json.dumps(res, default=str)))


def test_currents_tamper():
    """A changed multiplier of a stored Farkas or dual vector is refused."""
    _, _, vec = _vector("B09-00082/3,4")
    res = json.loads(json.dumps(currents.test(vec), default=str))
    bad = copy.deepcopy(res)
    entry = next(e for e in bad["certificate"]["lp"] if e.get("cert_lo") or e.get("empty"))
    cert = entry.get("empty") or entry["cert_lo"]
    t, v = cert["y"][0]
    cert["y"][0] = [t, str(F(v) * 2 + 1)]
    _, _, vec2 = _vector("B09-00082/3,4")
    with pytest.raises(ArithmeticError):
        currents.check(vec2, bad)


# --- the commutant test -----------------------------------------------------------------------------------------------

def test_commutant_222_host8_and_control_14():
    """No. 220 with the identified partner No. 219 (host V_E8) is excluded; No. 14 with its partners is not."""
    for number, excluded in ((220, True), (14, False)):
        L, v, _ = _vector(number)
        ps = [p for p in smallhosts.partners(v["atlas_id"]) if partners.algebra(p)[0]]
        assert ps
        res = [commutant.test(L["datum"], L["R"], v["rows_true"], p, L["auts"], partners.algebra(p)[0], host_c=p["host"],
                              glue_check=p["glue_check"])["excluded"] for p in ps]
        assert any(res) == excluded


# --- the records ------------------------------------------------------------------------------------------------------

def _load(name):
    with open(os.path.join(REC, name)) as f:
        return json.load(f)


def test_summary():
    s = _load("summary.json")
    assert s["orbits"] == 734 and s["arrangements"] == 971 and s["candidates"] == 597
    assert s["excluded_by_currents_among_608"] == list(run.TARGET_12)
    assert [x["key"] for x in s["excluded_by_gluing"]] == [run.B10_00303]
    assert all(v == "viable" or v.startswith("viable;") for v in s["the 10"].values())
    assert s["viable"] == 596 and s["excluded_by_commutant"] == []
    assert [x["number"] for x in s["beyond_definition"]["excluded_among_viable"]] == [220]


def test_no_identified_candidate_excluded():
    ident = {x["index"] for x in _load(os.path.join("..", "identifications.json"))["identifications"]}
    s = _load("summary.json")
    assert not ident & set(s["excluded_by_currents_among_608"])
    assert not ident & {x["number"] for x in s["excluded_by_commutant"]}
    assert not ident & {x["number"] for x in s["beyond_definition"]["excluded_among_viable"]}


def test_record_currents_checks_on_a_sample():
    """The stored certificates of three excluded vectors verify and give the verdict again."""
    cur = _load("currents.json")
    sample = [v for r in cur["data"] for v in r["vectors"] if v["number"] is None and v["stage_a"] == "consistent"
              and run._stage_a_name(v["key"]) in ("B08-00290/0,1,2", "B12-00200/1,1,0", "B12-01183/1,2,0,0")]
    assert len(sample) == 3
    for r in sample:
        L = vectors.load(r["key"].split("/")[0])
        v = next(x for x in L["vectors"] if x["key"] == r["key"])
        assert currents.check(currents.Vector(v["c"], v["h"], v["rows"], L["basis"]), r)
