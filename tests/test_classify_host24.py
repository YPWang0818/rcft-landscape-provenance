"""Tests of voaclass.classify.host24 (group G, hosts of central charge 24): the representation and Schellekens-list
kernels, the glue codes and their orbits, the Griess algebra of No. 38, the parafermion characters of No. 217, and the
fourteen candidates against data/classifications.json."""
from fractions import Fraction as F

import pytest

from voaclass import classify as cl
from voaclass.classify import host24 as H
from voaclass.vvmf import engine

# the admissible current algebras need the C engine when logs/classify/ is cold
needs_engine = pytest.mark.skipif(not engine.available(), reason="c-src/vvmf is not built (make -C c-src/vvmf)")

FOURTEEN = {38, 160, 161, 217, 246, 249, 250, 288, 292, 306, 309, 310, 311, 365}


def test_the_candidates_are_those_of_the_data():
    """The fourteen candidates of the c = 24 hosts are recorded under G."""
    assert set(H.CANDIDATES) == FOURTEEN
    assert all(cl.recorded(i)["method"] == "G" for i in FOURTEEN)
    assert {i: cl.hypotheses(i, "G") for i in FOURTEEN if cl.hypotheses(i, "G")} == {
        217: ["mtc"], 306: ["commutant"], 309: ["commutant"]}
    assert cl.FAMILIES["G"][0] == "voaclass.classify.host24"


def test_other_candidates_are_open():
    assert H.classify(1)["status"] == "open"
    assert H.classify(313)["status"] == "open"


def test_representations():
    # sp(6) in sl(18) with index 3: only 6 x C^3, centralizer sl(3)
    reps = [r for r in H.representations((("C", 3),), 18, "complex", (3,)) if r["index"] == (3,)]
    assert len(reps) == 1 and reps[0]["parts"] == ((((1, 0, 0),), 3, "complex"),) and reps[0]["centralizer"] == 8
    # sp(6) in so(20): 6 + 6 (index 1, centralizer so(8) + sp(2)) and 14 (index 2, centralizer so(6))
    so20 = sorted((int(r["index"][0]), r["centralizer"]) for r in H.representations((("C", 3),), 20, "orthogonal", (3,)))
    assert so20 == [(1, 31), (2, 15)]
    # the 56 restricted to sp(6) has index 12 or 36 (Sym^3 6), never 24
    assert H._e7_index_of_sp6() == [1, 3]
    # su(4) of index 3 in sl(12): centralizers 4, 5, 8; in so(6) only the vector 6
    assert H._su4_options() == {"index_3_in_sl12": [4, 5, 8], "in_so6": [(1, 0)]}
    # so(12) in so(48): 12 x C^3 has index 3 and centralizer so(3)
    r = [x for x in H.representations((("D", 6),), 48, "orthogonal", (3,)) if x["index"] == (3,) and x["trivial"] == 12]
    assert len(r) == 1 and r[0]["centralizer"] == 3 + 66


def test_level_filter():
    assert list(H.level_filter((("E", 8, 3),))) == ["E8,1^3"]
    so12 = H.level_filter((("D", 6, 3), ("D", 6, 1)))
    assert {a: sorted({s["centralizer"] for s in v}) for a, v in so12.items()} == \
        {"D24,1": [3], "D12,1^2": [1], "D6,1^4": [0]}
    assert list(H.level_filter((("A", 6, 3), ("A", 6, 1)))) == ["A6,1^4"]
    sl9 = H.level_filter((("A", 8, 3),), ["A8,1^3", "C8,1 F4,1^2", "E7,2 B5,1 F4,1", "A15,1 D9,1", "E8,1^3", "D16,1 E8,1"])
    assert {a: sorted({s["centralizer"] for s in v}) for a, v in sl9.items()} == {"A8,1^3": [0], "E8,1^3": [0]}


def test_d6_codes_and_orbits():
    for host, dim1, auts, passing in (("D24,1", 1128, 192, 32), ("D12,1^2", 552, 32, 16), ("D6,1^4", 264, 24, 8)):
        e = H.so12_embeddings(host)
        assert e["code"]["ok"] and e["code"]["dim_H1"] == dim1
        assert e["automorphisms"] == auts and e["with_currents"] == passing
        assert e["orbits"] == [passing] and e["subalgebra_orbits"] == 1


def test_a6_code():
    e = H.su7_embeddings()
    assert e["code_words"] == 49 and e["weights"] == ["0", "2", "3"] and e["code_ok"]
    assert e["automorphisms"] == 24 and e["subalgebras"] == 16 and e["with_current"] == 4 and e["orbits"] == [4]


def test_griess_algebra_of_no_38():
    g = H.griess_3c()
    assert g["ok"] and g["inner_e12_e13"] == "1/256" and g["c_check"] == "16/11" and g["ising_vectors"] == 3
    assert g["product"] == "e12 e13 = 1/32 (e12 + e13) -1/32 e23"


def test_parafermion_characters():
    pf = H.parafermion_check([1, 0, 9, 22])
    assert pf["ok"]
    assert sorted(pf["lowest_weights"].values()) == [0, 2, 2, 2, 2, 2, 2, 3, 3]
    assert pf["characters"]["(0, 0)"] == [1, 0, 3, 8]


@pytest.mark.parametrize("index", sorted(set(H.CANDIDATES) - {217, 246, 288, 306, 309}))
def test_argument_without_current_algebras(index):
    """The arguments that do not use the admissible current algebras run without the C engine."""
    r = H.classify(index)
    assert r["status"] == "classified" and r["n_voas"] == 1


@needs_engine
@pytest.mark.parametrize("index", sorted(FOURTEEN))
def test_candidate(index):
    r = cl.classify(index)
    assert r["status"] == "classified" and r["method"] == "G" and r["n_voas"] == 1
    g = r["details"]["G:host24" if "G:host24" in r["details"] else "G"]      # the key is "G" while it is G's only module
    assert g["status"] == "classified" and g["argument"] == H.ARGUMENTS[index]
    assert cl.compare(r) == []


def test_details_of_so16():
    s = H.classify(310)["steps"]
    assert sorted(s["matching_hosts"]) == ["D8,1^3", "E8,1^3"] and s["classes"] == 1
    assert H.classify(311)["steps"]["matching_hosts"]["D16,1 E8,1"]["orbits"] == 1


@needs_engine
def test_details_of_219_and_249():
    s = H.classify(217)["steps"]
    assert s["partner_modules_below_1"] == [("0", 1), ("3/4", 80), ("5/6", 84), ("5/6", 84)]
    assert {t: c["dim_H1"] for t, c in s["cases"].items()} == {0: 240, 1: 408, 2: 576, 3: 744}
    s = H.classify(246)["steps"]
    assert s["solutions_dimU'2_m"] == [(1, 1), (3, 0)] and s["allowed"] == [(3, 0)]
    assert F(H.classify(309)["steps"]["h_tau"]) == F(2, 5)
