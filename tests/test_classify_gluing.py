"""Tests of voaclass.classify.gluing (group G with hosts of central charge 8 and 16): the partner table, the kernels (so(32)
centralizers, the shapes of Minchenko's Table 9, the character test of a copy of e8, iterated cyclic extensions, the closed
form of B_n at level one), a sample of candidates against data/classifications.json, and (slow) every candidate of the
partner table."""
import pytest

from voaclass import classify as cl, data
from voaclass.classify import gluing as G
from voaclass.gluing import partner as P, so32

HOST24 = {160, 161, 310, 311, 365, 249, 250, 288, 292, 246, 306, 309, 38, 217}


def test_partner_table_covers_group_G():
    """Every candidate of method G with a host of central charge 8 or 16 has a partner, with a known argument."""
    want = (set(cl.candidates("G")) - HOST24) | {278}         # No. 278 is recorded under L
    assert set(G.candidates()) == want and len(want) == 89
    for i in G.candidates():
        e = G.partner(i)
        assert e["host"] in (8, 16) and e["argument"] in G.ARGUMENTS and e["uniqueness"]
        assert all(len(g) == len(e["blocks"]) for g in e["generators"])
    assert {i for i in G.candidates() if G.partner(i)["argument"] == "alternative"} == \
        {14, 107, 155, 144, 149, 278, 403, 502, 508, 514}


def test_centralizers_in_so32():
    """No. 550: g2 + g2 on (7 x C^3) + 7 + C^4 has centralizer so(3) + so(4) = A1,14 + A1,1 + A1,1 (paper, Section
    "The two candidates with two VOAs")."""
    targets = [("G2", None, 3), ("G2", None, 1)]
    reps = so32.orthogonal_representations(targets)
    found = [r for r in reps if G.centralizer_dim(r) == 9]
    assert len(found) == 1
    assert G.so32_weight_one(found[0]) == ["A1,1", "A1,1", "A1,14"]


def test_table9_shapes():
    assert G.table9([("A", 2, 6)]) == "sl3 of index 6"
    assert G.table9([("A", 2, 10)]) == "sl3 of index 10"
    assert G.table9([("A", 2, 3)]) is None
    assert G.table9([("A", 2, 1), ("A", 2, 1)]) is None                       # regular
    assert G.table9([("A", 2, 2), ("G2", None, 1)]) == "sl3 + G2"
    assert G.table9([("B", 2, 1), ("A", 3, 1)]) is None                       # indices (1, 1): so5_sl4_classes
    assert G.table9([("B", 2, 2), ("A", 3, 1)]) == "so5 + sl4"
    assert G.table9([("A", 1, 1), ("A", 5, 1), ("A", 2, 1)]) is None


def test_character_test_removes_false_cartan_data():
    """C5 has no Cartan datum of a subalgebra of index 1 in e8: the list of e8.joint_cartan_data (which tests only Weyl
    groups of at most 1152 elements) is cut to nothing."""
    targets = [("A", 1, 1), ("A", 1, 2), ("C", 5, 1)]
    embs, skipped = G.embeddings(targets, 16, 16, hosts=("E8+E8",))
    assert embs == [] and skipped["not a representation"] > 0


def test_iterated_cyclic_extension():
    """Z2 x Z2 current groups on one D_n block are extended one cyclic step at a time; the result is certified."""
    prt = P.Partner(["A1,2", "A1,6", "D5,1"], [[[0], [6], [1, 0, 0, 0, 0]], [[2], [0], [1, 0, 0, 0, 0]]])
    c = data.candidate(96)
    assert len(prt.group) == 4 and P.certify(prt, c["atlas_id"], c["c"], 16)["certified"]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_bn_level_one_closed_form(n):
    a, b = P.block_data(f"B{n},1"), P.block_data(f"B{n},1", kac_peterson=True)
    assert a["labels"] == b["labels"] and a["h"] == b["h"]
    assert max(abs(complex(x) - complex(y)) for ra, rb in zip(a["S"], b["S"]) for x, y in zip(ra, rb)) < 1e-60


def test_conformal_test():
    """No. 40 (c = 8/3 = c(A1,16)): a row is not a combination of A1,16 characters, which excludes the class of sl3 of
    index 6 whose commutant would have V_1 = A1,16.  Control: No. 4, the VOA of A2,1, contains A1,4 conformally."""
    ok, row = G.decomposes(40, ["A1,16"])
    assert not ok and row is not None
    assert G.decomposes(4, ["A1,4"])[0]


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

def _check(i):
    r = G.classify(i)
    e = cl.recorded(i)
    assert r["status"] == "classified", (i, r.get("why"))
    assert r["n_voas"] == e["n_voas"] and e["method"] == "G", i
    return r


@pytest.mark.parametrize("index", [14, 75, 89, 500, 40, 452])
def test_sample(index):
    r = _check(index)
    if index == 500:                          # the so(32) side is closed by the dimension of V_1 alone
        assert r["outcomes"].get("mismatch (dimension of V_1)") == 1
    if index == 40:
        assert any("A1,16" in n for n in r["notes"])
    if index == 452:                          # two embeddings in the records, one Cartan datum here
        assert r["outcomes"].get("match") == 1


def test_through_the_hook():
    r = cl.classify(75)
    assert r["method"] == "G" and not cl.compare(r)


@pytest.mark.slow
@pytest.mark.parametrize("index", [364, 550])
def test_two_voas(index):
    r = _check(index)
    assert r["n_voas"] == 2 and r["distinct"]


def test_369_generator_constant_terms():
    """No. 364 (Step 3): of the ten Cartan data, b_J (J = (1, w5, 7 w1), lowest weight 3) has no constant term for nine, so L(J)
    is not in the double commutant; the tenth, the one that matches, has the constant term 1."""
    r = G.generator_constant_terms(364)
    assert r["generators"] == [[[1, 0, 0, 0, 0, 1, 7, 0], "3"]]
    consts = [d["constant_terms"] for d in r["data"]]
    assert len(consts) == 10 and sorted(consts) == [[0]] * 9 + [[1]]
    assert [d["outcome"] for d in r["data"] if d["constant_terms"] == [1]] == ["match"]
    assert all(d["outcome"] != "match" for d in r["data"] if d["constant_terms"] == [0])


@pytest.mark.slow
def test_full_sweep():
    bad = []
    for i in G.candidates():
        r = G.classify(i)
        if r["status"] != "classified" or r["n_voas"] != cl.recorded(i)["n_voas"]:
            bad.append((i, r.get("why")))
    assert not bad


def test_so5_sl4_index_one_classes():
    """sl4 + so5 of indices (1, 1) in e8: two classes with different decompositions of 248 (No. 265 one VOA)."""
    from voaclass.classify import gluing as g
    r = g.so5_sl4_classes()
    assert set(r) == {"5 + 5x1", "(4 x 2) + 2x1"}
    assert r["(4 x 2) + 2x1"].get(("4", "5")) == 1 and ("4", "5") not in r["5 + 5x1"]
    assert g.table9([("A", 3, 1), ("B", 2, 1)]) is None
    res = g.classify(265)
    assert res["n_voas"] == 1 and "caveat" not in res


EXCEPTIONAL = {47, 96, 108, 184, 185, 225, 227, 229, 261, 268, 364, 456, 528, 539, 550, 570}      # the list of the paper (Lemma "diagonal")


def test_outer_symmetries_sample():
    assert G.exceptional(550)[0]["b"] == [((1, 0), ((0, 1), (0, 1)))]
    assert G.exceptional(96) and G.exceptional(184) and not G.exceptional(336)


@pytest.mark.slow
def test_outer_symmetries_all():
    assert {n for n in G.candidates() if G.exceptional(n)} == EXCEPTIONAL
