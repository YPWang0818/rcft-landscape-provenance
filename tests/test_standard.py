"""The standard constructions (voaclass.standard): blocks, simple-current extensions, named models, explicit gluings."""
import collections
import copy
from fractions import Fraction as F

import pytest

from voaclass import data, identify, standard
from voaclass.standard import blocks, catalogue, explicit, extension

MISLABELLED = set()          # candidates whose specification is known to be wrong (none)
CANDIDATES = standard.candidates()


def multiset(mods):
    return collections.Counter((F(h), tuple(s)) for h, s in mods)


def block_modules(key, n=12):
    b = blocks.block(key)
    return multiset((b.h(x), b.series(x, n)) for x in b.labels())


def sce(keys, gens, n=12):
    return multiset(extension.characters(keys, extension.extension(keys, gens), n))


# ---------------------------------------------------------------------------
# every candidate of the family
# ---------------------------------------------------------------------------

def test_counts():
    kinds = collections.Counter(identify.identification(i)["kind"] for i in CANDIDATES)
    assert kinds == {"catalogue": 260, "sce": 194, "explicit": 12}


@pytest.mark.parametrize("index", [pytest.param(i, marks=pytest.mark.xfail(
    strict=True, reason="labels 10 and 11 of the referenced candidate 459 are exchanged in the specification"))
    if i in MISLABELLED else i for i in CANDIDATES])
def test_candidate(index):
    res = standard.verify(index, 16)
    assert res["identified"] is True and res["coefficients"] == 16
    assert res["modules"] == data.candidate(index)["rank"]


@pytest.mark.parametrize("index", [i for i in CANDIDATES if identify.identification(i)["kind"] in ("catalogue", "sce")][::9])
def test_central_charge_and_truncation(index):
    spec = identify.identification(index)["spec"]
    assert standard.central_charge(spec) == F(data.candidate(index)["c"])
    short, full = standard.build(spec, 5), standard.build(spec, 16)
    assert [(h, s[:5]) for h, s in full] == short


def test_products_with_other_kinds():
    # candidate 248 is the product of A_{1,1} with a referenced candidate: voaclass.identify multiplies
    assert identify.verify(248)["identified"] is True


def test_unknown_kind():
    with pytest.raises(KeyError):
        standard.build({"kind": "vl_plus"}, 4)
    with pytest.raises(KeyError):
        standard.verify(89)


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------

def test_series_helpers():
    assert blocks.mul([1, 1, 1], [1, -1], 3) == [1, 0, 0]
    assert list(blocks.euler(8)) == [1, -1, -1, 0, 0, 1, 0, 1]
    assert list(blocks.partitions(1, 8)) == [1, 1, 2, 3, 5, 7, 11, 15]
    assert blocks.mul(blocks.euler(12), blocks.partitions(1, 12), 12) == [1] + [0] * 11
    assert blocks.mul(blocks.partitions(2, 12), blocks.partitions(3, 12), 12) == list(blocks.partitions(5, 12))


def test_ising():
    b = blocks.block("M(4,3)")
    assert b.c == F(1, 2) and sorted(b.h(x) for x in b.labels()) == [0, F(1, 16), F(1, 2)]
    assert b.series((1, 1), 9) == [1, 0, 1, 1, 2, 2, 3, 3, 5]
    assert b.series((2, 1), 9) == [1, 1, 1, 1, 2, 2, 3, 4, 5]
    assert b.series((1, 2), 9) == [1, 1, 1, 2, 2, 3, 4, 5, 6]
    assert b.canonical((2, 3)) == (1, 1) and b.act((2, 1), (1, 1)) == (1, 3) == b.canonical((2, 1))
    assert b.act((2, 1), (1, 2)) == (1, 2)
    with pytest.raises(ValueError):
        b.act((1, 2), (1, 1))
    with pytest.raises(ValueError):
        blocks.Minimal(6, 4)


def test_minimal_models_are_unitary_series():
    for m in range(3, 9):
        b = blocks.block(f"M({m + 1},{m})")
        assert b.c == 1 - F(6, m * (m + 1)) and len(b.labels()) == m * (m - 1) // 2
        J = (m - 1, 1)
        assert b.h(J) == F((m - 1) * (m - 2), 4)
        assert all(b.act(J, b.act(J, x)) == x for x in b.labels())


def test_affine_block():
    b = blocks.block("A1,4")
    assert b.c == 2 and b.labels() == [(i,) for i in range(5)] and b.vacuum() == (0,)
    assert b.currents() == [(0,), (4,)] and b.act((4,), (1,)) == (3,)
    with pytest.raises(ValueError):
        b.act((2,), (0,))
    assert b.series((0,), 5) == [1, 3, 9, 22, 51]          # generic up to q^4: the null vector has weight 5
    e7 = blocks.block("E7,1")
    assert e7.c == 7 and [e7.h(J) for J in e7.currents()] == [0, F(3, 4)]
    assert e7.series(e7.currents()[1], 3) == [56, 968, 7504]
    assert [blocks.block("E6,1").h(J) for J in blocks.block("E6,1").currents()] == [0, F(2, 3), F(2, 3)]
    assert sorted(blocks.block("D4,1").h(J) for J in blocks.block("D4,1").currents()) == [0, F(1, 2), F(1, 2), F(1, 2)]
    assert blocks.block("G2,3").currents() == [(0, 0)]
    with pytest.raises(ValueError):
        blocks.block("H3,1")


@pytest.mark.parametrize("key,order", [("A4,2", 5), ("B3,2", 2), ("C3,2", 2), ("D5,1", 4), ("D6,1", 4), ("E6,1", 3),
                                       ("E7,1", 2), ("A2,6", 3), ("F4,1", 1)])
def test_affine_simple_currents_form_the_centre(key, order):
    b = blocks.block(key)
    J = b.currents()
    assert len(J) == order and b.vacuum() in J
    for x in J:
        assert sorted(b.act(x, y) for y in J) == sorted(J)                    # a group
        assert sorted(b.act(x, y) for y in b.labels()) == sorted(b.labels())    # acting by permutations
    # the monodromy charge is a character: Q_J(x) + Q_K(x) = Q_{JK}(x) mod 1
    for x in J:
        for y in J:
            for lab in b.labels()[:12]:
                q = lambda j, m: b.h(j) + b.h(m) - b.h(b.act(j, m))
                assert (q(x, lab) + q(y, lab) - q(b.act(x, y), lab)).denominator == 1


def test_diagram_automorphisms_reject_wrong_numbering():
    b = blocks.Affine("D", 5, 1)
    blocks._CHECKED.discard("D5")
    b._auts = [[1, 2, 0, 3, 4, 5]]
    with pytest.raises(AssertionError):
        b._check()
    blocks._CHECKED.discard("D5")
    b._auts = blocks.diagram_automorphisms("D", 5)
    b._check()


def test_lattice_blocks_agree_with_affine_level_one():
    assert block_modules("U1(2)") == block_modules("A1,1")
    assert block_modules("Lattice[[2]]") == block_modules("A1,1")
    assert block_modules("Lattice[[2,-1],[-1,2]]") == block_modules("A2,1")
    assert block_modules("Lattice[[4]]") == block_modules("U1(4)")
    b = blocks.block("Lattice[[2,1],[1,4]]")
    assert b.c == 2 and len(b.labels()) == 7 and b.h(0) == 0
    assert sorted(b.h(a) for a in b.labels()) == [0, F(1, 7), F(1, 7), F(2, 7), F(2, 7), F(4, 7), F(4, 7)]
    # x^2 + xy + 2y^2 takes the value 1 twice and 2 four times: 1 + (2 + 2) q + (4 + 2 * 2 + 5) q^2
    assert b.series(0, 3) == [1, 4, 13]
    with pytest.raises(ValueError):
        blocks.Lattice([[1]])


def test_u1():
    b = blocks.block("U1(12)")
    assert [b.h(a) for a in (0, 1, 6, 11)] == [0, F(1, 24), F(3, 2), F(1, 24)]
    assert b.act(7, 8) == 3 and b.series(0, 5) == [1, 1, 2, 3, 5]
    assert b.series(6, 3) == [2, 2, 4]


def test_su2_refined():
    # level 1, vacuum module: the basic representation, 1 + (y^2 + 1 + y^-2) q + ...
    r = blocks.su2_refined(1, 0, 4)
    assert r[0] == {0: 1} and r[1] == {-2: 1, 0: 1, 2: 1} and r[2] == {-2: 1, 0: 2, 2: 1}
    for k, j in ((3, 2), (7, 5), (16, 16)):
        ref = blocks.su2_refined(k, j, 8)
        assert [sum(d.values()) for d in ref] == blocks.block(f"A1,{k}").series((j,), 8)
        assert all(d.get(x) == d.get(-x) for d in ref for x in d)


def test_parafermions():
    assert block_modules("PF2") == block_modules("M(4,3)")
    assert block_modules("PF3") == block_modules("Potts3")
    for k in (4, 5, 9, 16):
        b = blocks.block(f"PF{k}")
        assert len(b.labels()) == k * (k + 1) // 2 and b.c == F(2 * (k - 1), k + 2)
        assert b.h((0, 2)) == F(k - 1, k)
        assert b.canonical((k, k)) == (0, 0) and b.act((0, 2), (k, k - 2)) == (0, 0)
    # L_sl2(k) is the extension of V_{sqrt(2k) Z} (x) K(sl_2, k) by Z_k
    for k in (2, 3, 4, 7):
        assert sce([f"U1({2 * k})", f"PF{k}"], [[2, [0, 2]]]) == block_modules(f"A1,{k}")


def test_potts_blocks():
    assert block_modules("Potts3") == sce(["M(6,5)"], [[[4, 1]]])
    assert block_modules("TriPotts3") == sce(["M(7,6)"], [[[5, 1]]])
    b = blocks.block("TriPotts3")
    assert b.c == F(6, 7) and len(b.labels()) == 9
    assert [b.h((0, j)) for j in range(3)] == [0, F(4, 3), F(4, 3)]
    assert b.series((0, 0), 6) == [1, 0, 1, 1, 2, 3]            # L(6/7, 0) + L(6/7, 5)
    assert b.act((0, 1), (2, 2)) == (2, 0)
    with pytest.raises(ValueError):
        b.act((1, 0), (0, 0))


# ---------------------------------------------------------------------------
# simple-current extensions
# ---------------------------------------------------------------------------

def test_extension_known_cases():
    # SU(2)_4 of type D is SU(3)_1; the fixed point (2) gives two modules
    assert sce(["A1,4"], [[[4]]]) == block_modules("A2,1")
    mods = extension.extension(["A1,4"], [[[4]]])
    assert [(m["h"], m["stabiliser"], m["copy"]) for m in mods] == [(0, 1, 0), (F(1, 3), 2, 0), (F(1, 3), 2, 1)]
    # D_8 at level 1 extended by a spinor is E_8 at level 1; D_4 by all its currents (triality) is not integral
    assert sce(["D8,1"], [[[0, 0, 0, 0, 0, 0, 0, 1]]]) == block_modules("E8,1")
    assert block_modules("E8,1") == collections.Counter({(F(0), (1, 248, 4124, 34752, 213126, 1057504, 4530744,
                                                                17333248, 60655377, 197230000, 603096260,
                                                                1749556736)): 1})
    # E_7 x A_1 at level 1 extended by (56, 2) is E_8
    assert sce(["E7,1", "A1,1"], [[[0, 0, 0, 0, 0, 0, 1], [1]]]) == block_modules("E8,1")
    # the Z_3 extension of SU(3)_3 is SO(8)_1: the fixed point gives three modules
    assert sce(["A2,3"], [[[3, 0]]]) == block_modules("D4,1")
    assert max(m["stabiliser"] for m in extension.extension(["A2,3"], [[[3, 0]]])) == 3


def test_extension_refuses_non_integral_currents():
    with pytest.raises(ValueError, match="not an integer"):
        extension.extension(["A1,2"], [[[2]]])
    with pytest.raises(ValueError):
        extension.extension(["A1,2", "A1,2"], [[[2]]])
    with pytest.raises(ValueError, match="not a simple current"):
        extension.extension(["A1,4"], [[[2]]])


def test_extension_without_generators_is_the_product():
    mods = extension.extension(["A1,1", "M(4,3)"])
    assert len(mods) == 6 and all(m["stabiliser"] == 1 for m in mods)
    assert sce(["A1,1", "M(4,3)"], []) == multiset(
        (h1 + h2, blocks.mul(s1, s2, 12)) for (h1, s1), n1 in block_modules("A1,1").items()
        for (h2, s2), n2 in block_modules("M(4,3)").items())


def test_two_generators():
    spec = identify.identification(184)["spec"]
    P = extension.Product(spec["blocks"], spec["generators"])
    assert len(P.group) == 9 and all(P.h(J).denominator == 1 for J in P.group)
    assert len(extension.extension(spec["blocks"], spec["generators"])) == 9


def test_is_cyclic():
    add = lambda a, b: tuple((x + y) % m for x, y, m in zip(a, b, (2, 2)))
    assert not extension._is_cyclic([(0, 0), (0, 1), (1, 0), (1, 1)], add, (0, 0))
    add4 = lambda a, b: ((a[0] + b[0]) % 4,)
    assert extension._is_cyclic([(i,) for i in range(4)], add4, (0,))


# ---------------------------------------------------------------------------
# named models
# ---------------------------------------------------------------------------

def test_every_name_of_the_data_is_known():
    names = {m for i in CANDIDATES for m in identify.identification(i)["spec"].get("models", [])}
    assert len(names) == 65
    for name in names:
        keys, gens = catalogue.model(name)
        P = extension.Product(keys, gens)
        assert len(P.group) in (1, 2, 3)


def test_names():
    assert catalogue.model("SU(2)_3") == (["A1,3"], [])
    assert catalogue.model("SO(7)_1") == (["B3,1"], [])
    assert catalogue.model("SO(16)_1") == (["D8,1"], [])
    assert catalogue.model("Sp(8)_1") == (["C4,1"], [])
    assert catalogue.model("(E7)_1") == (["E7,1"], [])
    assert catalogue.model("M(5,4)") == (["M(5,4)"], [])
    assert catalogue.model("U(1)_6") == (["U1(6)"], [])
    assert catalogue.model("SU(2)_8 D") == (["A1,8"], [[[8]]])
    assert catalogue.model("[SU(2)_6 x SO(3)_1]/Z_2") == (["A1,6", "A1,2"], [[[6], [2]]])
    assert catalogue.model("[SU(2)_6 x SO(4)_1]/Z_2") == (["A1,6", "A1,1", "A1,1"], [[[6], [1], [1]]])
    assert catalogue.model("[SU(2)_6 x SO(2)_1]/Z_2") == (["A1,6", "U1(4)"], [[[6], 2]])
    assert catalogue.model("[SU(2)_5 x Sp(6)_1]/Z_2") == (["A1,5", "C3,1"], [[[5], [0, 0, 1]]])
    assert catalogue.model("calE_1") == (["U1(4)", "M(5,4)"], [[2, [3, 1]]])
    assert catalogue.model("calE_5") == (["D5,1", "M(5,4)"], [[[1, 0, 0, 0, 0], [3, 1]]])
    for bad in ("SU(2)_6 D", "Monster", "[SU(3)_1 x SU(3)_1]/Z_2", "SO(4)_2"):
        with pytest.raises(KeyError):
            catalogue.model(bad)


def test_named_extensions():
    # the currents of the names [X x Y]/Z_2 have weight 2 (3 for SU(2)_1 x SU(2)_11)
    for name, h in (("[SU(2)_6 x SO(9)_1]/Z_2", 2), ("[SU(2)_7 x SU(2)_1]/Z_2", 2), ("[SU(2)_1 x SU(2)_11]/Z_2", 3),
                    ("[SU(2)_3 x SU(2)_5]/Z_2", 2), ("[SU(2)_5 x Sp(6)_1]/Z_2", 2), ("[SU(2)_6 x SU(4)_1]/Z_2", 2),
                    ("calE_4", 2), ("SU(3)_6/Z_3", 2), ("SU(2)_12 D", 3)):
        keys, gens = catalogue.model(name)
        P = extension.Product(keys, gens)
        assert sorted(P.h(J) for J in P.group)[1] == h
    assert standard.build({"kind": "catalogue", "models": ["Potts(W3)"]}, 6) == \
        [(h, s) for h, s in standard.build({"kind": "sce", "blocks": ["Potts3"], "generators": []}, 6)]
    # the vector module of so(n) at level 1 has weight 1/2 and n states of lowest weight
    for n in (5, 6, 7, 8, 11, 16):
        keys, vec = catalogue._so(n)
        b = blocks.block(keys[0])
        assert b.h(blocks.label(vec[0])) == F(1, 2) and b.series(blocks.label(vec[0]), 1) == [n] and b.c == F(n, 2)


# ---------------------------------------------------------------------------
# explicit gluings
# ---------------------------------------------------------------------------

EXPLICIT = [i for i in CANDIDATES if identify.identification(i)["kind"] == "explicit"]


@pytest.mark.parametrize("index", EXPLICIT)
def test_explicit_consistency(index):
    spec = identify.identification(index)["spec"]
    res = explicit.check(spec)
    assert res["vacuum"] and res["disjoint"] and res["copies"] == 0
    refs = identify.references(spec)
    if index in MISLABELLED:
        assert res["simple_current_extension"] is False
    elif refs:                                  # a block times a referenced candidate: a simple-current extension
        assert res["simple_current_extension"] is True and not res["gluing_record"]
    else:                                       # a gluing along a subcategory that is not pointed
        assert res["simple_current_extension"] is None
    assert res["gluing_record"] == (index in (33, 134, 237, 254, 259, 562))


def test_extensions_by_minimal_models():
    # candidate 6: E6,1 x L(6/7, 0) + L(6/7, 5) extended by the Z_3 current (27, half of the fixed point of weight 4/3)
    spec = identify.identification(6)["spec"]
    assert spec["blocks"] == ["E6,1", "TriPotts3"]
    tri = blocks.block("TriPotts3")
    assert tri.h((0, 1)) == F(4, 3) and blocks.block("E6,1").h((1, 0, 0, 0, 0, 0)) == F(2, 3)
    mods = sorted(standard.build(spec, 4))
    assert [h for h, _ in mods] == [0, F(1, 7), F(5, 7)] and mods[0][1] == [1, 78, 784, 5271]
    # candidate 33: F4,1 and M(6,5) glued along the Fibonacci subcategories {0, 26} and {(1,1), (3,1)}
    spec = identify.identification(33)["spec"]
    f4, m65 = blocks.block("F4,1"), blocks.block("M(6,5)")
    assert f4.h((0, 0, 0, 1)) + m65.h((3, 1)) == 2
    assert [m65.h((1, s)) + 0 for s in range(1, 6)] == [0, F(1, 8), F(2, 3), F(13, 8), 3]
    assert sorted(h for h, _ in standard.build(spec, 2)) == [0, F(1, 8), F(5, 8), F(2, 3), 1]


def test_explicit_recognises_a_simple_current_extension():
    # SU(2)_4 of type D written out, with its fixed point listed twice
    spec = {"kind": "explicit", "blocks": ["A1,4"],
            "modules": [[[[[0]], 1], [[[4]], 1]], [[[[2]], 1]], [[[[2]], 1]]]}
    assert multiset(standard.build(spec, 10)) == block_modules("A2,1", 10)
    res = explicit.check(spec)
    assert res == {"vacuum": True, "disjoint": True, "copies": 1, "gluing_record": False,
                   "simple_current_extension": True}
    spec["modules"].pop()                       # one copy of the fixed point missing
    assert explicit.check(spec)["simple_current_extension"] is False
    bad = {"kind": "explicit", "blocks": ["A1,4"], "modules": [[[[[0]], 1], [[[2]], 1]]]}
    with pytest.raises(ValueError, match="non-integer"):
        standard.build(bad, 6)


def test_explicit_multiplicities_and_shifts():
    # the character of M(4,3) x M(4,3) module (1,1)(1,1) + 2 (2,1)(2,1): weights 0 and 1
    spec = {"kind": "explicit", "blocks": ["M(4,3)", "M(4,3)"],
            "modules": [[[[[1, 1], [1, 1]], 1], [[[2, 1], [2, 1]], 2]]]}
    (h, s), = standard.build(spec, 6)
    v, e = blocks.block("M(4,3)").series((1, 1), 6), blocks.block("M(4,3)").series((2, 1), 6)
    vv, ee = blocks.mul(v, v, 6), blocks.mul(e, e, 6)
    assert h == 0 and s == [vv[i] + (2 * ee[i - 1] if i else 0) for i in range(6)]
