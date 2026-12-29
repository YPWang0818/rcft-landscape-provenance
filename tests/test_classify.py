"""Tests of voaclass.classify: the method tables, the exact kernels of the current-algebra theorems, a sample of
candidates classified by Theorems A, A', B, B' against data/classifications.json, and (slow) the full sweep of the 385
candidates of method group T."""
from fractions import Fraction as F

import pytest

from voaclass import affine, data
from voaclass.classify import (BASE, FAMILIES, ORDER, SPECIFIC, TARGET, candidates, classify, compare, current, hypotheses,
                               inputs, pending, recorded)
from voaclass.standard.blocks import block
from voaclass.vvmf import engine

needs_engine = pytest.mark.skipif(not engine.available(), reason="c-src/vvmf is not built (make -C c-src/vvmf)")


# ---------------------------------------------------------------------------
# the method tables (data only)
# ---------------------------------------------------------------------------

def test_counts_of_the_data():
    assert len(candidates()) == 574
    assert len(candidates("T")) == 387
    assert set(ORDER) == set(FAMILIES) == set(BASE)


def test_hypotheses_reproduce_the_data():
    """For every classified candidate the hypotheses follow from its recorded method by BASE, SPECIFIC and TARGET."""
    for i in candidates():
        e = recorded(i)
        if e["status"] != "classified":
            continue
        assert hypotheses(i, e["method"]) == e["hypotheses"], i
        assert pending(i) == e["pending"], i
        assert e.get("reduces_to") == TARGET.get(i), i
    assert [i for i, e in ((i, recorded(i)) for i in candidates()) if "mtc" in e.get("hypotheses", [])] == [217]
    assert hypotheses(271, "R") == []                         # the target, No. 265, is on a datum that determines its category
    assert all(i in candidates() for i in SPECIFIC)


# ---------------------------------------------------------------------------
# exact kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("series,rank,count", [("A", 1, 1), ("A", 2, 2), ("A", 5, 2), ("B", 3, 1), ("C", 3, 1),
                                               ("D", 4, 6), ("D", 5, 2), ("D", 6, 2), ("E6", None, 2), ("E7", None, 1),
                                               ("E8", None, 1), ("F4", None, 1), ("G2", None, 1)])
def test_diagram_symmetries(series, rank, count):
    assert len(current.diagram_symmetries(affine.root_data(series, rank))) == count


def test_outer_automorphisms_preserve_weights_and_characters():
    for key in ("A3,2", "D4,1", "E6,1", "D5,1"):
        b = block(key)
        for f in current.outer_automorphisms(key):
            for lab in b.labels():
                assert b.h(f(lab)) == b.h(lab)
                assert b.series(f(lab), 6) == b.series(lab, 6)


def test_product_automorphisms_permute_equal_factors():
    assert len(current.product_automorphisms(["A1,1", "A1,1", "A1,1"])) == 6
    assert len(current.product_automorphisms(["A2,1", "A2,1"])) == 2 * 2 * 2
    assert len(current.product_automorphisms(["A2,1", "A2,2"])) == 4


def test_currents_and_subgroups():
    assert current.is_current(block("M(5,4)"), (1, 4)) and not current.is_current(block("M(5,4)"), (2, 1))
    assert current.is_current(block("A1,3"), (3,)) and not current.is_current(block("A1,3"), (1,))
    keys = ["A1,1", "A1,1"]
    bl = [block(k) for k in keys]
    sc = [(a, b) for a in ((0,), (1,)) for b in ((0,), (1,))]
    subs = current.subgroups(sc, current._fusion(bl), ((0,), (0,)))
    assert len(subs) == 5                                     # 1, three of order 2, Z2 x Z2


def test_decompositions_of_a_known_extension():
    """The vacuum character of the D-type extension L(0) + L(4) of A1,4 (the conformal embedding in A2,1) has exactly one
    decomposition into A1,4 characters, with support {(0), (4)}."""
    keys = ["A1,4"]
    n = 12
    classes = current.vacuum_classes(keys, n)
    b = block("A1,4")
    row = [x + y for x, y in zip(b.series((0,), n), [0] + b.series((4,), n - 1))]
    decs = current.decompositions(row, classes)
    assert len(decs) == 1
    (A,) = current.label_choices(decs[0], classes)
    assert A == frozenset({((0,),), ((4,),)})


def test_split_pairs_of_no_134():
    """Condition (iv) of Theorem B on the support of No. 134 (U = Ex(A1,16), C = M(18,17)_D): L(8) is fixed by L(16) and
    gives the pair 8^+-, L(50/51; 1, 9) is fixed by J and gives N^+-; one pair on each side, so (iv) holds (four object
    assignments, permuted transitively by the two automorphisms that are -1 on L(16) and on J)."""
    support = [((0,), (1, 1)), ((0,), (1, 17)), ((10,), (1, 11)), ((10,), (1, 7)), ((12,), (1, 13)), ((12,), (1, 5)),
               ((14,), (1, 9)), ((16,), (1, 1)), ((16,), (1, 17)), ((2,), (1, 9)), ((4,), (1, 13)), ((4,), (1, 5)),
               ((6,), (1, 11)), ((6,), (1, 7)), ((8,), (1, 15)), ((8,), (1, 3)), ((8,), (1, 9))]
    pairs = [((lab,), mu) for lab, mu in support]               # U-labels are tuples over the factors
    bl = [block("A1,16")]
    M = block("M(18,17)")
    Up = {((0,),), ((16,),)}
    split = current.split_labels(pairs, Up, current._fusion(bl), ((0,),), M, "D")
    assert split == {"U": [((8,),)], "C": [M.canonical((1, 9))], "U_stabilizers": [2]}
    assert current.split_condition(split)
    assert current.split_labels(pairs, Up, current._fusion(bl), ((0,),), M, "A")["C"] == []
    assert not current.split_condition({"U": [((4,),), ((8,),)], "C": [], "U_stabilizers": [2, 2]})
    assert not current.split_condition({"U": [((4,),)], "C": [], "U_stabilizers": [4]})


def test_determining_summands_of_theorem_B_prime():
    """Part (c) of Theorem B': with U = A1,2 (an Ising category) and L(2) x J glued inside W, a module of W whose summands
    all carry L(1) (fixed by L(2)) is not determined by its decomposition; a summand with the vacuum of U determines it.
    Condition (3): a split C-label inside W and in a coset L + gamma != L is refused."""
    bl = [block("A1,2")]
    M = block("M(7,6)")
    J = M.canonical((5, 1))
    sc = lambda u: all(current.is_current(b, x) for b, x in zip(bl, u))          # noqa: E731
    mult, vac = current._fusion(bl), ((0,),)
    W0 = {((0,), (1, 1), 0), ((2,), J, 0)}
    A = W0 | {((1,), (3, 1), 3), ((1,), (2, 1), 3)}
    assert current.determining_summands(A, sc, mult, vac) == {0: ((0,), (1, 1), 0), 3: None}
    assert current.determining_summands(A | {((0,), (3, 1), 3)}, sc, mult, vac)[3] == ((0,), (3, 1), 3)
    assert current.determining_summands(A - {((2,), J, 0)}, sc, mult, vac)[3] is not None     # nothing glued: all determined
    Q = M.canonical((3, 1))
    assert current.split_location({((0,), (1, 1), 0), ((1,), Q, 3)}, [Q], M) == ([3], True)
    assert current.split_location({((0,), (1, 1), 0), ((1,), Q, 0)}, [Q], M) == ([0], True)
    assert current.split_location({((0,), (1, 1), 0), ((1,), Q, 0), ((1,), Q, 3)}, [Q], M) == ([0, 3], False)


@needs_engine
@pytest.mark.parametrize("index,theorem,U,C", [(6, "B", [], ["(3, 1)"]), (259, "B", ["((4,),)"], []),
                                                (223, "B'", [], ["(3, 1)"])])
def test_split_pairs_recorded(index, theorem, U, C):
    """The split pairs the theorems record: on the side of C (No. 6, M(7,6)_D), of U (No. 259, Ex(A1,8)), and in the
    charged summands of a Theorem-B' gluing (No. 223: M^+- of M(7,6)_D glued with cosets of the lattice)."""
    (res,) = current.classify(index)["per_algebra"]
    assert res["theorem"] == theorem
    (orbit,) = res["orbits"]
    assert orbit["split"] == {"U": U, "C": C}


def test_quantum_dimensions():
    """The q-Weyl formula: sqrt 2 for the spinor of B4,1 and the spin-1/2 of A1,2, the golden ratio for F4,1, 1 for a
    simple current."""
    from flint import arb
    phi = (1 + arb(5).sqrt()) / 2
    assert abs(current.quantum_dimension(block("B4,1"), (0, 0, 0, 1)) - arb(2).sqrt()) < 1e-12
    assert abs(current.quantum_dimension(block("A1,2"), (1,)) - arb(2).sqrt()) < 1e-12
    assert abs(current.quantum_dimension(block("F4,1"), (0, 0, 0, 1)) - phi) < 1e-12
    assert abs(current.quantum_dimension(block("A1,4"), (4,)) - 1) < 1e-12


def test_category_kinds():
    """The categories of global dimension <= 4 of Lemma lem:countW, and some that are not."""
    kinds = {(): "trivial", ("E8,1",): "trivial", ("A1,1",): "pointed", ("A3,1",): "pointed", ("A1,1", "A1,1"): "pointed",
             ("E6,1",): "pointed", ("A1,2",): "Ising", ("B5,1",): "Ising", ("C2,1",): "Ising", ("F4,1",): "Fibonacci",
             ("G2,1",): "Fibonacci", ("A1,3",): None, ("A4,1",): None, ("A1,1", "A1,1", "A1,1"): None,
             ("A1,1", "G2,1"): None, ("A1,5",): None}
    assert {k: current.category_kind(list(k)) for k in kinds} == kinds


def test_condition_one_of_theorem_B_prime():
    """Condition (1) of Theorem B' as stated: no module of positive integral weight (A1,4 has the simple current L(4) of
    weight 1, which the weaker test of Theorem A' (i) -- non-simple-current modules of weight >= 2 -- would let through),
    and the hypotheses of Lemma lem:countW.  A refusal leaves the algebra open before any decomposition."""
    assert current.condition_B1([], 3) == ("trivial", None)
    assert current.condition_B1(["A1,1"], 4) == ("pointed", None)
    assert current.condition_B1(["F4,1"], 5) == ("Fibonacci", None)
    assert current.condition_B1(["A1,2"], 6) == ("Ising", None)
    kind, why = current.condition_B1(["A1,4"], 6)
    assert kind is None and "positive integral weight" in why
    assert "Lemma countW" in current.condition_B1(["A1,3"], 6)[1]          # four modules, not of the four kinds
    assert "m = 4 needs" in current.condition_B1(["A2,1"], 4)[1]
    assert "m = 5 needs" in current.condition_B1(["A1,2"], 5)[1]
    assert "not in 3..6" in current.condition_B1(["A1,1"], 7)[1]
    r = current.theorem(223, ["A1,4", "u(1)^1"], F(6, 7))
    assert r["theorem"] == "B'" and r["status"] == "open" and "positive integral weight" in r["why"]


def test_simple_current_count():
    assert inputs.simple_current_count(data.datum(data.candidate(1)["atlas_id"])) == 1          # Fibonacci
    assert inputs.simple_current_count(data.datum(data.candidate(126)["atlas_id"])) == 8


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

SAMPLE = {1: "A", 57: "A", 58: "B", 100: "B", 126: "A'", 63: "B'", 421: "B'"}


@needs_engine
@pytest.mark.parametrize("index", sorted(SAMPLE))
def test_sample(index):
    r = classify(index)
    assert compare(r) == []
    (res,) = r["details"]["T"]["per_algebra"]
    assert res["theorem"] == SAMPLE[index]


@needs_engine
def test_deeper_branching():
    """No. 566: on the 16 stored levels the branching test gives no verdict for A1,1 + A1,1 + C3,1 (c' = 8/7, no theorem);
    on 24 certified levels it is excluded, and Theorem A decides the remaining A1,1 + A1,5 + C3,1."""
    al = inputs.admissible_algebras(566)
    assert [a["algebra"] for a in al["algebras"]] == [["A1,1", "A1,5", "C3,1"]]
    assert {"algebra": "A1,1 + A1,1 + C3,1", "removed_by": "branching (branching) on 24 levels"} in al["removed"]
    assert compare(classify(566)) == []


@needs_engine
def test_theorem_A_prime_bound():
    """No. 126, V_1 = E6,1 + u(1): s_V = 8 simple currents, R = 3 modules of E6,1, so N <= 12; the one VOA has N = 12."""
    r = current.theorem(126, ["E6,1", "u(1)^1"])
    assert (r["s_V"], r["R_max"], r["N_max"], r["N"]) == (8, 3, 12, [12])


@needs_engine
@pytest.mark.slow
@pytest.mark.parametrize("index,levels", [(134, 66), (419, 37)])
def test_deep_rows(index, levels):
    """Theorem B with A1,16 x L(50/51) (modules up to weight 60) and Theorem B' with N <= 120: continued rows, certified."""
    r = classify(index)
    assert compare(r) == []
    (res,) = r["details"]["T"]["per_algebra"]
    assert res["levels"] == levels and res["rows"] == "certified"


@needs_engine
@pytest.mark.slow
def test_all_T_candidates():
    bad = [i for i in candidates("T") if compare(classify(i))]
    assert bad == []
