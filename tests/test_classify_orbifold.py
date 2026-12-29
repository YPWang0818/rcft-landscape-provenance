"""Group O of the classification (voaclass.classify.orbifold): twisted doubles at c = 8 and inverse orbifolds."""
from fractions import Fraction as F

import pytest

from voaclass import classify
from voaclass.classify import orbifold as orb

DOUBLES = {142: "(3C, 2A)", 143: "(3D, 2A)", 164: "(3B, 2A)"}
INVERSE = {197: 200, 394: 396, 488: 490}          # candidate -> the candidate of V // sigma


def _agrees(index, res):
    rec = classify.recorded(index)
    assert "O" in [rec["method"]] + rec["other_methods"]     # the twisted doubles are recorded under L
    assert res["status"] == rec["status"] == "classified"
    assert res["n_voas"] == rec["n_voas"]
    assert rec["hypotheses"] == []


# --- twisted doubles -----------------------------------------------------------

def test_s3_pairs():
    """Seven pairs of classes (3X, 2Y) are realized, each by one type of involution of c(sigma); (3A, 2A) is not."""
    pairs, rejected = orb.s3_pairs()
    assert sorted(pairs) == [("3A", "2B"), ("3B", "2A"), ("3B", "2B"), ("3C", "2A"), ("3C", "2B"), ("3D", "2A"),
                             ("3D", "2B")]
    assert all(len(t) == 1 for t in pairs.values())
    assert sorted(r["trace"] for r in rejected) == [0, 4, 64, 132]


@pytest.mark.parametrize("index", sorted(DOUBLES))
def test_twisted_doubles(index):
    res = orb.classify(index)
    _agrees(index, res)
    assert res["matches"] == [DOUBLES[index]]


# --- the pieces of the inverse orbifold -----------------------------------------

@pytest.mark.parametrize("n,w", [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
def test_double_block_relations(n, w):
    """rho_V (x) rho_{D^w(Z_n)} is a representation (S^2 = C, (S T)^3 = S^2 in balls) on the datum of No. 488."""
    rep = orb.OrbifoldRep("B12-00772", F(20, 7), n, w)
    assert rep.check_relations(128) < 1e-30
    assert len(rep.comps) == 12 * n * n


def test_integer_points():
    # x + y = 3, x - 2 y <= 0, x, y >= 0: (0, 3), (1, 2), (2, 1)
    pts, _ = orb.integer_points(2, [({0: F(1), 1: F(1)}, F(3))], [({0: F(1), 1: F(-2)}, F(0))])
    assert sorted(pts) == [(0, 3), (1, 2), (2, 1)]
    with pytest.raises(ValueError):
        orb.integer_points(2, [({0: F(1), 1: F(-1)}, F(0))], [])                 # x = y: unbounded


def test_inner_classes_g2():
    """Two classes of order 3 in G2: centralizers A2 (dimension 8) and A1 + u(1) (dimension 4)."""
    assert sorted(d for _, d in orb.inner_classes("G2", None, 3)) == [4, 8]
    assert [d for _, d in orb.inner_classes("A", 1, 2)] == [1]                     # the rotation by pi in SO(3)


def test_a1_d_involutions():
    """The fixed-point characters of the three involutions of A_{1,40}^D differ at q^1 or q^10 (21 against 20)."""
    inv = {c["class"]: c["fixed_vacuum"] for c in orb.a1_d_involutions(40, 11)}
    assert inv["(rotation by pi, +)"] == [1, 1, 5, 10, 27, 52, 113, 211, 410, 733, 1349]
    assert inv["(rotation by pi, -)"][10] == 1348
    assert inv["(identity, -)"][:3] == [1, 3, 9]


# --- the inverse orbifolds (certified forms and continuations: 1 - 4 min each) ---

@pytest.mark.slow
@pytest.mark.parametrize("index", sorted(INVERSE))
def test_inverse_orbifolds(index):
    res = orb.classify(index)
    _agrees(index, res)
    assert res["lands"] == [INVERSE[index]]
    assert all(not a["judged"] for a in res["anomalous"].values())                    # no anomalous sigma (No. 488)
    if index == 394:                                                                   # the three u(1) algebras: no VOA
        assert sorted(a["n_voas"] for a in res["algebras"]) == [0, 0, 0, 1]
