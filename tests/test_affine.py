from fractions import Fraction

from voaclass import affine, data


def test_level_one_characters_are_candidates():
    # E7 at level 1 and G2 at level 1 are candidates of the paper
    e7 = affine.root_data("E7")
    assert affine.central_charge(e7, 1) == 7
    vac = affine.wzw_qseries("E7", None, (0,) * 7, 1, 8)
    cand = next(c for c in data.candidates() if c["known_theory"] == "(E7)_1")
    assert vac[:9] == cand["characters"][0][:9]
    g2 = affine.root_data("G2")
    cand = next(c for c in data.candidates() if c["known_theory"] == "(G2)_1")
    assert affine.wzw_qseries("G2", None, (0, 0), 1, 8)[:9] == cand["characters"][0][:9]


def test_su2_level_k():
    rd = affine.root_data("A", 1)
    assert affine.central_charge(rd, 20) == Fraction(30, 11)
    assert affine.conformal_weight(rd, (10,), 20) == Fraction(15, 11)
    assert affine.wzw_qseries("A", 1, (10,), 20, 3) == [11, 33, 99, 242]
    assert affine.wzw_qseries("A", 1, (0,), 20, 4) == [1, 3, 9, 22, 51]
