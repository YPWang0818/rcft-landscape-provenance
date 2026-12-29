"""No. 341, Lemma ex341-B0 (voaclass.exotic.c341_universal): the Virasoro-universal coefficients of the proof from the Virasoro
algebra alone, the Kac determinants of the words, the zero modes on a top, and I_2, I_3, I_5 recomputed from the record l1."""
import copy
import json
from fractions import Fraction as F

import pytest

from voaclass.exotic import c341_universal as U


@pytest.fixture(scope="module")
def rec():
    return U.verify()


def test_record_checks(rec):
    assert U.check(rec)


def test_shapovalov_small_cases():
    c, h = F(17, 10), F(4)
    assert U.shapovalov((1,), (1,), c, h) == 2 * h
    assert U.shapovalov((2,), (2,), c, h) == 4 * h + c / 2
    assert U.shapovalov((2,), (1, 1), c, h) == 6 * h
    assert U.shapovalov((1, 1), (1, 1), c, h) == 4 * h * (2 * h + 1)
    assert U.shapovalov((2,), (2,), c, F(0)) == c / 2


def test_kac_determinant_level2_formula():
    """det at level 2 of M(c,h) = 2h(16h^2 + 2(c-5)h + c) (Kac)."""
    c = F(17, 10)
    for h in (F(4), F(6), F(1, 3)):
        G = U.gram([(2,), (1, 1)], c, h)
        assert U._det(G) == 2 * h * (16 * h * h + 2 * (c - 5) * h + c)


def test_beta_solves_the_gram_system():
    c, h = F(17, 10), F(4)
    b1, b2 = F(100, 257), F(-143, 6168)
    assert (4 * h + c / 2) * b1 + 6 * h * b2 == 6
    assert 6 * h * b1 + 4 * h * (2 * h + 1) * b2 == 6


def test_zero_mode_formula():
    y = F(2, 35)
    assert U.zero_mode_factor("L2", y) == y                     # o(omega) = L_0
    assert U.zero_mode_factor("L3", y) == -2 * y                # (d omega)_(2) = -2 omega_(1)
    assert U.zero_mode_factor("L1W", y) == -4                   # (L_{-1}W)_(4) = -4 W_(3)
    assert U.zero_mode_factor("L1L1W", y) == 20
    assert U.zero_mode_factor("L2W", y) == 4 + y


def test_universal_equals_shipped_file(rec):
    shipped = U.shipped_uni()
    assert len(rec["universal_lines"]) == len(shipped)
    assert rec["equal_to_uni_txt"]


def test_tamper_record_l1(rec):
    """A changed D_5 in the record l1 changes I_5: the recomputation detects it."""
    r = json.load(open(U.L1_RECORD))
    bad = copy.deepcopy(r)
    bad["values"]["D5"] = str(F(bad["values"]["D5"]) * 2)
    inv = U.invariants_from_record(bad, U.universal())
    assert inv["I2"] == U.H2["I2"] and inv["I3"] == U.H2["I3"] and inv["I5"] != U.H2["I5"]


def test_tamper_check(rec):
    for key, val in (("all_nonzero", False), ("equal_to_uni_txt", False), ("equal_to_H2", False)):
        bad = dict(rec)
        bad[key] = val
        with pytest.raises(AssertionError):
            U.check(bad)
