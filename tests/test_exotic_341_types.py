"""No. 341, paragraph "A = V" (voaclass.exotic.c341_types): exact lowest lines of the curve types in lattice Neveu-Schwarz modules."""
import copy
from fractions import Fraction as F

import pytest

from voaclass.exotic import c341, c341_types as CT


@pytest.fixture(scope="module")
def rec():
    return CT.verify()


def test_types_exact_and_lowest(rec):
    assert CT.check(rec)
    for t in rec["types"]:
        a, y = F(t["type"][0]), F(t["type"][1])
        assert F(t["T_weight"]) == a + y


def test_v_key_is_the_sector_of_G_A():
    """The coset lambda_v of C_v is the sector where (C_a)_{3/2} has L_0^A = 3/2 (stage sectors)."""
    r = c341.st_sectors()
    assert r["sectors"][CT.V_KEY]["omega_A"] == ["3/2"]


def test_wrong_y_has_no_line():
    t = dict(CT.TYPES[0], type=["0", "31/35"])
    r = CT.check_type(t)
    assert r["dim_line"] == 0 and not r["lowest"]


def test_check_rejects_tampered(rec):
    bad = copy.deepcopy(rec)
    bad["types"][0]["lower"] = [{"coset": "v", "lattice_weight": "1", "states": 8, "T_eigenvalue": "29/70", "dim": 1}]
    bad["types"][0]["lowest"] = False
    with pytest.raises(AssertionError):
        CT.check(bad)
