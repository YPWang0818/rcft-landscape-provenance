"""No. 360 (voaclass.exotic.c360): dim U_1, the conjugate datum, the certified space of the multiplicity characters with the
integer b = dim U_2 forced by non-negativity and integrality, and the enclosure of the stored rows; tamper tests."""
import copy
from fractions import Fraction as F

import pytest

from voaclass.exotic import c360, stage


def _run(name):
    return stage.run(c360.STAGES[name], "mock", log=None)


@pytest.fixture(scope="module")
def polar():
    return _run("polar")


def test_u1():
    r = _run("u1")
    assert c360.check_u1(r)
    import copy, pytest
    for e in ("nullity_L0U", "nullity_L0U_minus_1"):     # a wrong kernel dimension at one ideal is refused
        bad = copy.deepcopy(r); bad["ideals"][3][e] += 1
        with pytest.raises(AssertionError):
            c360.check_u1(bad)
    bad = copy.deepcopy(r); bad["ideals"].pop()            # every ideal above p is required
    with pytest.raises(AssertionError):
        c360.check_u1(bad)


def test_conjugate_datum():
    r = _run("conjugate")
    assert r["conjugate"] and r["permutation"] == [0, 2, 1, 3, 4, 6, 5, 9, 8, 7, 11, 10] and r["c"] == ["8", "8"]


def test_polar_forces_b_and_encloses_the_rows(polar):
    assert c360.check_polar(polar)
    assert polar["bounds_from"] == [("lower", 5), ("upper", 10)] or polar["bounds_from"] == [["lower", 5], ["upper", 10]]
    assert 283.99 < polar["b_lower"] < 284.01 and 325.99 < polar["b_upper"] < 326.01
    assert polar["enclosure"]["lowest_weight_class_1_7"] == "8/7" and polar["enclosure"]["max_radius"] < 3e-5


def test_polar_check_rejects_tampering(polar):
    for key, val in (("b_survivors", [284, 392]), ("rows_are_No_360", False)):
        bad = copy.deepcopy(polar)
        bad[key] = val
        with pytest.raises(AssertionError):
            c360.check_polar(bad)


def test_the_integrality_argument_needs_dim_U1():
    """With dim U_1 = 44 (the other integer solution that the coefficients allow) the forced b is 368, not 284: the computation of
    dim U_1 is what fixes the vacuum row."""
    r = c360.st_polar({"cert_N": 16, "cert_prec": 256, "enc_N": 20, "levels": 6, "dim_U1": 44})
    assert r["b_survivors"] == [368] and not r.get("rows_are_No_360")


@pytest.mark.slow
def test_verify_mock():
    res = c360.verify("mock", log=None)
    assert res["ok"] and len(res["statements"]) == 7


def test_u4_record_and_tamper():
    """The six vectors of U_4 outside W_4: the record of the exact check (L_0^W - 4) v = 0, with tamper tests."""
    r = stage.run(c360.STAGES["u4"], "mock", log=None)
    assert c360.check_u4(r)
    assert {lab: x["charge"] for lab, x in r["vectors"].items()} == {lab: lab.split("_")[1] for lab in c360.U4_LABELS}
    for lab, key in (("singlet_2", "residual_zero"), ("spinor_-1", "weight_four")):
        bad = copy.deepcopy(r)
        bad["vectors"][lab][key] = False
        with pytest.raises(AssertionError):
            c360.check_u4(bad)
    bad = copy.deepcopy(r)
    del bad["vectors"]["spinor_3"]
    with pytest.raises(AssertionError):
        c360.check_u4(bad)


@pytest.mark.slow
def test_u4_vector_exact():
    """One vector recomputed exactly (spinor_3, 2654 terms, about 40 s), and a perturbed copy fails."""
    from voaclass.exotic import c359_alg as alg
    x = c360.u4_vector("spinor_3")
    assert x["residual_zero"] and x["charge"] == "3"
    con = alg.load()
    vec = dict(c360.load_tops4()["vectors"]["spinor_3"])
    k0 = next(iter(vec))
    vec[k0] = [str(F(vec[k0][0]) + 1)] + vec[k0][1:]
    V = alg.kvec(vec)
    M = alg.MSpace(alg.gram16(con))
    assert not (M.prod(alg.kvec(con["omega_W"]), 1, V) - V.scale(4)).iszero()
