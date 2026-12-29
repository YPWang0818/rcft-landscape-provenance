"""No. 341, stage `vacuum` (voaclass.exotic.c341_vacuum): the vacuum series of the record `channels` recomputed through weight 18,
weight 19 from f(z) = f(z/(z-1)); the symmetry itself, the shipped record with tamper tests, and the smoke run (weight 12)."""
import copy
from fractions import Fraction as F
from math import comb

import pytest

from voaclass.exotic import c341, c341_vacuum as cv, stage


@pytest.fixture(scope="module")
def shipped():
    return c341.STAGES["vacuum"].shipped()


@pytest.fixture(scope="module")
def smoke():
    return stage.run(c341.STAGES["vacuum"], "smoke", log=None)


def _binom_series(a, n):
    """Coefficients of (1 - z)^a through z^n (a any integer)."""
    return [F((-1) ** k * comb(a, k)) if a >= 0 else F(comb(-a + k - 1, k)) for k in range(n + 1)]


def test_symmetry_identities():
    """(1 - z)^3 + (1 - z)^-3 is invariant under z -> z/(z-1) (1 - z goes to 1/(1 - z)); (1 - z)^-3 alone is not."""
    sym = [x + y for x, y in zip(_binom_series(3, 21), _binom_series(-3, 21))]
    assert cv.symmetric_through(sym, 21)
    assert all(cv.odd_from_lower(sym, n) == sym[n] for n in range(1, 22, 2))
    assert not cv.symmetric_through(_binom_series(-3, 21), 21)


def test_channels_record_is_symmetric():
    """Every series of the record channels satisfies the identities through z^20; its weight 19 is the forced value."""
    vac = cv.channels_vacuum()
    for name in cv.SERIES:
        assert len(vac[name]) == cv.LENGTH
        assert cv.symmetric_through(vac[name], 20), name
        assert cv.odd_from_lower(vac[name], 19) == F(vac[name][19]), name


def test_shipped_record(shipped):
    assert cv.check(shipped)
    assert shipped["nv"] == 20 and shipped["checked_weights"] == list(range(21)) and shipped["unchecked_weights"] == []
    assert shipped["derived_weights"] == [] and shipped["weight20"] == cv.WEIGHT20_DONE
    assert shipped["all_agree"] is True and shipped["code_commit"]
    assert all(s["dims"] == c341.VAC_DIMS[:21] for s in shipped["series"].values())


def _tampered(r, vac):
    def new(f):
        bad = copy.deepcopy(r)
        f(bad)
        return bad, vac
    yield new(lambda b: b["series"]["V_b"]["computed"].__setitem__(7, str(F(b["series"]["V_b"]["computed"][7]) + 1)))
    yield new(lambda b: b["series"]["S0"]["computed"].__setitem__(18, "1"))
    yield new(lambda b: b["series"]["V_phi"]["computed"].pop())
    yield new(lambda b: b["series"]["V_phi"]["computed"].__setitem__(20, str(F(b["series"]["V_phi"]["computed"][20]) + 1)))
    yield new(lambda b: b["agree"].__setitem__("S0", False))
    yield new(lambda b: b["symmetric"].__setitem__("V_b", False))
    yield new(lambda b: b.__setitem__("all_agree", False))
    yield new(lambda b: b["series"]["V_b"]["dims"].__setitem__(10, 31))
    yield new(lambda b: b["series"]["V_b"].__setitem__("strong_generation", False))
    yield new(lambda b: b["series"]["S0"].__setitem__("x2", "10"))
    yield new(lambda b: b.__setitem__("unchecked_weights", [20]))
    yield new(lambda b: b.__setitem__("checked_weights", list(range(20))))
    yield new(lambda b: b.__setitem__("weight20", "recomputed"))
    yield new(lambda b: b["series"].pop("S0"))
    for name, w in (("V_b", 5), ("V_phi", 19), ("S0", 20)):         # the record channels changed (weight 20 by its digest)
        v = copy.deepcopy(vac)
        v[name][w] = str(F(v[name][w]) + F(1, 7))
        yield r, v


def test_check_rejects_tampered(shipped):
    n = 0
    for bad, vac in _tampered(shipped, cv.channels_vacuum()):
        n += 1
        with pytest.raises((AssertionError, KeyError)):
            cv.check(bad, vac)
    assert n == 17


def test_smoke_against_record(smoke, shipped):
    assert smoke["nv"] == 12 and smoke["checked_weights"] == list(range(14)) and smoke["all_agree"] is True
    assert cv.compare(smoke, shipped)
    bad = copy.deepcopy(smoke)
    bad["series"]["V_phi"]["computed"][12] = str(F(bad["series"]["V_phi"]["computed"][12]) * 2)
    with pytest.raises(AssertionError):
        cv.compare(bad, shipped)


def test_compute_parameters():
    for nv in (11, 22):
        with pytest.raises(ValueError):
            cv.compute({"nv": nv})
