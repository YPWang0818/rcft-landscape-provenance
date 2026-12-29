"""Lemma ex-line (Section 30, "the last integer"; voaclass.exotic.vvspace.line / check_line / ell_from_currents and
principal.line_statement): the hypotheses -- radii of the balls for (1, 0) and (0, 1) with sum < 1/5, every stored coefficient
of X the only integer in ball(1, 0) and of X' in ball(1, 0) + ball(0, 1), n_1' >= n_1 + 11 -- and l from dim U_1.  Tampered
records and candidates must be rejected."""
import copy
from fractions import Fraction as F

import pytest
from flint import acb, arb

from voaclass.exotic import c297, principal as pr, vvspace


# ------------------------------------------------------------------------------------------------ l from dim U_1, exactly
def test_ell_from_currents():
    assert vvspace.ell_from_currents(3, 14, 3) == 0 and vvspace.ell_from_currents(3, 14, 14) == 1
    assert vvspace.ell_from_currents(3, 16, 3) == 0 and vvspace.ell_from_currents(9, 22, 9) == 0
    assert vvspace.ell_from_currents(9, 22, 22) == 1
    assert vvspace.ell_from_currents(3, 14, 3 + 11 * 7) == 7            # large l is controlled: the gap grows faster than the error
    with pytest.raises(ValueError):
        vvspace.ell_from_currents(3, 14, 8)                              # between the lines: no l
    with pytest.raises(ValueError):
        vvspace.ell_from_currents(3, 3, 3)                               # no gap


def test_ell_inequality_brute_force():
    """For every gap D >= 2 and dim U_1 in {n_1, n_1'} only the intended l satisfies |dim U_1 - n_1 - l D| < (2 + 3 l)/5."""
    for D in range(2, 30):
        for d, want in ((0, 0), (D, 1)):
            sols = [l for l in range(200) if abs(F(d - l * D)) < F(2 + 3 * l, 5)]
            assert sols == [want]
            assert vvspace.ell_from_currents(5, 5 + D, 5 + d) == want


# ------------------------------------------------------------------------------------------------ synthetic records
def _cands(monkeypatch, table):
    from voaclass import data
    monkeypatch.setattr(data, "candidate", lambda index: table[index])


def _enc(rows, N=4, rad=0.01):
    return {(i, t): acb(arb(rows[i][t] if t < len(rows[i]) else 0, rad), arb(0, rad)) for i in range(len(rows)) for t in range(N)}


def _synthetic(monkeypatch, n1=3, n1p=14, rad=(0.05, 0.05), x_rows=None):
    X = {"h": ["0", "1/11"], "characters": [[1, n1, 7, 9], [0, 2, 4]]}
    Xp = {"h": ["0", "1/11"], "characters": [[1, n1p, 8, 10], [1, 3, 5]]}
    _cands(monkeypatch, {1: X, 2: Xp})
    sp = {"rank": 2, "h": [F(0), F(1, 11)], "N": 4, "certified": True}
    B10 = _enc(x_rows or [[1, n1, 7, 9], [0, 2, 4]], rad=rad[0])
    B01 = _enc([[0, n1p - n1, 1, 1], [1, 1, 1]], rad=rad[1])
    sp["enclose"] = lambda values: B10 if values == {0: 1, 1: 0} else B01
    rec, _, _ = vvspace.line(sp, 1, 1, 2)
    rec.update({"dim": 2, "certified": {"certified": True, "N": 4, "prec": 256}})
    return rec


def test_synthetic_line_passes(monkeypatch):
    rec = _synthetic(monkeypatch)
    vvspace.check_line(rec, 1, 2)
    assert rec["radii_sum_below_1_5"] and rec["currents"] == [3, 14]
    st = pr.line_statement("x", rec, 1, 2, 3, "B10-00224", "1/11")
    assert st["ok"] and st["value"]["l"] == 0 and "No. 1" in st["claim"]
    assert pr.line_statement("x", rec, 1, 2, 14, "B10-00224", "1/11")["value"]["l"] == 1
    assert not pr.line_statement("x", rec, 1, 2, 8, "B10-00224", "1/11")["ok"]      # dim U_1 fits neither line


def test_synthetic_radii_too_large(monkeypatch):
    rec = _synthetic(monkeypatch, rad=(0.12, 0.09))                    # each < 1/5, the sum is not
    assert not rec["radii_sum_below_1_5"]
    with pytest.raises(AssertionError, match="not below 1/5"):
        vvspace.check_line(rec, 1, 2)
    assert not pr.line_statement("x", rec, 1, 2, 3, "B10-00224", "1/11")["ok"]


def test_synthetic_coefficient_outside_ball(monkeypatch):
    rec = _synthetic(monkeypatch, x_rows=[[1, 3, 7, 9], [0, 2, 5]])     # X has 4 where the ball holds 5
    with pytest.raises(AssertionError, match="No. 1 is not the only integer"):
        vvspace.check_line(rec, 1, 2)


def test_synthetic_gap_too_small(monkeypatch):
    rec = _synthetic(monkeypatch, n1=3, n1p=13)
    with pytest.raises(AssertionError, match="n_1 \\+ 11"):
        vvspace.check_line(rec, 1, 2)


def test_synthetic_tampered_fields(monkeypatch):
    rec = _synthetic(monkeypatch)
    for key, val, msg in (("currents", [3, 15], "recorded currents"), ("candidates", [2, 1], "for the candidates"),
                          ("dim", None, "not certified")):
        bad = copy.deepcopy(rec)
        bad[key] = val
        with pytest.raises(AssertionError, match=msg):
            vvspace.check_line(bad, 1, 2)
    bad = copy.deepcopy(rec)
    bad["radii"]["X0"] = 1e-9                                         # radii smaller than the balls that were used
    with pytest.raises(AssertionError, match="wider than the recorded radii"):
        vvspace.check_line(bad, 1, 2)


# ------------------------------------------------------------------------------------------------ the real data of Nos. 297/298
@pytest.fixture(scope="module")
def polar300():
    return pr.st_polar(c297.SPEC, c297.STAGES["polar"].full)


def test_300_301_line(polar300):
    vvspace.check_line(polar300, 297, 298)
    r = polar300["radii"]
    assert 0 < r["X0"] < 0.02 and 0 < r["X1"] < 0.02                  # the table after Lemma ex-line: sum < 0.03
    assert pr.line_statement("x", polar300, 297, 298, 3, "B10-00224", "1/11")["value"]["l"] == 0
    assert pr.line_statement("x", polar300, 297, 298, 14, "B10-00224", "1/11")["value"]["l"] == 1


def test_300_301_radii_cover_every_order(polar300):
    """The recorded radii are the largest over every row and every order < N of the coefficients a (not u): recompute them."""
    from voaclass import data
    from voaclass.exotic import vvspace as vs
    d = data.datum("B10-00224")
    h = [F(x) for x in polar300["e"]]
    sp = vs.space("B10-00224", 6, h, [0, 1], N=20, prec=256)
    B10, B01 = sp["enclose"]({0: 1, 1: 0}), sp["enclose"]({0: 0, 1: 1})
    assert set(B10) == {(i, t) for i in range(d["rank"]) for t in range(20)}
    assert polar300["radii"]["X0"] == max(max(float(z.real.rad()), float(z.imag.rad())) for z in B10.values())
    assert polar300["radii"]["X1"] == max(max(float(z.real.rad()), float(z.imag.rad())) for z in B01.values())
    top = max(B10, key=lambda k: float(B10[k].real.rad()))
    assert top[1] >= 15                                                # the largest radius sits at a high order (a = u e^(pi(m + e)))


def test_300_301_tampered_candidate(polar300, monkeypatch):
    """One stored coefficient of No. 298 changed by 1: it is no longer in ball(1, 0) + ball(0, 1), and the lemma does not apply."""
    from voaclass import data
    real = data.candidate
    bad = copy.deepcopy(real(298))
    bad["characters"][3][10] += 1

    def cand(index):
        return bad if index == 298 else real(index)
    h = [F(x) for x in polar300["e"]]
    sp = vvspace.space("B10-00224", 6, h, [0, 1], N=20, prec=256)
    monkeypatch.setattr(data, "candidate", cand)
    rec, _, _ = vvspace.line(sp, 1, 297, 298)
    rec.update({"dim": 2, "certified": polar300["certified"]})
    assert not rec["matches"]["298"]["ok"] and rec["matches"]["297"]["ok"]
    with pytest.raises(AssertionError, match="No. 298 is not the only integer"):
        vvspace.check_line(rec, 297, 298)
    assert not pr.line_statement("x", rec, 297, 298, 14, "B10-00224", "1/11")["ok"]


def test_300_301_tampered_radii(polar300):
    bad = copy.deepcopy(polar300)
    bad["radii"]["X0"] = 0.19
    with pytest.raises(AssertionError, match="not below 1/5"):
        vvspace.check_line(bad, 297, 298)
    assert not pr.line_statement("x", bad, 297, 298, 3, "B10-00224", "1/11")["ok"]
