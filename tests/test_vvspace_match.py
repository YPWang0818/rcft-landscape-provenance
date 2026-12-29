"""voaclass.exotic.vvspace.match_rows: a candidate lies in the certified space only if every stored coefficient of every row
is the only integer in its ball, the rows aligned by a non-negative integer shift (a fractional or negative shift refuses)."""
from fractions import Fraction as F

from flint import acb, arb

from voaclass.exotic import vvspace


def _space(h, N=4):
    return {"rank": len(h), "h": [F(x) for x in h], "N": N}


def _enc(rows, N=4, rad=0.1):
    return {(i, t): acb(arb(rows[i][t] if t < len(rows[i]) else 0, rad), arb(0, rad)) for i in range(len(rows)) for t in range(N)}


def _cand(monkeypatch, h, chars):
    from voaclass import data
    monkeypatch.setattr(data, "candidate", lambda index: {"h": [str(x) for x in h], "characters": chars})


def test_row_shift():
    assert vvspace.row_shift("5/3", F(2, 3)) == 1 and vvspace.row_shift("0", 0) == 0
    assert vvspace.row_shift("1/2", 0) is None and vvspace.row_shift("0", F(1, 3)) is None


def test_match_all_coefficients(monkeypatch):
    _cand(monkeypatch, ["0", "1"], [[1, 3, 5, 7], [2, 4, 6]])
    sp = _space([0, 0])
    m = vvspace.match_rows(sp, _enc([[1, 3, 5, 7], [0, 2, 4, 6]]), 0)
    assert m["ok"] and m["checked"] == 7
    assert vvspace.max_radius(_enc([[1, 3, 5, 7], [0, 2, 4, 6]])) >= 0.1


def test_refuses(monkeypatch):
    _cand(monkeypatch, ["0", "1"], [[1, 3, 5, 7], [2, 4, 6]])
    sp = _space([0, 0])
    assert not vvspace.match_rows(sp, _enc([[1, 3, 5, 8], [0, 2, 4, 6]]), 0)["ok"]          # a wrong coefficient
    assert not vvspace.match_rows(sp, _enc([[1, 3, 5, 7], [0, 2, 4, 6]], rad=0.6), 0)["ok"]  # two integers in a ball
    assert not vvspace.match_rows(_space([0, 0], N=3), _enc([[1, 3, 5], [0, 2, 4]], N=3), 0)["ok"]   # not all coefficients
    _cand(monkeypatch, ["0", "1/2"], [[1, 3, 5, 7], [2, 4, 6]])
    m = vvspace.match_rows(sp, _enc([[1, 3, 5, 7], [2, 4, 6, 0]]), 0)                   # the old int() truncation matched
    assert not m["ok"] and "not the exponent" in m["reason"]
