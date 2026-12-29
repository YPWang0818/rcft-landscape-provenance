"""The modular data of the targets of the reductions, and the fusion rules of the partners at central charge 24."""
from collections import Counter
from fractions import Fraction as F

from voaclass import data
from voaclass.classify import condensed, host24, reduction


def test_target_data():
    res = {n: condensed.check(n) for n in reduction.REDUCTIONS}
    assert all(r["ok"] for r in res.values())
    assert Counter(r["method"] for r in res.values()) == {"fusion": 16, "fermion": 5, "split": 4, "lattice": 4, "factor": 4}


def test_wrong_target(monkeypatch):
    from voaclass import classify
    monkeypatch.setitem(classify.TARGET, 499, 504)
    assert not condensed.check(499)["ok"]


def test_e8_level_3():
    labels, h, N = host24.e8_level3_fusion()
    assert sorted(h) == [F(0), F(10, 11), F(16, 11), F(20, 11), F(24, 11)]
    assert all(N[a][b] == N[b][a] for a in range(5) for b in range(5))


def test_partner_fusion():
    for n, keys, gen in [(38, ["E8,3"], []), (365, ["A6,3", "A6,1"], [((3, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0))])]:
        c = data.candidate(n)
        assert host24.certified_partner(keys, gen, c["atlas_id"], F(c["c"]))["certified"]
