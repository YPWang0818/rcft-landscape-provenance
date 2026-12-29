"""Stage A from certified enclosures (voaclass.stage_a.certified), the gluing certificate (voaclass.stage_a.holomorphic24)
"""
import json
import os
from fractions import Fraction as F

import pytest

from voaclass.stage_a import atlas, certified, exclude, holomorphic24, run, spaces, weight2, xi

W = atlas.window()


def test_up_is_an_upper_bound_and_keeps_zero():
    from flint import arb
    assert certified.up(arb(0)) == 0
    for x in (arb("1e-40", "1e-45"), arb(3, 1), arb("0.7")):
        assert float(certified.up(x)) >= float(x.upper())


def test_worked_example_agrees_with_the_pipeline():
    """B06-00157: box [0, 2], three admissible points; a = 1 excluded by the second moment with the
    slack of the certified weight-two space; a = 0, 2 consistent."""
    rec, certs = certified.process("B06-00157")
    assert rec["comparison"]["all"], rec["comparison"]
    assert rec["box"] == [[0, 2]] and rec["points"] == 3
    verdicts = {tuple(v["a"]): (v["verdict"], v.get("test")) for v in rec["vectors"]}
    assert verdicts == {(0,): ("consistent", None), (1,): ("excluded", "second moment"), (2,): ("consistent", None)}
    assert rec["weight0"]["kappa_log10"] < -40 and rec["max_error_rows"] < 1e-6
    assert 0 < max(v["max_slack"] for v in rec["vectors"]) < 1e-6
    (exc,) = certs["excluded"]
    assert exc["a"] == [1] and exc["certificate"]["proofs"]                  # the dual vectors are recorded


def test_empty_space_is_proved_empty():
    rec, _ = certified.process("B03-00007")
    assert rec["box"] == "empty" and rec["points"] == 0 and rec["comparison"]["all"]


def test_slack_zero_is_the_exact_test():
    """The second-moment test with a zero slack table decides like the exact one (moments.second, slack=None)."""
    d = W["B06-00157"]
    R = xi.Reduced(d, prec=384)
    fm, fm2 = spaces.load("B06-00157", R)
    sp = xi.CharacterSpace(R, fm, depth=34)
    basis = weight2.space(R, exclude.LEVELS + 2, fm=fm2)["basis"]
    for a in ([0], [1], [2]):
        rows = [[int(x) for x in r] for r in sp.rows(a, 32)]
        h, g = exclude.grid(R, rows)
        zero = [[F(0)] * exclude.LEVELS for _ in g]
        exact = exclude.second_moment(h, g, basis, d.c)
        slack = exclude.second_moment(h, g, basis, d.c, slack=zero)
        assert (exact is None) == (slack is None)


def test_dong_mason_condition():
    """Every non-zero value of Schellekens' list has an algebra; the eleven glued values of the dropped vectors have none."""
    assert all(holomorphic24.algebras(N) for N in holomorphic24.SCHELLEKENS)
    for N in (488, 528, 600, 616, 648, 672, 840, 872, 876, 936, 1000):
        assert holomorphic24.algebras(N) == []
    assert any(("D24", 1, 1) in a for a in holomorphic24.algebras(1128))                  # V_{D24} (a Niemeier lattice)


def test_gluing_certificate_file():
    path = os.path.join(atlas.ROOT, "data", "stage_a", "gluing.json")
    with open(path) as f:
        doc = json.load(f)
    assert doc["n_vectors"] == 38 and doc["controls"]["schellekens_values_with_an_algebra"] == 30
    for v in doc["vectors"]:
        assert v["matchings"] and all(not a for a in v["algebras"].values())
