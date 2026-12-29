"""The searches of Nos. 198, 368, 369 (voaclass.classify.searches, tori, cutspace, assignments) and their exact engine
(voaclass.classify.ideals): the engine on small systems, the torus classes, the known VOA found again, and the record."""
from fractions import Fraction as F

import pytest

from voaclass.classify import ideals, searches, tori
from voaclass.classify.assignments import flag_gauge


def P(*terms):
    """P(((), c), ((i,), c), ((i, j), c), ...)"""
    return {tuple(sorted(m)): F(c) for m, c in terms}


# ------------------------------------------------------------------------------------------------ the engine
def test_propagation_empty_and_point():
    # x0 + x1 = 1, x0 - x1 = 0, x0 x1 = 1/4: one point (1/2, 1/2); with x0 x1 = 1 it is empty
    base = [P(((0,), 1), ((1,), 1), ((), -1)), P(((0,), 1), ((1,), -1))]
    r = ideals.propagate(base + [P(((0, 1), 1), ((), F(-1, 4)))], 2)
    assert r.status == "point" and ideals.point_of(r, 2) == [F(1, 2), F(1, 2)]
    assert ideals.propagate(base + [P(((0, 1), 1), ((), -1))], 2).status == "empty"


def test_propagation_open_and_linear_combinations():
    # x0^2 = 1 alone: open; x0^2 - x1 = 0, x0^2 - x1 - 1 = 0: the difference is the constant -1
    assert ideals.propagate([P(((0, 0), 1), ((), -1))], 1).status == "open"
    assert ideals.propagate([P(((0, 0), 1), ((1,), -1)), P(((0, 0), 1), ((1,), -1), ((), -1))], 2).status == "empty"


def test_macaulay_escalation():
    # x y = 1, x^2 = 0: empty, but only x * (x y - 1) - y * x^2 = -x shows it (degree 3)
    polys = [P(((0, 1), 1), ((), -1)), P(((0, 0), 1))]
    assert ideals.propagate(polys, 2).status == "open"
    r = ideals.decide(polys, 2)
    assert r.status == "empty" and r.rounds == 3


def test_groebner_and_trace_form():
    # x^2 = 1, y^2 = x: four points (x = +-1, y^2 = x); (x - 1)^2 = 0, y = 0: one double point
    G, info = ideals.groebner([P(((0, 0), 1), ((), -1)), P(((1, 1), 1), ((0,), -1))], 2)
    assert ideals.trace_form_rank(G, 2) == (4, 4) and info["exact"] in ("traced", "untraced")
    G, _ = ideals.groebner([P(((0, 0), 1), ((0,), -2), ((), 1)), P(((1,), 1))], 2)
    assert ideals.trace_form_rank(G, 2) == (2, 1)
    assert ideals.groebner([P(((0,), 1)), P(((0,), 1), ((), 1))], 1)[0] == [{(): F(1)}]


def test_flag_gauge():
    # three charged coordinates of weights 1, 1, 2 under a rank-one torus: x0 = 1; or x0 = 0, x1 = 1; or x0 = x1 = 0, x2 = 1
    W = [(F(1),), (F(1),), (F(2),)]
    cases = flag_gauge(W, [0, 1, 2])
    assert [(c, sorted(g.items())) for c, g in cases] == [
        ([0], [(0, 1)]), ([1], [(0, 0), (1, 1)]), ([2], [(0, 0), (1, 0), (2, 1)])]


# ------------------------------------------------------------------------------------------------ the searches
def test_torus_classes():
    assert len(tori.classes("g2a4")) == 1115
    assert len(searches.surviving("b368")) == 41 and len(searches.surviving("e198")) == 19


def test_a112():
    assert searches.run("a112") == searches.record("a112")


def test_square_step():
    # x^2 = 0 and x y = 1: empty; (x + 1)^2 = 0 and y = x: one point, found with the square
    assert searches._with_squares([P(((0, 0), 1)), P(((0, 1), 1), ((), -1))], 2).status == "empty"
    r = searches._with_squares([P(((0, 0), 1), ((0,), 2), ((), 1)), P(((1,), 1), ((0,), -1))], 2)
    assert r.status == "point" and ideals.point_of(r, 2) == [F(-1), F(-1)]


def test_record():
    for name in searches.RUNS:
        assert searches.record(name)["ok"], name
    assert [searches.record(n)["classes"] for n in ("u1cubed", "b368", "e369")] == [19, 41, 41]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["u1cubed", "b368", "a368"])
def test_search(name):
    assert searches.run(name) == searches.record(name)
