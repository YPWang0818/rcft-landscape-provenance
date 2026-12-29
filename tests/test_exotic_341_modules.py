"""No. 341, Section "The modules" (voaclass.exotic.c341_modules, c341_fz): the functional spaces, the line relations, the twelve lowest types."""
import copy
import json
import os
from fractions import Fraction as F

import numpy as np
import pytest

from voaclass.exotic import c341, c341_fz as fz, c341_modules as cm, stage

P = cm.P
REC = os.path.join(stage.RECORDS, "341")


def load(name):
    with open(os.path.join(REC, name)) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def shipped():
    return load("modules_computed.json")


@pytest.fixture(scope="module")
def channel10():
    return fz.Channel(fz.Module(P, F(10), cm.L10, 5), cm.L10)


def test_shipped_record(shipped):
    assert shipped["source"] == "computed" and cm.check(shipped)


def test_shipped_against_the_converted_record(shipped):
    old, s = load("modules.json"), cm.summary(shipped)
    for k in ("p", "line_relation_degrees", "common_factor_roots", "lowest_types", "rank_bound"):
        assert s[k] == old[k], k


def test_model_against_exact_values():
    """The mode matrices (C) against the exact eigenvalue polynomials, the points p1, p2, and [L_1, L_{-1}] = 2 L_0."""
    M = fz.Module(P, F(27, 5), 4)
    assert [int(M.mode(g, h - 1, 0)[0, 0]) for g, h in fz.EVEN] == fz.curve(F(27, 5), P)
    for t, pt in (("p1", (F(1, 10), F(-135, 122), F(19943550, 26047))), ("p2", (F(1, 2), F(585, 61), F(1049474250, 26047)))):
        assert fz.external(t, P) == [fz.red(x, P) for x in pt]
    up, down = M.mode(fz.T, 0, 4) @ M.mode(fz.T, 2, 6), M.mode(fz.T, 2, 4) @ M.mode(fz.T, 0, 2)
    assert np.array_equal((up - down) % P, 2 * fz.red(F(27, 5) + 2, P) * np.eye(M.dim(4), dtype=np.int64) % P)


def test_blocks_against_the_exact_record():
    b = load("channels.json")["virasoro_blocks"]
    for key, h in (("T0", F(0)), ("T1", F(3, 5))):
        assert cm.virasoro_block(h, F(3, 5), F(3, 5), 10, P) == [fz.red(F(x), P) for x in b[key][:11]]
    with pytest.raises(ArithmeticError):                                   # 0 x 0 does not contain 3/5: seen by the null vector of level 6
        cm.virasoro_block(F(3, 5), F(3, 5), F(0), 6, P)


def test_channel_10(channel10):
    """F_10: the exact channel coefficients theta H^{-1} theta of the crossing, theta_y as a polynomial in y, the relations of G' as a cross-check, a
    line at every y of F_p, zero between the curve top and the point top of one weight."""
    C, eb = channel10, fz.curve(F(27, 5), P)
    th = C.functional(eb, eb)
    A = load("channels.json")["channels"]["chan_27o5_27o5_10"]["A"]
    for l in range(5):                                                     # noqa: E741
        assert fz.pair(C.level(th, 2 * l), C.M.H[l], C.level(th, 2 * l), P) == fz.red(F(A[l]), P)
    N = C.curve_functional()
    y = 123456
    v = N @ np.array([pow(y, k, P) for k in range(N.shape[1])], dtype=np.int64) % P
    assert np.array_equal(v, C.functional(fz.curve(y, P), fz.curve(y, P)))
    S = fz.Channel(C.M, C.L, super_=True)
    assert np.array_equal(v, S.functional(fz.curve(y, P), fz.curve(y, P)))
    assert C.locus()["dim_max"] == 1 == S.locus()["dim_max"]
    for a, b in cm.SAME_WEIGHT:
        assert C.dim(fz.external(a, P), fz.external(b, P)) == 0
    assert C.dim(eb, fz.curve(F(27, 5), P)) == 1


def test_whole_minor_of_the_converted_record():
    """The minor of degree 8 for L(10), coefficient by coefficient, at a prime where the converted record ships it."""
    v = load("modules.json")["fz_loci"]["fz_locus_10_L8_p1300501"]
    w = cm.whole_minor(F(10), 8, 1300501)
    assert (w["rank"], w["degree"], w["monic"]) == (v["rank"], v["degree"], v["monic"])


def test_determinant_and_solutions():
    import flint
    q = lambda *c: flint.nmod_poly(list(c), P)                             # noqa: E731
    assert cm.determinant([[q(1), q(0, 1)], [q(0, 1), q(1)]]) == q(1, 0, P - 1)
    M = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0]])                       # kernel: X_1, X_3, X_5 free
    assert cm.solutions(M, P)[1] is None
    M = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [6, 0, P - 5, 0, 1]])  # mu'^2 - 5 mu' + 6 = 0
    assert cm.solutions(M, P)[1] == 2
    M = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [6, 0, P - 5, 0, 1], [2, 0, P - 1, 0, 0]])
    assert cm.solutions(M, P)[1] == 1
    assert cm.solutions(np.vstack([M, [[1, 0, 0, 0, 1]]]), P)[1] == 0


def _tampered(r):
    def new(f):
        bad = copy.deepcopy(r)
        f(bad)
        return bad
    for lab in ("0", "1/10"):
        for k in cm.ROWS:
            yield new(lambda b: b["relations"][lab][k][0].__setitem__(0, (b["relations"][lab][k][0][0] + 1) % P))       # noqa: B023
        for t in ("p1", "p2"):
            yield new(lambda b: b["points"][t][lab]["Eo"][0].__setitem__(0, (b["points"][t][lab]["Eo"][0][0] + 1) % P))  # noqa: B023
    yield new(lambda b: b["functionals"]["same_weight"].popitem())
    yield new(lambda b: b["functionals"]["same_weight"].__setitem__("10: (p1, 1/10)", 1))
    yield new(lambda b: b["functionals"]["pairs"]["27/5 odd: (1/5, p1)"].__setitem__("dim", 2))
    yield new(lambda b: b["functionals"]["equal_types"]["10"]["roots"].pop())
    yield new(lambda b: b["functionals"]["equal_types"]["27/5"]["dims_at_roots"].__setitem__(0, 2))
    yield new(lambda b: b["functionals"].pop("equal_types"))
    yield new(lambda b: b["conclusion"]["lowest_types"].pop())
    yield new(lambda b: b["conclusion"].__setitem__("rank_bound", 11))
    yield new(lambda b: b["relations"].pop("0"))
    yield new(lambda b: b.__setitem__("p", 1300501))


def test_check_rejects_tampered(shipped):
    n = 0
    for bad in _tampered(shipped):
        n += 1
        with pytest.raises((AssertionError, KeyError)):
            cm.check(bad)
    assert n == 26


def test_label_factor_matters(shipped):
    """With the other relative sign in x * x the three curve types of label 1/10 would have no solution: the sign is tested by the data."""
    R = copy.deepcopy(shipped["relations"]["1/10"])
    R["Eo"][2] = [(P - c) % P for c in R["Eo"][2]]
    for y in ("1/35", "4/35", "9/35"):
        r = fz.red(F(y), P)
        assert cm.solutions(cm.value(R, r, P, "1/10"), P)[1] == 0
        assert cm.solutions(cm.value(shipped["relations"]["1/10"], r, P, "1/10"), P)[1] == 1


@pytest.mark.slow
def test_full(shipped):
    r = cm.compute()
    assert cm.check(r)
    assert {k: v for k, v in r.items() if k != "seconds"} == {k: v for k, v in shipped.items() if k != "seconds"}


@pytest.mark.slow
def test_whole_minors_of_the_converted_record():
    """All ten minors of the converted record (rank, degree, and the coefficients or the roots), for one of the two roots of 1 - 120 x."""
    for v in load("modules.json")["fz_loci"].values():
        p = v["p"]
        ok = False
        for root in (0, 1):
            w = cm.whole_minor(F(v["x"]), v["L"], p, root)
            assert (w["rank"], w["degree"]) == (v["rank"], v["degree"])
            ok = ok or (w["monic"] == v["monic"] if "monic" in v else set(w["roots"]) == {fz.red(F(a), p) for a, _ in v["roots"]})
        assert ok, v


def test_an_empty_functional_system_is_rejected(shipped):
    for change in ({"minor": [1], "degree": 0, "roots": [], "dims_at_roots": []}, {"L": 3}, {"unknowns": 0, "rows": 0, "quotient": 0}):
        bad = copy.deepcopy(shipped)
        bad["functionals"]["equal_types"]["10"].update(change)
        with pytest.raises(AssertionError):
            cm.check(bad)
