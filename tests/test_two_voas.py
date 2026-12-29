"""The candidates with two vertex operator algebras (364, 550): both realizations build, have the recorded weight-one
Lie algebras, and these differ (voaclass.identify.verify_two; voaclass.commutants.weight_one)."""
import copy
import random
from fractions import Fraction as F

import pytest

from voaclass import identify
from voaclass.commutants import weight_one as W


@pytest.fixture(scope="module", params=[364, 550])
def result(request):
    return identify.verify_two(request.param)


EXPECTED = {364: ["A1,1", "A1,16"], 550: ["A1,1 + A1,7 + A1,8", "A1,1 + A1,1 + A1,14"]}


def test_verified(result):
    assert result["verified"] and result["distinct"]
    assert [r["weight_one"] for r in result["realizations"]] == EXPECTED[result["candidate"]]
    for r in result["realizations"]:
        assert r["identified"] and r["dim"] == r["dim_from_character"]


@pytest.mark.parametrize("index", [364, 550])
def test_first_realization_is_the_spec(index):
    e = identify.identification(index)
    assert len(e["realizations"]) == 2 and e["realizations"][0]["spec"] == e["spec"]


@pytest.mark.parametrize("alg", [W.e8_algebra(), W.so_algebra(16)], ids=["e8", "so32"])
def test_form_invariant(alg):
    rng = random.Random(1)

    def element():
        x = {("e", rng.randrange(len(alg.R))): F(rng.randint(-5, 5)) for _ in range(6)}
        x.update({("h", k): F(rng.randint(-5, 5)) for k in range(alg.r)})
        return x
    for _ in range(5):
        x, y, z = element(), element(), element()
        assert alg.form(alg.bracket(x, y), z) == alg.form(x, alg.bracket(y, z))


def test_so32_jacobi():
    alg = W.so_algebra(16)
    rng = random.Random(2)
    xs = [{("e", rng.randrange(len(alg.R))): F(1), ("h", rng.randrange(16)): F(1)} for _ in range(3)]
    a, b, c = xs

    def add(*ys):
        out = {}
        for y in ys:
            for k, v in y.items():
                out[k] = out.get(k, 0) + v
        return {k: v for k, v in out.items() if v}
    assert not add(alg.bracket(a, alg.bracket(b, c)), alg.bracket(b, alg.bracket(c, a)), alg.bracket(c, alg.bracket(a, b)))


def test_wrong_representation_refused():
    """The adjoint representation with the two simple roots exchanged does not have the Cartan datum of the spec."""
    spec = copy.deepcopy(identify.identification(364)["realizations"][1]["spec"])
    rep = spec["within"][0]["rep"]
    rep["e"], rep["f"] = rep["e"][::-1], rep["f"][::-1]
    with pytest.raises(ArithmeticError):
        W.weight_one(spec)


def test_without_within_the_search_fails():
    """Without the regular subalgebra the generic search finds no sl3 of index 6 (the reason for `within`)."""
    spec = copy.deepcopy(identify.identification(364)["realizations"][1]["spec"])
    del spec["within"]
    with pytest.raises(RuntimeError):
        W.weight_one(spec)


@pytest.mark.parametrize("index, label", [(133, "A1,24"), (313, "A2,2"), (506, "A1,1 + A1,1 + A1,6"),
                                          (551, "A1,1 + A1,7")])
def test_controls(index, label):
    """Other commutants: the computed weight-one algebra is the recorded one, of the dimension read off the vacuum
    character."""
    spec = identify.identification(index)["spec"]
    w = W.weight_one(spec)
    assert w["label"] == label
    assert w["dim"] == next(co[1] for h, co in identify.build(spec, 2) if h == 0)


def _copies(index):
    import numpy as np
    from voaclass.commutants import subalgebra
    sub = subalgebra(identify.identification(index)["spec"])
    out = []
    for c in range(2):
        out.append([(s, n, np.asarray(cr, dtype=np.int64)[:, 8 * c:8 * c + 8]) for (s, n, _), cr in
                    zip(sub["targets"], sub["coroots"]) if np.asarray(cr)[:, 8 * c:8 * c + 8].any()])
    return out


def test_584_weight_one():
    """No. 570: in the first E8 the trivial representation does not occur under A1 + A1 + A2 (centralizer 0 for every
    subalgebra with this Cartan datum); in the second the sl3 is the image of 3 + 3 + 3 in a regular A8 ("within", copy
    1), with centralizer D4 of level 1, of the dimension 28 of the trivial summand and of the vacuum character."""
    from voaclass import data
    c0, c1 = _copies(570)
    assert W.trivial_multiplicity(c0) == 0 and W.trivial_multiplicity(c1) == 28
    spec = identify.identification(570)["spec"]
    w = W.weight_one(spec)
    assert w["label"] == "D4,1" and w["dim"] == 28 == data.candidate(570)["characters"][0][1]
    assert [p["construction"] for p in w["parts"]] == ["character (no trivial summand)", "representation"]
    assert identify.identification(570)["description"].endswith("V_1 = D4,1")


def test_584_wrong_representation_refused():
    """The representation of copy 1 with the two simple roots exchanged does not give the Cartan datum of the spec."""
    spec = copy.deepcopy(identify.identification(570)["spec"])
    rep = spec["within"][0]["rep"]
    rep["e"], rep["f"] = rep["e"][::-1], rep["f"][::-1]
    with pytest.raises(ArithmeticError):
        W.weight_one(spec)


def test_565_description():
    """The stored description of No. 551 names the weight-one algebra that weight_one computes (test_controls)."""
    assert identify.identification(551)["description"].endswith("V_1 = A1,1 + A1,7")


def test_584_without_within_the_search_fails():
    """Without the representation the generic search finds no generators in copy 1 (the reason for `within`)."""
    spec = copy.deepcopy(identify.identification(570)["spec"])
    del spec["within"]
    with pytest.raises(RuntimeError, match="factor 1"):
        W.weight_one(spec)
