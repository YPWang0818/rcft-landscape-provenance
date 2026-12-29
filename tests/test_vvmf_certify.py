"""voaclass.vvmf.certify: certified upper bounds on the dimension of a space of weight-zero vector-valued modular functions.
Each bound is checked against the numerical dimension of the C engine and must fail one below it."""
from fractions import Fraction

import pytest

from voaclass import data
from voaclass.vvmf import api, certify, engine


def _cases():
    # (candidate, numerical dimension of the space with the exponents h_i mod 1 - c/24 of its datum)
    return [1, 89, 100, 367]


@pytest.mark.parametrize("index", _cases())
def test_bound_equals_numerical_dimension(index):
    c = data.candidate(index)
    d = data.datum(c["atlas_id"])
    if engine.available():
        dim = api.forms(c["atlas_id"], c["c"], 0, n_out=6)["dim"]
    else:
        pytest.skip("c-src/vvmf is not built")
    res = api.forms_dimension_bound(c["atlas_id"], c["c"], dim)
    assert res["certified"] and res["kappa_log10"] < -10
    if dim:
        low = api.forms_dimension_bound(c["atlas_id"], c["c"], dim - 1)
        assert not low["certified"]


@pytest.mark.parametrize("index", _cases())
def test_enclosure_contains_the_candidate(index):
    """The space with the candidate's own lowest weights: free coefficients from the candidate, every other coefficient of the
    first levels enclosed in a ball around the stored integer."""
    c = data.candidate(index)
    d = data.datum(c["atlas_id"])
    row_of, reps = api.reduced_rows(d)
    h = [Fraction(x) for x in c["h"]]
    # numerical dimension = number of polar-or-constant coefficients that are free; take the free positions by pivoting
    for dim in range(0, 4):
        res = api.forms_dimension_bound(c["atlas_id"], c["c"], dim, h=h, N=14)
        if res["certified"]:
            break
    assert res["certified"]
    vals = {}
    for r, m in res["free"]:
        i = reps[r]
        vals[(r, m)] = c["characters"][i][m]
    enc = certify.enclose(res, vals)
    for i in range(d["rank"]):
        for m in range(6):
            assert certify.integer_in(enc[(row_of[i], m)], c["characters"][i][m]), (i, m)


def test_e8_line():
    """B01-00000 at c = 8: the line of j^(1/3) = 1 + 248 q + 4124 q^2 + ..., certified, and dim 0 is not."""
    S = data.modular_S(data.datum_rank12("B01-00000"), 256)
    exps = [Fraction(-1, 3)]
    res = certify.dimension_bound(S, exps, [0], 1, free=[(0, 0)], N=12)
    assert res["certified"]
    enc = certify.enclose(res, {(0, 0): 1})
    assert [certify.integer_in(enc[(0, m)], v) for m, v in enumerate([1, 248, 4124, 34752, 213126])] == [True] * 5
    assert certify.excludes(enc[(0, 1)], 16)
    assert not certify.dimension_bound(S, exps, [0], 0, N=12)["certified"]


@pytest.mark.parametrize("N", [2, 4, 8, 16])
def test_no_false_bound_below_the_dimension(N):
    """The E8 line exists, so dim <= 0 must never be certified, whatever the truncation."""
    S = data.modular_S(data.datum_rank12("B01-00000"), 256)
    assert not certify.dimension_bound(S, [Fraction(-1, 3)], [0], 0, N=N)["certified"]


# ---------------------------------------------------------------- weight k > 0: F(-1/tau) = tau^k S F(tau)
def _eta_power(k, n):
    p = [1] + [0] * (n - 1)
    for j in range(1, n):
        for _ in range(k):
            for m in range(n - 1, j - 1, -1):
                p[m] -= p[m - j]
    return p


def test_weight_4_eisenstein():
    """S = 1, exponent 0, weight 4: the line of E_4 = 1 + 240 q + 2160 q^2 + ...; dim <= 0 is not certified."""
    from flint import acb
    res = certify.dimension_bound([[acb(1)]], [Fraction(0)], [0], 1, free=[(0, 0)], N=12, weight=4)
    assert res["certified"] and res["weight"] == 4 and res["kappa_log10"] < -15
    enc = certify.enclose(res, {(0, 0): 1})
    assert all(certify.integer_in(enc[(0, m)], v) for m, v in enumerate([1, 240, 2160, 6720, 17520, 30240, 60480]))
    assert not certify.dimension_bound([[acb(1)]], [Fraction(0)], [0], 0, N=12, weight=4)["certified"]


def test_weight_2():
    """M_2 = 0 for the trivial character (certified); eta^4 spans the weight-2 forms with S = -1 and exponent 1/6
    (eta^4(-1/tau) = -tau^2 eta^4(tau)); its coefficients are enclosed, and dim <= 0 is not certified there."""
    from flint import acb
    assert certify.dimension_bound([[acb(1)]], [Fraction(0)], [0], 0, N=12, weight=2)["certified"]
    assert certify.dimension_bound([[acb(1)]], [Fraction(1, 6)], [0], 0, N=12, weight=2)["certified"]
    res = certify.dimension_bound([[acb(-1)]], [Fraction(1, 6)], [0], 1, free=[(0, 0)], N=12, weight=2)
    assert res["certified"]
    enc = certify.enclose(res, {(0, 0): 1})
    assert all(certify.integer_in(enc[(0, m)], v) for m, v in enumerate(_eta_power(4, 10)))
    assert not certify.dimension_bound([[acb(-1)]], [Fraction(1, 6)], [0], 0, N=12, weight=2)["certified"]
    with pytest.raises(ValueError):
        certify.dimension_bound([[acb(1)]], [Fraction(0)], [0], 0, N=12, weight=3)


def test_weight_0_unchanged_by_the_weight_argument():
    S = data.modular_S(data.datum_rank12("B01-00000"), 256)
    a = certify.dimension_bound(S, [Fraction(-1, 3)], [0], 1, free=[(0, 0)], N=12)
    b = certify.dimension_bound(S, [Fraction(-1, 3)], [0], 1, free=[(0, 0)], N=12, weight=0)
    assert a["kappa_log10"] == b["kappa_log10"] and a["B"] == b["B"] and a["eta"] == b["eta"]


@pytest.mark.slow
def test_163_weight_2_forms():
    """No. 163, the residue test for D4,1 (x) V_sqrt12Z extended by (8_v; 6): the 5 weight-2 forms of the dual representation
    (56 rows): the bound 5 is certified (the dimension formula gives 5), and the constant terms on the 11 polar rows have rank 5."""
    from voaclass.exotic import residue163
    from voaclass.residue import certified
    rep = residue163.Rep(residue163.extended_u())
    eqs = certified.equation_balls(rep, N=10)
    assert eqs["n_forms"] == 5 and eqs["certified"] and eqs["full_rank"] and eqs["certificate"]["kappa_log10"] < -12
    assert len(eqs["free_polar"]) == 6 and eqs["max_radius"] < 1e-12
