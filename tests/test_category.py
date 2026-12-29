"""voaclass.gluing.category: the data that determine their braided category."""
from fractions import Fraction as F

import pytest
from flint import ctx

from voaclass import data
from voaclass.classify import BASE, SPECIFIC, TARGET, candidates, recorded
from voaclass.gluing import category as K


@pytest.fixture(autouse=True)
def precision():
    old, ctx.prec = ctx.prec, 192
    yield
    ctx.prec = old


def uses_category():
    return {i for i in candidates() if (e := recorded(i))["method"] and "mtc" in SPECIFIC.get(i, BASE[e["method"]])}


def test_all_but_one_datum():
    ids = {data.candidate(i)["atlas_id"] for i in uses_category()}
    assert {a for a in ids if not K.certificate(a)["ok"]} == {"B09-00143"}


def test_types():
    want = {"B07-00029": ("even", 6), "B10-00104": ("even", 10), "B10-00105": ("even", 10), "B11-00093": ("even", 10),
            "B05-00011": ("D", 12), "B06-00001": ("D", 16), "B12-00079": ("odd", 23), "B06-00157": ("G2, 3", None),
            "B09-00082": ("G2, 4", None), "B12-00066": ("PSU(3)_7", None), "B10-00041": ("C(3, 3)ad", None)}
    for a, t in want.items():
        (f,) = K.certificate(a)["factors"]
        assert (f["type"], f.get("k")) == t, a


def test_central_charge():
    for a in ("B07-00029", "B10-00164", "B12-00715", "B09-00143"):
        D = K._record(a)
        assert K.gauss_c(D.N, D.h) == D.c


def test_controls():
    """A changed twist of X, a real twist, or a changed level is not accepted."""
    D = K._record("B08-00280")
    x = K.d_type(D)["X"]
    h = list(D.h)
    h[x] = F(1, 2)
    assert K.d_type(K.Datum(D.N, h, D.c)) is None
    E = K._record("B10-00104")
    f = K.even_level(E)["fermion"]
    h = list(E.h)
    h[f] = F(0)
    assert K.even_level(K.Datum(E.N, h, E.c)) is None
    assert K.odd_level(D) is None and K.d_type(E) is None
