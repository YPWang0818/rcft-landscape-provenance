from fractions import Fraction

import pytest

from voaclass import data
from voaclass.vvmf import api, engine

pytestmark = pytest.mark.skipif(not engine.available(), reason="c-src/vvmf is not built (make -C c-src/vvmf)")


@pytest.mark.parametrize("index", [1, 89, 100, 367, 589])
def test_continuation_reproduces_the_stored_coefficients(index):
    c = data.candidate(index)
    res = api.continue_candidate(c, n_known=3, n_out=14)
    assert res["integral"] and res["first_negative"] is None
    for i in range(c["rank"]):
        shift = int(Fraction(c["h"][i]))
        assert res["series"][i][shift:] == c["characters"][i][:14 - shift]
