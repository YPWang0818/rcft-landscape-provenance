"""voaclass.commutants.embedding: existence of subalgebras of e8 and e8 + e8 with a given Cartan datum."""
import json
import os

import numpy as np

from voaclass.commutants import embedding
from voaclass.gluing import e8

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _d(*x):
    return np.array(x, dtype=np.int64) * 2


def test_regular_and_impossible():
    R = e8.roots()
    a = R[0]
    b = next(r for r in R if e8.ip(a, r) == -1)
    assert embedding.chevalley_generators([("A", 2, np.array([a, b]))], 1)            # a regular A2
    assert embedding.chevalley_generators([("A", 1, np.array([a])), ("A", 1, np.array([a]))], 1) is False
    assert embedding.chevalley_generators([("A", 1, np.array([2 * a]))], 1)           # principal sl2 of an A2


def test_commuting_pair_and_relations():
    # so(4) = sl2 + sl2 inside so(8), both of index 2
    gens = embedding.chevalley_generators([("A", 1, np.array([_d(-1, -1, 1, 1, 0, 0, 0, 0)])),
                                           ("A", 1, np.array([_d(-1, 1, 1, -1, 0, 0, 0, 0)]))], 1)
    assert gens and len(gens) == 2


def test_explicit_sl3():
    ad1, ad2 = _d(2, -1, 1, 0, 0, 0, 0, 0), _d(-1, 2, 1, 0, 0, 0, 0, 0)
    assert embedding.explicit_match([("A", 2, 3)], [ad2, ad1])                         # up to the diagram automorphism
    assert embedding.explicit_match([("A", 2, 3)], [_d(1, -1, 0, 0, 0, 0, 0, 0), _d(0, 1, -1, 0, 0, 0, 0, 0)]) is None


def test_every_e8_commutant_datum_comes_from_a_subalgebra():
    with open(os.path.join(ROOT, "data", "identifications.json")) as f:
        entries = json.load(f)["identifications"]
    specs = [e["spec"] for e in entries if e["kind"] in ("e8_commutant", "e16_commutant")]
    assert len(specs) == 31
    assert all(embedding.subalgebra_exists(s) is not None for s in specs)
