"""No. 341, step (1) of the nilpotency (voaclass.exotic.c341_fibres): the fibre functionals of R_a, R_b, R_c at weight 12 modulo primes."""
import copy
import json
import os
from fractions import Fraction as F

import pytest

from voaclass.exotic import c341, c341_fibres as cf, c341_fz as fz, stage

REC = os.path.join(stage.RECORDS, "341")


def load(name):
    with open(os.path.join(REC, name)) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def shipped():
    return load("fibres.json")


def test_shipped_record(shipped):
    assert shipped["source"] == "computed" and cf.check(shipped)["primes_contradiction"] == 11


def test_shipped_equals_the_converted_record(shipped):
    old = load("nilpotency.json")["E1"]
    assert shipped["exact"] == old["exact"]
    assert {k: v["vals"] for k, v in shipped["primes"].items()} == {k: v["vals"] for k, v in old["primes"].items()}


def test_one_prime_recomputed(shipped):
    """All values, the fibre dimensions included, at one prime (about 15 s); the other root of 1 - 120 y in the channel modules is another prime
    ideal above p and gives the same rational values."""
    p = cf.PRIMES[0]
    assert cf.at_prime(p, root=1) == shipped["primes"][f"p{p}"]


def test_wrong_point_has_no_fibre(monkeypatch):
    """At (1, a' + 1, b'), not a point of the variety, the even fibre of F_{27/5} is zero."""
    p = cf.PRIMES[0]
    M = fz.Module(p, F(27, 5), 10)
    assert cf.module_fibre(M, 9, 0)[0] == 1
    monkeypatch.setattr(cf, "A_W", cf.A_W + 1)
    assert cf.module_fibre(M, 9, 0)[0] == 0


def _tampered(r):
    k = f"p{cf.PRIMES[3]}"
    for name in ("V", "N", "M"):
        for i in (0, 1):
            bad = copy.deepcopy(r)
            v = bad["primes"][k]["vals"]
            q = str((name, 12, i, i))
            v[q] = [v[q][0] + 1] if name == "V" else v[q] + 1
            yield bad
    bad = copy.deepcopy(r)
    bad["primes"][k]["vals"][str(("N", 11, 0, 0))] = 1
    yield bad
    for dims in ({"even": 2, "odd": 0}, {"even": 1, "odd": 1}):
        bad = copy.deepcopy(r)
        bad["primes"][k]["fibres"]["M"] = dims
        yield bad
    bad = copy.deepcopy(r)
    bad["primes"][k]["vac_fibre_dim"] = 2
    yield bad
    bad = copy.deepcopy(r)
    del bad["primes"][k]
    yield bad
    bad = copy.deepcopy(r)
    del bad["primes"][k]["vals"][str(("M", 13, 1, 1))]
    yield bad
    bad = copy.deepcopy(r)
    bad["exact"] = None
    yield bad


def test_check_rejects_tampered(shipped):
    n = 0
    for bad in _tampered(shipped):
        n += 1
        with pytest.raises((AssertionError, KeyError)):
            cf.check(bad)
    assert n == 13


def test_reconstruction_needs_enough_primes(shipped):
    two = {v["p"]: v for v in list(shipped["primes"].values())[:2]}
    assert cf.reconstruct(two) is None


@pytest.mark.slow
def test_full(shipped):
    r = cf.compute()
    assert cf.check(r)["primes_contradiction"] == 11
    assert {k: r[k] for k in ("exact", "primes")} == {k: shipped[k] for k in ("exact", "primes")}
    assert c341.check_E1(r)["primes_contradiction"] == 11
