"""Checks of statements that the identifications in the paper use beyond the characters: gluings, momentum classes, lifts, the direct
constructions of Nos. 237 and 454, the conformal subalgebras of 36 commutants, and the separation of the listed vectors."""
import collections

import pytest

from voaclass import data, identify
from voaclass.commutants import generators
from voaclass.lattices import choices
from voaclass.orbifolds import direct
from voaclass.standard import gluing

ORBIFOLDS = [e["index"] for e in identify.identifications() if e["kind"] in ("lattice_orbifold", "lattice_s3")]


@pytest.mark.parametrize("n", sorted(gluing.GLUINGS))
def test_gluing(n):
    r = gluing.verify(n)
    assert r["identified"] and r["type"] == ("Fibonacci" if n in (33, 259) else "Ising")


def test_gluing_detects_a_wrong_factor(monkeypatch):
    monkeypatch.setitem(gluing.GLUINGS, 254, gluing.GLUINGS[562])
    assert not gluing.verify(254)["identified"]


@pytest.mark.parametrize("n", ORBIFOLDS)
def test_momenta(n):
    r = choices.momenta(identify.identification(n)["spec"])
    assert r["data"] == {data.candidate(n)["atlas_id"]: 1}
    assert r["choices"] == (3 if n in (392, 494, 495, 496) else 1)


def test_lift_relations():
    for n in (494, 495, 496):
        assert choices.lift_relations(identify.identification(n)["spec"])
    bad = dict(identify.identification(494)["spec"], beta_sigma=["0", "1/5", "0", "0"])
    assert not choices.lift_relations(bad)


def test_direct_constructions():
    assert direct.permutation()["identified"]
    r = direct.commutant_468()
    assert r["identified"] and r["vacuum"] == [1, 52, 404, 2354]


def test_commutant_generators_are_complete():
    commutants = {e["index"] for e in identify.identifications() if e["kind"] in
                  ("e8_commutant", "e16_commutant", "d16_commutant", "ambient_commutant", "coset")} | {248, 583}
    assert set(generators.records()) == commutants - identify.COMMUTANT - {584}


@pytest.mark.parametrize("n", sorted(generators.records()))
def test_commutant_generators(n):
    assert generators.check(n)["candidate"] == n and generators.characters(n)


def test_commutant_generators_detect_an_error(monkeypatch):
    import copy
    bad = copy.deepcopy(generators.records()[35])
    bad["chain"]["steps"][0]["words"][0][0][0][0] = 2
    monkeypatch.setitem(generators.records(), 35, bad)
    with pytest.raises(generators.Failure):
        generators.check(35)


def test_separation():
    got = collections.Counter(identify.separation(e["index"]) for e in identify.identifications()
                              if identify.datum_argument(e["index"]) != "exact")
    assert got == {("alone", None): 75, ("vacuum", 1): 73, ("vacuum", 2): 4, ("classes", 0): 9}
