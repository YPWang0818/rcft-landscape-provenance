"""The dispatcher voaclass.identify: references, products, the hypotheses and the datum argument."""
import collections
from fractions import Fraction as F

import pytest

from voaclass import identify
from voaclass.standard import modular

ALL = [e["index"] for e in identify.identifications()]


def _using(label):
    return {n for n in ALL if label in identify.conditions(n)}


def test_hypotheses():
    assert _using("commutant hypothesis") == {89, 133, 159, 250, 327, 332, 398, 491, 550, 551, 570, 582}
    assert len(_using("completeness of the Atlas")) == 96
    assert identify.conditions(1) == [] and identify.conditions(39) == [] and identify.conditions(40) == ["completeness of the Atlas"]
    assert sum(1 for n in ALL if not identify.conditions(n)) == 467
    assert collections.Counter(tuple(identify.conditions(n)) for n in ALL) == {
        (): 467, ("completeness of the Atlas",): 95, ("commutant hypothesis",): 11,
        ("commutant hypothesis", "completeness of the Atlas"): 1}
    assert identify.conditions(570) == ["commutant hypothesis", "completeness of the Atlas"]


def test_datum_argument():
    assert collections.Counter(identify.datum_argument(n) for n in ALL) == {
        "exact": 413, "category of U, exact": 15, "commutant, exact": 45, "dual pair, exact": 3, "mirror extension, exact": 1,
        "gluing, exact": 1, "Atlas": 96}


# the orbifolds U // G by inner automorphisms whose U is identified exactly on the same record: {candidate: candidate of U}
INNER_PARENTS = {78: 77, 147: 146, 160: 162, 197: 200, 198: 200, 268: 267, 310: 312, 368: 370, 372: 371, 374: 371, 375: 371,
                 394: 396, 487: 490, 503: 502, 571: 573}


def test_inner_orbifolds_use_the_category_of_u():
    got = {n for n in ALL if identify.datum_argument(n) == "category of U, exact"}
    assert got == set(INNER_PARENTS)
    for n, m in INNER_PARENTS.items():
        p = identify.inner_parent(n)
        assert p["candidate"] == m and sorted(p["bijection"]) == list(range(len(p["bijection"])))
        assert identify.conditions(n) == []
        assert p["conditions"] == identify.inner_conditions(identify.identification(n)["spec"]) is not None
    # U of No. 217 (No. 218) has a fixed orbit of a group of order 3, U of No. 336 (No. 335) two fixed orbits: outside the
    # exact computation of the datum (modular.datum covers at most one fixed orbit, of a group of order 2)
    for n in (217, 336):
        assert identify.inner_parent(n) is None and identify.datum_argument(n) == "Atlas"
        assert identify.conditions(n) == ["completeness of the Atlas"]
    for n in (376, 549, 454):                                      # other kinds: unchanged
        assert identify.inner_parent(n) is None


def test_inner_parent_refuses_a_wrong_u(monkeypatch):
    """Controls: U on another record (G2,4 instead of G2,3), U with another central charge, U not covered by the exact computation
    (fixed orbits), and a construction that is not an orbifold by inner automorphisms are all refused.  The first and the last
    are refused by the rank (9 != 6); `test_record_bijection_uses_fusion` and `test_wrong_record_of_the_same_rank` reach the
    comparison of twists and fusion rules."""
    from voaclass import data
    keys, gens = identify.parent_presentation(identify.identification(78)["spec"])
    rec, c = data.candidate(78)["atlas_id"], F(data.candidate(78)["c"])
    assert modular.on_record(keys, gens, rec, c) is not None
    assert modular.on_record(["G2,4"], [], rec, F(7)) is None                       # U = G2,4 lies on B09-00082
    assert modular.on_record(["G2,4"], [], data.candidate(197)["atlas_id"], F(7)) is not None
    assert modular.on_record(keys, gens, rec, c + 1) is None                       # wrong central charge
    others = [d["atlas_id"] for d in data.all_data() if int(d["rank"]) == 6 and d["atlas_id"] != rec]
    assert others and all(modular.on_record(keys, gens, o, c) is None for o in others)   # every other record of rank 6
    k2, g2 = identify.parent_presentation(identify.identification(217)["spec"])
    assert modular.on_record(k2, g2, data.candidate(217)["atlas_id"], data.candidate(217)["c"]) is None   # fixed points
    assert identify.parent_presentation(identify.identification(77)["spec"]) is None
    # the same check on a falsified specification: No. 78 with G2,4 in place of G2,3
    import copy
    bad = copy.deepcopy(identify.identification(78))
    bad["spec"]["blocks"] = ["G2,4"]
    bad["spec"]["h"] = {"G2,4": bad["spec"]["h"]["G2,3"]}
    real = identify.identification
    monkeypatch.setattr(identify, "identification", lambda n: bad if n == 78 else real(n))
    identify.inner_parent.cache_clear()
    identify.datum_argument.cache_clear()
    try:
        assert identify.inner_parent(78) is None and identify.datum_argument(78) == "Atlas"
    finally:
        identify.inner_parent.cache_clear()
        identify.datum_argument.cache_clear()


def test_record_bijection_uses_twists():
    """Changing one twist of a computed datum makes it miss the record."""
    from voaclass import data
    V = modular.datum(["G2,3"])
    rec = data.candidate(77)["atlas_id"]
    assert modular.record_bijection(V, rec) is not None
    W = dict(V, h=[V["h"][0]] + [h + F(1, 2) for h in V["h"][1:]])
    assert modular.record_bijection(W, rec) is None


def _parent_datum(n):
    keys, gens = identify.parent_presentation(identify.identification(n)["spec"])
    return keys, gens, modular.datum(keys, gens)


@pytest.mark.parametrize("n", [78, 160])
def test_record_bijection_uses_fusion(n, monkeypatch):
    """With the twists kept, raising any one fusion coefficient of U's computed datum by 1 makes it miss the record (U of No. 78:
    G2,3; U of No. 160: the extension of A1,24, with a fixed point); also through on_record."""
    from voaclass import data
    keys, gens, V = _parent_datum(n)
    rec = data.candidate(n)["atlas_id"]
    assert modular.record_bijection(V, rec) is not None
    r = len(V["h"])
    for a in range(r):
        for b in range(r):
            for c in range(r):
                N = [[list(row) for row in mat] for mat in V["fusion"]]
                N[a][b][c] += 1
                assert modular.record_bijection(dict(V, fusion=N), rec) is None, (a, b, c)
    N = [[list(row) for row in mat] for mat in V["fusion"]]
    N[1][1][0] += 1
    monkeypatch.setattr(modular, "datum", lambda k, g=(): dict(V, fusion=N))
    assert modular.on_record(keys, gens, rec, data.candidate(n)["c"]) is None


@pytest.mark.parametrize("n", [160, 487])
def test_wrong_record_of_the_same_rank(n):
    """U with a fixed point (Nos. 160, 487) against every other record of its rank: refused by the twists and fusion rules (the
    rank and the central charge passed agree, so neither refuses)."""
    from voaclass import data
    keys, gens, V = _parent_datum(n)
    c, rec = data.candidate(n)["c"], data.candidate(n)["atlas_id"]
    assert any(m["stabiliser"] > 1 for m in modular.extension(keys, gens))           # U has a fixed point
    others = [d["atlas_id"] for d in data.all_data() if int(d["rank"]) == len(V["h"]) and d["atlas_id"] != rec]
    assert len(others) > 10
    assert modular.on_record(keys, gens, rec, c) is not None
    assert all(modular.on_record(keys, gens, o, c) is None for o in others)


KLEIN = (160, 310, 368, 487)


def test_klein_u_has_one_invertible_object():
    """Condition (i) of Theorem innerorb for the Klein four-group comes from Lemma sectors, whose hypothesis is that the vacuum is
    the only invertible module of U: checked on the computed fusion rules of U (and on G2,3 for the S_3 of No. 374)."""
    for n in KLEIN:
        _, _, V = _parent_datum(n)
        assert V is not None and identify._invertible(V) == [0]
        assert identify.inner_parent(n)["conditions"]["group"] == "Z_2 x Z_2"
    assert identify._invertible(modular.datum(["G2,3"])) == [0]
    assert identify.inner_parent(374)["conditions"]["group"] == "S_3"


def test_inner_conditions_refuse():
    """The label "category of U, exact" needs the conditions: a Klein four-group on U = Ex(A1,8) x A1,1, whose simple current
    L(1) of A1,1 is a second invertible object (Lemma sectors does not apply; the characters are still built), and a cyclic g that
    is not of type 0 are refused."""
    from voaclass.orbifolds import inner
    klein = {"kind": "so3_orbifold", "blocks": ["A1,8", "A1,1"], "generators": [[[8], [0]]], "S": [0], "group": "K"}
    keys, gens = identify.parent_presentation(klein)
    assert len(identify._invertible(modular.datum(keys, gens))) == 2
    assert inner.so3_orbifold(klein, 4) and identify.inner_conditions(klein) is None
    cyc = {"kind": "inner_orbifold", "blocks": ["G2,3"], "generators": [], "h": {"G2,3": [[0, 1], 2]}}
    with pytest.raises(ValueError, match="type 0"):
        inner.sectors(["G2,3"], [], cyc["h"], 2)
    assert identify.inner_conditions(cyc) is None
    assert identify.inner_conditions({"kind": "sce", "blocks": ["G2,3"], "generators": []}) is None


@pytest.mark.parametrize("n", [1, 36, 141, 61])
def test_modular_datum(n):
    pi = modular.match(n)
    assert sorted(pi) == list(range(len(pi)))


def test_modular_datum_does_not_apply():
    assert modular.match(40) is None                               # a fixed point of a group of order 8


def test_modular_datum_detects_a_wrong_candidate():
    """Control: the modules of F4,1 are not on the datum of another candidate of rank 2."""
    V = modular.datum(["F4,1"])
    chars = [[1, 52], [26, 299]]
    from voaclass import data
    assert modular.bijection(V, chars, data.candidate(1)) is not None
    other = next(c for c in data.candidates() if c["rank"] == 2 and c["index"] != 1)
    assert modular.bijection(V, chars, other) is None


@pytest.mark.slow
def test_every_exact_modular_datum():
    assert all(modular.match(n) for n in ALL if identify.datum_argument(n) == "exact")


def test_ref_reads_the_candidate():
    assert identify.build({"kind": "ref", "candidate": 1}, 3) == [(0, [1, 52, 377]), (identify.Fraction(3, 5), [26, 299, 1702])]


def test_levels_argument():
    assert identify.unique_by_twists()
    assert identify.distinct_prefixes()
    counts = collections.Counter(identify.levels_argument(n) for n in ALL)
    assert counts == {"automorphism": 226, "principal part": 310, "completeness": 38}


def test_563_is_the_commutant_of_g2_in_78():
    """Every character of No. 78 is chi_0 a + chi_7 b with a, b characters of No. 549 in exactly one way (the twelve occur
    once each), so the commutant of G2,1 in the VOA of No. 78 has the characters of No. 549."""
    from voaclass import data
    from voaclass.standard import blocks
    big, small, g = data.candidate(78), data.candidate(549), blocks.block("G2,1")
    vac = g.vacuum()
    tau = next(x for x in g.labels() if x != vac)
    used = []
    for h, row in zip(big["h"], big["characters"]):
        hits = []
        for i, (hi, a) in enumerate(zip(small["h"], small["characters"])):
            for j, (hj, b) in enumerate(zip(small["h"], small["characters"])):
                parts = [(F(hi) - F(h), blocks.mul(a, g.series(vac, 16), 16)),
                         (F(hj) + g.h(tau) - F(h), blocks.mul(b, g.series(tau, 16), 16))]
                if any(s.denominator != 1 or s < 0 for s, _ in parts):
                    continue
                total = [sum(p[n - int(s)] for s, p in parts if n >= s) for n in range(16)]
                if total == list(row):
                    hits.append((i, j))
        assert len(hits) == 1, (h, hits)
        used += hits[0]
    assert sorted(used) == list(range(12))


# ---------------------------------------------------------------------------------------------------------------------
# commutants in holomorphic lattice VOAs: the reversed datum of the double commutant W (Proposition commutantmodules(b))
# ---------------------------------------------------------------------------------------------------------------------

COMMUTANT_KINDS = set(identify.COMMUTANT_KINDS)
# the commutants of the paper's Section on commutants (45 of the commutant kinds, No. 584's coset being the 46th, and the products
# 251, 600) whose W is covered by modular.datum: all but Nos. 261 and 570
COMMUTANTS_EXACT = ({e["index"] for e in identify.identifications() if e["kind"] in COMMUTANT_KINDS} - {261, 570, 584}) | {248, 583}


def test_commutants_use_the_reversed_datum_of_w():
    got = {n for n in ALL if identify.datum_argument(n) == "commutant, exact"}
    assert got == COMMUTANTS_EXACT and len(got) == 45
    for n in got:
        p = identify.commutant_parent(n)
        assert sorted(p["bijection"]) == list(range(len(p["bijection"])))
        assert ("Hypothesis commutant" in p["conditions"]["strong rationality"]) == (n in identify.COMMUTANT)
        assert identify.conditions(n) == (["commutant hypothesis"] if n in identify.COMMUTANT else [])
    # W with fixed points outside modular.datum (No. 261: a fixed orbit in a group of order 4; No. 570: two fixed orbits with
    # stabilizers of order 3, and Hypothesis commutant)
    for n in (261, 570):
        assert identify.commutant_parent(n) is None and identify.datum_argument(n) == "Atlas"
    # No. 584: its recorded coset is not known to be strongly rational; the paper's gluing gives its datum (special_parent)
    assert identify.commutant_parent(584) is None and identify.datum_argument(584) == "gluing, exact"
    assert [f["kind"] for f in identify.commutant_parent(248)["factors"]] == ["sce", "ref"]
    assert [f["kind"] for f in identify.commutant_parent(583)["factors"]] == ["coset", "sce"]


def _w_datum(n):
    from voaclass import commutants
    from voaclass.standard import blocks
    sub = commutants.subalgebra(identify.identification(n)["spec"])
    return modular.datum(list(sub["blocks"]), [tuple(blocks.label(x) for x in g) for g in sub["generators"]])


@pytest.mark.parametrize("n", [35, 89, 108, 167])
def test_commutant_datum_is_reversed_and_on_no_other_record(n):
    """The reversed datum of W is on the candidate's record and on no other record of the same rank; W's own datum (not reversed) is
    not on the record (Nos. 35, 89: one fixed point of a group of order 2 in W)."""
    from voaclass import data
    W, rec = _w_datum(n), data.candidate(n)["atlas_id"]
    assert modular.record_bijection(modular.reversed_datum(W), rec) is not None
    assert modular.record_bijection(W, rec) is None
    others = [d["atlas_id"] for d in data.all_data() if int(d["rank"]) == len(W["h"]) and d["atlas_id"] != rec]
    assert others and all(modular.record_bijection(modular.reversed_datum(W), o) is None for o in others)


def test_commutant_parent_refuses(monkeypatch):
    """Controls: condition (D) failing (commutants.analyse raises Inconsistent), the strong rationality not established (the
    candidate taken out of the records of conformal subalgebras) and one fusion coefficient of W changed all refuse the label."""
    from voaclass import commutants
    from voaclass.commutants import generators, modules
    real_records, real_datum = generators.records, modular.datum

    def clear():
        identify.commutant_parent.cache_clear()
        identify.datum_argument.cache_clear()

    def inconsistent(spec, n):
        raise modules.Inconsistent("(N3) fails")
    try:
        clear()
        monkeypatch.setattr(commutants, "analyse", inconsistent)
        assert identify.commutant_parent(35) is None and identify.datum_argument(35) == "Atlas"
        monkeypatch.undo()
        clear()
        monkeypatch.setattr(generators, "records", lambda: {k: v for k, v in real_records().items() if k != 35})
        assert identify.commutant_parent(35) is None
        monkeypatch.undo()
        clear()

        def bad(keys, gens=()):
            V = real_datum(keys, gens)
            if list(keys) == ["A1,12"]:
                N = [[list(row) for row in mat] for mat in V["fusion"]]
                N[1][1][0] += 1
                V = dict(V, fusion=N)
            return V
        monkeypatch.setattr(modular, "datum", bad)
        assert identify.commutant_parent(35) is None
    finally:
        monkeypatch.undo()
        clear()
    assert identify.commutant_parent(35) is not None


# ---------------------------------------------------------------------------------------------------------------------
# Nos. 376, 549, 454 (Lemma dualpairs), 410 (the mirror extension), 601 (the gluing)
# ---------------------------------------------------------------------------------------------------------------------

def test_special_routes():
    assert {n: identify.datum_argument(n) for n in identify.SPECIAL} == {
        376: "dual pair, exact", 549: "dual pair, exact", 454: "dual pair, exact", 398: "mirror extension, exact",
        584: "gluing, exact"}
    for n in identify.SPECIAL:
        p = identify.special_parent(n)
        assert sorted(p["bijection"]) == list(range(12))
        assert identify.conditions(n) == (["commutant hypothesis"] if n == 398 else [])


def test_dual_pair_data():
    """Lemma dualpairs(a): the reversed datum of A times the datum of X is on the record; without the reversal it is not (the
    twists of A1,1, G2,1 and Ex(A1,8) are not real), and the datum of No. 376 is not on that of No. 549."""
    from voaclass import data
    U = modular.datum(identify.inner_parent(78)["blocks"], identify.inner_parent(78)["generators"])
    E = modular.datum(["A1,8"], [((8,),)])
    H = modular.datum(["E7,1", "A1,5"], [((0, 0, 0, 0, 0, 0, 1), (5,))])
    for n, A, X in ((376, modular.datum(["A1,1"]), U), (549, modular.datum(["G2,1"]), U), (454, E, H)):
        rec = data.candidate(n)["atlas_id"]
        assert modular.record_bijection(modular.deligne(modular.reversed_datum(A), X), rec) is not None
        assert modular.record_bijection(modular.deligne(A, X), rec) is None
    sem = modular.deligne(modular.reversed_datum(modular.datum(["A1,1"])), U)
    assert modular.record_bijection(sem, data.candidate(549)["atlas_id"]) is None
    assert modular.record_bijection(modular.datum(["G2,4"]), data.candidate(398)["atlas_id"]) is None


def test_dual_pair_conditions_refuse(monkeypatch):
    """A subalgebra with a module of integral weight (A1,4 for A1,1 in No. 376: L(4) has weight 1, so A need not be its own double
    commutant) and No. 454 without L(8) in X are refused."""
    import copy
    from voaclass.orbifolds import direct
    bad = copy.deepcopy(identify.identification(376))
    bad["spec"]["sub"][0]["level"] = 4
    real, real468 = identify.identification, direct.commutant_468

    def clear():
        identify.special_parent.cache_clear()
        identify.datum_argument.cache_clear()
    try:
        clear()
        monkeypatch.setattr(identify, "identification", lambda n: bad if n == 376 else real(n))
        assert identify.special_parent(376) is None and identify.datum_argument(376) == "Atlas"
        monkeypatch.undo()
        clear()
        monkeypatch.setattr(direct, "commutant_468", lambda n=16: dict(real468(n), occurs_in_H=[0, 2, 4, 6]))
        assert identify.special_parent(454) is None
    finally:
        monkeypatch.undo()
        clear()
    assert identify.special_parent(376) is not None and identify.special_parent(454) is not None


def test_glued_datum():
    """(I4)(a) for the gluings along Ising and Fibonacci parts: the product of the two centralizers is on the record of the
    candidate (all six of GLUINGS; the identification uses it for No. 584 only), not on the conjugate record of No. 578, whose
    datum is the complex conjugate of No. 584's; and a falsified factor (No. 254 with the factors of No. 562) finds no gluing."""
    from voaclass import data
    from voaclass.standard import gluing
    for n in gluing.GLUINGS:
        g = gluing.glued_datum(n)
        assert g["ok"] and g["record"] == data.candidate(n)["atlas_id"], n
    DA, DB, found = gluing._gluings(584, 4)
    (_, TA, _, TB), = found
    V = modular.deligne({"h": [DA[1][a] for a in TA[0]], "fusion": [[[DA[3][a][b][c] for c in TA[0]] for b in TA[0]] for a in TA[0]]},
                        {"h": [DB[1][a] for a in TB[0]], "fusion": [[[DB[3][a][b][c] for c in TB[0]] for b in TB[0]] for a in TB[0]]})
    assert modular.record_bijection(V, data.candidate(578)["atlas_id"]) is None
    assert modular.record_bijection(modular.reversed_datum(V), data.candidate(578)["atlas_id"]) is not None


def test_glued_datum_refuses_a_wrong_factor(monkeypatch):
    from voaclass.standard import gluing
    monkeypatch.setitem(gluing.GLUINGS, 254, gluing.GLUINGS[562])
    assert not gluing.glued_datum(254)["ok"]
