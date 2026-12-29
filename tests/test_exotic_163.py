"""No. 163, the identification path through Zhu quotients modulo one prime ideal (voaclass.exotic.c163, zhu_slots, zhu_cartan
(the route in U), zhu_coset (the route in the coset)): the records of the two routes with their checks (tampered records must
fail), the slot matching over the Atlas data, the generic pieces on small examples, the sparse product against its oracle, and
the smoke runs of the new stages (TOP = 4) compared with the references in the records.  The older tests of No. 163 (light stages,
the second argument) are in tests/test_exotic_lattice.py."""
import copy
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.sparse as sps

from voaclass.exotic import c163, modp, stage, zhu_coset, zhu_slots

P = c163.P0


def _shipped(name):
    return c163.STAGES[name].shipped()


def _fails(check, rec):
    with pytest.raises(AssertionError):
        check(rec)


# ---------------------------------------------------------------- the records
def test_zhu_records_check():
    c163.check_zhu_u(_shipped("zhu_u"))
    c163.check_zhu_coset(_shipped("zhu_coset"))


def test_zhu_u_record_tampered():
    rec = _shipped("zhu_u")
    bad = copy.deepcopy(rec)
    del bad["results"]["c;-7"]
    _fails(c163.check_zhu_u, bad)
    bad = copy.deepcopy(rec)
    bad["results"]["v;1"] = {"dim": 1, "complement_weights": [0], "one_in_ideal": False}
    _fails(c163.check_zhu_u, bad)
    bad = copy.deepcopy(rec)
    bad["results"]["0;2"]["spectrum"][0]["root"] += 1
    _fails(c163.check_zhu_u, bad)
    bad = copy.deepcopy(rec)
    bad["dim_E_by_weight"][5] -= 1
    _fails(c163.check_zhu_u, bad)
    bad = copy.deepcopy(rec)
    bad["p"] = 2097133
    _fails(c163.check_zhu_u, bad)


def test_zhu_coset_record_tampered():
    rec = _shipped("zhu_coset")
    bad = copy.deepcopy(rec)
    bad["results"]["0;4"]["complement_weights"] = [0, 4]
    _fails(c163.check_zhu_coset, bad)
    bad = copy.deepcopy(rec)
    bad["results"]["0;0"]["spectrum"] = bad["results"]["0;0"]["spectrum"][:1]
    _fails(c163.check_zhu_coset, bad)
    bad = copy.deepcopy(rec)
    bad["dims_C"][6] = 86
    _fails(c163.check_zhu_coset, bad)


# ---------------------------------------------------------------- the slots and the datum
_LOW = {"lower": {str(n): c163.COSET[n] for n in range(2, 7)}, "upper": {str(n): c163.COSET[n] for n in range(2, 7)}}


def test_slots_from_records():
    sl = c163.derive_slots(_shipped("zhu_u"), _shipped("zhu_coset"), _LOW)
    assert sl["dim_U0_formula"] == [1, 5, 22, 80, 271, 851] == sl["dim_E_route_U"]
    assert sl["z_bound"] == 15 and sl["highest_weights"] == 124 and sl["empty"] == 121
    assert not sl["missing"] and not sl["conditions_fail"]
    assert sl["rank_bound"] == 8 and sl["H"] == "22/3"
    assert sorted(h["atlas_id"] for h in sl["hits"]) == ["B01-00000", "B03-00000", "B03-00001", "B08-00283"]
    assert sorted(sl["hits_c_0_mod_8"]) == ["B01-00000", "B08-00283"]
    assert sl["lowest_weights"] == [["0"], ["1/3"], ["1/3"], ["2/3"], ["2/3"], ["1"], ["1/5"], ["4/5"]]
    assert sum(1 for v in sl["validation_top5_agrees"].values() if v) == 10 and sl["validation_top5_agrees"]["0;4"] is False


def test_slots_tampered():
    zu, zc = _shipped("zhu_u"), _shipped("zhu_coset")
    bad = copy.deepcopy(zc)
    del bad["results"]["0;4"]                     # then (0;4) comes from the route in U, where (b) fails
    sl = c163.derive_slots(zu, bad, _LOW)
    assert sl["conditions_fail"] == ["0;4"]
    bad = copy.deepcopy(zu)
    del bad["results"]["s;3"]
    assert c163.derive_slots(bad, zc, _LOW)["missing"] == ["s;3"]
    bad = copy.deepcopy(zc)                       # a wrong eigenvalue at (0;4): B08-00283 no longer matches
    bad["results"]["0;4"]["spectrum"] = [{"root": zhu_slots.residue(F(2, 5), P), "multiplicity": 1},
                                         {"root": 1, "multiplicity": 1}]
    hits = [h["atlas_id"] for h in c163.derive_slots(zu, bad, _LOW)["hits"]]
    assert "B08-00283" not in hits


def test_match_small():
    # a datum with spins 0, 1/2 at c = 8 (H = 2/12 + 16/24 = 5/6) against slots with given residues
    d = {"atlas_id": "toy", "rank": 2, "spins": ["0", "1/2"], "c": "8"}
    r = lambda *xs: [zhu_slots.residue(F(x), P) for x in xs]          # noqa: E731
    assert zhu_slots.bound_H(2, 8) == F(5, 6)
    assert zhu_slots.match(d, [("a", 2, r(0, F(1, 2)))], 8, P) == {0: "a", 1: "a"}
    assert zhu_slots.match(d, [("a", 1, r(0)), ("b", 1, r(F(1, 2)))], 8, P) == {0: "a", 1: "b"}
    assert zhu_slots.match(d, [("a", 1, r(0)), ("b", 1, r(F(3, 2)))], 8, P) is None          # 3/2 > H
    assert zhu_slots.match(d, [("a", 2, r(F(1, 2)))], 8, P) is None                           # the vacuum needs the residue of 0
    assert zhu_slots.match({"rank": 3, "spins": ["0", "0", "0"]}, [("a", 2, r(0, 1))], 8, P) is None


def test_top_rule_d4():
    rule, info = zhu_slots.d4_rule(c163.construction())
    assert info == {"centre_norm": 12, "centre_pairings": [0, 0, 0, 0]}
    assert len(rule.allowed) == 25 and all(len(rule.orbit(t)) == (1 if lab == "0" else 8) for lab, t in rule.tops.items())
    assert rule.highest("v", 3) == [1, 0, 0, 0, 3]
    assert rule.out("0", (0, 0, 0, 0, 1)) and not rule.out("0", (0, 0, 0, 0, -1)) and rule.out("0", (2, -1, 0, 0, 0))
    assert not rule.out("v", (-2, 1, 0, 0, 0))              # (1,0,0,0) -> (-1,1,0,0): in the orbit of 8_v, below the top


def test_classes_greedy_complement():
    p = 101
    J = modp.Span(p, 4)
    J.append(np.array([[1, 0, 1, 0], [0, 0, 0, 1]], dtype=np.uint64))     # e0 + e2, e3
    Q = zhu_slots.Classes(J, 4, p)
    assert Q.comp == [0, 1]                                                 # the lowest coordinates
    assert Q.of(np.array([[0, 0, 1, 5]], dtype=np.uint64)).tolist() == [[p - 1, 0]]   # e2 = -e0 modulo J


def test_quotient_spectrum():
    p = 101
    J = modp.Span(p, 3)
    J.append(np.array([[0, 0, 1]], dtype=np.uint64))
    om = lambda idx: np.array([[0, 0, 0], [3, 5, 7]], dtype=np.uint64)[:len(idx)]  # noqa: E731  omega*1 = 0, omega*c1 = 3 + 5 c1
    r = zhu_slots.quotient(J, [0, 2, 3], 4, om, np.array([[1, 0, 0]], dtype=np.uint64), p)
    assert r["dim"] == 2 and r["complement_weights"] == [0, 2] and r["condition_b"] and r["condition_c"]
    assert sorted(s["root"] for s in r["spectrum"]) == [0, 5]


def test_spmul_against_oracle():
    rng = np.random.default_rng(5)
    M = sps.random(40, 30, density=0.2, random_state=1, format="csr")
    M.data = rng.integers(0, P, size=M.nnz).astype(np.float64)
    M = sps.csr_matrix((M.data.astype(np.int64), M.indices, M.indptr), shape=M.shape)
    X = rng.integers(0, P, size=(7, 30), dtype=np.uint64)
    assert np.array_equal(zhu_coset._spmul(M, X, P), zhu_coset._spmul_ref(M, X, P))


# ---------------------------------------------------------------- the light stages of the path, and the smoke runs
def test_coset_dims_low_and_commutants():
    rec = stage.run(c163.STAGES["coset_dims_low"], "mock", log=None)
    c163.check_coset_dims_low(rec)
    cm = stage.run(c163.STAGES["commutants"], "mock", log=None)
    c163.check_commutants(cm)


def test_zhu_coset_smoke():
    rec = stage.run(c163.STAGES["zhu_coset"], "smoke", log=None)       # TOP 4, compared with the reference of the record
    assert rec["results"]["0;0"]["complement_weights"] == [0, 2, 2, 3, 4, 4, 4] and rec["results"]["v;0"]["dim"] == 2


def test_zhu_u_smoke():
    rec = stage.run(c163.STAGES["zhu_u"], "smoke", log=None)           # TOP 4, compared with the reference of the record
    assert rec["dim_E_by_weight"] == [1, 5, 22, 80, 271]
    assert [rec["results"][k]["dim"] for k in ("0;0", "v;0", "s;0", "c;0", "0;1")] == [7, 0, 0, 0, 4]


@pytest.mark.parametrize("modulus", [0, P])
def test_lvoa_block_many_against_block(modulus):
    """The loop over the acting keys in C (lvoa_block_many) against the reference: one lvoa_block call per key."""
    from voaclass.exotic.sector import Sector
    G = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]]                      # A_3
    S = Sector(G, forms=[[1, 0, 0]], lmax=4, modulus=modulus)
    checked, retried = 0, False
    for g, lev in ((1, 2), (2, 1), (2, 2), (3, 1)):
        for mu in S.weights(g):
            keys = S.keys(g, mu)
            for w in S.weights(lev):
                for m in range(-2, g + lev):
                    lt, wt = lev + g - m - 1, S.add(w, mu)
                    if S.size(lt, wt) == 0 or S.size(lev, w) == 0 or len(keys) < 2:
                        continue
                    enc, tgt = S.encoded(lev, w), S._target(lt, wt)
                    tgt._capm = 1 + checked % 3                    # a tiny capacity: the partial fill and the retry of lvoa_block_many
                    got = tgt.block_many([S.algebra_key(a) for a in keys], m, enc)
                    ref = [tgt.block(S.algebra_key(a), m, enc) for a in keys]
                    ai = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(ref)]) if ref else np.zeros(0)
                    for t, x in zip((0, 1, 3, 4), (0, 1, 2, 3)):
                        assert np.array_equal(got[t], np.concatenate([r[x] for r in ref]))
                    assert np.array_equal(got[2], ai)
                    retried = retried or len(got[0]) > 3
                    checked += 1
    assert checked > 20
    assert retried, "the capacity was never exceeded"
