"""Nos. 297 and 401 (voaclass.exotic.principal, c297, c401): the light stages for real, the heavy stages from their shipped records
(mock) and with reduced parameters (smoke, compared with the records)."""
import copy
from fractions import Fraction as F

import pytest

from voaclass.exotic import c297, c401, principal as pr, stage


def _run(mod, name, mode="mock"):
    return stage.run(mod.STAGES[name], mode, log=None)


# ------------------------------------------------------------------------------------------------ helpers
def test_kspan_and_triple():
    P = pr.setting(c297.SPEC)
    e, h, f = P.triple
    S = pr.KSpan([e, f], P.K)
    assert S.contains([e.scale(3) + f]) and not S.contains([h])
    co = S.coords([e.scale(F(1, 2)) - f])[0]
    assert [F(int(x.p), int(x.q)) for x in co[0]] == [F(1, 2), F(-1)] and all(x == 0 for x in co[1])
    assert P.theta0(e) == f.scale(-1) and P.J(P.J(e)) == e


def test_shape_moments_and_sub_shapes():
    assert pr.shape_moments({0: 2, 4: 1, 8: 2, 12: 2, 16: 1, 20: 1, 24: 1}) == (11936, 3203456)
    assert pr.shape_moments({}) == (48, 2 * (4 ** 4 + 2 ** 4) + 2 * 2 ** 4)      # L(s)_2 = V_4 + V_2 + V_0
    res, w2, both = pr.sub_shapes({0: 2, 2: 1, 4: 1}, 5, (88, 0))
    assert {tuple(sorted(s.items())) for s in res} == {((0, 2), (2, 1)), ((4, 1),)} and w2 == [{4: 1}] and both == []


def test_mulmod_and_commutant():
    import numpy as np
    p = 2097143
    rng = np.random.default_rng(1)
    A, B = rng.integers(0, p, (5, 7)), rng.integers(0, p, (7, 3))
    ref = (A.astype(object) @ B.astype(object)) % p
    assert (pr.mulmod(A, B, p) == ref.astype(np.int64)).all()
    D = np.diag([1, 1, 2]).astype(np.int64)
    assert pr.commutant_dimension([D], p, blocks=[2, 1]) == 5


def test_mulmod_by_rows():
    """mulmod takes the rows of A in chunks: the same int64 result for every chunk size (one that does not divide the row
    count, one of a single row, one above the row count), from int64 and from uint64 input, equal to the exact product; a
    62-bit prime is refused by mulmod and goes through the exact path of _mulmod_rows (checked against the exact product too)."""
    import numpy as np
    rng = np.random.default_rng(7)
    for p in (2097143, 2097133):                                             # 21-bit primes of Nos. 297, 401
        A, B = rng.integers(0, p, (23, 40)), rng.integers(0, p, (40, 9))
        ref = ((A.astype(object) @ B.astype(object)) % p).astype(np.int64)
        whole = pr.mulmod(A, B, p, rows=10 ** 6)
        assert whole.dtype == np.int64 and (whole == ref).all()
        for rows in (7, 1, 23, 24):
            assert (pr.mulmod(A, B, p, rows=rows) == whole).all()
            assert (pr.mulmod(A.astype(np.uint64), B, p, rows=rows) == whole).all()
        assert (pr._mulmod_rows(A, B.astype(np.uint64), p) == ref.astype(np.uint64)).all()
    q = 4611686018427387847                                                  # a 62-bit prime
    A, B = rng.integers(0, 2 ** 62, (5, 6), dtype=np.int64) % q, rng.integers(0, 2 ** 62, (6, 4), dtype=np.int64) % q
    with pytest.raises(ValueError):
        pr.mulmod(A, B, q)
    ref = ((A.astype(object) @ B.astype(object)) % q).astype(np.uint64)
    assert (pr._mulmod_rows(A, B.astype(np.uint64), q) == ref).all()


# ------------------------------------------------------------------------------------------------ No. 297, light
def test_300_weight_two():
    r = _run(c297, "weight_two")
    assert r["dim_Y"] == 45 and r["dim_U2"] == 54 and r["omega_in_U2"] and r["omega_C_in_Y0"]
    cl = r["closure"]
    assert cl["y1_in_U2"] and cl["y2_in_s"] and cl["y3_in_C1"] and cl["pairs"] == 225
    assert r["sugawara"]["c_s"] == "84/29" and r["sugawara"]["c_C"] == "90/29" and r["brackets"]["level"] == "56"
    assert r["letters"]["integral"] and r["letters"]["basis_of_Y"]


def test_300_unitarity_virasoro_shape_top():
    u = _run(c297, "unitarity")
    assert u["J_U2_in_U2"] and u["J_s"] and not u["conj_U2_is_U2"] and u["theta0_U2_is_conj_U2"]
    v = _run(c297, "virasoro")
    e = v["vectors"]["1/2"]
    assert e["idempotent"] and e["c"] == "1/2" and e["J_fixed"] and e["average"] == ["1/24", "11/90"]
    assert v["decomposition"]["identity"] and v["decomposition"]["positive"]
    s = _run(c297, "shape")
    assert s["unique_is_the_shape"] and s["with_both"] == [{"0": 1, "4": 1, "8": 1, "12": 1, "16": 1}]
    assert _run(c297, "top")["commutant_mod_p"] == 2


def test_300_category_moment_datum_polar():
    c = _run(c297, "category")
    assert c["sigma2_k1"] == "1/11" and c["sigma2_k2"] == "1/8" and c["matches_global_dimension"]
    m = _run(c297, "moment")
    assert all(e["negative"] for e in m["ends"])
    d = _run(c297, "datum")
    assert d["same_c"] == ["B10-00224"] and sorted(h["atlas_id"] for h in d["hits"]) == ["B10-00224", "B10-00227"]
    p = _run(c297, "polar")
    assert p["dim"] == 2 and p["certified"]["certified"] and p["candidates"] == [297, 298] and p["currents"] == [3, 14]
    assert p["matches"]["297"]["ok"] and p["matches"]["298"]["ok"] and p["radii_sum_below_1_5"] and p["radii_sum"] < 0.03
    assert p["B01_vacuum"][:3] == ["0", "11", "66"] and p["B01_q1_excludes_0"]
    assert pr.line_statement("x", p, 297, 298, 3, "B10-00224", "1/11")["ok"]


def test_300_mock_statements():
    res = c297.verify("mock", log=None)
    bad = [s["label"] for s in res["statements"] if not s["ok"]]
    assert res["ok"], bad


# ------------------------------------------------------------------------------------------------ No. 401
def test_413_light():
    r = _run(c401, "weight_two")
    assert r["dim_Y"] == 114 and r["dim_U2"] == 123 and r["closure"]["y1_in_U2"] and r["omega_in_U2"]
    v = _run(c401, "virasoro")
    assert v["commute"] and v["decomposition"]["identity"]
    assert v["vectors"]["4/5"]["average"] == ["2/45", "369/3575", "-1/2027025"]
    po = _run(c401, "potts")
    assert po["primary"] and po["lowering_in_U"] and po["h0_weight_zero"]
    s = _run(c401, "shape")
    assert s["with_second_moment"] == 41 and s["unique_is_the_shape"]


def test_413_mock_records():
    for name in ("certificate", "bound", "ranks", "singular"):
        st = c401.STAGES[name]
        rec = st.shipped()
        st.check(rec)
    bad = copy.deepcopy(c401.STAGES["certificate"].shipped())
    bad["runs"][0]["s2_failures"] = 1
    with pytest.raises(AssertionError):
        c401.STAGES["certificate"].check(bad)


def test_413_mock_statements():
    res = c401.verify("mock", log=None)
    bad = [s["label"] for s in res["statements"] if not s["ok"]]
    assert res["ok"], bad


# ------------------------------------------------------------------------------------------------ smoke runs of the heavy stages
@pytest.mark.slow
def test_300_smoke_certificate():
    _run(c297, "certificate", "smoke")


def test_300_smoke_singular():
    _run(c297, "singular", "smoke")


def test_413_smoke_singular():
    _run(c401, "singular", "smoke")


@pytest.mark.slow
def test_413_smoke_certificate_and_ranks():
    _run(c401, "certificate", "smoke")
    _run(c401, "ranks", "smoke")


@pytest.mark.parametrize("cand", [297, 401])
def test_bound_record_complete(cand):
    """The bound records of 300 and 413 pass principal.check_bound; deleting the largest raising table into weight 5 and
    restating B is refused (the entries must be exactly the expected tables)."""
    import copy
    import importlib
    from voaclass.exotic import certificate, principal
    mod = importlib.import_module(f"voaclass.exotic.c{cand}")
    st = mod.STAGES["bound"]
    rec = st.shipped()
    st.check(rec)
    bad = copy.deepcopy(rec)
    top = [e for e in bad["entries"] if e["kt"] == 5 and e["kt"] > e["k"]]
    bad["entries"].remove(max(top, key=lambda e: e["colsum"] * e["delta"]))
    bad["log10_B"] = certificate.bound_from_norms(bad["meta"], bad["entries"], bad["sources"], principal.setting(mod.SPEC).G, 5)["log10_B"]
    with pytest.raises(AssertionError):
        st.check(bad)
    bad = copy.deepcopy(rec)
    bad["sources"][0]["den"] = 2
    with pytest.raises(AssertionError):
        st.check(bad)
