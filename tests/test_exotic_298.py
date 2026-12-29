"""No. 298 (voaclass.exotic.c298, c298_alg, c298_cert, c298_bounds; C programs of c-src/c298): the record checks with tampered
records, the light stages for real, the C certificate against the Python oracle and with a wrong line, and (slow) a smoke run of the
certificate and the mock verification."""
import copy
import json
import math
import os
from fractions import Fraction as F

import pytest

from voaclass.exotic import c298, c298_alg as alg, c298_bounds as bnd, c298_cert as crt, c298_split as spl, certificate, stage

REC = os.path.join(stage.ROOT, "data", "exotic", "records", "298")


def _rec(name):
    return json.load(open(os.path.join(REC, name + ".json")))


def _raises(check, rec):
    with pytest.raises(AssertionError):
        check(rec)


@pytest.fixture(scope="module")
def G():
    return alg.G2A6(lmax=3)


# ------------------------------------------------------------------------------------------------ the shipped records
def test_certificate_record_and_tampering():
    rec = _rec("certificate")
    full = crt.check_certificate(rec)
    assert len(full) == 8 and len(rec["runs"]) == 16 and rec["source"] == "computed" and rec["bits"] == 62
    assert abs(sum(math.log10(p) for p in full) - 149.311) < 1e-3
    bad = copy.deepcopy(rec)                                  # a failure
    bad["runs"][5]["failures"] = 1
    _raises(crt.check_certificate, bad)
    bad = copy.deepcopy(rec)                                  # a wrong dimension
    bad["runs"][0]["W"]["5"] = 7317
    _raises(crt.check_certificate, bad)
    bad = copy.deepcopy(rec)                                  # the block (7; varpi)
    bad["runs"][3]["W"]["7"] = 991
    _raises(crt.check_certificate, bad)
    bad = copy.deepcopy(rec)                                  # an ideal twice
    bad["runs"][1]["ideal"] = bad["runs"][0]["ideal"]
    _raises(crt.check_certificate, bad)
    bad = copy.deepcopy(rec)                                  # not an ideal of F
    bad["runs"][0]["ideal"] = [bad["runs"][0]["ideal"][0] + 1]
    _raises(crt.check_certificate, bad)
    bad = copy.deepcopy(rec)                                  # too few primes for 2B
    keep = sorted(full)[-6:]
    bad["runs"] = [r for r in bad["runs"] if r["p"] in keep]
    bad["primes"] = keep
    bad["log10_product"] = sum(math.log10(p) for p in keep)
    _raises(crt.check_certificate, bad)
    # a computed (62-bit) record needs no 48 ideals, only prod p > 2B: 8 primes
    primes, tot = certificate.primes_needed(147.233, alg.Field(-11))
    assert len(primes) == 8 and tot > 147.233 + math.log10(2)
    runs = [{"p": p, "ideal": [r], "W": rec["runs"][0]["W"], "failures": 0} for p in primes for r in crt.ideals_of(alg.Field(-11), p)]
    comp = {"source": "computed", "wmax": 5, "t7": [1, 1], "runs": runs, "primes": primes, "log10_product": tot}
    assert len(crt.check_certificate(comp)) == 8
    comp["runs"] = comp["runs"][:-1]                          # an incomplete prime: the product drops below 2B
    comp["log10_product"] = sum(math.log10(p) for p in primes[:-1])
    _raises(crt.check_certificate, comp)


def test_bound_ranks_zhu_records_and_tampering():
    b = _rec("bound")
    crt.check_bound(b)
    assert b["bound_log10"] == 147.223 and b["Delta"] == 120
    bad = copy.deepcopy(b)
    bad["log10"]["7"]["pair"] = 148.0
    _raises(crt.check_bound, bad)
    r = _rec("ranks")
    crt.check_ranks(r)
    assert r["raising_rank_weight6"]["rank"] == 23412 and r["p0"]["rankR"][:5] == [34, 369, 2323, 10953, 43202]
    bad = copy.deepcopy(r)
    bad["p0"]["rankR"][3] -= 1
    _raises(crt.check_ranks, bad)
    bad = copy.deepcopy(r)
    bad["C_nullity"]["6"][1] = 5
    _raises(crt.check_ranks, bad)
    bad = copy.deepcopy(r)
    bad["p0"]["active"][0][5] -= 1                             # (6; 0): R' short of the complement
    _raises(crt.check_ranks, bad)
    bad = copy.deepcopy(r)                                     # Step 5: the raising rank at weight 6
    bad["raising_rank_weight6"]["rank"] = 23411
    _raises(crt.check_ranks, bad)
    bad = copy.deepcopy(r)
    bad["raising_rank_weight6"]["dims"][5] = 7317
    _raises(crt.check_ranks, bad)
    bad = copy.deepcopy(r)
    del bad["raising_rank_weight6"]
    _raises(crt.check_ranks, bad)
    z = _rec("zhu_h0")
    assert bnd.check_zhu_h0(z)["roots"] == ["0", "1/11", "2/5"]
    bad = copy.deepcopy(z)
    next(x for x in bad["roots"] if int(x["h"]) == 0)["kernel"] = 2
    _raises(bnd.check_zhu_h0, bad)


def test_st_ranks_allmodes_and_raising6(monkeypatch):
    """st_ranks (full parameters): the run at p_0 with every non-raising mode, and a second run with TOP = 6 whose W'_6 is the
    record's raising_rank_weight6 (fake runs of c298_cert: the arguments and the shape of the record)."""
    from types import SimpleNamespace
    from voaclass.exotic.field import Field
    r = _rec("ranks")
    calls = []

    def fake(G, p, ideal, top, t7=None, p0=False, allmodes=False, **kw):
        calls.append((top, t7, p0, allmodes))
        if top == 6:
            return {"W": {str(n): d for n, d in enumerate(crt.DIM_U + [23412]) if n}, "closure": {"failures": 0}, "time_s": 1}
        return {k: copy.deepcopy(v) for k, v in r.items() if k not in ("raising_rank_weight6", "source", "allmodes")}
    monkeypatch.setattr(crt, "run_cert", fake)
    rec = crt.st_ranks(lambda: SimpleNamespace(K=Field(-11)), c298.STAGES["ranks"].full)
    assert calls == [(5, (1, 1), True, True), (6, None, False, False)]
    assert rec["allmodes"] is True and rec["raising_rank_weight6"]["rank"] == 23412
    assert rec["raising_rank_weight6"]["dims"] == [1, 14, 120, 519, 2130, 7318, 23412]
    crt.check_ranks(rec)


def test_finite_check_record_and_tampering():
    rec = _rec("finite_systems")
    bnd.check_finite_check(rec)
    res = bnd.finite_check(rec)
    assert res["ok"] and [len(s["primes"]) for s in res["systems"]] == [1, 1, 1, 4, 4]
    bad = copy.deepcopy(rec)                                  # a wrong coefficient: a known root is lost
    bad["systems"][4]["polynomials"][2]["coefficients"][0] += 1
    _raises(bnd.check_finite_check, bad)
    # a polynomial vanishing at 3/7 + 5 at its only prime: the check finds the survivor n = 5
    p = 2097143
    x = (3 + 7 * 5) * pow(7, -1, p) % p
    bad = copy.deepcopy(rec)
    s1 = bad["systems"][0]
    s1["polynomials"][0]["coefficients"] = [(-x) % p, 1]
    s1["polynomials"][0]["degree"] = 1
    out = bnd.finite_check(bad)
    assert not out["ok"] and out["systems"][0]["survivors"] == [5]


# ------------------------------------------------------------------------------------------------ light stages
def test_construction_unitarity(G):
    co = alg.construction(G)
    assert co["ok"] and co["c_g2"] == "14/3" and co["c_prime"] == "4/3" and co["dim_Y"] == 7
    assert co["chevalley_simple"]                        # Lemma ex298-g2modp: f = -J_-a for the simple roots
    assert co["Y_torus_weights"] == [[-2, 1], [-1, 0], [-1, 1], [0, 0], [1, -1], [1, 0], [2, -1]]
    un = alg.unitarity(G)
    assert un["ok"]


def test_wrong_line_fails_the_closure(G):
    """The seed of the other root also closes (it is the conjugate algebra); p2 alone does not."""
    P = G.prod
    other = alg.G2A6(dict(G.con, line={"a_over_b": [str(G.ab[0]), str(-G.ab[1])]}), lmax=3)
    assert all(other.U2.contains([P(u, 3, v)]) for u in other.Y for v in other.Y)
    bad = alg.G2A6(dict(G.con, line={"a_over_b": ["0", "0"]}), lmax=3)
    assert not all(bad.U2.contains([P(u, 3, v)]) for u in bad.Y for v in bad.Y)


def test_recoupling_and_ward():
    rc = alg.recoupling()
    assert rc["ok"] and rc["psi"] == {"7": "0", "27": "-2/3", "64": "1/2"}
    w = alg.ward_record()
    assert w["ok"] and w["level6_L2L2L2"] == "55/87"
    # the Ward formula at a minimal-model point: c = 1/2, h = 1/2 (the Ising fermion): phi x phi = 1 + (2h/c) T + ...
    assert alg.ward(F(1, 2), F(1, 2), 2)[(2,)] == F(2)
    # Gram matrix of the vacuum module at level 4: <L_{-4}1, L_{-4}1> = 5c, <L_{-2}^2 1, L_{-2}^2 1> = c(8 + c)/2... (c = 1)
    parts, Gm = alg.VirVacuum(1).gram(4)
    assert dict(zip(parts, [Gm[i][i] for i in range(len(parts))])) == {(4,): F(5), (2, 2): F(9, 2)}


def test_dA_hbound_category():
    con = json.load(open(alg.CONSTRUCTION))
    d = bnd.dA_bound(con["moment"]["W_in_s"])
    assert d["negative_2_to_6"] and d["negative_2_to_11"] and 10.3376 < d["dA_max_upper"] < 10.34
    h = bnd.hbound(d["dA_max_upper"])
    assert h["r_max"] == 748 and h["h_max"] == "46750" and h["ok"]
    c = bnd.near_group(d["dA_max_upper"])
    assert c["k_is_1"] and c["global_dimension_check"]
    # with a weaker lower bound at weight 6 the bound gets worse, never better
    worse = bnd.dA_bound(con["moment"]["W_in_s"], known=bnd.KNOWN[:6] + [20000])
    assert worse["dA_max_upper"] > d["dA_max_upper"]


def test_moment_polynomial_nonnegative():
    """W(s) = (s_max - s) c f(s)^2 with c > 0, s = 1/4 - h, s_max = 1/4 - 1/11: so Psi = W >= 0 for h >= 1/11 (exactly)."""
    import sympy
    con = json.load(open(alg.CONSTRUCTION))
    s = sympy.symbols("s")
    W = sympy.Poly([sympy.Rational(x) for x in reversed(con["moment"]["W_in_s"])], s)
    smax = sympy.Rational(1, 4) - sympy.Rational(1, 11)
    q, r = sympy.div(W, sympy.Poly(smax - s, s))
    assert r.is_zero and q.degree() == 12
    c, factors = sympy.factor_list(q.as_expr())
    assert c > 0 and all(e % 2 == 0 for _, e in factors)          # q = c * (square)


def test_forced(G):
    fo = alg.forced(G)
    assert fo["ok"] and fo["kernel_dim"] == 2 and fo["quadric"] == ["1", "-885/2174", "1863/17392"]


# ------------------------------------------------------------------------------------------------ the C programs
def test_cert_against_python_oracle(G):
    p = certificate.split_primes(G.K, 1, bits=62)[0]
    r = crt.ideals_of(G.K, p)[0]
    rec = crt.run_cert(G, p, r, 3)              # the C program needs the weight of the seed (3)
    assert rec["W"] == {"1": 14, "2": 120, "3": 519} and rec["closure"]["failures"] == 0
    assert crt.python_raising_ranks(G, p, r, 2) == [1, rec["W"]["1"], rec["W"]["2"]]


def test_cert_weight3_and_wrong_line(G):
    p = certificate.split_primes(G.K, 1, bits=62)[0]
    r = crt.ideals_of(G.K, p)[1]
    rec = crt.run_cert(G, p, r, 3)
    assert rec["W"] == {"1": 14, "2": 120, "3": 519} and rec["closure"]["failures"] == 0
    bad = crt.run_cert(G, p, r, 3, seed=G.seed_of((0, 0)))
    assert bad["closure"]["failures"] > 0
    # a 21-bit prime of the original run gives the same dimensions
    p0 = 2097143
    rec0 = crt.run_cert(G, p0, crt.ideals_of(G.K, p0)[0], 3)
    assert rec0["W"] == rec["W"] and rec0["closure"]["failures"] == 0


# ------------------------------------------------------------------------------------------------ the Zhu quotients, finite systems
def test_zhu_against_python_oracle(G, tmp_path):
    """c298_zhu at TOP = 3 against exact products in Python: dim U[0]_n, rank span{a o b}, rank of it with the products a * b, b of
    positive torus weight."""
    p = spl.P0
    z = spl.run_zhu(G, p, 3, ["common"], str(tmp_path), ucache=False)
    o = spl.python_oracle(G, p, spl.ideal_root(G.K, p), 3)
    assert z["dim_U0"] == o["dim_U0"] == [1, 2, 12, 39]
    assert z["rank_circ"] == o["rank_circ"] == 21 and z["rank_common_products"] == o["rank_circ_star"] == 46


def test_zhu_quotients_top4(G, tmp_path):
    """The Cartan quotients at TOP = 4 (the dimensions of the original computation at TOP 4: 3, 4, 3 with complements of weights
    (0, 2, 4), (0, 2, 3, 4), (0, 2, 4)); Singular finds h undetermined there; the pencil file at h = 0."""
    p = spl.P0
    z = spl.run_zhu(G, p, 4, ["common"] + ["case:" + spl.CASES[t] for t in ("1", "7", "14")], str(tmp_path), ucache=False)
    q = {c["name"]: (c["dim"], c["complement_weights"]) for c in z["cases"]}
    assert q == {"r1": (3, [0, 2, 4]), "r7": (4, [0, 2, 3, 4]), "r14": (3, [0, 2, 4])} and z["dim_E"] == 192
    out = spl.singular(z["cases"][0]["script"])
    assert spl._block(out, "PENCIL") == (1, None) and spl._block(out, "RANK")[1] is None
    k, one = spl.pencil_kernel(z["cases"][0]["pencil"], 0, p)
    assert k >= 1 and one


def test_singular_parsing_and_roots():
    p = 2097143
    cf = spl.poly_coeffs("h^3+152519*h^2+610078*h", p)
    assert cf == [0, 610078, 152519, 1] and cf == next(s for s in _rec("finite_systems")["systems"]
                                                       if s["top_type"] == "1")["polynomials"][0]["coefficients"]
    assert spl.poly_coeffs("h^2-1", p) == [p - 1, 0, 1] and spl.poly_coeffs("2*h-h^2+3", p) == [3, 2, p - 1]
    rts = spl.roots_mod_p(cf, p)
    assert [str(spl.ratrec(h, p)) for h, _ in rts] == ["0", "2/5", "1/11"] and all(m == 1 for _, m in rts)
    out = "PENCIL dim\n0\nPENCIL h\nh^3+152519*h^2+610078*h\n[1]:\n   _[1]=1\n   _[2]=h\nMULT dim\n2\nMULT h\n0\n"
    assert spl._block(out, "PENCIL") == (0, "h^3+152519*h^2+610078*h") and spl._block(out, "MULT") == (2, None)
    with pytest.raises(ValueError):
        spl.poly_coeffs("h^2+x", p)


def test_pencil_kernel(tmp_path):
    """A pencil on a 2-dimensional quotient: chi(omega * b) = h chi(b) with omega * 1 = x1, omega * x1 = 0 in the classes: at h = 0
    the functionals vanishing on x1 (one-dimensional, chi(1) free), at h = 1 none with chi(1) != 0."""
    p = 101
    path = tmp_path / "t.pencil"
    path.write_text("2 2\n1 0\n0 1 1 0\n0 0 0 1\n")
    assert spl.pencil_kernel(str(path), 0, p) == (1, True)
    k, one = spl.pencil_kernel(str(path), 1, p)
    assert k == 0 and not one


def test_zhu_h0_and_finite_systems_compare_tampering():
    z = _rec("zhu_h0")
    ref = z["top5"]
    smoke = {"top": 5, "dim_U0": z["dim_U0"][:6], "nu0": [0, 0], "quotient_dim": 3, "complement_weights": [0, 2, 4],
             "other_nu": [{"nu0": q["nu0"], "dim": q["dim"], "weights_of_the_complement": q["weights_of_the_complement"]}
                          for q in ref["quotients"][1:]]}
    spl.compare_zhu_h0(smoke, z)
    bad = copy.deepcopy(smoke)
    bad["other_nu"][1]["dim"] = 3
    _raises(lambda r: spl.compare_zhu_h0(r, z), bad)
    bad = copy.deepcopy(smoke)
    bad["dim_U0"][5] = 417
    _raises(lambda r: spl.compare_zhu_h0(r, z), bad)
    fs = _rec("finite_systems")
    p = spl.P0
    sm = {"top": 5, "runs": {str(p): {"dim_U0": fs["dim_U0"][:6]}},
          "systems": [{"top_type": s["top_type"], "known_roots": s["known_roots"],
                       "polynomials": [{"p": p, "coefficients": None, "groebner_dim": 1}]} for s in fs["systems"]]}
    spl.compare_finite_systems(sm, fs)
    sm["systems"][4]["polynomials"][0]["coefficients"] = next(s for s in fs["systems"] if s["top_type"] == "27")["polynomials"][0]["coefficients"]
    spl.compare_finite_systems(sm, fs)                          # the record's own polynomial has the known roots
    bad = copy.deepcopy(sm)
    bad["systems"][4]["polynomials"][0]["coefficients"] = [1, 0, 1]
    _raises(lambda r: spl.compare_finite_systems(r, fs), bad)
    bad = copy.deepcopy(sm)
    bad["systems"][0]["polynomials"][0]["groebner_dim"] = -1
    _raises(lambda r: spl.compare_finite_systems(r, fs), bad)
    bad = copy.deepcopy(sm)
    bad["runs"][str(p)]["dim_U0"][4] = 137
    _raises(lambda r: spl.compare_finite_systems(r, fs), bad)
    bad = copy.deepcopy(fs)                                     # a prime whose run had an incomplete block (6; 0)
    bad["dim_U0_by_prime"]["2097041"][6] = 1235
    _raises(bnd.check_finite_check, bad)
    bad = copy.deepcopy(fs)                                     # a prime without recorded block dimensions
    del bad["dim_U0_by_prime"]["2096957"]
    _raises(bnd.check_finite_check, bad)
    bad = copy.deepcopy(fs)                                     # a computed record without a polynomial is rejected
    bad["systems"][2]["polynomials"][0]["coefficients"] = None
    _raises(bnd.check_finite_check, bad)


def test_computed_zhu_h0_record_ranks():
    """zhu_h0_record (full run): rank_I is the rank of O(U) + a * b as generated (1824, the paper's), rank_I_closed that of the span
    closed under * (1828 at p_0); check_zhu_h0 requires 1824 and 1824 <= rank_I_closed <= dim_E."""
    z = _rec("zhu_h0")
    other = {tuple(o["nu0"]): o for o in z["other_nu"]}
    cases = [{"name": "r1", "nu0": [0, 0], "dim": 3, "complement_weights": [0, 2, 4], "one_in_ideal": False, "eliminant": [1],
              "roots": z["roots"]}]
    for t, nu in (("7", (1, 0)), ("14", (0, 1)), ("27", (2, 0))):
        o = other[nu]
        cases.append({"name": "r" + t, "nu0": list(nu), "dim": o["dim"], "complement_weights": o["weights_of_the_complement"],
                      "one_in_ideal": False, "eliminant": [1] if o["h"] else None, "roots": o["h"]})
    res = {"p": spl.P0, "ideal": z["ideal"], "top": 6,
           "zhu": {"dim_E": 1846, "rank_common_products": 1824, "rank_common": 1828, "dim_U0": z["dim_U0"], "cases": cases}}
    rec = spl.zhu_h0_record(res)
    assert rec["rank_I"] == 1824 and rec["rank_I_closed"] == 1828
    assert bnd.check_zhu_h0(rec)["rank_I_closed"] == 1828
    spl.compare_zhu_h0(rec, rec)
    assert spl.merge_zhu_h0(rec, z)["top5"] == z["top5"] and "top5" not in rec        # promote keeps the TOP-5 reference
    for k, v in (("rank_I", 1828), ("rank_I_closed", 1823), ("rank_I_closed", 1847)):
        bad = copy.deepcopy(rec)
        bad[k] = v
        _raises(bnd.check_zhu_h0, bad)


def test_computed_finite_systems_record_shape(monkeypatch):
    """st_finite_systems (full run) writes the top-level dim_U0 and dim_U0_by_prime of the shipped record, so the record checks and
    the smoke comparison take a computed record unchanged."""
    fs = _rec("finite_systems")
    polys = {}
    for s in fs["systems"]:
        for P in s["polynomials"]:
            polys.setdefault(P["p"], ({}, {}))
            polys[P["p"]][0][s["top_type"]] = P["coefficients"]
            polys[P["p"]][1][s["top_type"]] = P.get("groebner_dim", 0)

    def fake(p):
        return {"polys": polys[p][0], "dims": polys[p][1], "zhu": {"p": p, "dim_U0": fs["dim_U0_by_prime"][str(p)], "cases": []}}
    monkeypatch.setattr(spl, "p0_unit", lambda G_factory, top, log=None: fake(spl.P0))
    monkeypatch.setattr(spl, "_systems", lambda G_factory, p, top, cases, log=None: fake(p))
    rec = spl.st_finite_systems(lambda: None, {"top": 6, "primes": list(spl.PRIMES)})
    assert rec["dim_U0"] == fs["dim_U0"] and rec["dim_U0_by_prime"] == {str(p): fs["dim_U0_by_prime"][str(p)] for p in spl.PRIMES}
    bnd.check_finite_check(rec)
    assert bnd.finite_check(rec)["ok"]
    sm = {"top": 5, "runs": {str(spl.P0): {"dim_U0": rec["dim_U0"][:6]}},
          "systems": [{"top_type": s["top_type"], "known_roots": s["known_roots"],
                       "polynomials": [{"p": spl.P0, "coefficients": None, "groebner_dim": 1}]} for s in rec["systems"]]}
    spl.compare_finite_systems(sm, rec)


@pytest.mark.slow
def test_smoke_zhu_and_finite_systems():
    rec = stage.run(c298.STAGES["zhu_h0"], "smoke", log=None)
    assert rec["dim_E"] == 610 and rec["quotient_dim"] == 3 and [o["dim"] for o in rec["other_nu"]] == [6, 4, 6]
    fs = stage.run(c298.STAGES["finite_systems"], "smoke", log=None)
    assert all(P["coefficients"] is None for s in fs["systems"] for P in s["polynomials"])     # h undetermined at TOP 5


@pytest.mark.slow
def test_python_oracle_weight3(G):
    p = certificate.split_primes(G.K, 1, bits=62)[0]
    assert crt.python_raising_ranks(G, p, crt.ideals_of(G.K, p)[0], 3) == [1, 14, 120, 519]


@pytest.mark.slow
def test_gap_exact():
    rec = c298.st_gap()
    assert rec["ok"] and rec["circ"] == 18 and rec["star"] == 18


@pytest.mark.slow
def test_gap_rejects_a_tampered_coefficient(G):
    gap = json.load(open(c298.GAP))
    gap = dict(gap, coefficients=[list(c) for c in gap["coefficients"]])
    gap["coefficients"][3][0] = str(F(gap["coefficients"][3][0]) + 1)
    rec = crt.run_gap(G, gap)
    assert not rec["invariant_projection_zero"]


@pytest.mark.slow
def test_smoke_certificate():
    rec = stage.run(c298.STAGES["certificate"], "smoke", log=None)
    assert rec["runs"][0]["W"] == {"1": 14, "2": 120, "3": 519, "4": 2130} and rec["runs"][0]["failures"] == 0


@pytest.mark.slow
def test_mock_verify():
    res = c298.verify("mock", log=None)
    assert res["ok"] and len(res["statements"]) == 18
