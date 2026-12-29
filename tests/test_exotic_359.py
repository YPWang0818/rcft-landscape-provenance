"""No. 359 (voaclass.exotic.c359): the light stages for real, the heavy stages from their shipped records (mock), with tamper tests
of the record checks, and one smoke run per heavy stage (commutant, sector_dims, low_weights slow; ring, tops, pairs, the block stages
fast); the exact unitarity of step (0) and its tamper tests."""
import copy
import json
import os
from fractions import Fraction as F

import pytest

from voaclass.exotic import c359, c359_alg, c359_comm, c359_id, c359_pairs, c359_sector, c359_unitary, modp, stage
from voaclass.exotic import c359_pstages as pst

REC = os.path.join(stage.RECORDS, "359")


def _rec(name):
    return json.load(open(os.path.join(REC, name + ".json")))


def _run(name, mode="mock"):
    return stage.run(c359.STAGES[name], mode, log=None)


def test_lattice():
    r = _run("lattice")
    assert r["Lambda_P"]["det"] == 12 and r["Lambda_U"] == {"rank": 5, "det": 12} and r["Lambda_7"]["det"] == 252
    assert r["Lambda_4"]["det"] == 21 and r["glue_order"] == 21 and r["beta2_norm"] == 84 and r["beta2_v_norm"] == "52"


def test_construction_exact():
    r = _run("construction")
    assert r["generators"] == 41 and r["moment_map"] and r["Psi_plus_0_Psi_plus"] and r["Psi_minus_0_Psi_minus"]
    assert r["omega_X_virasoro"]["(3)"][0] == "7/4" and r["omega_W_is_B4_plus_X"] and r["omega_W_weight_on_generators"]


def test_construction_detects_a_wrong_psi():
    """A perturbed Psi_+ violates the moment map: the exact check is not vacuous."""
    con = c359_alg.load()
    M = c359_alg.MSpace(c359_alg.gram16(con))
    gens, _, _ = c359_alg.generators()
    g = {lab: v for lab, _, v in gens}
    Pp = g["Psi_plus"]
    k = next(iter(Pp.co))
    bad = Pp + c359_alg.KVec(c359_alg.FIELD, {k: (1,) + (0,) * 7}, 1)
    assert not (M.prod(g["Psi_minus"], 2, bad) + g["J"].scale(F(1, 3))).iszero()


def test_coset_and_classes():
    r = _run("coset")
    assert r["C4_dims"] == [1, 0, 1, 4, 14] and r["central_charges"] == {"omega_C": "5/2", "omega_Ising": "1/2", "omega_C2": "4"}
    two = sorted({c["nu"] for c in r["classes"] if c["lowest_weight_in_P"] == "2"}, key=F)
    assert two == ["4/21", "16/21", "4/3"]


def test_ising_vector_exact():
    """The Ising vector exactly (formerly Hypothesis ex359(b)): the idempotent of c = 1/2 found modulo each of the eight prime ideals
    above p and above p' is the reduction of the exact rational vector omega_I = (1/16) b(-1)^2 1 + (1/4)(e^b - e^-b), b = 2 e_5.
    The competitor omega_I^- = (1/16) b(-1)^2 1 - (1/4)(e^b - e^-b) is a Virasoro vector of c = 1/2 as well, but omega_C_(1) does not
    kill it, so it is not in the commutant of omega_C; the two other sign patterns are not Virasoro vectors.  Perturbed records fail
    the check."""
    r = _run("ising")
    assert c359_sector.check_ising(r)
    assert r["omega_I"]["(3)"] == "1/4" and r["omega_4"]["(3)"] == "2"
    for red in r["reductions"].values():
        assert len(red["ideals"]) == 8 and all(x["commutant_dim"] == 2 and x["ising_is_reduction"] for x in red["ideals"])
    from voaclass.exotic.exact import Algebra
    A = Algebra(c359_alg.load()["Lambda_7_gram"], c359_alg.FIELD, lmax=3)
    oC = c359_sector.omega_C_K()
    w = c359_sector.ising_exact()
    b = tuple(int(i == 3) for i in range(7))
    mb = tuple(-x for x in b)
    # omega_I^-: flip the sign of both exponentials (subtract twice the e^{+-b} part of omega_I)
    ex = c359_alg.KVec(c359_alg.FIELD, {(b, ()): (1,) + (0,) * 7, (mb, ()): (-1,) + (0,) * 7}, 4)    # (e^b - e^-b)/4
    wm = w - ex.scale(2)
    assert (A.prod(wm, 1, wm) - wm.scale(2)).iszero() and A.vacuum(A.prod(wm, 3, wm))[0] == F(1, 4)     # Virasoro, c = 1/2
    assert not A.prod(oC, 1, wm).iszero() and A.prod(oC, 1, w).iszero()                                # only omega_I commutes
    flip = w + c359_alg.KVec(c359_alg.FIELD, {(mb, ()): (1,) + (0,) * 7}, 2)        # e^-b with coefficient +1/4: not Virasoro
    assert not (A.prod(flip, 1, flip) - flip.scale(2)).iszero()
    for tamper in ("reduction", "ideal", "competitor", "b"):
        bad = copy.deepcopy(r)
        if tamper == "reduction":
            bad["reductions"]["2097031"]["ideals"][5]["ising_is_reduction"] = False
        elif tamper == "ideal":
            del bad["reductions"]["2097097"]["ideals"][3]
        elif tamper == "competitor":
            bad["sign_patterns"]["-+"]["omega_C_(n)_zero"][1] = True
        else:
            bad["b_orthonormal"][4], bad["b_orthonormal"][5] = "0", "2"
        with pytest.raises(AssertionError):
            c359_sector.check_ising(bad)


def test_krylov_kernel_matches_dense():
    C = c359_sector.Coset()
    c = [c for c in c359_sector.classes() if c["nu"] == "16/21"][0]
    S = C.sector([F(x) for x in c["mu_min"]], 3)
    assert C.kernel_dim(S, 3, dense_max=0)[0] == C.kernel_dim(S, 3, dense_max=10 ** 9)[0] == 9


def test_assembly_of_the_record():
    r = _rec("sector_dims")
    assert c359_sector.assemble(c359_sector.dims_of(r), 6) == [1, 16, 89, 640, 3549, 17342, 72999]
    bad = copy.deepcopy(r)
    k = next(iter(bad["classes"]))
    bad["classes"][k]["dims"]["3"] += 1
    with pytest.raises(AssertionError):
        c359_sector.check_sector_dims(bad)


def test_randomized_kernels_of_the_record():
    """49 randomized sector kernels (the vacuum class at levels 4, 5, 6 and 46 charged levels), each confirmed; total 49 * 2 p^-4."""
    r = _rec("sector_dims")
    k, b, tot = c359_sector.randomized_summary(r)
    assert k == 49 and abs(tot - 49 * 2 * 2097097.0 ** -4) < 1e-30
    vac = r["classes"]["0,0,0,0"]
    assert [vac["sizes"][lev] for lev in "456"] == [5642, 24779, 95358]
    assert c359_sector.check_sector_dims(r)
    for tamper in ("count", "bound", "method", "total", "dim"):
        bad = copy.deepcopy(r)
        v = bad["classes"]["0,0,0,0"]
        if tamper == "count":
            bad["randomized_kernels"] = 48
        elif tamper == "bound":
            v["failure_bounds"]["5"] = 0.0
        elif tamper == "method":
            v["methods"]["6"] = "dense elimination"
        elif tamper == "total":
            bad["total_failure_bound"] /= 2
        else:
            v["dims"]["4"] = 13
        with pytest.raises(AssertionError):
            c359_sector.check_sector_dims(bad)


def test_commutant_record_and_tamper():
    b = 77.77
    r = _rec("commutant")
    assert c359_comm.check_commutant(r, b)
    bad = copy.deepcopy(r)
    bad["runs"][0]["ideals"][0]["failures"] = 1
    with pytest.raises(AssertionError):
        c359_comm.check_commutant(bad, b)
    bad = copy.deepcopy(r)
    bad["runs"][0]["ideals"][1]["r"] = bad["runs"][0]["ideals"][0]["r"]
    with pytest.raises(AssertionError):
        c359_comm.check_commutant(bad, b)
    bad = copy.deepcopy(r)
    bad["runs"] = bad["runs"][:4]  # 10^74.7 < 10^77.77
    bad["log10_product"] = sum(__import__("math").log10(x["p"]) for x in bad["runs"])
    with pytest.raises(AssertionError):
        c359_comm.check_commutant(bad, b)


def test_commutant_detects_a_non_commutant_vector(monkeypatch):
    """Psi_+ itself is not in Com(W): with it among the base vectors the ideal run reports failures."""
    gens, _, _ = c359_alg.generators()
    psi = [x for x in gens if x[0] == "Psi_plus"][0]
    monkeypatch.setattr(c359_comm, "_pairs", lambda: ([x for x in gens if x[0] in ("J", "Psi_minus")], [psi]))
    p = modp.primes(1, bits=62, condition=c359_alg.FIELD.split)[0]
    r = c359_comm.ideal_run(p, 1)
    assert r["ideals"][0]["failures"] > 0


@pytest.fixture(scope="module")
def unitary():
    return _run("unitary")


def test_unitary_exact(unitary):
    """Step (0): Psi_- = N* D N phi(Psi_+) over K, D totally positive, the centraliser and phi-stability, all exact."""
    r = unitary
    assert c359_unitary.check_unitary(r)
    assert r["states_in_N_phi_Psi_plus"] == 34 and r["block_dimension"] == 487


def test_unitary_check_rejects_tampering(unitary):
    for path, val in ((("identity_exact",), False), (("positivity", "positive", "+1-1"), False),
                      (("centraliser", "relations_on_prescribed_rows"), 1), (("phi", "phi_stable"), False),
                      (("centraliser", "E_F_kill_other_generators", "F2"), False)):
        bad = copy.deepcopy(r := unitary)
        d = bad
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = val
        with pytest.raises(AssertionError):
            c359_unitary.check_unitary(bad)


def test_unitary_detects_wrong_parameters(monkeypatch):
    """A perturbed v_1 breaks the exact identity; a character with a negative real embedding breaks positivity."""
    dat = c359_unitary.load_data()
    M = c359_unitary._setup()
    bad = copy.deepcopy(dat)
    bad["v"][0][0] = str(F(bad["v"][0][0]) + F(1, 1000))
    assert not c359_unitary._identity(M, bad)["identity_exact"]
    bad = copy.deepcopy(dat)
    bad["characters"][2] = ["-1/6", "0", "0", "-1/24", "0", "0", "0", "0"]
    assert not all(c359_unitary._positive(bad)["positive"].values())


def test_unitary_centraliser_needs_the_cartan_of_W():
    """Without the Cartan subalgebra of so(9) + C J_1 the prescribed values are not those of a torus element centralising the
    generators: the relation X_base^3 X_0^4 X_1^-2 = 1 would be needed, and it fails (the value is about 0.0033)."""
    dat = c359_unitary.load_data()
    K = c359_unitary.K
    x = c359_unitary._el
    xb, x0, x1 = x(dat["character_at_base"]), x(dat["characters"][0]), x(dat["characters"][1])
    val = K.mul(K.mul(K.mul(xb, K.mul(xb, xb)), K.mul(K.mul(x0, x0), K.mul(x0, x0))), c359_unitary._inv(K.mul(x1, x1)))
    assert val != K.one() and abs(K.embeddings(val)[0] - 0.0033477) < 1e-6


def test_pairs_record():
    r = _rec("pairs")
    assert c359_pairs.check_pairs(r)
    assert {x["h"] for x in r["pairs"]} == {"0", "2/9", "2/7", "3/7", "4/7", "5/9", "5/7", "6/7", "8/9", "1", "8/7"}
    bad = copy.deepcopy(r)
    bad["largest_weight_of_a_realizing_space"] = "3/2"
    with pytest.raises(AssertionError):
        c359_pairs.check_pairs(bad)
    bad = copy.deepcopy(r)
    bad["pairs"] = bad["pairs"][:11]
    with pytest.raises(AssertionError):
        c359_pairs.check_pairs(bad)


def test_pairs_smoke():
    """Two classes gamma, levels <= 1: the pairs found are pairs of the record (the full run sees all twelve classes, so its lowest
    weights can only be smaller)."""
    r = _run("pairs", "smoke")
    assert r["sectors"] == 42 and r["not_split"] == 0 and r["all_pairs_are_roots_from_above"] and len(r["pairs"]) == 9
    full = {(tuple(x["beta"]), x["x"]): F(x["N_min"]) for x in _rec("pairs")["pairs"]}
    assert all(full[(tuple(x["beta"]), x["x"])] <= F(x["N_min"]) for x in r["pairs"])


def test_zhu_bound_from_tops():
    zb = c359.zhu_bound(_rec("tops"))
    assert set(zb) == {"2097097", "2097031"}
    for v in zb.values():
        assert v["dims"] == [2, 3, 5, 2] and v["class_weights_le_3"] and v["distinct_roots"] and v["half_norms"] == ["0", "2/21", "8/21", "6/7"]


@pytest.mark.parametrize("name", ["ring", "tops"])
def test_ring_tops_records(name):
    assert c359.STAGES[name].check(_rec(name))


def test_ring_record_tamper():
    r = _rec("ring")
    for k, v in (("B", {"2": 1, "3": 0, "4": 1, "5": 0}), ("R", {"2": 1, "3": 3, "4": 10, "5": 21})):
        bad = copy.deepcopy(r)
        bad[k] = v
        with pytest.raises(AssertionError):
            c359.check_ring(bad)
    bad = copy.deepcopy(r)
    bad["pairs"][3]["bad"] = 2
    with pytest.raises(AssertionError):
        c359.check_ring(bad)
    bad = copy.deepcopy(r)
    bad["omega_power_in_ideal"]["4"] = False
    with pytest.raises(AssertionError):
        c359.check_ring(bad)


def test_light_parts_of_ring_and_tops():
    """The ten pairs {a, -a} (eight with s_a = 2, two with s_a = 4) and the 91 candidate torus weights, against the records."""
    from voaclass.exotic import c359_ring
    ps = c359_ring.pairs()
    assert [c["nu"] for c in ps] == [x["nu"] for x in _rec("ring")["pairs"]] and [c359_ring.s_of(c) for c in ps] == [2] * 8 + [4] * 2
    tw = c359.tops_light(_run("coset"))
    assert len(tw) == 91 and tw == sorted(",".join(x["beta"]) for x in _rec("tops")["runs"]["2097031"]["lex"]["results"])


def test_smoke_ring():
    """Weights <= 4 (5 s): R_n = 1,3,10, B_n = 1,0,0, omega^2 in I'_4, the pairs with relations (their modules, the new relations
    in the record's order, every product in C) -- compared with the record (stage.run calls compare_ring)."""
    r = _run("ring", "smoke")
    assert r["B"] == {"2": 1, "3": 0, "4": 0} and r["omega_power_in_ideal"]["4"] and len(r["pairs"]) == 4
    assert r["pairs"][0]["new"] == {"2": 0, "3": 1, "4": 5}
    bad = copy.deepcopy(r)
    bad["pairs"][1]["new"]["4"] += 1
    with pytest.raises(AssertionError):
        c359.compare_ring(bad, _rec("ring"))


def test_smoke_tops():
    """Weights <= 4 at p and p' (15 s): the 2 x 2 x 91 quotients equal to the original computation at the same weight (the record's
    smoke reference); a changed reference is detected."""
    r = _run("tops", "smoke")
    assert set(r["runs"]) == {"2097097", "2097031"} and all(len(d[o]["results"]) == 91 for d in r["runs"].values() for o in d)
    ref = _rec("tops")
    ref["smoke_reference"]["runs"]["2097097"]["lex"]["results"][5]["dim"] += 1
    with pytest.raises(AssertionError):
        c359.compare_tops(r, ref)


def test_merge_tops_keeps_the_smoke_reference():
    """promote of a full-run tops record: the smoke reference of the replaced record is kept (compare_tops needs it)."""
    old = _rec("tops")
    new = {k: v for k, v in old.items() if k != "smoke_reference"}
    new.update(source="computed", kernels={"randomized": 0, "total_failure_bound": 0.0})
    m = c359.merge_tops(new, old)
    assert m["smoke_reference"] == old["smoke_reference"] and m["replaces"] == old["source"] and m["runs"] == old["runs"]
    assert c359.STAGES["tops"].merge is c359.merge_tops
    c359.check_tops(m)


def test_product_lands_in_the_coset():
    """The intertwining operator V_{K+mu} x V_{K-mu} -> V_K of the class 12/7 (placeholder norm 4 > |mu|^2 = 16/7, so the mode
    shift d = 4) and of the class 4/21 (d = 2): u_(m) v of weight 3 and 4 lie in C^(4) (no residual), and they are not all zero."""
    from voaclass.exotic import c359_ring
    R = c359_ring.Coset4(c359_ring.P0, 4)
    for nu, d in (("12/7", 4), ("4/21", 2)):
        c = next(c for c in c359_ring.pairs() if c["nu"] == nu)
        Sp, Sm, mu = c359_ring.class_sectors(R, c, 2)
        pr = c359_ring.Product(R, Sp, Sm, mu)
        assert pr.d == d
        Mp, Mm = R.module(c, Sp, 2)[0], R.module(c, Sm, 2)[0]
        nonzero = 0
        for n in (3, 4):
            for l1 in (1, 2):
                for l2 in (1, 2):
                    if Mp[l1].shape[0] and Mm[l2].shape[0]:
                        V = pr.apply(Mp[l1][0], l1, Mm[l2], l2, n)
                        assert R.to_C(V, n)[1] == 0
                        nonzero += int(V.any())
        assert nonzero


def test_resume_ring_and_tops(tmp_path, monkeypatch):
    """Full mode with the smoke parameters, interrupted (units dropped) and resumed: the same records (20 s)."""
    from test_exotic_stage import _as_full, _resume_identical
    monkeypatch.setattr(stage, "LOGS", str(tmp_path / "logs"))
    _resume_identical(_as_full(c359, "ring"), ["pair02", "C_L4"])
    _resume_identical(_as_full(c359, "tops", dict(c359.TOPS_SMOKE, primes=[2097097])), ["p2097097_lex", "p2097097_class_1_3.1_3.2_3.0"])


@pytest.mark.parametrize("name", ["generators", "condb", "weight6", "weight7"])
def test_smoke_block_stages(name):
    """The stages on the blocks of V_{Gamma_P} with reduced parameters, compared with their records (stage.run calls compare)."""
    _run(name, "smoke")


@pytest.mark.slow
def test_smoke_low_weights():
    r = _run("low_weights", "smoke")
    assert r["dims"] == r["words"] == [1, 16, 89, 640] and r["blocks_mismatched"] == 0 and r["pull_back_checked"]


def test_brackets_of_weight_7():
    from voaclass.exotic import c359_pstages as pst
    cb = _rec("condb")["weights"]
    t3 = [",".join(o["block"]) for o in cb["3"]["orbits"] if o["rank_with_S2"] < o["dim_P"]]
    s5 = [",".join(o["block"]) for o in cb["5"]["orbits"]]
    orbs, nblocks = pst.bracket_orbits(pst.PSpace(7), t3, s5)
    assert len(orbs) == 83 and nblocks == 545 and {pst.wkey(w) for w, _ in orbs} == set(_rec("weight7")["orbits"])


def test_mapped_kernels_against_T():
    from voaclass.exotic import c359_p
    S = c359_p.PSpace(3)
    K = c359_p.PKernels(S)
    for w in S.weights(3)[:60]:
        r = K.check_block(3, w)
        assert r["killed_by_T"] and r["independent"] and r.get("dense", r["mapped"]) == r["mapped"]


def test_record_tamper():
    for name, check in (("weight6", c359.check_weight6), ("weight7", c359.check_weight7)):
        r = _rec(name)
        assert check(r)
        k = next(k for k, v in r["orbits"].items() if v["dim_P"] > 0)
        r["orbits"][k]["rank_C1"] = r["orbits"][k]["dim_P"] - 1       # a rank short of dim P, the flag "equal" left as it was
        with pytest.raises(AssertionError):
            check(r)
    t = _rec("tops")
    t["runs"]["2097031"]["lex"]["results"][0]["dim"] += 1
    with pytest.raises(AssertionError):
        c359.check_tops(t)


def test_identification():
    rc = c359_id.st_recognition()
    assert rc["h_bound"] == "15" and rc["numerator_bound_below_p"] and rc["spin_denominator_max"] == 144 and rc["records"] == 542
    assert rc["difference_numerator_bound"] == 15 * 144 * 9
    assert [h["atlas_id"] for h in c359_id.st_datum()["hits"]] == ["B01-00000", "B09-00139", "B09-00161", "B12-00057"]


def test_polar():
    po = _run("polar")
    assert [po[a]["dim"] for a in ("B01-00000", "B09-00139", "B09-00161", "B12-00057")] == [1, 1, 2, 2]
    assert po["B12-00057"]["coefficients"] == ["1", "2"] and po["B12-00057"]["rows_are_No_359"]
    assert po["B09-00161"]["differs"] == ["415", 89] and po["B12-00057"]["list_exponents"]["dim"] == 1
    # the certified upper bounds (ball arithmetic): dim V <= d, the bound d - 1 not certified, and the enclosures
    cert = [po[a]["certified"] for a in ("B01-00000", "B09-00139", "B09-00161", "B12-00057")]
    assert [c["d"] for c in cert if c["certified"]] == [1, 1, 2, 2] and all(c["smaller_bound_fails"] for c in cert)
    assert all(c["kappa_log10"] < -20 for c in cert)
    assert [c["first_excluded"] for c in cert] == [1, 1, 2, None] and cert[3]["rows_are_No_359"]
    le = po["B12-00057"]["list_exponents"]["certified"]
    assert le["certified"] and le["d"] == 1 and le["rows_are_No_359"]
    # every stored coefficient of No. 359 (16 per character, through q^15 above each lowest weight) is the only integer in its ball
    for e in (cert[3]["enclosure"], le["enclosure"]):
        assert e["certified"] and e["N"] == 20 and e["stored_coefficients"] == 192 and e["max_radius"] < 1e-4 and e["kappa_log10"] < -25


@pytest.mark.slow
def test_bound():
    assert 77.7 < _run("bound")["log10_bound"] < 77.8


@pytest.mark.slow
def test_smoke_commutant():
    r = _run("commutant", "smoke")
    assert r["runs"][0]["ideals"][0]["checks"] == 8776 and r["failures"] == 0


@pytest.mark.slow
def test_smoke_sector_dims():
    r = _run("sector_dims", "smoke")
    assert c359_sector.assemble(c359_sector.dims_of(r), 3) == [1, 16, 89, 640]
    # the vacuum class at level 4 (5642 states) is a randomized kernel: dimension 14, minimal polynomial of degree 37 as recorded
    v = r["classes"]["0,0,0,0"]
    assert v["dims"]["4"] == 14 and v["methods"]["4"] == "Krylov (randomized)" and v["degrees"]["4"] == 37
    assert r["randomized_kernels"] == 7


@pytest.mark.slow
def test_verify_mock():
    res = c359.verify("mock", log=None)
    assert res["ok"] and len(res["statements"]) == 23
    hows = {s["label"]: s["how"] for s in res["statements"]}
    assert hows["thm:ex359 step (0)"].startswith("exact") and "numerical" not in hows["thm:ex359 step (0)"]
    assert "probabilistic" in hows["thm:ex359 step (2), Hypothesis ex359"]
    assert "certified non-singular minor" in hows["sec:ex359 (identification): the polar spaces"]
    assert not any("Hypothesis (a)" in k or "Hypothesis (c)" in k or "Hypothesis (d)" in k for k in hows)
    # no statement rests on a spanning hypothesis ("no spanning hypothesis" next to "not covered by Hypothesis ex359" is fine)
    assert not any("spanning" in h.replace("no spanning hypothesis", "").replace("without any spanning assumption", "")
                   and "Hypothesis" in h for h in hows.values())
    assert "no spanning hypothesis" in hows["sec:ex359 (modules from above): the lowest weights"]
    assert "no hypothesis" in hows["sec:ex359-kernels (the Ising vector)"] and not any("ex359(b)" in k for k in hows)


def test_streamed_images_equal_the_tables():
    """chunked.images (the operator in column chunks, sketched per chunk) against the operator assembled from its whole table,
    with and without a sketch; ChunkedOp against the sparse matrix; the float product against exact integers."""
    import numpy as np
    from voaclass.exotic import c359_p, chunked
    from voaclass.exotic.coset import _apply_sketch, _sketch
    p = c359_p.P0
    rng = np.random.default_rng(3)
    A, B = rng.integers(0, p, (7, 5000)), rng.integers(0, p, (5000, 3))
    exact = np.array([[sum(int(a) * int(b) for a, b in zip(A[i], B[:, j])) % p for j in range(3)] for i in range(7)])
    assert (chunked.mulmod(A, B, p) == exact).all()
    S = c359_p.PSpace(3)
    K = c359_p.PKernels(S)
    D = c359_p.Spans(S, K)
    gens = [D.gen(1, w, row) for w in S.weights(1) if S.size(1, w) for row in D.P_block(1, w)]
    w3 = max(S.weights(3), key=lambda w: S.size(3, w))
    N = S.size(3, w3)
    Sk = _sketch(N, 200, p, np.random.default_rng(7))
    Sks = chunked.sketch_matrix(Sk, p)
    seen = 0
    for g in gens:
        src = tuple(x - y for x, y in zip(w3, g[1]))
        if not S.size(2, src):
            continue
        Bs = D.P_block(2, src)
        M = c359_p.op(S, g[2], g[3], -1, 1, g[1], 2, src, p)
        if M is None or Bs.shape[0] == 0:
            continue
        ref = c359_p.mulT(M, Bs, p)
        for width in (3, 1 << 16):                                    # many chunks, one chunk
            assert (chunked.images(S, g[2], g[3], -1, 1, g[1], 2, src, p, Bs, max_entries=50 * width) == ref).all()
            parts = list(chunked.chunks(S, g[2], g[3], -1, 1, g[1], 2, src, p, first=width, max_cols=width))
            assert sum(c1 - c0 for c0, c1, _ in parts) <= S.size(2, src)
            T = chunked.ChunkedOp((N, S.size(2, src)), parts, p)
            assert (T.toarray() == M.toarray() % p).all() and ((T @ Bs.T) == ref.T).all()
        sk = chunked.images(S, g[2], g[3], -1, 1, g[1], 2, src, p, Bs, Sks, dense=200 * 7)
        assert (sk == _apply_sketch(Sk, ref.astype(np.uint64), p).astype(np.int64)).all()
        seen += int(ref.any())
    assert seen >= 4
    # the span with a sketch narrower than the block: the same rank as without (the rank is far below the width)
    D2 = c359_p.Spans(S, K, sketch_width=300)
    full = D.span(gens, 3, w3).rank()
    assert D2.span(gens, 3, w3, sketch=True).rank() == full and D2.span(gens, 3, w3, sketch=True, target=full).rank() == full


def test_kernel_dimension_is_the_number_of_basis_rows():
    from voaclass.exotic import c359_p
    S = c359_p.PSpace(3)
    K = c359_p.PKernels(S)
    for n in (2, 3):
        for w in S.weights(n)[:80]:
            if S.size(n, w):
                assert K.dim(n, w) == K.basis(n, w).shape[0]


@pytest.fixture(scope="module")
def blocks2():
    """The stage blocks at weight <= 2 (388 blocks, a few seconds)."""
    from voaclass.exotic import c359_pstages as pst
    return pst.st_blocks({"nmax": 2, "dense_max": 3000}, log=lambda m: None)


def test_blocks_check_and_compare(blocks2):
    """Stage blocks (record shipped): the check recounts every block, the comparison of a reduced run with a record finds every
    changed entry; the shipped record must have n <= 5."""
    from voaclass.exotic import c359_pstages as pst
    r = blocks2
    assert r["block_counts"] == [73, 315] and r["totals"] == [16, 89] and r["all_ok"] and r["dense_compared"] == 388
    assert pst.check_blocks(r, nmax=2) and pst.compare_blocks(r, r)
    with pytest.raises(AssertionError):
        pst.check_blocks(r)                                        # the shipped record: n <= 5
    k = next(iter(r["blocks"]["2"]))
    for i, v in ((1, r["blocks"]["2"][k][1] + 1), (3, False), (4, False), (5, None)):
        bad = copy.deepcopy(r)
        bad["blocks"]["2"][k][i] = v
        with pytest.raises(AssertionError):
            pst.check_blocks(bad, nmax=2)
        with pytest.raises(AssertionError):
            pst.compare_blocks(r, bad)
    bad = copy.deepcopy(r)
    del bad["blocks"]["1"][next(iter(bad["blocks"]["1"]))]
    with pytest.raises(AssertionError):
        pst.check_blocks(bad, nmax=2)


def test_blocks_record():
    """The shipped record (n <= 5, 4701 blocks, 4331 by dense elimination): in ORDER, check_blocks passes, a wrong count is refused."""
    import copy
    st = c359.STAGES["blocks"]
    assert "blocks" not in c359.PENDING and "blocks" in c359.ORDER and st.is_shipped()
    assert st.full == {"nmax": 5, "dense_max": 3000} and st.smoke == {"nmax": 3, "dense_max": 3000}
    rec = st.shipped()
    assert pst.check_blocks(rec) and rec["dense_compared"] == 4331 and rec["block_counts"] == [73, 315, 769, 1355, 2189]
    bad = copy.deepcopy(rec)
    bad["dense_compared"] = 2451
    with pytest.raises(AssertionError):
        pst.check_blocks(bad)


@pytest.mark.slow
def test_smoke_blocks():
    """The smoke run (n <= 3, 1157 blocks, about 30 s): checked by itself, or compared with the record once it is shipped."""
    r = _run("blocks", "smoke")
    assert r["totals"] == [16, 89, 640] and r["block_counts"] == [73, 315, 769] and r["dense_compared"] == 1157 and r["all_ok"]
