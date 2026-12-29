"""Nos. 163, 399, 400 (voaclass.exotic.c163 / c399 / c400): the light stages for real; the heavy stages from their shipped records
(mock, with the stage's consistency check, which must reject a tampered record) and one reduced (smoke) run per heavy stage that has
one, compared with the record."""
import copy
import os
from fractions import Fraction as F

import pytest

from voaclass.exotic import c163, c399, c400, stage
from voaclass.vvmf import engine as vvmf_engine


def _run(mod, name, mode="mock"):
    return stage.run(mod.STAGES[name], mode, log=None)


# ---------------------------------------------------------------- No. 163, light
def test_163_lattice_and_construction():
    la = _run(c163, "lattice")
    assert la["det"] == 5 and la["dim_V1"] == 134 and la["coset_lowest_weights"] == {"1": "1/5", "2": "4/5"}
    assert la["Lambda_A_det"] == 12 and la["m_a"] == ["0", "1/6", "1/2", "13/24", "2/3", "7/8"] and la["alpha_norm"] == "12"
    assert la["Lambda_C_gram"] == [[4, 1, 0], [1, 4, 0], [0, 0, 4]] and la["glue_vectors"] == 16
    co = _run(c163, "construction")
    assert (co["dim_U1"], co["dim_affine_part"], co["dim_Y"], co["dim_U2"]) == (29, 164, 104, 268)
    assert co["reduced_basis_spans_Y"] and co["highest_weight_vectors_in_Y"]


def test_163_unitarity_virasoro_exponentials():
    u = _run(c163, "unitarity")
    assert u["U1"]["stable"] and u["U2"]["stable"] and u["V1_form_positive"] and u["lambda"][-1] == -1
    v = _run(c163, "virasoro")
    assert [x["c"] for x in v["vectors"]] == ["7/10", "7/10"] and v["decomposition"]["equals_omega"]
    assert all(x["hermitian_twist_positive_character"] and x["in_U2"] for x in v["vectors"])
    assert [x["average"][4] for x in v["vectors"]] == ["3/80", "-3/80"] and v["dim_invariants_U2"] == 5
    e = _run(c163, "exponentials")
    assert e["count"] == 40 and e["all_in_U2"]


def test_163_coset_exact():
    c = _run(c163, "coset_exact")
    assert c["homomorphism"]["bad"] == 0 and c["homomorphism"]["nonzero"] > 0
    assert c["dim_C2"] == 2 and c["dim_C3"] == 5 and c["C2_in_U2"] and c["C3_in_raising_words"]
    assert c["u_u_over_form_u_u"] == ["4/3", "0"] and c["quasi_primary_C3"] == 3 and c["denominator_primes"] == [2, 3, 5, 19]


def test_163_moment_and_category():
    m = _run(c163, "moment")
    assert all(e["negative"] for e in m["ends"])
    c = _run(c163, "category")
    assert c["sigma2_k1"] == "1/9" and c["dim_Rep_U"] == ["315/2", "135/2"]
    assert c["spins_of_objects_of_dimension_1_plus_d_N"]["B08-00283"] == ["1/5", "4/5"]


@pytest.mark.skipif(not vvmf_engine.available(), reason="c-src/vvmf not built")
def test_163_polar():
    p = _run(c163, "polar")
    assert p["dim"] == 2 and p["X1_is_v"] and p["X0_constants_j1_j2"] == ["0", "6"] and p["candidate_in_plane"]
    assert p["S_identity"]["S_v_equals_v"]


# ---------------------------------------------------------------- No. 399 and No. 400, light
def test_411_light():
    la = _run(c399, "lattice")
    assert la["det"] == 9 and la["dim_V1"] == 92 and la["overlattice_det"] == "1" and la["coroot_norms"] == ["8", "6", "2"]
    co = _run(c399, "construction")
    assert (co["dim_U1"], co["dim_affine_part"], co["dim_Y"], co["dim_U2"]) == (9, 49, 95, 144) and co["hw_weights_verified"]
    u = _run(c399, "unitarity")
    assert u["U1"]["stable"] and u["U2"]["stable"]
    v = _run(c399, "virasoro")
    assert [x["c"] for x in v["vectors"]] == ["14/15", "154/155"] and v["decomposition"]["equals_omega"]
    assert v["u_relations"]["(u, u)"] == ["5187/2", "0"] and v["idempotents_match"]
    m = _run(c399, "moment")
    assert all(e["negative"] for e in m["ends"])
    c = _run(c399, "category")
    assert c["sigma2_k1"] == "1/13" and set(c["hits"]) >= {"B12-00071", "B12-00281", "B12-00282"}


def test_411_polar():
    """Lemma ex-line, certified: dim <= 2 (voaclass.vvmf.certify); radii of the balls for (1, 0) and (0, 1) with sum < 1/5; No. 399
    in ball(1, 0), No. 400 in ball(1, 0) + ball(0, 1); currents 9 and 22; dim U_1 = 9 gives l = 0, dim tilde U_1 = 22 gives l = 1."""
    from voaclass.exotic import principal as pr, vvspace
    p = _run(c399, "polar")
    assert p["dim"] == 2 and p["certified"]["certified"] and p["candidates"] == [399, 400] and p["currents"] == [9, 22]
    assert p["matches"]["399"]["ok"] and p["matches"]["400"]["ok"] and p["radii_sum_below_1_5"] and p["radii_sum"] < 0.18
    assert p["B01_vacuum"] == ["0", "13", "78", "351"] and p["B01_q1_excludes_0"] and p["B01_polar"][1] == "1"
    vvspace.check_line(p, 399, 400)
    assert pr.line_statement("x", p, 399, 400, 9, "B12-00281", "2/13")["value"]["l"] == 0
    assert pr.line_statement("x", p, 399, 400, 22, "B12-00281", "2/13")["value"]["l"] == 1


def test_412_light():
    la = _run(c400, "lattice")
    assert la["H4_norm"] == "8" and la["Lambda_prime_det"] == "9" and la["Lambda_prime_even"] and not la["h_in_Lambda_dual"]
    assert la["momenta_charge_minus4_norm_le_2"] == 0
    assert _run(c400, "charges")["Y_types_a_odd"] == [(1, 0, 1), (1, 1, 0), (1, 2, 1), (3, 1, 0)]
    assert _run(c400, "weights")["weight_zero_pairs"] == [(1, -4)]
    assert _run(c400, "e8")["400"]


@pytest.mark.slow
def test_412_blocks():
    b = _run(c400, "blocks")
    assert [b["lower"][str(n)] for n in range(5)] == [1, 1, 9, 1, 1] == [b["upper"][str(n)] for n in range(5)]


# ---------------------------------------------------------------- heavy stages: shipped records and their checks
HEAVY = [(c163, "certificate"), (c163, "coset_dims"), (c163, "coset_strong"), (c163, "coset_ring"), (c163, "coset_zhu"),
         (c399, "certificate")]


@pytest.mark.parametrize("mod,name", HEAVY)
def test_shipped_records(mod, name):
    st = mod.STAGES[name]
    rec = st.shipped()
    st.check(rec)
    assert rec["source"]                                          # converted from the paper's run, or "computed" (full mode)


def _tamper(name, rec):
    rec = copy.deepcopy(rec)
    if name == "certificate":
        rec["ideals"][3]["failures"] = 1
    elif name == "coset_dims":
        rec["upper"]["12"] += 1
    elif name == "coset_strong":
        rec["weights"]["10"]["equal"] = False
    elif name == "coset_ring":
        rec["Q"]["17"] = 3
    elif name == "coset_zhu":
        rec["omega_eigenvalues"]["11/4"] = 1
    elif name == "bound":
        for e in rec["entries"]:
            e["colsum"] *= 1e3
    return rec


@pytest.mark.parametrize("mod,name", HEAVY)
def test_checks_reject_tampered_records(mod, name):
    st = mod.STAGES[name]
    with pytest.raises(AssertionError):
        st.check(_tamper(name, st.shipped()))


@pytest.mark.slow
def test_verify_mock():
    for mod, n in ((c163, 31), (c399, 14)):            # each with the statement of its stage genus
        if not _has_bound(mod):
            continue                              # the bound record of the full run is not shipped yet
        res = mod.verify("mock", log=None)
        assert res["ok"] and len(res["statements"]) == n, [s["label"] for s in res["statements"] if not s["ok"]]


# ---------------------------------------------------------------- smoke runs (reduced parameters), compared with the records
def test_163_smoke_coset_dims():
    _run(c163, "coset_dims", "smoke")


def test_163_smoke_coset_strong():
    _run(c163, "coset_strong", "smoke")


def test_163_smoke_certificate():
    rec = _run(c163, "certificate", "smoke")
    assert rec["ideals"][0]["rank_W"] == [1, 29, 268, 2162]




# ---------------------------------------------------------------- the stages ported as light computations
def test_411_singular():
    rec = _run(c399, "singular")
    c399.check_singular(rec)
    bad = copy.deepcopy(rec)
    bad["sectors"]["2"]["kernel_by_level"]["1"] = 3
    with pytest.raises(AssertionError):
        c399.check_singular(bad)


@pytest.mark.slow
def test_163_singular():
    c163.check_singular(_run(c163, "singular"))


@pytest.mark.slow
@pytest.mark.skipif(not vvmf_engine.available(), reason="c-src/vvmf not built")
def test_163_residue_smoke():
    """Proposition ex163-cert recomputed (the certified test in ball arithmetic, about 2.5 minutes unloaded, and the numerical
    cross-check), compared with the shipped record."""
    rec = _run(c163, "residue", "smoke")
    c163.check_residue(rec)


def test_163_residue():
    """Proposition ex163-cert: the shipped record of the full run (mock) and its check, with tamper tests."""
    rec = _run(c163, "residue")
    c163.check_residue(rec)
    assert rec["n_forms"] == 5 and rec["by_m"]["3"]["surviving"] == 2
    c = rec["certified"]
    assert c["excluded_m"] == [0, 1, 2, 4, 5, 6] and c["passing"]["3"] == 2
    assert all(len(v["survivors"]) == 2 for v in c["by_m"].values())
    for path in (("passing", "0"), ("by_m", "1", "survivors", 0, "excluded"), ("functions", "certified"), ("plane", "m3_is_No_163")):
        bad = copy.deepcopy(c)
        node = bad
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = 1 if path[0] == "passing" else False
        with pytest.raises(AssertionError):
            c163.check_residue_certified(bad)


def test_411_tops_leaves():
    """Three first-order leaves modulo P0 (the full exact tree is the slow test below)."""
    from voaclass.exotic import zhu_cartan
    Z = zhu_cartan.ZhuCartan(c399.construction(), c399.P0, 921358)
    assert [len(b) for b in [Z.ebasis()[1][Z.ebasis()[1] == n] for n in range(5)]] == [1, 3, 14, 55, 223]
    r = Z.leaf_modp({"order": "021", "nu": [0, 0, 0], "imposed": []})
    assert r["dim"] == 2 and sorted(r["h"]) == [0, F(2, 9)]
    assert Z.leaf_modp({"order": "021", "nu": [0, 0, 1], "imposed": []})["one_in_ideal"]


def test_411_tops():
    """Proposition ex399-tops from the shipped record (mock): the table, and per nu' the outcome of the pairs of (2,1,1) (10 of 11
    excluded: 3 by the system on T[nu], 7 only by the one on T[nu']; (2,2,0): both give 11/13) and of the refinement of (3,0,1)
    (22 systems: 16 exclude nu', 6 give polynomials not vanishing at the third root; refined values 1, 11/9)."""
    rec = _run(c399, "tops")
    c399.check_tops(rec)
    assert sorted(c399._tops_values(rec)) == sorted(c399.TOPS)
    o = c399.tops_outcomes(rec)
    by = {"".join(map(str, x["nu2"])): x["excluded_by"] for x in o["211"]["per_nu2"]}
    assert sorted(k for k, v in by.items() if "on_T_nu" in v) == ["020", "120", "211"]
    assert by["220"] == [] and sum(v == ["on_T_nu2"] for v in by.values()) == 7
    poly = sorted("".join(map(str, x["nu2"])) for x in o["301"]["per_nu2"] if not x["excluded"])
    assert poly == ["011", "020", "110", "121", "130", "220"]
    assert not any(x["vanishes_at"].get(c399.THIRD_ROOT) for x in o["301"]["per_nu2"])
    assert rec.get("code_commit")


@pytest.mark.parametrize("where", ["pair_excluded", "pair_values", "refined_excluded", "refined_root"])
def test_411_tops_tampered(where):
    """The check recomputes the outcomes from the exact systems: a changed system is refused."""
    rec = copy.deepcopy(_run(c399, "tops"))
    if where == "pair_excluded":                    # the system on T[nu'] of (0,2,1) no longer excludes
        x = next(r for r in rec["pairs"]["211"] if r["nu2"] == [0, 2, 1])["on_T_nu2"]
        x.update(one_in_ideal=False, roots=["11/13"], polynomial="h - 11/13", dim_E_mod_I=1)
    elif where == "pair_values":                    # (2,2,0) on T[nu'] gives another value
        x = next(r for r in rec["pairs"]["211"] if r["nu2"] == [2, 2, 0])["on_T_nu2"]
        x.update(roots=["5/9"], polynomial="h - 5/9")
    elif where == "refined_excluded":               # a refining system that excluded gives a polynomial at the third root
        x = next(y for y in rec["refinements"]["301"] if y["nu"] == [0, 1, 0])
        x.update(one_in_ideal=False, roots=[c399.THIRD_ROOT], polynomial="h - " + c399.THIRD_ROOT, dim_E_mod_I=1)
    else:                                           # a polynomial that vanishes at the third root
        x = next(y for y in rec["refinements"]["301"] if y["nu"] == [0, 1, 1])
        x.update(roots=["7/13", c399.THIRD_ROOT], polynomial=f"(h - 7/13)*(h - {c399.THIRD_ROOT})")
    with pytest.raises(AssertionError):
        c399.check_tops(rec)


@pytest.mark.slow
def test_411_tops_smoke():
    """The leaf (3,0,1) with its 22 refining systems and the 11 pairs of (2,1,1), recomputed exactly (about 6 minutes, 1.6 GB),
    compared with the shipped record."""
    rec = _run(c399, "tops", "smoke")
    c399.check_tops_smoke(rec)
    assert len(rec["refinements"]["301"]) == 22 and len(rec["pairs"]["211"]) == 11


# ---------------------------------------------------------------- extensions of the shared engines
def test_coset_sector_modes():
    """Sector on a coset whose shift representative is longer than 2: the modes act (they were dropped before the fix)."""
    from voaclass.exotic import singular
    from voaclass.exotic.sector import Sector
    C = c399.construction()
    secs = singular.sectors_of(C)
    for name in ("2", "7"):
        T = Sector(C.G, C.forms, shift=secs[name], lmax=1)
        w = T.weights(0)[0]
        tg = T._target(0, w)
        r = tg.block(T.algebra_key(((0,) * 8, ((1, 7),))), 0, T.encoded(0, w))
        beta = T.keys(0, w)[0][0]
        pair = sum(T.G[7][j] * beta[j] for j in range(9))
        assert (len(r[0]) == 1 and int(r[2][0]) == pair) if pair else len(r[0]) == 0


def test_complement_lowered():
    """certificate.Engine.complement_ranks(lowered=True): the images of h-perp on W_3 complete R_2 (1273 -> 1274 of 1418 - 144)."""
    import numpy as np
    from voaclass.exotic import glued
    C = c399.construction()
    E = c399.engine(3)
    p, r = c399.P0, (921358,)
    S = E.sector(p)
    V1, ok = glued.hperp_rows(C, S, p, r)
    W = E.raising_spans(p, [r], [{(0, E.zero): np.ones((1, 1), dtype=np.uint64)}], 3)[0]
    a = E.complement_ranks(p, r, V1, top=3, W=W)
    b = E.complement_ranks(p, r, V1, top=3, W=W, lowered=True)
    assert ok and a["rank_R"][2] == 1273 and b["rank_R"][2] == 1274 and b["rank_R"][3] == 10681


def test_moment_gram():
    """moment.certificate(gram=...) gives the bounds of the paper for No. 399 (the tail through theta of the lattice)."""
    from voaclass.exotic import glued, moment
    C = c399.construction()
    _, V = glued.vertex_dims(C.G, 60)
    psi = [F(x) for x in C.data["moment"]["psi"]]
    res = moment.certificate(V, [1, 9, 144, 1007, 6157], 8, F(2, 13), [F(1, 10), F(1, 9)], psi, upper=[0, 1, 2], lower=[0, 3, 4],
                             N=60, gram=C.G)
    assert all(e["negative"] for e in res) and res[0]["upper_bound"].startswith("[-0.00026459")
    assert moment._lambda_min_lower(C.G) == F(1, 32)


def test_163_smoke_ring():
    rec = _run(c163, "coset_ring", "smoke")
    assert rec["R_upper"]["9"] == 102 and rec["minimal_relations"]["8"] == 46 and rec["minimal_relations"]["9"] == 161


def test_zhu_toy():
    """The Zhu-from-above code on L_1(sl2): A = C + M_2(C), [omega] has the eigenvalues 0 and 1/4."""
    rec = _run(c163, "coset_zhu", "smoke")
    assert rec["dim_quotient"] == 5 and rec["omega_eigenvalues"] == {"0": 1, "1/4": 4}


def test_411_smoke_certificate_complement():
    rec = _run(c399, "certificate", "smoke")
    assert rec["p0"]["rank_R_without_lowered"] == [83, 1273, 10681] and rec["p0"]["rank_Dprime"] == {"3": 860}


def test_163_coset_bounds_bounded_memory():
    """The memory-bounded bounds (sketched ranks, quasi-primary recursion, 3-byte echelons) equal the dense ones and the table
    through weight 8."""
    E = c163._engine(8)
    T = c163.COSET
    sizes = [E.size(n) for n in range(9)]
    lo = E.raising_bounded(8, targets={n: T[n] for n in range(9)})
    up = E.module_upper_qp(8, targets={n: (sizes[n] - sizes[n - 1]) - (T[n] - T[n - 1]) for n in range(2, 9)})
    E2 = c163._engine(8)
    assert [lo[n] for n in range(2, 9)] == [E2.raising(8)[n] for n in range(2, 9)] == T[2:9]
    assert [up[n] for n in range(2, 9)] == [E2.module_upper(8)[n] for n in range(2, 9)] == T[2:9]
    assert E.qp_record[8]["rank_QP"] == 1304 and E.qp_record[8]["echelon_bytes"] == 1304 * 1368 * 3


def test_163_plane_certified():
    """Step 6 in ball arithmetic: dim <= 2 with the free constants of the vacuum and of j1; the F with free values 1, m has the
    rows of No. 163 + (m - 3) v (balls of radius < 1e-6 around the integers through level 9); for m = 3 the balls contain
    exactly the 128 stored coefficients of No. 163."""
    from voaclass.exotic import residue163
    rec, rows = residue163.plane_certificate(levels=10)
    assert rec["certificate"]["certified"] and rec["smaller_bound_fails"] and rec["max_radius"] < 1e-6
    assert rec["m3_is_No_163"] and rec["m3_stored_coefficients"] == 128 and rec["m3_max_radius"] < 1e-5 and rec["differences_are_v"]
    assert rec["constants_j1_j2"] == {str(m): [m, 6 - m] for m in range(7)}
    assert rows[0][0][:6] == [1, 29, 268, 2162, 12531, 61495]


def test_163_plane_refuses_a_misaligned_row(monkeypatch):
    """The rows of No. 163 are aligned with the space by vvspace.row_shift: a lowest weight that is not the bound plus a
    non-negative integer (here 1/3 + 1/2) refuses the match instead of truncating the shift."""
    from voaclass import data
    from voaclass.exotic import residue163
    real = data.candidate
    bad = copy.deepcopy(real(163))
    bad["h"][1] = "5/6"
    monkeypatch.setattr(data, "candidate", lambda index: bad if index == 163 else real(index))
    rec, _ = residue163.plane_certificate(levels=4)
    assert not rec["m3_is_No_163"]


def test_act_coords_in_pieces():
    """A mode table applied in groups of the acting states gives the images of the whole table (L_1(sl2); V_K[1], V_K[2] act)."""
    import numpy as np
    from fractions import Fraction as F
    from voaclass.exotic import coset
    from voaclass.exotic.exact import KVec
    from voaclass.exotic.field import Field
    K = Field(-1)
    one = (1, 0)
    lets = [KVec(K, {((0,), ((1, 0),)): one}), KVec(K, {((1,), ()): one}), KVec(K, {((-1,), ()): one})]
    E = coset.CosetEngine([[2]], K, [(v, 1) for v in lets], c163.P0, 1, 7)
    E.raising(7)
    rng = np.random.default_rng(5)
    seen = 0
    for g, m, k in [(1, -1, 3), (1, 0, 4), (1, 1, 4), (1, -2, 2), (2, -1, 3), (2, 1, 4), (2, -2, 2), (2, 3, 5)]:
        n = k + g - m - 1
        X = rng.integers(0, c163.P0, size=(3, E.size(g)), dtype=np.uint64)
        src = rng.integers(0, c163.P0, size=(4, E.size(k)), dtype=np.uint64)
        whole = E.act_coords(n, X, g, m, k, src)
        assert whole.shape == (12, len(E._piv[n]))
        for pieces in (1, 2, 5, 1000):
            E.drop()
            part = E.act_coords(n, X, g, m, k, src, pieces=pieces)
            assert part.shape == whole.shape and (part == whole).all() and not E._tab
        seen += bool(whole.any())
    assert seen >= 6


@pytest.mark.parametrize("mod", [c163, c399])
def test_extra_source_completes_R2(mod):
    """The extra vector x0 = n_(1)(y_a (0) y_b) of R_2: at p0 it raises the rank of R_2 in the torus-neutral block of weight 2 by one,
    to the complement of W_2 there; no other block of weight 2 is short (light)."""
    rec = _run(mod, "extra_source")
    mod.check_extra_source(rec)
    assert rec["rank_R2_block_with"] == rec["rank_R2_block_without"] + 1 and not rec["other_short_blocks"]


@pytest.mark.slow
@pytest.mark.parametrize("mod", [c163, c399])
def test_bound_smoke(mod):
    """The bound at w_max = 3 (engine cjobs): the same norm entries as the record on its transitions."""
    if not _has_bound(mod):
        pytest.skip("the bound record is not shipped yet")
    _run(mod, "bound", "smoke")


def test_certificate_extra_records():
    """The records of the added ideals pass their checks (a placeholder before the ideal runs)."""
    for mod in (c163, c399):
        st = mod.STAGES["certificate_extra"]
        st.check(st.shipped())


def _has_bound(mod):
    return os.path.exists(os.path.join(stage.RECORDS, str(mod.CANDIDATE), "bound.json"))


@pytest.mark.parametrize("mod", [c163, c399])
def test_bound_records(mod):
    if not _has_bound(mod):
        pytest.skip("the bound record is not shipped yet (run of the stage bound pending)")
    """The bound records (computed in this repository): the check recomputes B from the norm entries, the sources exactly; tampered
    entries are refused; B is below the stated value."""
    st = mod.STAGES["bound"]
    rec = st.shipped()
    st.check(rec)
    assert rec["log10_B"] < mod.BOUND_STATED
    with pytest.raises(AssertionError):
        st.check(_tamper("bound", rec))
    from voaclass.exotic import certificate
    bad = copy.deepcopy(rec)                     # the largest raising table into weight 5 deleted, B restated: refused
    top = [e for e in bad["entries"] if e["kt"] == 5 and e["kt"] > e["k"]]
    bad["entries"].remove(max(top, key=lambda e: e["colsum"] * e["delta"]))
    bad["log10_B"] = certificate.bound_from_norms(bad["meta"], bad["entries"], bad["sources"], mod.construction().G, 5)["log10_B"]
    with pytest.raises(AssertionError):
        st.check(bad)


# ---------------------------------------------------------------- the genus of the ambient lattices (Section "The ambient lattice")
@pytest.mark.parametrize("mod, det, order", [(c163, 5, 5806080), (c399, 9, 645120)])
def test_genus_one_class(mod, det, order):
    """B08-00283 (No. 163) and B12-00281 (No. 399): the discriminant form is the only one with its values, the 2-neighbours give
    no other class, |O(Lambda)| = 5806080 (2 |W(E7)|), resp. 645120 (2 |W(D7)|), and the mass of the genus equals 1/|O(Lambda)|."""
    from voaclass.exotic import glued
    ge = _run(mod, "genus")
    assert ge["det"] == det and ge["rank"] == 8 and ge["forms_with_these_values"] == 1 and ge["neighbour_prime"] == 2
    assert ge["classes"] == 1 and ge["orders"] == [order] and ge["sum_inverse_orders"] == str(F(1, order))
    assert ge["mass_contains_sum"] and ge["complete"] and glued.check_genus(ge, mod.GENUS_ORDER)
    assert not glued.check_genus(ge, order + 1) and not glued.check_genus(dict(ge, classes=2), order)
