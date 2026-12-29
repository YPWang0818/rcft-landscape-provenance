"""Tests of voaclass.moments: the second-moment, branching and fourth-moment tests on the weight-one currents, and the
exclusions of the candidates of this family."""
import json
from fractions import Fraction as F

import pytest

from voaclass import affine, data
from voaclass.vvmf import engine
from voaclass.moments import (CANDIDATES, branching, current_algebras, dimension, fourth, involutions, lp, second, series,
                              splitting, tables, verify)

needs_engine = pytest.mark.skipif(not engine.available(), reason="c-src/vvmf is not built (make -C c-src/vvmf)")


# ---------------------------------------------------------------------------
# exact kernels (no modular forms needed)
# ---------------------------------------------------------------------------

def test_series():
    assert series.eisenstein2(4) == [1, -24, -72, -96]
    assert series.eisenstein4(3) == [1, 240, 2160]
    assert series.minimal_series_index(F(1, 2)) == 3 and series.minimal_series_index(F(6, 7)) == 6
    assert series.minimal_series_index(F(7, 9)) is None and series.minimal_series_index(F(5, 18)) is None
    ising = dict(series.minimal_characters(3, 8))
    assert ising[F(0)] == (1, 0, 1, 1, 2, 2, 3, 3, 5)
    assert ising[F(1, 2)] == (1, 1, 1, 1, 2, 2, 3, 4, 5)
    assert ising[F(1, 16)] == (1, 1, 1, 2, 2, 3, 4, 5, 6)
    # the D-type extension of M(7,6): L(6/7,0) + L(6/7,5) is the vacuum character of the tricritical 3-state Potts VOA
    m76 = dict(series.minimal_characters(6, 8))
    assert len(m76) == 15 and F(5) in m76 and m76[F(0)][:5] == (1, 0, 1, 1, 2)


def test_exact_lp_infeasible_and_bound():
    # x <= 0 and x >= 1/3
    A, b = [[1], [-1]], [0, F(-1, 3)]
    r = lp.exact_lp([0], A, b)
    assert r["status"] == "infeasible"
    assert lp.verify_farkas(A, b, r["certificate"][0])
    assert not lp.verify_farkas(A, [1, F(-1, 3)], r["certificate"][0])           # feasible system: the same vector proves nothing
    # min x + y on x >= 3/7, y >= 2/7, with the equation x - y = 1/7
    A, b = [[-1, 0], [0, -1]], [F(-3, 7), F(-2, 7)]
    r = lp.exact_lp([1, 1], A, b, [[1, -1]], [F(1, 7)])
    assert r["status"] == "bounded" and r["lower"] == F(5, 7)
    assert lp.exact_range([1, 0], [[1, 0], [-1, 0], [0, 1], [0, -1]], [2, 1, 1, 1], (-10, 10)) == (-1, 2)
    assert lp.solve_affine([([1, 1], 2), ([1, -1], 0)], 2) == ([1, 1], [])
    assert lp.solve_affine([([1, 1], 2), ([2, 2], 5)], 2) is None


def test_second_moment_infeasible_certificate():
    # one row, one form f = 1 + 0 q: T_00 = alpha + 1 = 0 forces alpha = -1, then T_01 = (E_2 chi)_1 = 1 - 24 < 0
    basis, rows, h = [[[F(1), F(0)]]], [[1, 1]], [F(0)]
    res = second.feasible(basis, rows, h, 2)
    assert res["feasible"] is False
    A, b = res["system"]
    assert lp.verify_farkas(A, b, res["certificate"])
    assert second.current_algebras(basis, rows, h, 4, 2)["algebras"] == []


def test_sl2_moments_against_enumeration():
    for d in range(0, 11):
        pairs = fourth.brute_force_pairs(d)
        m2s = {x for x, _ in pairs}
        top = d * (d * d - 1) // 3
        assert {t for t in range(0, top + 3) if second.sl2_moment_ok(t, d)} == m2s
        for m2 in range(0, top + 3):
            assert bool(fourth.pair_status(m2, None, d)) == (m2 in m2s)
        if d <= 8:
            hi = max((y for _, y in pairs), default=0)
            for m2 in sorted(m2s):
                for m4 in range(m2 % 24, hi + 25, 24):
                    assert fourth.pair_status(m2, m4, d) == ((m2, m4) in pairs), (d, m2, m4)
    # the bound on the spins
    assert fourth.pair_status(8, None, 3) is True and fourth.pair_status(8, None, 3, s_max=1) is False
    assert fourth.spin_bound(8, 2) == 8 and fourth.spin_bound(8, 2, d=5) == 4 and fourth.spin_bound(1, F(1, 4)) == 1 and fourth.spin_bound(1, 1) == 2
    assert (fourth.p2(2), fourth.p4(2), fourth.p2(1), fourth.p4(1)) == (8, 32, 2, 2)


def test_affine_sl2_grades():
    for k in (1, 2, 5, 8):
        for lam in range(k + 1):
            grades, h = fourth.sl2_module_moments(k, lam, 9)
            assert [g[0] for g in grades] == affine.wzw_qseries("A", 1, (lam,), k, 8)
            assert h == affine.conformal_weight(affine.root_data("A", 1), (lam,), k)
            assert grades[0] == (lam + 1, fourth.p2(lam), fourth.p4(lam))
    # a row of L(k, lam) branches into itself; one state less does not
    k, lam, n = 3, 2, 8
    grades, h = fourth.sl2_module_moments(k, lam, n)
    assert fourth.row_branching([g for g in grades], h, k) is True
    bad = [g for g in grades]
    bad[3] = (bad[3][0] - 1, bad[3][1], bad[3][2])
    assert fourth.row_branching(bad, h, k) is False


def test_level_one_branching_of_a_product():
    # L_sl2(1, l) (x) L_G2(1, mu): the branching returns the characters of G2 at level 1
    n = 10
    rd = affine.root_data("G2")
    g2 = {affine.conformal_weight(rd, lab, 1): affine.wzw_qseries("G2", None, lab, 1, n) for lab in affine.level_weights(rd, 1)}
    rows, moms, hs, expect = [], [], [], []
    for l in (0, 1):
        grades, h = fourth.sl2_module_moments(1, l, n + 1)
        for hc, ch in sorted(g2.items()):
            rows.append(series.mul([g[0] for g in grades], ch, n))
            moms.append(series.mul([g[1] for g in grades], ch, n))
            hs.append(h + hc)
            expect.append((l, hc, ch))
    b = second.level_one_branching(rows, moms, hs)
    for (b0, b1), (l, hc, ch), h in zip(b, expect, hs):
        got, other = (b0, b1) if l == 0 else (b1, b0)
        assert other == {}
        top = h + n - (0 if l == 0 else F(1, 4))
        assert got == {hc + i: ch[i] for i in range(len(ch)) if ch[i] and hc + i <= top}
    # a second moment that belongs to no branching
    moms[0][1] += 1
    assert "bad" in second.level_one_branching(rows, moms, hs)


def test_branching_certificates():
    # blocks q^n / phi(q)^2, one per level: the row 1 + q + 5 q^2 needs the multiplicity -1 at level 1
    N = 5
    fock = series.inv_phi_power(2, N)
    blocks = [(n, n, series.shifted(fock, n, N), n == 0) for n in range(N + 1)]
    row = [1, 1, 5, 10, 20, 36]
    y = branching.branching_certificate(row, blocks)
    assert y is not None and branching.verify_branching_certificate(row, blocks, y)
    good = [a + 2 * b for a, b in zip(fock, series.shifted(fock, 2, N))]
    assert branching.branching_certificate(good, blocks) is None
    assert branching.branching_test(good, blocks) == "ok"
    assert not branching.verify_branching_certificate(good, blocks, y)
    # central charges and ranks
    assert branching.sugawara(["A1,8", "A1,8", "u(1)^1"]) == F(29, 5) and branching.algebra_rank(["B3,1", "u(1)^3"]) == 6
    assert branching.commutant_kind(F(7, 9)) is None and branching.commutant_kind(F(6, 7)) == ("minimal", 6)
    assert branching.lattice_rank_excludes(["u(1)^7"], 7, pointed=False)
    assert not branching.lattice_rank_excludes(["u(1)^7"], 7, pointed=True)
    assert not branching.lattice_rank_excludes(["u(1)^7"], F(70, 9), pointed=False)


def test_branching_of_affine_characters():
    # E7 at level 1 (c = 7): its characters branch under E7 and under its conformal subalgebras at level 1
    rd = affine.root_data("E7")
    mods = sorted((affine.conformal_weight(rd, lab, 1), affine.wzw_qseries("E7", None, lab, 1, 11)) for lab in affine.level_weights(rd, 1))
    h_rows, rows = [h % 1 for h, _ in mods], [([0] * int(h) + s)[:12] for h, s in mods]
    for alg in (["E7,1"], ["A7,1"], ["D6,1", "A1,1"], ["E6,1", "u(1)^1"], ["A1,1"] * 7):
        res = branching.branch_algebra(7, h_rows, rows, alg)
        assert res["status"] == "ok" and res["c_prime"] == "0"
    assert branching.branch_algebra(7, h_rows, rows, ["G2,1", "F4,1"])["reason"] == "central-charge"          # c' = -1
    res = branching.branch_algebra(7, h_rows, rows, ["E6,1", "A1,1"])            # c' = 0, but not a subalgebra of E7
    assert res["status"] == "excluded" and res["reason"] == "branching" and res["certificate"]
    # the vacuum test: so(16) at level 1 has more states at weight 1 than E7
    assert branching.branch_algebra(8, h_rows, rows, ["D8,1"])["reason"] == "vacuum"


def test_involutions():
    assert involutions.inner_involution_dimensions("G2") == {6: 3, 14: 1}
    assert set(involutions.inner_involution_dimensions("D", 4)) == {12, 16, 28}
    so8 = involutions.orthogonal_involution_dimensions(8)
    assert sorted(so8) == [12, 13, 16, 21, 28] and "u(4)" in so8[16] and "so(3) + so(5)" in so8[13]
    assert set(involutions.inner_involution_dimensions("D", 4)) <= set(so8)
    assert sorted(involutions.orthogonal_involution_dimensions(7)) == [9, 11, 15, 21]
    assert set(involutions.inner_involution_dimensions("B", 3)) == {9, 11, 15, 21}          # so(7): all automorphisms inner
    assert involutions.root_sl2_centralizer("A", 4) == {"dim": 9, "rank": 3, "roots": 6}     # sl3 + u(1) in sl5
    assert involutions.root_sl2_centralizer("C", 3)["dim"] == 10                             # so(5) = sp(4) in sp(6)
    assert involutions.root_sl2_centralizer("G2")["dim"] == 3


def test_global_dimensions():
    from flint import arb
    ising, = dimension.virasoro_extensions(3)                        # h_{2,1} = 1/2: no extension
    assert ising["D2"].overlaps(arb(4)) and ising["modules"] == 3 and ising["max_currents"] == 2
    a, d = dimension.virasoro_extensions(6)                          # c = 6/7 and its extension by the field of weight 5
    assert abs(float(a["D2"].mid()) - 111.5507633) < 1e-6 and (a["modules"], a["max_currents"]) == (15, 2)
    assert abs(float(d["D2"].mid()) - 27.8876908) < 1e-6 and (d["modules"], d["max_currents"]) == (9, 3)
    assert dimension.contains_no_integer(arb(17) / 2) and not dimension.contains_no_integer(arb(2).sqrt() ** 2)
    # the Fibonacci-type datum of (F4)_1: D^2 = 1 + phi^2
    D2 = dimension.datum_global_dimension(data.datum("B02-00000"))
    assert abs(float(D2.mid()) - 3.6180339887) < 1e-9
    assert dimension.lattice_determinants(data.datum("B02-00000"), F(26, 5), 1) is None      # c - 1 > 1


def test_tables_and_pointedness():
    tab = tables.table(196)
    assert tab["n1"] == 7 and tab["c"] == 7 and len(tab["rows"]) == 9
    assert tab["rows"][1][:3] == [0, 84, 812] and tab["h_rows"][1] == F(1, 4)        # lowest weight 5/4: one leading zero
    assert not tables.is_pointed(tab["datum"])
    su3 = next(c for c in data.candidates() if c["known_theory"] == "SU(3)_1")
    assert tables.is_pointed(data.datum(su3["atlas_id"]))
    assert len(tables.table(su3["index"])["rows"]) == 2                              # the two conjugate modules share a row


# ---------------------------------------------------------------------------
# validation on known theories
# ---------------------------------------------------------------------------

KNOWN = {"(F4)_1": "F4,1", "(G2)_1": "G2,1", "(E7)_1": "E7,1", "(E6)_1": "E6,1", "SU(2)_2": "A1,2", "SU(2)_5": "A1,5",
         "(G2)_2": "G2,2", "SU(3)_2": "A2,2", "Sp(6)_1": "C3,1", "SO(8)_1": "D4,1", "SO(7)_1": "B3,1"}


@needs_engine
@pytest.mark.parametrize("theory", sorted(KNOWN))
def test_known_affine_algebra_is_returned(theory):
    cand = next(c for c in data.candidates() if c["known_theory"] == theory)
    res = current_algebras(cand["index"])
    assert res["applies"] and res["feasible"] and not res["excluded"]
    assert res["second_moment"] == [[KNOWN[theory]]]
    assert res["algebras"] == [[KNOWN[theory]]]
    assert res["branching"][0]["status"] == "ok" and res["branching"][0]["c_prime"] == "0"


@needs_engine
@pytest.mark.parametrize("theory", ["SU(2)_2", "SU(3)_2", "(G2)_2", "SU(2)_5"])
def test_fourth_moment_passes_known(theory):
    cand = next(c for c in data.candidates() if c["known_theory"] == theory)
    tab = tables.table(cand["index"])
    assert tables.check_forms(tab, weights=(2, 4)) == {"ok": True, "failed": []}
    w2, w4 = tables.forms(tab["atlas_id"], tab["c"], 2), tables.forms(tab["atlas_id"], tab["c"], 4)
    res, = fourth.fourth_moment_test(tables.basis(w2), tables.basis(w4), tab["rows"], tab["h_rows"], [[KNOWN[theory]]], 10)
    assert res["status"] == "ok"


@needs_engine
def test_forms_checks_reject_a_wrong_vector():
    tab = dict(tables.table(1))
    rows = [list(r) for r in tab["rows"]]
    rows[1][2] += 1
    tab["rows"] = rows
    assert not tables.check_forms(tab)["ok"]


@needs_engine
@pytest.mark.parametrize("theory,factor,algebra", [("SU(2)_1 x (G2)_1", "(G2)_1", "G2,1"), ("SU(2)_1 x (E7)_1", "(E7)_1", "E7,1"),
                                                   ("SU(2)_1 x SU(2)_12 D", "SU(2)_12 D", "A1,12")])
def test_tensor_splitting_of_known_products(theory, factor, algebra):
    cand = next(c for c in data.candidates() if c["known_theory"] == theory)
    fac = next(c for c in data.candidates() if c["known_theory"] == factor)
    res = splitting.tensor_split(cand["index"])
    assert res["split"] and res["unique_moments"] and res["consistent"] and not res["excluded"]
    assert res["factor_datum"] == fac["atlas_id"] and res["c_factor"] == fac["c"]
    assert all(t["algebras"] == [[algebra]] for t in res["tests"])
    got = sorted((F(w), tuple(ch)) for w, ch in res["characters"].values())
    n = len(got[0][1])
    assert got == sorted((F(h), tuple(ch[:n])) for h, ch in zip(fac["h"], fac["characters"]))


# ---------------------------------------------------------------------------
# the exclusions
# ---------------------------------------------------------------------------

def _removed(res):
    return {a["algebra"]: a["removed_by"] for a in res["details"]["algebras"]}


@needs_engine
def test_candidate_197_lattice_rank():
    res = verify(196)
    assert res["excluded"] and res["argument"] == "current algebras"
    d = res["details"]
    assert d["second_moment"]["t1"] == ["0", "0"] and d["second_moment"]["abelian"]
    assert _removed(res) == {"u(1)^7": "lattice rank"} and d["left"] == []
    deep = d["algebras"][0]["deeper_branching"]              # independent: chi_0 phi^7 has a negative coefficient at q^17
    assert deep["status"] == "excluded" and deep["row"] == 0
    json.dumps(res)


@needs_engine
@pytest.mark.parametrize("index,expected", [
    (393, {"u(1)^7": "branching", "A1,8 + u(1)^4": "fourth moment", "A1,8 + A1,8 + u(1)^1": "fourth moment"}),
    (395, {"A1,6 + A1,6 + u(1)^3": "branching", "A1,6 + A1,6 + A1,6": "fourth moment", "A1,6 + A1,6 + A1,8": "branching",
           "A1,6 + A1,8 + u(1)^3": "branching", "A1,6 + A1,8 + A1,8": "branching", "A1,8 + A1,8 + A1,8": "branching",
           "A2,5 + u(1)^1": "fourth moment", "A2,10 + u(1)^1": "branching"}),
    ("B12-00200/3,0,0", {"A2,3 + u(1)^2": "second moment", "A2,5 + u(1)^2": "branching", "B2,3": "second moment", "B2,5": "fourth moment",
           "B2,10": "branching"}),
    ("B12-00200/4,0,0", {"A2,3 + u(1)^3": "branching", "B2,3 + u(1)^1": "second moment"})])
def test_candidates_on_the_rank_12_datum(index, expected):
    res = verify(index)
    assert res["excluded"] and res["argument"] == "current algebras"
    assert _removed(res) == expected and res["details"]["left"] == []
    for a in res["details"]["algebras"]:
        if a["removed_by"] == "branching":                   # here always the central charge of the commutant
            assert a["detail"].startswith("central-charge") and branching.commutant_kind(F(a["c_prime"])) is None
        else:
            ev = a["evidence"]
            assert ev["t4_undecided" if a["removed_by"] == "fourth moment" else "t2_solutions"] == 0
    json.dumps(res)


@needs_engine
@pytest.mark.parametrize("index,algebra,reason", [
    ("B09-00082/3,4", "G2,4", "top"), ("B09-00272/1", "C3,1 + u(1)^1", "central-charge"), ("B12-00057/1,1,1", "C3,1 + u(1)^2", "vacuum"),
    ("B12-00061/0,0,3", "A1,5 + A1,5 + A1,5 + u(1)^1", "central-charge"), ("B12-00084/1", "u(1)^4", "central-charge"),
    ("B12-00200/0,0,1", "A3,1 + u(1)^4", "central-charge"), ("B12-01183/1,2,0,0", "B5,1", "branching")])
def test_candidates_removed_by_the_branching_test(index, algebra, reason):
    # the seven candidates of stage A that the branching test (which stage A does not run) excludes: the second-moment test
    # leaves one algebra, and the branching test removes it
    res = verify(index)
    assert res["excluded"] and res["argument"] == "branching"
    assert _removed(res) == {algebra: "branching"} and res["details"]["left"] == []
    (a,) = res["details"]["algebras"]
    assert a["detail"].startswith(reason)
    if reason == "branching":                                # a row with an exact Farkas certificate
        assert a["certificate"] and a["row"] == 1
    json.dumps(res)
    assert all(CANDIDATES[i] == "branching" for i in ("B09-00082/3,4", "B09-00272/1", "B12-00057/1,1,1", "B12-00061/0,0,3", "B12-00084/1", "B12-00200/0,0,1", "B12-01183/1,2,0,0"))


@needs_engine
def test_candidate_460_tensor_splitting():
    res = verify("B12-00547/1,2,0")
    assert res["excluded"] and res["argument"] == "tensor splitting"
    d = res["details"]
    assert d["left"] == ["A1,1 + A1,1"]
    sp = d["splitting"]
    assert sp["split"] and sp["unique_moments"] and sp["consistent"]
    assert sp["factor_datum"] == "B06-00001" and sp["c_factor"] == "8/3" and sp["n1_factor"] == 3
    assert sp["characters"]["0"][1][:5] == [1, 3, 9, 22, 68]
    assert len(sp["tests"]) == 6 and all(t["excluded"] and t["algebras"] == [] and t["t1"] == ["3", "3"] for t in sp["tests"])
    json.dumps(res)


@needs_engine
def test_candidate_503_global_dimension():
    res = verify(489)
    assert res["excluded"] and res["argument"] == "global dimension"
    d = res["details"]
    assert d["left"] == ["u(1)^2"] and d["algebras"][0]["c_prime"] == "6/7"
    gd = d["global_dimension"]
    assert gd["m"] == 6 and gd["D2_V"].startswith("940.0874417")
    assert [round(float(c["det_L"]), 2) for c in gd["cases"]] == [8.43, 33.71, 33.71, 134.84, 303.39]
    assert all(not c["integer_possible"] and c["radius"] < 1e-30 for c in gd["cases"])
    json.dumps(res)


@needs_engine
def test_candidate_379_semion_orbifold_inputs():
    res = verify(373)
    assert res["excluded"] and res["argument"] == "semion orbifold"
    d = res["details"]
    assert _removed(res) == {"B3,1 + u(1)^3": "branching", "A4,1": None} and d["left"] == ["A4,1"]
    b3 = d["algebras"][0]
    assert b3["c_prime"] == "1/2" and b3["certificate"]
    so = d["semion_orbifold"]
    assert so["root_sl2_centralizer"]["dim"] == 9 and so["factor_datum"] == "B06-00157"
    assert {(c["n_1"], tuple(c["algebras"])) for c in so["factor_candidates"]} == {(14, ("G2,3",)), (28, ("D4,1",))}
    assert so["fixed_dimensions"] == [6, 12, 13, 14, 16, 21, 28]
    json.dumps(res)


@needs_engine
def test_branching_certificate_of_379_is_exact():
    tab = tables.table(373)
    res = branching.branch_algebra(tab["c"], tab["h_rows"], tab["rows"], ["B3,1", "u(1)^3"])
    assert res["status"] == "excluded" and res["reason"] == "branching"
    factors, n_u1 = branching.parse_algebra(["B3,1", "u(1)^3"])
    N = len(tab["rows"][0]) - 1
    prepared = branching.prepare_blocks(branching.affine_modules(factors, N), ("minimal", 3), n_u1, N)
    blocks = branching.blocks_of_row(prepared, tab["h_rows"][res["row"]], N, ("minimal", 3), n_u1, is_vacuum=False)
    assert branching.verify_branching_certificate(tab["rows"][res["row"]], blocks, [F(v) for v in res["certificate"]])


@needs_engine
def test_family_list_and_command_line(capsys):
    assert set(CANDIDATES) == {196, 373, 393, 395, 489, "B09-00082/3,4", "B09-00272/1", "B12-00057/1,1,1", "B12-00061/0,0,3",
                               "B12-00084/1", "B12-00200/3,0,0", "B12-00200/4,0,0", "B12-00200/0,0,1", "B12-00547/1,2,0",
                               "B12-01183/1,2,0,0"}
    from voaclass.moments.__main__ import main
    main(["B12-00200/4,0,0"])
    out = capsys.readouterr().out
    assert out.startswith("vector B12-00200/4,0,0") and "excluded=True" in out
