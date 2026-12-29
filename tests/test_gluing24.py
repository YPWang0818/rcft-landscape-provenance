"""The exclusion with holomorphic hosts of central charge 24 (the datum B10-00303, c = 48/17: the vector that stage A drops is excluded, the three candidates are reproduced)."""
import itertools
import json
from fractions import Fraction

import pytest

from voaclass import affine, data, gluing24
from voaclass.gluing24 import fermions, schellekens, so16

W8 = so16.orthogonal((0, 0, 0, 0, 0, 0, 0, 1))
W7 = so16.orthogonal((0, 0, 0, 0, 0, 0, 1, 0))


@pytest.fixture(scope="module")
def fock():
    return fermions.Fock(3)


def test_schellekens_list():
    assert len(schellekens.SCHELLEKENS_LIST) == 71 and len(set(schellekens.SCHELLEKENS_LIST)) == 71
    dims = set()
    for alg in schellekens.SCHELLEKENS_LIST:
        dim, c, ratios = schellekens.algebra_data(alg)
        dims.add(dim)
        if alg:
            assert c == 24
        if ratios:
            assert ratios == {Fraction(dim - 24, 24)}
    assert len(dims) == 30 and min(dims) == 0 and max(dims) == 1128


def test_hosts_with_so16_of_index_three():
    hosts = schellekens.hosts_with_so16(3)
    assert hosts == {"D8,1^3": [(1, 1, 1)], "E8,2 B8,1": [(1, 1)], "A15,1 D9,1": [(1, 1)], "E8,1^3": [(1, 1, 1)],
                     "D16,1 E8,1": [(2, 1)], "D24,1": [(3,)]}
    assert schellekens.so16_copies(("A", 15, 1)) == (2, 1) and schellekens.so16_copies(("E", 8, 2)) == (2, 1)
    assert schellekens.so16_copies(("E", 7, 1)) == (0, 0) and schellekens.so16_copies(("C", 10, 1)) == (0, 0)
    # index 1 and 2: so(16) in a factor D_n / B_n / E8 at level 1, or two such, or A15,1, or one at level 2
    assert "D10,1 E7,1^2" in schellekens.hosts_with_so16(1) and "D8,2 B4,1^2" in schellekens.hosts_with_so16(2)


def test_glue_codes(fock):
    expected = {"D24,1": 1128, "D16,1 E8,1": 744, "D8,1^3": 360, "E8,1^3": 744}
    for name in fermions.HOSTS:
        code = fermions.glue_code(name)
        assert fermions.check_code(code)
        for twist in itertools.product((0, 1), repeat=3):
            assert fermions.Host(name, twist, fock).dimensions() == [1, expected[name], 196884, 21493760]
    assert not fermions.check_code(fermions.glue_code("E8,1^3")[:7] + (("V", "O", "O"),))
    assert ("S", "S", "S") in fermions.glue_code("D24,1") and ("V", "V", "O") in fermions.glue_code("D24,1")
    assert ("C", "C", "O") in fermions.glue_code("D8,1^3")


def test_weight_multiplicities_by_hand(fock):
    # H_1 of D24+ = the 1128 bilinears of 48 fermions (three complex fermions per coordinate and their conjugates)
    d24 = fermions.Host("D24,1", fock=fock)
    assert d24.mult((0,) * 8, 1) == 72                      # psi_i^(b) psibar_i^(b')
    assert d24.mult((2, 2, 0, 0, 0, 0, 0, 0), 1) == 9       # psi_1^(b) psi_2^(b')
    assert d24.mult((4, 0, 0, 0, 0, 0, 0, 0), 1) == 3       # psi_1^(b) psi_1^(b'), b < b'
    assert d24.mult(W8, 1) == 0 and d24.mult(tuple(3 * x for x in W8), 3) == 1
    d8 = fermions.Host("D8,1^3", fock=fock)
    assert d8.mult((0,) * 8, 1) == 24 and d8.mult((2, 2, 0, 0, 0, 0, 0, 0), 1) == 3 and d8.mult((4,) + (0,) * 7, 1) == 0
    e8 = fermions.Host("E8,1^3", fock=fock)
    assert e8.mult((0,) * 8, 1) == 24 and e8.mult(W8, 1) == 3 and e8.mult(W7, 1) == 0
    assert fermions.Host("E8,1^3", (0, 0, 1), fock).mult(W7, 1) == 1
    # the vacuum
    assert all(fermions.Host(n, fock=fock).mult((0,) * 8, 0) == 1 for n in fermions.HOSTS)


def test_coordinate_series():
    ns = fermions.coordinate_series(0, 24)
    assert ns[(0, 0)] == 1 and ns[(2, 4)] == 1 and ns[(-2, 4)] == 1 and ns[(0, 8)] == 1 and ns[(0, 16)] == 2
    r = fermions.coordinate_series(3, 24)
    assert r[(1, 1)] == 1 and r[(-1, 1)] == -1 and r[(3, 9)] == -1
    # sixteen fermions: the spinor sector starts with the 256 = 128 + 128 weights at grade 1
    assert sum(c for (m, g), c in fermions.coordinate_series(2, 8).items() if g == 1) ** 8 == 256
    emin = fermions.minimal_grades(24)
    # charge 1: two Ramond blocks (1/2 + 1/2) at q^(2/8); charge 3: three Neveu-Schwarz blocks at q^(3/2)
    assert emin[0] == 0 and emin[2] == 2 and emin[6] == 12 and emin[1] == 1 and emin[3] == 3


def test_partner_modules():
    mods = so16.partner_modules()
    assert len(mods) == 10 and so16.partner_central_charge() == Fraction(360, 17)
    spins = [Fraction(s) for s in data.datum("B10-00303")["spins"]]
    assert sorted(m["h_min"] % 1 for m in mods) == sorted((-s) % 1 for s in spins)
    assert gluing24.partner_pairing() == [[((0, 0, 0, 0, 0, 0, 0, 1), 1), ((0, 0, 0, 0, 0, 0, 0, 2), 2)],
                                          [((0, 0, 0, 0, 0, 0, 2, 0), 2), ((2, 0, 0, 0, 0, 0, 0, 1), 2)]]
    assert mods[0]["weights"] == ((0,) * 8, (0,) * 7 + (3,)) and mods[0]["h"] == (0, 3)


def test_orthogonal_coordinates_and_dimension():
    rd = affine.root_data("D", 8)
    assert W8 == (1,) * 8 and W7 == (1,) * 7 + (-1,) and so16.mirror(W8) == W7
    for lab in [(0,) * 8, (1, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0, 3), (0, 1, 0, 0, 0, 0, 1, 1), (2, 0, 0, 1, 0, 0, 0, 1)]:
        lam2 = so16.orthogonal(lab)
        assert so16.dynkin(lam2) == lab
        assert so16.dimension(lam2) == affine.weyl_dimension(rd, lab)
        # |lambda|^2 in the two coordinate systems
        w = rd.weight(lab)
        assert rd.inner(w, w) == Fraction(sum(x * x for x in lam2), 4)


def test_weight_bound():
    J = tuple(3 * x for x in W8)
    res = so16.weight_bound([J, so16.mirror(J)], grade=3)
    assert res["holds"] and res["E8,2 B8,1"] == Fraction(7, 2) and res["A15,1 D9,1"] == Fraction(13, 4)
    e8b8 = so16.grade_bound_e8_b8(J)
    assert sorted(e8b8.values()) == [Fraction(7, 2), Fraction(9, 2), 5] and all(isinstance(v, Fraction) for v in e8b8.values())
    a15d9 = so16.grade_bound_a15_d9(J)
    assert len(a15d9) == 12                                  # the pairs of classes of integral conformal weight
    assert a15d9[(8, (0,) * 9)] is None and a15d9[(6, (0,) * 8 + (1,))] == Fraction(13, 4)
    assert sorted(v for v in a15d9.values() if v is not None) == [Fraction(13, 4)] * 4 + [Fraction(17, 4)] * 4
    # the bound is attained where it must be: the adjoint weight e_1 + e_2 at grade 1, the vacuum at grade 0
    assert min(so16.grade_bound_e8_b8((2, 2, 0, 0, 0, 0, 0, 0)).values()) <= 1
    assert min(v for v in so16.grade_bound_a15_d9((2, 2, 0, 0, 0, 0, 0, 0)).values() if v is not None) <= 1
    assert min(so16.grade_bound_e8_b8((0,) * 8).values()) == 0
    # a weight that does not need a high grade is not excluded
    assert not so16.weight_bound([(2, 2, 0, 0, 0, 0, 0, 0)], grade=3)["holds"]


def test_alternating_window():
    # the vacuum: only the identity of the affine Weyl group contributes at grade 0
    assert so16.alternating_window((0,) * 8, 0) == {((0,) * 8, 0): 1}
    # extremal weights: a single term
    for lam2, n in ((W8, 1), (tuple(2 * x for x in W7), 2), (tuple(3 * x for x in W8), 3)):
        assert so16.alternating_window(lam2, n) == {(tuple(sorted(lam2)), n): 1}
    # the adjoint at grade 1 sees the vacuum through the affine reflection
    win = so16.alternating_window((2, 2, 0, 0, 0, 0, 0, 0), 1)
    assert win[((0,) * 8, 0)] == -1


def test_affine_and_finite_counts(fock):
    adj = (2, 2, 0, 0, 0, 0, 0, 0)
    for name in fermions.HOSTS:
        host = fermions.Host(name, fock=fock)
        # the currents J_{-1}|0> are descendants of the vacuum: one adjoint less among the affine highest-weight vectors
        assert so16.highest_weight_vectors(host, adj, 1, affine_count=False) == so16.highest_weight_vectors(host, adj, 1) + 1
        # no invariant of so(16) at grade 1 is a descendant; the Sugawara vector is one at grade 2
        assert so16.highest_weight_vectors(host, (0,) * 8, 1, False) == so16.highest_weight_vectors(host, (0,) * 8, 1)
        assert so16.highest_weight_vectors(host, (0,) * 8, 2, False) > so16.highest_weight_vectors(host, (0,) * 8, 2)
        assert so16.highest_weight_vectors(host, (0,) * 8, 0) == 1
        # the weights of the argument: finite and affine counts agree
        for lam, n in itertools.chain(*gluing24.partner_pairing(), [((0,) * 7 + (3,), 3)]):
            for lam2 in (so16.orthogonal(lam), so16.mirror(so16.orthogonal(lam))):
                assert so16.highest_weight_vectors(host, lam2, n, False) == so16.highest_weight_vectors(host, lam2, n)
    d24 = fermions.Host("D24,1", fock=fock)
    assert so16.highest_weight_vectors(d24, adj, 1, False) == 6                 # Lambda^2(16) (x) Sym^2(C^3)
    assert so16.highest_weight_vectors(d24, (4,) + (0,) * 7, 1, False) == 3     # traceless Sym^2(16) (x) Lambda^2(C^3)
    assert so16.highest_weight_vectors(d24, (0,) * 8, 1) == 3                   # the centralizer so(3)
    assert so16.highest_weight_vectors(d24, (8,) + (0,) * 7, 3) == 0            # not integrable at level 3
    with pytest.raises(ValueError):
        so16.highest_weight_vectors(d24, (0, 2, 0, 0, 0, 0, 0, 0), 1)


def test_mirror_labelling_is_the_complementary_twist(fock):
    targets = [(so16.orthogonal(lam), n) for lam, n in itertools.chain(*gluing24.partner_pairing())]
    targets += [((0,) * 8, 1), (tuple(3 * x for x in W8), 3)]
    for name in fermions.HOSTS:
        for twist in itertools.product((0, 1), repeat=3):
            a = fermions.Host(name, twist, fock)
            b = fermions.Host(name, tuple(1 - t for t in twist), fock)
            for lam2, n in targets:
                assert so16.highest_weight_vectors(a, so16.mirror(lam2), n) == so16.highest_weight_vectors(b, lam2, n)


def test_embedding_table(fock):
    table = gluing24.embedding_table(fock)
    assert len(table) == 32
    with_current = [e for e in table if e["double_commutant_possible"]]
    assert all(e["J"] == 1 and e["consistent"] for e in with_current)
    assert {(e["host"], e["n_1"], e["a"], e["b"]) for e in with_current} == {
        ("D24,1", 3, 0, 0), ("D16,1 E8,1", 1, 1, 1), ("D8,1^3", 0, 0, 3), ("E8,1^3", 0, 3, 0)}
    assert sorted(e["host"] for e in with_current).count("D24,1") == 4      # every subalgebra of D24, one labelling each
    assert sorted(e["host"] for e in with_current).count("D16,1 E8,1") == 2
    assert sorted(e["host"] for e in with_current).count("D8,1^3") == 1
    assert sorted(e["host"] for e in with_current).count("E8,1^3") == 1
    # the twisted diagonals of E8^3 have spinor multiplicities 1 and 2 at grade 1 and no current
    twisted = [e for e in table if e["host"] == "E8,1^3" and e["twist"] != [0, 0, 0]]
    assert {e["rows"][0][0] for e in twisted} == {1, 2} and all(e["J"] == 0 for e in twisted)
    # dim V_1 = the dimension of the centralizer does not depend on the labelling
    assert {(e["host"], e["n_1"]) for e in table} == {("D24,1", 3), ("D16,1 E8,1", 1), ("D8,1^3", 0), ("E8,1^3", 0)}


def test_decomposition_check(fock):
    checks = gluing24.decomposition_check(fock)
    assert len(checks) == 16 and all(c["ok"] for c in checks)
    by = {(c["host"], tuple(c["twist"])): c for c in checks}
    assert by[("D24,1", (0, 0, 0))]["irreps"][0] == 3 and by[("D24,1", (0, 0, 0))]["primaries"][0] == 11
    assert by[("D8,1^3", (0, 0, 0))]["irreps"][0] == 1


def test_candidate_rows():
    assert gluing24.candidate_rows(data.candidate("B10-00303/0,1,2")) == ([3, 4], [1, 2], 0)
    assert gluing24.candidate_rows(data.candidate(310)) == ([3, 4], [3, 0], 0)
    assert gluing24.candidate_rows(data.candidate(312)) == ([3, 4], [0, 0], 3)
    with pytest.raises(ValueError):
        gluing24.candidate_rows(data.candidate(1))


@pytest.mark.parametrize("index", gluing24.DROPPED)
def test_verify_excluded(index):
    r = gluing24.verify(index)
    assert r["candidate"] == index and r["excluded"] is True and r["seconds"] < 60
    d = r["details"]
    assert d["n_1"] == 0 and d["rows"]["leading_coefficients"] == [1, 2] and d["rows"]["objects"] == [3, 4]
    assert d["weight_bound"]["holds"] and d["weight_bound"]["lowest_possible_grade"] == {"A15,1 D9,1": "13/4", "E8,2 B8,1": "7/2"}
    assert [(x["n_1"], x["a"], x["b"]) for x in d["realized"]] == [(0, 0, 3), (0, 3, 0), (1, 1, 1), (3, 0, 0)]
    assert d["matching_embeddings"] == [] and all(c["ok"] for c in d["decomposition_check"])
    json.dumps(r)                                              # the record is serializable


def test_verify_controls():
    # the other candidates of the datum have the numbers of a host: they are not excluded by this argument
    for index, host in ((310, {"D8,1^3", "E8,1^3"}), (311, {"D16,1 E8,1"}), (312, {"D24,1"})):
        r = gluing24.verify(index, check_decomposition=False)
        assert r["excluded"] is False
        assert {e["host"] for e in r["details"]["matching_embeddings"]} == host


def test_datum_determines_the_category():
    from voaclass.gluing24 import evenspin
    for key in evenspin.LEVELS:
        assert evenspin.fusion_check(key)["ok"], evenspin.fusion_check(key)


def test_dropped_vector_excluded_by_the_dimension_of_h1():
    from voaclass.gluing24 import evenspin
    out = evenspin.dimension_exclusion()
    assert out["dim_H1"] == [488, 616] and out["excluded"]
    # the same condition holds for the simple ideals of Schellekens' algebras: D24 at dimension 1128, h/k = 46
    assert ("D24", 1128, 46) in [a for a in evenspin.simple_algebras(1128) if Fraction(a[2] * 24, 1104).denominator == 1]
