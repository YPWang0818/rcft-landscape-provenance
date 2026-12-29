"""Group R of the classification (voaclass.classify.reduction): the character tools (free fermions, condensation, the
commutant of fermions), the Lie-theoretic enumerations, the arguments for all 35 candidates, negative controls, and (slow)
the full classification against data/classifications.json."""
from fractions import Fraction as F

import pytest

from voaclass import classify, data
from voaclass.classify import TARGET
from voaclass.classify import reduction as R
from voaclass.standard import blocks


# --- characters ---------------------------------------------------------------

@pytest.mark.parametrize("n,key,labels", [(2, "U1(4)", [0, 2, 1, 3]), (3, "A1,2", [(0,), (2,), (1,)]),
                                          (5, "B2,1", [(0, 0), (1, 0), (0, 1)])])
def test_fermion_characters_against_blocks(n, key, labels):
    """F_n from free fermions equals so(n) at level one built by the blocks (lattice sums, Kac-Peterson)."""
    Fn = R.fermion_cat(n)
    b = blocks.block(key)
    for x, lab in enumerate(labels):
        assert Fn.h[x] == b.h(lab) and Fn.series[x] == b.series(lab, R.N_LEVELS)


def test_condensation_counts_fixed_points_twice():
    """Ising x Ising condensed by (psi, psi): the fixed point (sigma, sigma) gives two modules (the U1(4) of F_2)."""
    Fn = R.fermion_cat(1)
    W, order = R.condense(R.product(Fn, Fn), [("v", "v")])
    F2 = R.fermion_cat(2)
    assert order == 2 and R.same_rows(W, F2)


def test_ascent_and_commutant_of_fermions():
    """No. 231 with F_5 gives the rows of No. 420, whose only weight-1/2 current returns the vacuum row of No. 231."""
    V, T = R.candidate_cat(231), R.candidate_cat(420)
    assert R.same_rows(R.ascent(V, 1, 5), T)
    chis = [J for J in T.currents if J and T.h[J] == F(1, 2)]
    assert [J for J in chis if R.commutant_vacuum(T, J, 5) == V.series[0]] == chis == [1]


def test_symmetry_of_594():
    ok, detail = R.symmetry(577, [1, 2, 3])
    assert ok, detail


# --- Lie theory -----------------------------------------------------------------

@pytest.mark.parametrize("factor,m,dims", [
    ("G2,1", 2, [14, 6]), ("F4,1", 2, [52, 36, 24]), ("C3,1", 2, [21, 13, 9]), ("A2,1", 2, [8, 4, 3]),
    ("D4,1", 2, [28, 16, 12, 21, 13]), ("D4,1", 3, [28, 16, 10, 10, 14, 8]), ("A1,8", 2, [3, 1])])
def test_automorphism_classes_of_simple_algebras(factor, m, dims):
    """Inner classes by Kac coordinates and outer ones from Cartan's list (fixed dimensions)."""
    assert sorted(c["dim"] for c in R.factor_classes(factor, m)) == sorted(dims)


def test_inverse_kac_coordinates():
    for s in [(0, 0, 0, 1, 2), (0, 0, 1, 0, 1), (0, 1, 0, 1, 1)]:
        t = R._inverse_kac("D", 4, s, 3)
        rd, marks, _ = R._extended("D", 4)
        assert sum(a * x for a, x in zip(marks, t)) == 3
        assert R._kac_fixed_dim(rd, t, 3) == R._kac_fixed_dim(rd, s, 3)


def test_level_one_sl2():
    assert R.level_one_sl2(["G2,1", "A1,9"]) == [{"factor": "G2,1", "ideal": False, "centralizer": (6, 2)}]
    assert R.level_one_sl2(["A1,2", "C3,1"])[0]["centralizer"] == (13, 3)
    assert R.level_one_sl2(["A1,1", "A1,3"])[0]["ideal"]


# --- the 33 arguments (without the classification of the targets) ------------------------------------------------

def _check(index):
    kind = R.REDUCTIONS[index]
    return R.ARGUMENTS[kind](index, TARGET[index])


def test_registry_matches_the_data():
    rec = {e["index"]: e for e in data._load("classifications.json")["classifications"] if e["method"] == "R"}
    assert set(rec) == set(R.REDUCTIONS)
    assert all(rec[i].get("reduces_to") == TARGET.get(i) for i in rec)


@pytest.mark.parametrize("index", sorted(i for i, k in R.REDUCTIONS.items() if k != "semion_c"))
def test_argument_holds(index):
    res = _check(index)
    assert res["ok"] and res["classes"] == 1, res.get("why")


@pytest.mark.parametrize("index", [285, 372, 374, 459])
def test_argument_with_admissible_algebras_holds(index):
    res = _check(index)
    assert res["ok"] and res["classes"] == 1, res.get("why")


def test_boson_rank_test_excludes_the_inner_involutions():
    for i, kept in [(238, "sigma"), (495, "tau")]:
        auts = R._boson(i, TARGET[i])["automorphisms"]
        assert [a["kernel"] for a in auts if "excluded" not in a] == [kept]
        assert any(a["inner"] and "excluded" in a for a in auts)


def test_negative_controls():
    """Other candidates on the target's datum at the same central charge are not reached."""
    for v, t in [(499, 502), (499, 503), (499, 504), (340, 264), (340, 266), (510, 505)]:
        assert not R._ladder(v, t)["ok"]
    assert R._descent(509, 517)["why"] == "candidates whose ascent gives V: [518]"
    assert not R._boson(238, 51)["ok"]


def test_ladders_compose():
    """The ladder relations form chains: No. 231 + F_1 is No. 577, No. 501 + F_4 is No. 518, No. 420 + F_1 is No. 232."""
    assert R._ladder(231, 577)["ok"] and R._ladder(501, 518)["ok"] and R._descent(232, 420)["ok"]


# --- against the data ------------------------------------------------------------

@pytest.mark.parametrize("index", [231, 302, 448, 518])
def test_sample_against_the_data(index):
    r = classify.classify(index)
    assert r["method"] == "R" and classify.compare(r) == [], (classify.compare(r), r["hypotheses"])


@pytest.mark.slow
def test_all_33_against_the_data():
    bad = {i: classify.compare(r) for i in classify.candidates("R") for r in [classify.classify(i)] if classify.compare(r)}
    assert bad == {}
