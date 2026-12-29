"""Group L of the classification (voaclass.classify.lattice) and the lattice tools it uses (voaclass.lattices.genus)."""
import collections
from fractions import Fraction as F

import pytest
from flint import arb

from voaclass import classify
from voaclass.classify import lattice as cl
from voaclass.lattices import autgroup as ag
from voaclass.lattices import genus as gn
from voaclass.lattices.involution import Involution, involution_orbifold_modules
from voaclass.lattices.theta import reference_counts

A2 = [[2, -1], [-1, 2]]
D4 = [[2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2]]
L7 = [[2, -1], [-1, 4]]                       # the lattice of No. 92 (determinant 7)


# --- finite quadratic forms ------------------------------------------------

@pytest.mark.parametrize("n", [5, 8, 9, 10, 15, 17])
def test_forms_determined_by_values(n):
    """For the orders met in group L, a non-degenerate form is determined by its value multiset."""
    pats = collections.defaultdict(list)
    for f in gn.quadratic_forms(n):
        pats[f.value_multiset()].append(f)
    for v in pats:
        assert len(gn.forms_with_values(n, v)) == 1


def test_forms_distinguish_groups():
    # Z_2 x Z_2 with q = (1/4)(x^2 + y^2) and Z_4 with q(1) = 1/8: different values; Z_4 has 4 classes q(1) = a/8
    assert len(gn.quadratic_forms(4)) > 0
    assert gn.discriminant_values(D4) == (0, F(1, 2), F(1, 2), F(1, 2))
    assert len(gn.forms_with_values(4, gn.discriminant_values(D4))) == 1


# --- vectors, isometry, reduction, neighbours --------------------------------

def test_vectors_against_reference():
    G = [[2, -1, 0], [-1, 2, -1], [0, -1, 6]]
    V, n = gn.vectors(G, 8)
    got = collections.Counter(int(x) for x in n)
    ref = reference_counts(G, None, 8)
    assert got == {int(m): c for m, c in ref.items() if m > 0}


def test_isometric():
    U = [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 2], [1, 0, 0, 1]]           # unimodular
    G2 = [[sum(U[i][a] * D4[a][b] * U[j][b] for a in range(4) for b in range(4)) for j in range(4)] for i in range(4)]
    T = gn.isometric(D4, G2)
    assert T is not None
    A1A3 = [[2, 0, 0, 0], [0, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2]]       # det 8, not 4
    assert gn.isometric(D4, A1A3) is None
    A1x2A1 = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2]]         # det 16
    assert gn.isometric(D4, A1x2A1) is None


def test_reduced_lattices():
    assert len(gn.reduced_lattices(2, 7)) == 1                              # [[2,1],[1,4]] only
    assert len(gn.reduced_lattices(2, 15)) == 2                             # [[2,1],[1,8]] and [[4,1],[1,4]]
    assert len(gn.reduced_lattices(2, 3)) == 1                              # A2


def test_neighbours_stay_in_genus():
    G = [[2, -1, 0, 0, 0], [-1, 2, -1, 0, 0], [0, -1, 2, -1, 0], [0, 0, -1, 2, -1], [0, 0, 0, -1, 2]]   # A5
    vals = gn.discriminant_values(G)
    nb = gn.neighbours(G, 5)
    assert nb and all(gn._det(H) == 6 and gn.discriminant_values(H) == vals for H in nb)


def test_reflective_vectors():
    # A2: the three positive roots and the three vectors 3 w of norm 6 (w in A2^*, the reflections of the diagram
    # automorphism composed with Weyl reflections)
    assert sorted(n for _, n in gn.reflective_vectors(A2)) == [2, 2, 2, 6, 6, 6]
    for v, n in gn.reflective_vectors(L7):
        R = gn.reflection(L7, v)
        assert [[sum(R[t][i] * L7[t][u] * R[u][j] for t in range(2) for u in range(2)) for j in range(2)]
                for i in range(2)] == L7


# --- the datum, twists, n_1 ---------------------------------------------------

def test_analyse_datum():
    from voaclass import data
    info = cl.analyse_datum(data.candidate(92)["atlas_id"])
    assert not info["pointed"]
    b = [x for x in info["bosons"] if x["pointed"]]
    assert len(b) == 1 and b[0]["n"] == 7
    assert tuple(b[0]["values"]) == gn.discriminant_values(L7)
    assert cl.analyse_datum(data.candidate(406)["atlas_id"])["pointed"]


def test_twists_and_n1():
    """Every shift has order 2 (Involution checks it), there are 2^k of them, and n_1 agrees with the modules."""
    K = cl.LatticeData(D4)
    for g0, inv, _ in K.involutions():
        tw = cl.twists(inv)
        assert len(tw) in (0, 2 ** inv.k)
        for beta, _ in tw[:4]:
            Involution(D4, g0, beta)
            try:
                mods = involution_orbifold_modules(D4, g0, beta, 6)
            except ArithmeticError as exc:              # g = 1 (g0 = 1, beta = 0): the -1 eigenspace is empty
                assert "vanishing" in str(exc) and inv.k == 4 and not any(beta)
                continue
            vac = next(co for h, co, lab in mods if h == 0)
            assert vac[1] == cl.n1_of(K, inv, beta)


# --- isometry groups, the mass, conjugacy classes of involutions -----------------------------------------------

def _path(n):
    return [[2 if i == j else -int(abs(i - j) == 1) for j in range(n)] for i in range(n)]


@pytest.mark.parametrize("G,types,order", [(ag.E8, ["E8"], 696729600), (D4, ["D4"], 1152), (_path(8), ["A8"], 725760),
                                           (L7, ["A1"], 4)])
def test_isometry_groups(G, types, order):
    assert ag.chamber(G)["types"] == types and ag.order(G) == order


def test_mass():
    """E8 and A6 are alone in their genera; the genus of A8 has one more class, E7 + <18>-type, with 2 |W(E7)| isometries."""
    assert ag.minkowski(8) == 2 * 696729600 and ag.minkowski(2) == 24
    assert ag.genus_is_complete([ag.E8]) and ag.genus_is_complete([_path(6)])
    assert not ag.genus_is_complete([_path(8)])
    gap = ag.mass(_path(8)) - 1 / arb(ag.order(_path(8)))
    assert gap.overlaps(1 / arb(2 * 2903040))
    assert ag.genus_is_complete(gn.genus_classes(_path(8), 2))


def test_complements_in_e8():
    assert [ag.chamber(G)["types"] for G in ag.complements_in_e8([[2]])] == [["E7"]]
    assert [ag.chamber(G)["types"] for G in ag.complements_in_e8([[2, -1], [-1, 2]])] == [["E6"]]
    assert len(ag.complements_in_e8([[8]])) == 1


@pytest.mark.parametrize("G", [_path(1), _path(2), D4, ag.E8])
def test_involutions_of_level_one(G):
    """The conjugacy classes of involutions of V_Q for a root lattice Q, counted with the dimension of the fixed algebra, against
    Cartan's list of symmetric pairs: sl_2 (1), sl_3 (4; 3), so_8 up to triality (16; 12; 21; 13), e_8 (136; 120)."""
    K = cl.LatticeData(G)
    dims = []
    for g0, inv, gens in K.involutions():
        shifts = cl.twists(inv)
        for orbit in cl.shift_orbits(inv, shifts, gens):
            beta = shifts[orbit[0]][0]
            trivial = g0 == [[int(i == j) for j in range(K.r)] for i in range(K.r)] and all(
                sum(F(K.G[i][j]) * beta[j] for j in range(K.r)).denominator == 1 for i in range(K.r))
            if not trivial:
                dims.append(cl.n1_of(K, inv, beta))
    expected = {1: [1], 2: [3, 4], 4: [12, 13, 16, 21], 8: [120, 136]}[K.r]
    assert sorted(dims) == expected


# --- classification ---------------------------------------------------------------

def _check(index):
    res = cl.classify(index)
    rec = classify.recorded(index)
    assert res["status"] == "classified", res.get("why")
    assert res["n_voas"] == rec["n_voas"]
    assert rec["method"] == "L" and classify.hypotheses(index, "L") == rec["hypotheses"]
    return res


@pytest.mark.parametrize("index", [92, 186, 251, 406, 595])
def test_sample(index):
    """Candidates of rank <= 4 (genus by reduction): No. 92 (V_L^+), 406 (pointed), and others."""
    _check(index)


def test_not_lattice():
    assert cl.classify(1)["status"] == "open"                               # c = 26/5


def test_registered():
    assert "voaclass.classify.lattice" in classify.FAMILIES["L"]


@pytest.mark.slow
@pytest.mark.parametrize("index", classify.candidates("L"))
def test_sweep(index):
    """All 33 candidates of group L (about 1 minute in all)."""
    _check(index)
