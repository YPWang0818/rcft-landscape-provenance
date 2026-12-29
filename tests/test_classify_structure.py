"""Group S of the classification (voaclass.classify.structure) and its engine (voaclass.classify.weight2): the exact lattice
vertex algebra tools on small cases, every structure computation of the 14 candidates against the shipped records and the
statements of the paper, and (slow) the sweep through voaclass.classify against data/classifications.json."""
from fractions import Fraction as F

import pytest

from voaclass import classify as cl
from voaclass.classify import structure as st
from voaclass.classify import weight2 as w2

A2 = [[2, -1], [-1, 2]]


# ---------------------------------------------------------------------------------------------------- the engine
def test_sl2_triple_and_sugawara_a1():
    V = w2.Lattice([[2]], lmax=2)
    e, h, f, x = w2.sl2_triple(V, [2])
    assert x == [1]
    assert not w2.add((1, V.prod(e, 0, f)), (-1, h))
    om = V.sugawara([e, h, f], 1, 2)                    # sl2 at level one is the lattice VOA of A1
    assert om == V.omega()
    assert 2 * V.vac(V.prod(om, 3, om)) == 1


def test_chevalley_diagonal_a2():
    """the diagonal of A2 + A2 (index 2): Chevalley relations, dimension 8, Sugawara central charge 2*8/(2+3)."""
    G = [[2, -1, 0, 0], [-1, 2, 0, 0], [0, 0, 2, -1], [0, 0, -1, 2]]
    V = w2.Lattice(G, lmax=2)
    es, hs, fs, cor = w2.diagonal_chevalley(V, [((1, 0, 0, 0), (0, 1, 0, 0)), ((0, 0, 1, 0), (0, 0, 0, 1))], A2)
    assert cor == [[1, 0, 1, 0], [0, 1, 0, 1]]
    B = w2.generated(V, es + fs)
    assert len(B) == 8
    om = V.sugawara(B, 2, 3)
    assert 2 * V.vac(V.prod(om, 3, om)) == F(16, 5)
    assert len(w2.centralizer(V, B)) == 0


def test_neutral_commutant_a2():
    """Com_{V_A2}(sl3)_2 = 0: V_A2 is L_sl3(1, 0)."""
    V = w2.Lattice(A2, lmax=2)
    sl3 = w2.generated(V, [V.exp((1, 0)), V.exp((0, 1)), V.exp((-1, 0)), V.exp((0, -1))])
    basis, n = w2.neutral_commutant(V, sl3, [1, 1])
    assert len(sl3) == 8 and basis == []


def test_kernel_and_basis():
    rows = [{0: F(1), 1: F(-1)}, {1: F(2), 2: F(-2)}, {0: F(3), 2: F(-3)}]
    assert w2.kernel(rows, 3) == [[F(1), F(1), F(1)]]
    B = w2.Basis([{"a": F(1), "b": F(2)}, {"b": F(1)}])
    assert B.coords({"a": F(3), "b": F(7)}) == [F(3), F(1)]
    with pytest.raises(ArithmeticError):
        B.coords({"c": F(1)})


def test_odd_lattice_cocycle():
    """two odd basis vectors are refused (the kernel's cocycle would not be a super cocycle)."""
    with pytest.raises(ValueError):
        w2.Lattice([[1, 0], [0, 1]])
    V = w2.Lattice(st.D4_GRAM_SECTOR, lmax=2)
    assert V.weight(((1, 0), ())) == F(1, 2)


def test_d4_model_embeddings():
    """phi_a: W -> V_{M_a} and back."""
    import sympy as sp
    M = st.D4Model(lmax_w=2)
    v = {((1, 0), ()): sp.Integer(1), ((0, 0), ((1, 1), (1, 0))): sp.Rational(1, 3), ((-1, -1), ((1, 1),)): sp.Integer(2)}
    for a in (1, 2, 3):
        assert M.from_sector(M.to_sector(v, a), a) == v


def test_unitary_central_charges():
    assert st._unitary_virasoro(F(21, 22)) and st._unitary_virasoro(F(127, 110))
    assert not st._unitary_virasoro(F(47, 55))
    assert st._unitary_n1(F(7, 10)) and not st._unitary_n1(F(21, 22)) and not st._unitary_n1(F(127, 110))


# ---------------------------------------------------------------------------------------------------- the 14 candidates
def test_candidates_are_group_s():
    assert sorted(st.CANDIDATES) == cl.candidates("S")


def test_e7_twin():
    r = st.e7_twin()
    assert r["ok"] and r["neutral_states"] == 367 and r["dim"] == 5 and r["c_U"] == "55/13"
    assert sorted(s["kernel"] for s in r["solutions"]) == [1, 3]
    assert r["partner"]["ok"]


# ---------------------------------------------------------------------------------------------------- the partners, exactly
@pytest.mark.parametrize("coset, model, index, datum", [(133, 136, 135, "B08-00138"), (327, 329, 328, "B11-00042")])
def test_commutant_partner(coset, model, index, datum):
    """W = Com_{V_E8}(P): the double commutant of the coset's specification is P (the VOA of `model`), condition (D) holds, it is
    certified on the conjugate datum, and the datum of P is computed exactly and is the candidate's record."""
    r = st.commutant_partner(coset, model, index)
    assert r["ok"] and r["double_commutant_is_P"] and r["condition_D"] and r["double_commutant_certified"] and r["P_datum_exact"]
    assert r["datum"] == r["P_on_datum"] == datum
    # a wrong model (No. 136 against No. 328's datum) is refused
    assert not st.commutant_partner(327, 136, 328)["ok"]


def test_glued_601_datum():
    """No. 578: the gluing of M(5,4) and M(13,12)_E6 lies on B12-01261 (fusion rules and twists), its conjugate on B12-01214."""
    r = st.glued_601_datum()
    assert r["ok"] and r["c_W"] == "108/65" and r["pairs"]
    assert all(p["rank"] == 12 and p["B12-01261"] is not None and p["conjugate"] is not None for p in r["pairs"])


def test_glued_datum_wrong_record_refused():
    """The bijection test refuses a record with other twists: the product of the centralizers is not on B12-01214 itself."""
    from voaclass.standard import gluing as G, modular
    DA, DB = (G.factor(sp_, 2) for sp_ in G.GLUINGS[584])
    (CA, TA), (CB, TB) = next((a, b) for a in G.subcategories(DA) for b in G.subcategories(DB) if len(a[0]) == len(b[0]) == 3)
    V = st._product(DA[3], DA[1], TA[0], DB[3], DB[1], TB[0])
    assert modular.record_bijection(V, "B12-01214") is None


def test_commutant_datum_596():
    """No. 579: Q x S^rev = B12-00631 exactly, Q without non-trivial invertible objects; only No. 459 on that datum."""
    r = st.commutant_datum_596()
    assert r["ok"] and r["datum"] == "B12-01214" and r["datum_of_C"] == "B12-00631"
    assert [c["Q"] for c in r["choices"]] == [[0, 2, 3, 5, 6, 7]] and r["choices"][0]["invertibles_of_Q"] == [0]


def test_glued_datum_468():
    """No. 454: R x Fib(2/5) = the datum of No. 45 (B06-00016) exactly; with the opposite Fibonacci twist it is not."""
    from voaclass import data
    from voaclass.standard import modular
    r = st.glued_datum_468()
    assert r["ok"] and r["target"] == "B06-00016" and r["fibonacci_twists"] == ["2/5", "2/5"] and r["R_twists"] == ["0", "6/7", "2/7"]
    d = data.datum("B12-00583")
    N, h = data.fusion_tensor(d), st._twists(d)
    V = st._product(N, h, r["R"], st.FIB_FUSION, [F(0), F(3, 5)], [0, 1])
    assert modular.record_bijection(V, "B06-00016") is None


def test_t2_kernel_lines_small():
    """The kernels of the weights of two commuting diagonal actions: weights (1, 1), (2, 2), (1, -1), (0, 0) give two lines."""
    import sympy as sp
    A = [sp.diag(1, 2, 1, 0), sp.diag(1, 2, -1, 0)]
    r = st.t2_kernel_lines(A)
    assert r["joint_eigenvectors"] and sorted(r["lines"]) == ["-1", "1"] and r["x_line"] and not r["cube_roots_of_unity"]


def test_a24_frame():
    r = st.a24_frame()
    assert r["ok"] and r["dim_U2"] == 18 and r["stage1_dims"]["x_invariant_qp"] == 8
    assert r["stage2_dims"]["quasi_primary"] == 5 and r["pairs"][0]["c_e"] == "804/455"
    # the weights of t2 on U_2 have three different kernels, the lines l0/l1 = 1, w, w^2; x = y1 - y0 spans the first
    k = r["kernels"]
    assert k["joint_eigenvectors"] and len(k["lines"]) == 3 and k["cube_roots_of_unity"] and k["x_line"]
    assert r["partner"]["ok"]


def test_sp6_pair():
    r = st.sp6_pair()
    assert r["ok"] and r["griess"]["dim_L2"] == 126 and r["cubic"]["rational_roots"] == ["36/35"]
    assert r["norm_principal"] == "70" and r["checks"]["dim_P2"] == 5


def test_d4_commutant_and_reductions():
    r = st.d4_commutant_78()
    assert r["ok"] and r["types"] == ["AAA", "CCC"] and len(r["solutions"]) == 2
    for i in (375, 376, 549):
        assert st.d4_commutant(i)["ok"]


def test_d5_frame():
    r = st.d5_frame()
    assert r["ok"] and r["vacuum_C"][:6] == [1, 0, 2, 2, 5, 7]


def test_e8_level_rank():
    r = st.e8_level_rank()
    assert r["ok"] and r["weight2_target"] == 130 and len(r["self_dual_solutions"]) == 2


def test_subcategory_gluing():
    r = st.subcategory_gluing()
    assert r["ok"] and r["invertibles_of_datum"] == [0] and r["with_A2,1+u(1)"] == [459]
    assert r["datum_of_C"]["datum_of_C"] == "B12-00631"


def test_mirror_gluing():
    r = st.mirror_gluing()
    assert r["ok"] and r["datum_E"]["ok"]
    assert r["vacuum_C'"][:3] == [1, 0, 1] and r["levels"] == ["3,5"]
    assert r["c(e)"] == {"1,7": "14/15", "2,6": "27/20", "3,5": "54/35", "4,4": "8/5"}


@pytest.mark.parametrize("index", [198, 368, 369])
def test_virasoro_searches(index):
    assert st.virasoro_searches(index)["ok"]


def test_classify_one():
    r = cl.classify(135)
    assert r["status"] == "classified" and r["method"] == "S" and cl.compare(r) == []


@pytest.mark.slow
def test_group_s_sweep():
    for i in cl.candidates("S"):
        r = cl.classify(i)
        assert r["status"] == "classified" and cl.compare(r) == [], i
