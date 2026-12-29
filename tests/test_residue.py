"""The commutant residue test (voaclass.residue): its building blocks and the outcome for every candidate it excludes."""
import itertools
import math
from fractions import Fraction

import pytest

from voaclass import data, residue
from voaclass.residue import blocks, cases, principal, representation, sectors, solver, spaces

pytestmark = pytest.mark.skipif(not solver.available(), reason="no solver built (make -C c-src/vvmf; make -C c-src/residue)")

ALGEBRAS = ["A1,1", "A1,3", "A2,1", "B2,1", "C3,1", "A3,1", "B3,1", "G2,1", "G2,2", "A3,2"]


# ---------------------------------------------------------------------------------------------------------------------
# affine blocks
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 6])
def test_kac_peterson_S_of_su2(k):
    # S_ab = sqrt(2 / (k + 2)) sin(pi (a + 1)(b + 1) / (k + 2))
    b = blocks.block(f"A1,{k}")
    S = b.S(128)
    for (a,), (c,) in itertools.product(b.labels, repeat=2):
        want = math.sqrt(2 / (k + 2)) * math.sin(math.pi * (a + 1) * (c + 1) / (k + 2))
        z = S[b.labels.index((a,))][b.labels.index((c,))]
        assert abs(complex(z) - want) < 1e-14


@pytest.mark.parametrize("name", ALGEBRAS)
def test_kac_peterson_S_is_a_representation(name):
    # S^2 = C and (S T)^3 = S^2 with T = diag exp(2 pi i (h - c/24)), in ball arithmetic
    from flint import acb, acb_mat
    b = blocks.block(name)
    n = len(b.labels)
    with blocks.working_precision(200):
        S = acb_mat(n, n, [z for row in b.S(200) for z in row])
        e = [h - b.c / 24 for h in b.h]
        T = acb_mat(n, n, [acb.exp_pi_i(acb(2 * e[i].numerator) / e[i].denominator) if i == j else 0
                           for i in range(n) for j in range(n)])
        C = acb_mat(n, n, [int(b.conj[i] == j) for i in range(n) for j in range(n)])
        for D in (S * S - C, (S * T) * (S * T) * (S * T) - S * S):
            assert all(abs(D[i, j]) < 1e-50 for i in range(n) for j in range(n))
        assert S[0, 0].real > 0
    assert b.series(b.vacuum, 2) == [1, b.rd.dim]


def test_blocks_of_the_cases():
    c31 = blocks.block("C3,1")
    assert c31.c == Fraction(21, 5) and sorted(c31.h) == [0, Fraction(7, 20), Fraction(3, 5), Fraction(3, 4)]
    a32 = blocks.block("A3,2")
    assert len(a32.labels) == 10 and a32.h[a32.labels.index((0, 2, 0))] == 1
    u = blocks.product(("A1,1", "A1,1"))
    assert u.c == 2 and len(u.labels) == 4 and u.series(u.vacuum, 3) == [1, 6, 17]
    for index in residue.CANDIDATES:
        cases.case(index)                                    # dimensions equal n_1, subalgebras are ideals


# ---------------------------------------------------------------------------------------------------------------------
# the dimension formula, invariant subspaces, the solver
# ---------------------------------------------------------------------------------------------------------------------

def test_dimension_formula_for_the_trivial_representation():
    from flint import acb
    S = [[acb(1)]]
    dims = [representation.dimension_formula(S, [Fraction(0)], [0], weight=k) for k in (2, 4, 6, 8, 10, 12, 14, 24)]
    assert dims == [0, 1, 1, 1, 1, 2, 1, 3]


@pytest.mark.parametrize("index", [40, 100, 199])
def test_dimension_formula_agrees_with_the_numerical_spaces(index):
    from voaclass.vvmf import api, engine
    cand = data.candidate(index)
    d = data.datum(cand["atlas_id"])
    row_of, _ = api.reduced_rows(d)
    S = data.modular_S(d, 256)
    for sign in (1, -1):
        exps = [(sign * (Fraction(x) - Fraction(cand["c"]) / 24)) % 1 for x in d["spins"]]
        for k in (2, 4):
            numeric = engine.solution_space(S, exps, row_of, n_terms=14, n_out=2, prec=256, weight=k)["dim"]
            assert representation.dimension_formula(S, exps, data.conjugation(d), weight=k) == numeric


def test_invariant_subspaces():
    for atlas, c, want in (("B12-00282", 8, [1, 4, 7]), ("B12-00200", Fraction(70, 9), [12]), ("B09-00082", 7, [2, 3, 4])):
        d = data.datum(atlas)
        subs = sectors.invariant_subspaces(data.modular_S(d, 384), [Fraction(x) - Fraction(c) / 24 for x in d["spins"]],
                                           data.conjugation(d))
        assert sorted(s.dim for s in subs) == want and all(s.parity == 1 for s in subs)
    u = blocks.product(("A1,1", "A1,1"))
    subs = sectors.invariant_subspaces(u.S(384), [h - u.c / 24 for h in u.h], u.conj)
    assert sorted(s.dim for s in subs) == [1, 3]
    a = blocks.product(("A3,1",))
    subs = sectors.invariant_subspaces(a.S(384), [h - a.c / 24 for h in a.h], a.conj)
    assert sorted((s.dim, s.parity) for s in subs) == [(1, -1), (3, 1)]
    whole = sectors.invariant_subspaces(a.S(384), [h - a.c / 24 for h in a.h], a.conj, split=False)
    assert sorted((s.dim, s.parity) for s in whole) == [(1, -1), (3, 1)]


def test_null_space_by_elimination():
    import mpmath as mp
    mp.mp.prec = 200
    rows = [[1, 2, 0, 1, 3], [0, 1, 1, 0, 2], [2, 0, 1, 1, 0]]                    # rank 3 in dimension 5
    G = mp.matrix(5, 5)
    for r in rows:
        for i in range(5):
            for j in range(5):
                G[i, j] += r[i] * r[j]
    vectors, null_max, rest_min = solver.null_space(G, 2)
    assert len(vectors) == 2 and null_max < 1e-50 and rest_min > 1e-3
    for v in vectors:
        assert all(abs(sum(r[i] * v[i] for i in range(5))) < 1e-50 for r in rows)


def test_real_and_complex_programs_agree():
    import os
    import mpmath as mp
    if not (os.path.exists(solver.EXE) and os.path.exists(solver.EXE_REAL)):
        pytest.skip("both programs are needed")
    rep = representation.commutant_rep("B09-00082", "7", ("B2,1",))
    basis, exps, S, dim2, dim0 = min(spaces._sector_list(rep), key=lambda t: len(t[0]))
    Gc, Xc = solver.unit_solutions(S, exps, 0, 12, 3, 256, real=False)
    Gr, Xr = solver.unit_solutions(S, exps, 0, 12, 3, 256, real=True)
    d = len(exps)
    assert max(abs(Gc[i, j] - Gr[i, j]) for i in range(d) for j in range(d)) < mp.mpf(10) ** -30
    assert max(abs(Xc[t][j][n] - Xr[t][j][n]) for t in range(d) for j in range(d) for n in (1, 2)) < mp.mpf(10) ** -30


def test_equations_do_not_depend_on_the_decomposition():
    split = spaces.equations("B09-00082", 7, ("B2,1",), split=True)
    whole = spaces.equations("B09-00082", 7, ("B2,1",), split=False)
    assert [d for d, _ in whole.sector_dims] == [27] and sorted(d for d, _ in split.sector_dims) == [6, 9, 12]
    assert split.matrix == whole.matrix and split.n_forms == whole.n_forms == split.dim_formula == 3


def test_integer_points_against_brute_force():
    eqs = [[Fraction(1), Fraction(-1, 2), Fraction(0), Fraction(3)], [Fraction(0), Fraction(1), Fraction(1), Fraction(-2)]]
    rhs = [Fraction(4), Fraction(1)]
    ineq = [({0: 2, 1: 1}, 7), ({2: 1, 3: 3}, 9)]
    upper = [3, 4, 5, 3]
    brute = [x for x in itertools.product(*[range(u + 1) for u in upper])
             if all(sum(a * v for a, v in zip(row, x)) == b for row, b in zip(eqs, rhs))
             and all(sum(c * x[j] for j, c in co.items()) <= bound for co, bound in ineq)]
    assert brute and sorted(principal.integer_points(eqs, rhs, ineq, upper)) == sorted(brute)


# ---------------------------------------------------------------------------------------------------------------------
# the candidates
# ---------------------------------------------------------------------------------------------------------------------

# index -> {U: (components, weight-2 forms, principal parts, principal parts with the rows of integral weight free)}
EXPECTED = {
    199: {"A2,1": (27, 1, 2, 2), "B2,1": (27, 3, 1, 1)},
    397: {"C3,1": (48, 3, 4, 4)},
    "B12-00200/3,0,1": {"C3,1": (48, 3, 2, 2)},
    "B12-00200/0,1,0": {"C3,1": (48, 3, 3, 3)},
    "B12-00200/1,1,0": {"C3,1": (48, 3, 3, 3)},
    402: {"A1,1 x A1,1": (48, 4, 11, 11), "A3,2": (120, 7, 0, 2), "G2,2": (48, 4, 0, 0)},
    "B12-00282/0,1": {"A3,1": (48, 4, 0, 0), "B3,1": (36, 5, 0, 0), "A3,1 x G2,1": (96, 6, 0, 0), "A2,1 x B3,1": (108, 5, 0, 0)},
}


@pytest.fixture(scope="module")
def results():
    return {index: residue.verify(index, redundant=True) for index in residue.CANDIDATES}


def _tests(result):
    return {t["U"]: t for alg in result["details"]["algebras"] for t in alg["tests"] + alg.get("also", [])}


def _part(p):
    return {(x["V_module"], tuple(tuple(lab) for lab in x["U_module"])): x["p"] for x in p["principal_part"]}


@pytest.mark.parametrize("index", sorted(EXPECTED, key=str))
def test_candidate_is_excluded(results, index):
    r = results[index]
    assert r["candidate"] == index and r["argument"] == "commutant residue test" and r["seconds"] >= 0
    assert r["excluded"] is True
    assert r["details"]["excluded_integral_rows_free"] is True
    tests = _tests(r)
    assert set(tests) == set(EXPECTED[index])
    for name, (components, forms, parts, parts_free) in EXPECTED[index].items():
        t = tests[name]
        assert (t["components"], t["n_forms"], t["dimension_formula"]) == (components, forms, forms)
        assert len(t["all_modules_occur"]["principal_parts"]) == parts
        assert len(t["integral_rows_free"]["principal_parts"]) == parts_free
        assert t["all_modules_occur"]["survivors"] == t["integral_rows_free"]["survivors"] == 0
        # the numerical margins: rationals and duality to 25 digits, integers to 12
        assert t["recognition_error"] < 1e-25 and t["duality_defect"] < 1e-25 and t["max_denominator"] <= 1000
        assert t["dim_functions"] + t["independent_equations"] == len(t["polar_rows"])
        for p in t["all_modules_occur"]["principal_parts"] + t["integral_rows_free"]["principal_parts"]:
            assert p["exists"] and p["integral"] and p["max_frac"] < 1e-12
    assert "excluded" in residue.summary(r) and "NOT" not in residue.summary(r)


def test_candidate_200_details(results):
    tests = _tests(results[199])
    a2 = tests["A2,1"]
    assert a2["c_prime"] == "5" and a2["equations"] == ["1 - p(3; 01) - p(4; 01) + p(7; 00) = 0"]
    # both principal parts continue to non-negative integral functions, which reassemble into another candidate
    for p in a2["all_modules_occur"]["principal_parts"]:
        assert p["non_negative"] and not p["rows_reproduced"] and p["matches_candidates"] == [198]
        assert p["vacuum"] == [1, 3, 15, 91, 315, 1091, 3254, 9134, 23759, 59031]
    b2 = tests["B2,1"]
    (p,) = b2["all_modules_occur"]["principal_parts"]
    assert _part(p) == {(3, ((0, 1),)): 1, (4, ((0, 1),)): 1, (6, ((1, 0),)): 1}
    assert p["rows_reproduced"] and not p["non_negative"] and p["vacuum"][:5] == [1, 4, 22, 76, 232]
    first = p["negative"][0]
    assert (first["V_module"], first["U_module"], first["level"], first["coefficient"]) == (0, [[0, 1]], 0, -2)


def _row_space(matrix):
    """Reduced row echelon form over the rationals."""
    rows = [list(map(Fraction, r)) for r in matrix]
    out, col = [], 0
    while rows and col < len(rows[0]):
        piv = next((r for r in rows if r[col] != 0), None)
        if piv is None:
            col += 1
            continue
        rows.remove(piv)
        piv = [x / piv[col] for x in piv]
        rows = [[x - r[col] * y for x, y in zip(r, piv)] for r in rows]
        out = [[x - r[col] * y for x, y in zip(r, piv)] for r in out] + [piv]
        col += 1
    return sorted(out)


def test_equations_of_C31():
    # the three residue equations for U = C3,1 on the datum of No. 397 and the vectors B12-00200/3,0,1, /0,1,0, /1,1,0, in terms of the six polar multiplicities
    eqs = spaces.equations("B12-00200", Fraction(70, 9), ("C3,1",))
    rep = eqs.rep
    name = {rep.label(r): j for j, r in enumerate(eqs.rows)}
    cols = [name[(0, ((0, 0, 0),))], name[(2, ((1, 0, 0),))], name[(3, ((0, 0, 1),))], name[(4, ((0, 0, 0),))],
            name[(7, ((0, 1, 0),))], name[(9, ((0, 0, 1),))], name[(10, ((0, 0, 1),))]]
    assert sorted(cols) == list(range(7))
    # p11 + p16 + p30 = 1,  p41 = p11 + p13,  p37 = p11 - p13 + 2 p16 + p30   (vacuum, p11, p13, p16, p30, p37, p41)
    recorded = [[-1, 1, 0, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0, -1], [0, 1, -1, 2, 1, -1, 0]]
    mine = [[row[c] for c in cols] for row in eqs.matrix]
    assert _row_space(mine) == _row_space(recorded)


def test_candidates_406_to_409_details(results):
    key = {"p11": (2, ((1, 0, 0),)), "p13": (3, ((0, 0, 1),)), "p16": (4, ((0, 0, 0),)), "p30": (7, ((0, 1, 0),)),
           "p37": (9, ((0, 0, 1),)), "p41": (10, ((0, 0, 1),))}

    def parts(index):
        t = _tests(results[index])["C3,1"]
        out = {}
        for p in t["all_modules_occur"]["principal_parts"]:
            got = _part(p)
            assert set(got) <= set(key.values())
            out[tuple(got.get(key[k], 0) for k in ("p11", "p13", "p16", "p30", "p37", "p41"))] = p
        return out
    p406 = parts(397)
    assert set(p406) == {(0, 0, 0, 1, 1, 0), (0, 1, 0, 1, 0, 1), (1, 0, 0, 0, 1, 1), (1, 1, 0, 0, 0, 2)}
    assert [p406[k]["rows_reproduced"] for k in sorted(p406)] == [False, False, True, True]
    assert not any(p["non_negative"] for p in p406.values())
    for k, coefficients in (((1, 0, 0, 0, 1, 1), [-1, -6, -15, -51]), ((1, 1, 0, 0, 0, 2), [-2, -11, -33, -106])):
        neg = [n["coefficient"] for n in p406[k]["negative"] if (n["V_module"], n["U_module"]) == (0, [[0, 0, 1]])]
        assert neg[:4] == coefficients
    assert set(parts("B12-00200/3,0,1")) == {(0, 0, 0, 1, 1, 0), (1, 0, 0, 0, 1, 1)}
    for index in ("B12-00200/0,1,0", "B12-00200/1,1,0"):
        p = parts(index)
        assert set(p) == {(0, 0, 1, 0, 2, 0), (0, 1, 1, 0, 1, 1), (0, 2, 1, 0, 0, 2)}
        good = p[(0, 0, 1, 0, 2, 0)]
        assert good["non_negative"] and not good["rows_reproduced"] and good["matches_candidates"] == [398]
        assert good["vacuum"][:5] == [1, 0, 2, 7, 18] and good["mismatch"][0]["reassembled"][:4] == [1, 35, 273, 1555]
        assert not p[(0, 1, 1, 0, 1, 1)]["non_negative"] and not p[(0, 2, 1, 0, 0, 2)]["non_negative"]


def test_candidate_414_details(results):
    tests = _tests(results[402])
    a11 = tests["A1,1 x A1,1"]
    assert not any(p["non_negative"] for p in a11["all_modules_occur"]["principal_parts"])
    for p in a11["all_modules_occur"]["principal_parts"]:           # a negative first coefficient in the vacuum module
        assert any(n["V_module"] == 0 and n["level"] == 0 and n["coefficient"] in (-1, -2, -3) for n in p["negative"])
    a32 = tests["A3,2"]
    assert a32["rows"] == 84 and sorted(a32["invariant_subspaces"]) == [3, 4, 12, 16, 21, 28]
    free = a32["integral_rows_free"]["principal_parts"]
    assert [p["rows_reproduced"] for p in free] == [True, True] and not any(p["non_negative"] for p in free)
    assert sorted(p["negative"][0]["coefficient"] for p in free) == [-5, -3]
    assert all(p["negative"][0]["U_module"] in ([[0, 0, 1]], [[1, 0, 0]]) for p in free)


def test_verdict_needs_every_algebra(results):
    # the verdict is the conjunction over the algebras left for V_1: each of them contains a subalgebra with no survivor
    for index, r in results.items():
        assert [a["g"] for a in r["details"]["algebras"]] == [a["g"] for a in cases.CASES[index]["algebras"]]
        assert all(a["excluded"] and a["excluded_integral_rows_free"] for a in r["details"]["algebras"])
    with pytest.raises(KeyError):
        residue.verify(1)
