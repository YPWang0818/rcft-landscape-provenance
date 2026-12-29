"""Identifications by commutants in holomorphic lattice vertex operator algebras (voaclass.commutants)."""
import collections
from fractions import Fraction as F

import numpy as np
import pytest

from voaclass import affine, commutants, data, gluing, identify
from voaclass.commutants import hosts, modules, reduction, steps, sublattice
from voaclass.gluing import branching as br
from voaclass.gluing import commutant as gc
from voaclass.gluing import e8, partner
from voaclass.gluing import series as sr

OWN = [e["index"] for e in identify.identifications() if e["kind"] in commutants.KINDS]
BY_KIND = collections.Counter(identify.identification(i)["kind"] for i in OWN)
# candidates whose double commutant has a non-cyclic current group on one set of blocks (certified through iterated
# cyclic extensions, 5-12 s each), and the one whose S matrices take minutes
NON_CYCLIC = (225, 227, 261, 325)
SLOW_CERTIFICATE = (364,)


def root(*c):
    return e8.from_root_coordinates(list(c))


# ---------------------------------------------------------------------------
# the candidates
# ---------------------------------------------------------------------------

def test_the_family():
    assert BY_KIND == {"e8_commutant": 14, "e16_commutant": 17, "d16_commutant": 1, "ambient_commutant": 1,
                       "coset": 13}
    assert commutants.candidates() == sorted(OWN + [583])
    assert all(identify.FAMILIES[k] == "commutants" for k in commutants.KINDS)


@pytest.mark.parametrize("index", OWN)
def test_candidate_identified(index):
    res = identify.verify(index, 16)
    assert res["identified"] is True and res["coefficients"] == 16
    assert res["modules"] == data.candidate(index)["rank"]


def test_candidate_600_product_with_a_coset_factor():
    # the factor of this family times G2,1, multiplied here with the characters of voaclass.affine
    spec = identify.identification(583)["spec"]
    own = [f for f in spec["factors"] if f["kind"] == "coset"]
    other = [f for f in spec["factors"] if f["kind"] != "coset"]
    assert len(own) == 1 and other == [{"blocks": ["G2,1"], "generators": [], "kind": "sce"}]
    rd = affine.root_data("G2", None)
    g2 = [(affine.conformal_weight(rd, l, 1), affine.wzw_qseries("G2", None, l, 1, 15)[:16])
          for l in affine.level_weights(rd, 1)]
    got = collections.Counter()
    for h1, c1 in commutants.build(own[0], 16):
        for h2, c2 in g2:
            got[(h1 + h2, tuple(sum(c1[i] * c2[m - i] for i in range(m + 1)) for m in range(16)))] += 1
    c = data.candidate(583)
    assert got == collections.Counter((F(h), tuple(ch)) for h, ch in zip(c["h"], c["characters"]))


def test_positive_control_of_the_gluing_package():
    # candidate 89 is the control of voaclass.gluing: the same embedding, the same modules
    spec = identify.identification(89)["spec"]
    assert [int(x) for x in spec["factors"][0]["coroots"][0]] == gluing.CASES[89]["control_coroot"]
    assert spec["blocks"] == gluing.CASES[89]["blocks"] and spec["generators"] == gluing.CASES[89]["generators"]
    rec = commutants.verify(89)
    assert rec["identified"] and rec["host"] == "E8" and rec["group_order"] == 2
    assert rec["fixed_points"] == [{"h": "7/11", "stabilizer": 2, "rule": "positive exponents"}]


def test_fixed_points_of_the_candidates():
    with_fixed = {}
    for index in OWN:
        rec = commutants.analyse(identify.identification(index)["spec"], 4)
        assert rec["c"] == F(data.candidate(index)["c"])
        if rec["fixed_points"]:
            with_fixed[index] = sorted(f["rule"] for f in rec["fixed_points"])
    assert with_fixed == {35: ["dual modules"],
                          89: ["positive exponents"], 159: ["positive exponents"], 261: ["positive exponents"],
                          283: ["dual modules", "positive exponents"], 286: ["dual modules", "positive exponents"],
                          290: ["positive exponents"] * 2, 313: ["positive exponents"], 327: ["positive exponents"],
                          491: ["positive exponents"], 570: ["positive exponents"] * 2}


def test_cartan_data_pass_the_necessary_conditions():
    # every copy of E8: the adjoint representation restricts to a character and every simple coroot is the neutral
    # element of an sl2-triple
    seen = 0
    for index in OWN:
        cond = commutants.cartan_datum_conditions(identify.identification(index)["spec"])
        if cond is None:
            assert index in (167, 250, 497)
            continue
        assert cond and all(c["character"] and c["sl2"] for c in cond), index
        seen += len(cond)
    assert seen == 68                                           # one entry per copy of E8 that holds a component


def test_is_character():
    assert steps.is_character([("A", 1)], {(1,): 1, (-1,): 1, (0,): 2})
    assert not steps.is_character([("A", 1)], {(1,): 1, (0,): 2})                   # not invariant
    assert not steps.is_character([("A", 1)], {(2,): 1, (-2,): 1})                  # 3 - 1 is not a representation
    assert steps.decompose_character([("A", 1), ("A", 1)], {(1, 1): 1, (1, -1): 1, (-1, 1): 1, (-1, -1): 1}) == \
        {(1, 1): 1}


def test_niemeier_commutant_all_modules():
    rec = commutants.verify(250)
    assert rec["identified"] and rec["host"] == "D10E7^2" and rec["blocks"] == ["C3,3", "E7,1"]
    assert rec["modules"] == 10 and rec["fixed_points"] == []
    rows = commutants.build(identify.identification(250)["spec"], 5)
    assert rows[0] == (0, [1, 29, 346, 2198, 11924])                # the vacuum character


@pytest.mark.parametrize("index", [i for i in OWN if i not in NON_CYCLIC + SLOW_CERTIFICATE])
def test_double_commutant_has_the_conjugate_modular_data(index):
    assert commutants.certify(index)["certified"] is True


@pytest.mark.parametrize("index", [pytest.param(i, marks=pytest.mark.slow) if i != 261 else i for i in NON_CYCLIC])
def test_certificate_non_cyclic(index):
    assert commutants.certify(index)["certified"] is True


@pytest.mark.slow
def test_certificate_369():
    assert commutants.certify(364)["certified"] is True


def test_command_line(capsys):
    from voaclass.commutants.__main__ import main
    assert main(["89", "283", "583"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 3 and all("identified on 16 coefficients" in line for line in out)
    assert "dual modules" in out[1]


# ---------------------------------------------------------------------------
# reduction: folding into the alcove
# ---------------------------------------------------------------------------

def test_alcove_sign():
    # rho -> +1; a simple reflection of rho -> -1; a wall -> 0; the affine reflection at level h
    for series, n in (("A", 1), ("A", 2), ("G2", None), ("B", 3), ("C", 3), ("F4", None)):
        rd = affine.root_data(series, n)
        A = np.array(br.cartan_matrix(rd))
        rho = np.ones(rd.rank, dtype=np.int64)
        xs = [rho] + [rho - rho[i] * A[i] for i in range(rd.rank)]
        theta = max(rd.pos_roots, key=sum)
        tl = np.array([sum(theta[i] * A[i][j] for i in range(rd.rank)) for j in range(rd.rank)])
        xs.append(rho - (int(rho @ np.array(rd.comarks)) - rd.h_dual) * tl)      # s_0 rho
        wall = rho.copy()
        wall[0] = 0
        xs.append(wall)
        assert reduction.alcove_sign(np.array(xs), series, n).tolist() == [1] + [-1] * rd.rank + [-1, 0]


@pytest.mark.parametrize("series,n,H", [
    ("A", 1, [(2, 3, 4, 6, 5, 4, 3, 2)]),
    ("A", 2, [(1, 1, 3, 4, 3, 3, 3, 2), (1, 1, 1, 0, 0, 0, 0, -1)]),
    ("G2", None, [(0, -2, 0, -1, 0, 0, 0, 0), (0, 1, 0, 1, 0, 0, 0, 0)]),
    ("A", 3, [(1, 0, 0, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0, 0)]),
    ("C", 3, [(0, 0, 1, 0, -1, 0, 0, 0), (1, 0, 0, 0, 0, -1, 0, 0), (0, 1, 1, 2, 2, 2, 1, 0)]),
])
def test_fold_agrees_with_the_expanded_denominator(series, n, H):
    H2 = np.array([root(*h) for h in H])
    level = hosts.dynkin_index(series, n, H2)
    N = 6
    theta = sr.theta_Dplus(H2, N)
    cols = list(range(len(H)))
    a = br.read(br.divide(theta, cols, series, n, level, N), N, 8)
    b = br.read(reduction.fold(theta, cols, series, n, level, N), N, 8)
    assert a == b and len(a) > 1
    assert gc.reconstruction([(series, n, level)], b, N) == gc.host_character("E8", N)


def test_diagonal_reduce_agrees_with_the_product():
    # sl2 of index 1 + 3 = 4 and sl3 of index 1 + 1 = 2, diagonal in E8 + E8
    for series, n, Ha, Hb in (("A", 1, [(2, 3, 4, 6, 5, 4, 3, 2)], [(2, 1, 4, 4, 3, 2, 1, 0)]),
                              ("A", 2, [(0, 0, 0, 0, 0, 0, 0, 1), (-2, -3, -4, -6, -5, -4, -3, -2)],
                               [(1, 0, 0, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0, 0, 0)])):
        A2, B2 = np.array([root(*h) for h in Ha]), np.array([root(*h) for h in Hb])
        ka, kb = hosts.dynkin_index(series, n, A2), hosts.dynkin_index(series, n, B2)
        N, cols = 6, list(range(len(Ha)))
        ta, tb = sr.theta_Dplus(A2, N), sr.theta_Dplus(B2, N)
        direct = br.read(reduction.reduce(sr.product(ta, tb, 8 * N), cols, series, n, ka + kb, N), N, 16)
        left = reduction.reduce(ta, cols, series, n, ka, N)
        got = br.read(reduction.diagonal_reduce(left, tb, cols, series, n, ka, ka + kb, N), N, 16)
        assert got == direct and len(got) > 1


# ---------------------------------------------------------------------------
# sublattices
# ---------------------------------------------------------------------------

def test_integer_kernel_and_coset_vectors():
    K = sublattice.integer_kernel(np.array([[1, 2], [2, 4], [0, 1]]))
    assert K.tolist() in ([[2, -1, 0]], [[-2, 1, 0]])
    d4 = [[F(x) for x in row] for row in ([2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2])]
    counts = collections.Counter()
    V, den = sublattice.coset_vectors(d4, [0, 0, 0, 0], 6)
    for v in V:
        counts[int(v @ np.array([[2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2]]) @ v)] += 1
    assert den == 1 and counts == {0: 1, 2: 24, 4: 24, 6: 96}            # the theta series of D4
    V, den = sublattice.coset_vectors([[F(2)]], [F(1, 2)], 5)
    assert den == 2 and sorted(V[:, 0].tolist()) == [-3, -1, 1, 3]


def test_split_of_e8_along_d4():
    X = np.array([root(0, 1, 0, 0, 0, 0, 0, 0), root(0, 0, 0, 1, 0, 0, 0, 0), root(0, 0, 1, 0, 0, 0, 0, 0),
                  root(0, 0, 0, 0, 1, 0, 0, 0)])
    sp = sublattice.Split(e8.SIMPLE2, X)
    assert len(sp.L1) == 4 and len(sp.L2) == 4 and not np.any(sp.L1 @ sp.L2.T)
    assert len(sp.classes(np.zeros(8, dtype=np.int64))) == 4          # E8 / (D4 + D4)


def test_split_series_agrees_with_the_whole_lattice():
    # F4 in E8 (the step E8>G2F4) with the fugacities of the commuting G2
    (_, _), ((_, _, G), (_, _, Fm)) = steps.EMBEDDINGS["E8>G2F4"]
    H2 = np.array([root(*h) for h in Fm + G])
    N = 3
    whole = reduction.fold(sr.theta_Dplus(H2, N), [0, 1, 2, 3], "F4", None, 1, N)
    split = sublattice.split_series(e8.SIMPLE2, [np.zeros(8, dtype=np.int64)], H2, [0, 1, 2, 3], ("F4", None, 1), N)[0]
    key = lambda t: sorted(zip((t.g * (40 // t.unit)).tolist(), map(tuple, t.w.tolist()), t.c.tolist()))
    assert key(whole.merged()) == key(split.merged()) and len(split) > 10


def test_frenkel_kac_series_agrees_with_the_gluing_package():
    X = np.array([root(*steps._unit(8, i)) for i in range(7)])               # E7 in E8
    H2 = np.concatenate([X, root(2, 3, 4, 6, 5, 4, 3, 2)[None, :]])
    mine, rank = sublattice.frenkel_kac_series(e8.SIMPLE2, H2, list(range(7)), "E7", None, 5)
    theirs, _ = gc.regular_sectors(X, "E7", None, H2, list(range(7)), 5)
    assert rank == 7 and mine.unit == theirs.unit
    key = lambda t: sorted(zip(t.g.tolist(), map(tuple, t.w.tolist()), t.c.tolist()))
    assert key(mine) == key(theirs)


# ---------------------------------------------------------------------------
# hosts
# ---------------------------------------------------------------------------

def test_e8_spaces_agree_with_the_gluing_package():
    targets = [("A", 1, 1), ("A", 1, 1), ("A", 1, 11)]
    spec = identify.identification(461)["spec"]
    assert spec["kind"] == "e8_commutant"
    t, coroots = commutants.lattice_factors(spec)
    assert t == targets
    assert hosts.e8_spaces(targets, coroots, 8) == gc.e8_modules(targets, coroots, 8)


def test_e16_spaces_agree_with_the_gluing_package():
    spec = identify.identification(570)["spec"]                     # A1,1 x A1,3 x A2,6, the last one diagonal
    targets, coroots = commutants.lattice_factors(spec)
    pa = {f: (hosts.dynkin_index(s, n, c[:, :8]), c[:, :8]) for f, ((s, n, _), c) in enumerate(zip(targets, coroots))
          if np.any(c[:, :8])}
    pb = {f: (hosts.dynkin_index(s, n, c[:, 8:]), c[:, 8:]) for f, ((s, n, _), c) in enumerate(zip(targets, coroots))
          if np.any(c[:, 8:])}
    assert set(pa) & set(pb) == {2}
    assert hosts.e8_spaces(targets, coroots, 6) == gc.TwoCopies(targets, 6).modules(pa, pb)


@pytest.mark.parametrize("index,host", [(551, "E8+E8"), (510, "E8+E8"), (227, "E8+E8"), (290, "E8")])
def test_spaces_reconstruct_the_host(index, host):
    # sum_lambda B_lambda ch L(lambda) is the character of the host: F4 and B4 split off, D4 by Frenkel-Kac
    sub = commutants.subalgebra(identify.identification(index)["spec"])
    N = 5
    B = commutants.spaces(sub, N)
    assert gc.reconstruction(sub["targets"], B, N) == gc.host_character(host, N)


def test_d16_spaces_agree_with_the_gluing_package():
    sub = commutants.subalgebra(identify.identification(167)["spec"])       # G2 + G2 + G2 in so(7)^3 in so(32)
    assert sub["blocks"] == ["G2,1"] * 3
    H2 = np.concatenate(sub["coroots"])
    B = hosts.d16_spaces(sub["targets"], H2, +1, 4)
    assert B == gc.d16_modules(sub["targets"], H2, +1, 4)
    assert B == hosts.d16_spaces(sub["targets"], H2, -1, 4)                 # a zero weight: both spinor cosets
    assert gc.reconstruction(sub["targets"], B, 4) == gc.host_character("D16+", 4)


def test_d16_spaces_with_a_factor_split_off():
    sub = commutants.subalgebra(identify.identification(497)["spec"])       # A1,7 x C5,1: C5 is split off
    assert sub["targets"] == [("A", 1, 7), ("C", 5, 1)]
    N = 3
    B = commutants.spaces(sub, N)
    assert B == gc.d16_modules(sub["targets"], np.concatenate(sub["coroots"]), +1, N)
    assert gc.reconstruction(sub["targets"], B, N) == gc.host_character("D16+", N)


def test_niemeier_spaces_reconstruct_the_character():
    # sum B ch = J + 744 - 744 + 456: the character of the lattice vertex operator algebra of N(D10 E7^2)
    sub = commutants.subalgebra(identify.identification(250)["spec"])
    assert sub["host"] == "D10E7^2" and sub["c_host"] == 24
    N = 4
    B = commutants.spaces(sub, N)
    assert gc.reconstruction(sub["targets"], B, N) == [1, 456, 196884, 21493760, 864299970]
    # the product of the two parts and the folded diagonal reduction agree
    cols, R = hosts.columns(sub["targets"])
    H = np.zeros((R, 26), dtype=np.int64)
    H[cols[0]] = sub["coroots"][0]
    D = hosts._d_cosets(H[:, :10], N)
    E = hosts._e7_cosets(H[:, 10:18], N)
    direct = reduction.reduce(sr.product(D["s"], E[1], 8 * N), cols[0], "C", 3, 3, N)
    left = reduction.reduce(D["s"], cols[0], "C", 3, 2, N)
    folded = reduction.diagonal_reduce(left, E[1], cols[0], "C", 3, 2, 3, N)
    key = lambda t: sorted(zip(t.g.tolist(), map(tuple, t.w.tolist()), t.c.tolist()))
    assert key(direct.merged()) == key(folded.merged()) and len(folded) > 5


def test_dynkin_index():
    assert hosts.dynkin_index("A", 1, [root(2, 3, 4, 6, 5, 4, 3, 2)]) == 1
    assert hosts.dynkin_index("A", 1, [root(4, 4, 6, 6, 0, 0, 0, 0)]) == 20
    assert hosts.dynkin_index("A", 1, [np.zeros(8, dtype=np.int64)]) == 0
    with pytest.raises(ValueError):
        hosts.dynkin_index("A", 2, [root(1, 0, 0, 0, 0, 0, 0, 0), root(0, 1, 0, 0, 0, 0, 0, 0)])


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------

ADJOINT = {
    "E8>E7A1": {(1, 0, 0, 0, 0, 0, 0, 0): 1, (0, 0, 0, 0, 0, 0, 1, 1): 1, (0, 0, 0, 0, 0, 0, 0, 2): 1},
    "E8>E6A2": {(0, 1, 0, 0, 0, 0, 0, 0): 1, (0, 0, 0, 0, 0, 1, 1, 0): 1, (1, 0, 0, 0, 0, 0, 0, 1): 1,
                (0, 0, 0, 0, 0, 0, 1, 1): 1},
    "E8>G2F4": {(0, 1, 0, 0, 0, 0): 1, (1, 0, 0, 0, 0, 1): 1, (0, 0, 1, 0, 0, 0): 1},      # (14,1) + (7,26) + (1,52)
    "E7>A13F4": {(2, 0, 0, 0, 0): 1, (2, 0, 0, 0, 1): 1, (0, 1, 0, 0, 0): 1},              # (3,1) + (3,26) + (1,52)
    "E7>G2C3": {(0, 1, 0, 0, 0): 1, (0, 0, 2, 0, 0): 1, (1, 0, 0, 1, 0): 1},               # (14,1) + (1,21) + (7,14)
    "E6>G2A22": {(0, 1, 0, 0): 1, (1, 0, 1, 1): 1, (0, 0, 1, 1): 1},                       # (14,1) + (7,8) + (1,8)
    "F4>G2A18": {(0, 0, 2): 1, (1, 0, 4): 1, (0, 1, 0): 1},                                # (1,3) + (7,5) + (14,1)
    "F4>B4M54": {(0, 0, 0, 1): 1, (0, 1, 0, 0): 1},                                        # 16 + 36
    "G2>A1A13": {(2, 0): 1, (0, 2): 1, (1, 3): 1},                                         # (3,1) + (1,3) + (2,4)
    "A21>A14": {(2,): 1, (4,): 1},                                                         # 3 + 5
}


def test_every_step_of_the_specifications_is_known():
    names = set()
    for e in identify.identifications():
        for spec in commutants._own(e["spec"]):
            names.update(steps.step_names(spec))
    fixed = set(steps.EMBEDDINGS) | {"E8>D8", "G2G2>G22M", "B3>G2M54", "SO8>A112", "SO(14)_1>C3,2",
                                     "diagonal C3,1 x C3,2"}
    other = {n for n in names if n not in fixed}
    assert set(steps.EMBEDDINGS) | {"E8>D8"} <= names
    assert other == {"A1,1xA1,12", "A1,1xA1,16", "A1,1xA1,3", "A1,1xA1,8", "A1,3xA1,13", "A1,3xA1,4", "A1,3xA1,8",
                     "A1,4xA1,8", "SO(16)>SO(8)", "SO(18)>SO(7)", "SO(20)>SO(14)", "SO(25)>SO(7)", "SO(32)>SO(7)"}


@pytest.mark.parametrize("name", sorted(steps.EMBEDDINGS))
def test_step_gram_matrix_and_adjoint_representation(name):
    assert steps.check(name) == ADJOINT[name]


@pytest.mark.parametrize("chain,targets", [
    ([["E8>G2F4", ["E8a"], ["g", "f"]]], ["g", "f"]),
    ([["E8>E7A1", ["E8a"], ["e7", "a"]], ["E7>A13F4", ["e7"], ["a3", "f"]]], ["a", "a3", "f"]),
    ([["E8>E7A1", ["E8a"], ["e7", "a"]], ["E7>G2C3", ["e7"], ["g", "c"]]], ["a", "g", "c"]),
    ([["E8>G2F4", ["E8a"], ["g", "f"]], ["F4>G2A18", ["f"], ["g2", "a8"]]], ["g", "g2", "a8"]),
    ([["E8>G2F4", ["E8a"], ["g", "f"]], ["F4>B4M54", ["f"], ["b", "m"]]], ["g", "b"]),
])
def test_cartan_datum_is_unique_in_e8(chain, targets):
    # the only W(E8)-orbit of tuples in the E8 lattice with this Gram matrix whose restriction of the adjoint
    # representation is a character (voaclass.gluing.e8, conditions (C1)-(C3)) is the one of the steps
    slots = steps.run(steps.host_slots("E8")[0], chain)
    tg = tuple((slots[t]["series"], slots[t]["n"], slots[t]["level"]) for t in targets)
    found = e8.joint_cartan_data(tg, None)
    assert len(found) == 1
    mine = e8.canonical([row for t in targets for row in slots[t]["coroots"]])
    theirs = [row for blk in found[0] for row in blk]
    assert all(np.array_equal(a, b) for a, b in zip(mine, theirs))


def test_conformal_subalgebras_have_constant_multiplicity_spaces():
    # E8_1 > G2_1 x F4_1 and E8_1 > E7_1 x A1_3 x F4_1 (through E7 > A1_3 x F4): the commutant is trivial
    slots = steps.run(steps.host_slots("E8")[0], [["E8>G2F4", ["E8a"], ["g", "f"]]])
    B = hosts.e8_spaces([("G2", None, 1), ("F4", None, 1)], [slots["g"]["coroots"], slots["f"]["coroots"]], 6)
    assert B == {(0, 0, 0, 0, 0, 0): [1, 0, 0, 0, 0, 0, 0], (1, 0, 0, 0, 0, 1): [0, 1, 0, 0, 0, 0, 0]}
    slots = steps.run(steps.host_slots("E8")[0], [["E8>E7A1", ["E8a"], ["e7", "a"]], ["E7>A13F4", ["e7"], ["b", "f"]]])
    tg = [("A", 1, 1), ("A", 1, 3), ("F4", None, 1)]
    B = hosts.e8_spaces(tg, [slots[t]["coroots"] for t in ("a", "b", "f")], 6)
    assert all(sum(v) == 1 for v in B.values()) and len(B) == 4
    assert gc.reconstruction(tg, B, 6) == gc.host_character("E8", 6)


def test_orthogonal_and_diagonal_steps():
    slots, c = steps.host_slots("D16+")
    assert c == 16 and slots["D16"]["n"] == 32
    slots = steps.run(slots, [["SO(32)>SO(7)", ["D16"], ["a", "r"]], ["SO(25)>SO(7)", ["r"], ["b", "s"]],
                              ["B3>G2M54", ["a"], ["g", "m"]], ["B3>G2M54", ["b"], ["g2", "m2"]],
                              ["G2G2>G22M", ["g", "g2"], ["gg", "m3"]]])
    assert slots["s"]["n"] == 18 and slots["s"]["frame"].shape == (9, 16)
    assert slots["m"] == steps.COSET and steps.block_key(slots["gg"]) == "G2,2"
    assert (slots["gg"]["coroots"] != 0).sum(axis=1).tolist() == [6, 4]
    # so(8) > sl2 on 5 + 3, and sp(6) on the 14 of so(14)
    e, _ = steps.host_slots("E8")
    s8 = steps.run(e, [["E8>D8", ["E8a"], ["d"]], ["SO(16)>SO(8)", ["d"], ["x", "y"]], ["SO8>A112", ["x"], ["a", "w"]]])
    assert steps.block_key(s8["a"]) == "A1,12" and sorted(abs(s8["a"]["coroots"][0]).tolist()) == [0] * 5 + [4, 4, 8]
    n, _ = steps.host_slots("D10E7^2")
    c3 = steps.run(n, [["SO(20)>SO(14)", ["D10"], ["d7", "d3"]],
                       [{"solve": {"parent": "SO(14)_1", "children": ["C3,2"]}}, ["d7"], ["c"]]])
    assert steps.block_key(c3["c"]) == "C3,2"
    with pytest.raises(ValueError):
        steps.run(steps.host_slots("E8^2")[0], [["E8>E7A1", ["E8a"], ["e", "a"]], ["E8>E7A1", ["E8b"], ["f", "b"]],
                                                ["A1,1xA1,3", ["a", "b"], ["x", "w"]]])        # the levels are 1, 1
    with pytest.raises(ValueError):
        steps.run(steps.host_slots("E8")[0], [["E8>E7A1", ["E8a"], ["e", "a"]], ["E7>A13F4", ["a"], ["x", "f"]]])
    with pytest.raises(KeyError):
        steps.apply("E8>A8", [steps.host_slots("E8")[0]["E8a"]])


def test_subalgebra_of_a_chain():
    sub = commutants.subalgebra(identify.identification(108)["spec"])
    assert sub["host"] == "E8^2" and sub["blocks"] == ["E7,1", "A1,13"]
    a1 = sub["coroots"][1]
    assert hosts.dynkin_index("A", 1, a1[:, :8]) == 1 and hosts.dynkin_index("A", 1, a1[:, 8:]) == 12


# ---------------------------------------------------------------------------
# the current group and the modules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("index", [89, 225, 250, 261, 325, 364, 378, 510, 570, 575])
def test_current_group_agrees_with_the_verlinde_formula(index):
    # blocks with currents of A1, A2, A5, C3, D4, D5, D6, E6, E7; groups of order 1, 2, 4, 6
    sub = commutants.subalgebra(identify.identification(index)["spec"])
    blocks, generators = sub["blocks"], sub["generators"]
    mine = modules.CurrentGroup(blocks, generators)
    theirs = partner.Partner(blocks, [[tuple(l) for l in g] for g in generators])
    assert mine.c == theirs.c and mine.group == theirs.group
    labels = mine.labels()
    assert labels == theirs.labels()
    for lam in labels:
        assert mine.h(lam) == theirs.h(lam)
        for g in mine.group:
            assert mine.act(g, lam) == theirs.act(g, lam)
    assert mine.orbits() == theirs.orbits()


def test_simple_currents_of_e6_and_d4():
    # the three currents of E6,1 form Z_3 and act simply transitively; those of D4 at level 2 form Z_2 x Z_2
    g = modules.CurrentGroup(["E6,1"], [])
    J = ((1, 0, 0, 0, 0, 0),)
    orbit = [g.vacuum, g.act(J, g.vacuum), g.act(J, g.act(J, g.vacuum))]
    assert len(set(orbit)) == 3 and g.act(J, orbit[2]) == g.vacuum
    d = modules.CurrentGroup(["D4,2"], [[[2, 0, 0, 0]], [[0, 0, 2, 0]]])
    assert len(d.group) == 4 and all(d.act(x, x) == d.vacuum for x in d.group)
    assert sorted(s for _, s in d.orbits()) == sorted(s for _, s in partner.Partner(
        ["D4,2"], [[(2, 0, 0, 0)], [(0, 0, 2, 0)]]).orbits())


def test_not_a_simple_current():
    with pytest.raises(ValueError):
        modules.CurrentGroup(["A1,4"], [[[2]]])
    with pytest.raises(ValueError):
        modules.CurrentGroup(["A1,2"], [[[2]]])                # weight 1/2: not integral
    with pytest.raises(ValueError):
        modules.CurrentGroup(["G2,1"], [[[1, 0]]])


def test_conjugate_copies():
    # the two modules of the fixed point of the D-type extension of A1,k are dual to each other for k = 4 mod 8
    assert modules.conjugate_copies(modules.CurrentGroup(["A1,12"], [[[12]]])) == {frozenset({(6,)})}
    assert modules.conjugate_copies(modules.CurrentGroup(["A1,20"], [[[20]]])) == {frozenset({(10,)})}
    assert modules.conjugate_copies(modules.CurrentGroup(["A1,8"], [[[8]]])) == set()
    assert modules.conjugate_copies(modules.CurrentGroup(["A1,1", "A1,12"], [[[0], [12]]])) == \
        {frozenset({(0, 6)}), frozenset({(1, 6)})}


def _fake_spaces(h_mod, c_host):
    """Multiplicity spaces of an imaginary commutant of Ex(A1,8) with the given module weights per orbit."""
    def spaces(N):
        B = {}
        for j in range(0, 9, 2):
            h = F(j * (j + 2), 40)
            orbit = min(j, 8 - j)
            ser = [0] * (N + 1)
            for g in range(N + 1):
                x = g - h - h_mod[orbit]
                if x >= 0 and x.denominator == 1:
                    ser[g] = (2 if orbit == 4 else 1) * (int(x) + 1) if (orbit, int(x)) != (0, 1) else 0
            B[(j,)] = ser
        return B
    return spaces


def test_fixed_point_rules():
    h_mod = {0: F(0), 2: F(4, 5), 4: F(2, 5)}
    rec = modules.analyse(["A1,8"], [[[8]]], _fake_spaces(h_mod, 8), 8, 6)
    assert rec["c"] == F(8) - F(12, 5) and rec["group_order"] == 2 and rec["depth"] >= 6
    assert rec["modules"] == [(0, [1, 0, 3, 4, 5, 6]), (F(2, 5), [1, 2, 3, 4, 5, 6]), (F(2, 5), [1, 2, 3, 4, 5, 6]),
                              (F(4, 5), [1, 2, 3, 4, 5, 6])]
    assert rec["fixed_points"] == [{"h": F(2, 5), "stabilizer": 2, "rule": "positive exponents"}]
    # the same spaces in a host of central charge 24: h - c/24 = 2/5 - 9/10 < 0, and the copies are self-dual
    with pytest.raises(modules.Undetermined):
        modules.analyse(["A1,8"], [[[8]]], _fake_spaces(h_mod, 24), 24, 6)


def test_necessary_conditions_are_checked():
    spec = identify.identification(89)["spec"]
    sub = commutants.subalgebra(spec)
    # the same embedding with the affine algebra itself as double commutant: B_20 contains a vacuum-like vector
    with pytest.raises(modules.Inconsistent):
        modules.modules(sub["blocks"], [], lambda N: commutants.spaces(sub, N), 8, 4)
    # a group that is not there: the orbits are not constant
    spec9 = identify.identification(458)["spec"]                   # A1,11 without extension
    sub9 = commutants.subalgebra(spec9)
    assert sub9["generators"] == []
    rows = commutants.build(spec9, 4)
    assert len(rows) == 12
    with pytest.raises((modules.Inconsistent, ValueError)):
        modules.modules(["A1,12"], [[[12]]], lambda N: commutants.spaces(sub9, N), 8, 4)


def test_specification_errors():
    spec = dict(identify.identification(89)["spec"])
    bad = dict(spec, factors=[dict(spec["factors"][0], level=19)])
    with pytest.raises(ValueError):
        commutants.build(dict(bad, blocks=["A1,19"], generators=[]), 4)
    with pytest.raises(KeyError):
        commutants.build({"kind": "sce"}, 4)
    e16 = identify.identification(332)["spec"]
    f0 = dict(e16["factors"][0])
    f0["pieces"] = [[0, 2, f0["pieces"][0][2]], f0["pieces"][1]]
    with pytest.raises(ValueError):
        commutants.lattice_factors(dict(e16, factors=[f0] + e16["factors"][1:]))
    d16 = identify.identification(497)["spec"]
    with pytest.raises(ValueError):
        commutants.orthogonal_representation(d16["blocks"], d16["rep"][:1] + d16["rep"][2:])


@pytest.mark.parametrize("index", [39, 261, 551])
def test_one_diagonal_factor_is_branched_without_the_product(index):
    # hosts.e8_spaces branches a single factor diagonal in E8 + E8 by reduction.diagonal_reduce; the same spaces from
    # the product of the two theta series of the copies
    from math import lcm
    sub = commutants.subalgebra(identify.identification(index)["spec"])
    targets, N = sub["targets"], 5
    cols, _ = hosts.columns(targets)
    coroots = [np.asarray(c, dtype=np.int64) for c in sub["coroots"]]
    pieces = [{}, {}]
    for f, (s, n, k) in enumerate(targets):
        for c in range(2):
            part = coroots[f][:, 8 * c:8 * c + 8]
            idx = hosts.dynkin_index(s, n, part)
            if idx:
                pieces[c][f] = (idx, part)
    where = [sum(f in p for p in pieces) for f in range(len(targets))]
    assert where.count(2) == 1
    (t1, p1), (t2, p2) = [hosts.copy_series(targets, pieces[c], {f for f in pieces[c] if where[f] == 1}, N)
                          for c in range(2)]
    unit = lcm(t1.unit, t2.unit)
    theta = sr.product(t1.with_unit(unit), t2.with_unit(unit), N * unit)
    f = where.index(2)
    direct = br.read(reduction.reduce(theta, cols[f], *targets[f], N), N, p1 + p2)
    assert hosts.e8_spaces(targets, sub["coroots"], N) == direct
