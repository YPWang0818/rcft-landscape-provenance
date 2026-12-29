"""The gluing-principle exclusions with hosts of central charge 8 and 16 (voaclass.gluing)."""
import itertools
import random
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from voaclass import affine, data, gluing
from voaclass.gluing import analysis, branching, commutant, e8, fixedpoint, partner, series, so32

(DROPPED,) = gluing.DROPPED
EXCLUDED = {220: {"refused": 1},
            "B08-00290/0,1,2": {"refused": 11, "mismatch": 4},
            DROPPED: {"refused": 6, "fixed-point split": 1},       # not a candidate: a vector that stage A drops
            "B12-01183/1,1,0,1": {"refused": 36, "mismatch": 3},
            "B12-01183/2,0,0,1": {"refused": 36, "mismatch": 3}}


# ---------------------------------------------------------------------------
# the candidates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("index", sorted(EXCLUDED, key=str))
def test_excluded(index):
    res = gluing.verify(index)
    assert res["candidate"] == index and res["excluded"] is True
    d = res["details"]
    assert d["partner"]["certified"]
    assert d["outcomes"] == EXCLUDED[index]
    assert all(e["outcome"] != "match" for e in d["embeddings"])


def test_candidate_222_single_embedding_has_larger_double_commutant():
    emb = gluing.verify(220)["details"]["embeddings"]
    assert len(emb) == 1 and "Com(Com) is larger than W" in emb[0]["reason"]
    # the neutral element is the characteristic 00000022 (the principal sl2 of G2 in G2 + F4)
    h = e8.from_root_coordinates(emb[0]["coroots"][0][0])
    assert tuple(int(x) for x in e8.labels(h)) == (0, 0, 0, 0, 0, 0, 2, 2) and e8.ip(h, h) == 56


def test_candidate_222_depends_on_the_sl2_condition():
    # without (C4) the lattice vector 00200000 of norm 56 passes (C1)-(C3) and its multiplicity spaces are the rows
    # of the candidate, to all stored coefficients; it is not the neutral element of an sl2-triple
    res = gluing.verify(220, sl2_test=None, full=True)
    match = [e for e in res["details"]["embeddings"] if e["outcome"] == "match"]
    assert not res["excluded"] and len(match) == 1 and match[0]["depth"] == 17
    h = e8.from_root_coordinates(match[0]["coroots"][0][0])
    lab = tuple(int(x) for x in e8.labels(h))
    assert lab == (0, 0, 2, 0, 0, 0, 0, 0)
    assert not e8.sl2_triple_exists(lab) and lab not in e8.SL2_CHARACTERISTICS


@pytest.mark.parametrize("index", ["B08-00290/0,1,2", DROPPED, "B12-01183/1,1,0,1", "B12-01183/2,0,0,1"])
def test_excluded_without_the_sl2_condition(index):
    assert gluing.verify(index, sl2_test=None)["excluded"]


def test_dropped_vector_fixed_points():
    assert DROPPED == "B12-00579/1,1,1" and data.candidate(DROPPED)["n_1"] == 14
    emb = [e for e in gluing.verify(DROPPED)["details"]["embeddings"] if e["outcome"] == "fixed-point split"]
    assert len(emb) == 1 and emb[0]["n_1"] == 14
    fp = emb[0]["fixed_points"]
    assert fp["status"] == "excluded"
    for rec in fp["explicit_embeddings"]:
        assert (rec["rank_of_V_1"], rec["roots_of_V_1"], rec["dim_V_1"]) == (2, 12, 14)        # V_1 = G2
        by_h = {x["h"]: (x["dim_lowest_space"], x["weyl_orbits_of_nonzero_weights"]) for x in rec["fixed_points"]}
        assert by_h == {"2/5": (8, [6]), "19/35": (10, [6]), "4/35": (2, [])}                   # 7 + 1, 7 + 3, 1 + 1
        assert not rec["candidate_possible"]


def test_positive_control_89():
    res = gluing.verify(89)
    d = res["details"]
    assert not res["excluded"] and d["reproduced"] and d["coefficients_compared"] == 16
    assert d["control_embedding_matches"]
    match = [e for e in d["embeddings"] if e["outcome"] == "match"]
    assert len(match) == 1 and match[0]["depth"] == 17 and match[0]["n_1"] == 24
    # directly: the seven characters from the commutant of the level-20 sl2 with coroot 4a1 + 4a2 + 6a3 + 6a4
    h = e8.from_root_coordinates([4, 4, 6, 6, 0, 0, 0, 0])
    B = commutant.e8_modules([("A", 1, 20)], [h[None, :]], 19)
    rd = affine.root_data("A", 1)
    cand = data.candidate(89)
    rows = Counter((Fraction(x), tuple(c)) for x, c in zip(cand["h"], cand["characters"]))
    got = Counter()
    for lam in range(0, 11, 2):
        ser = B[(lam,)]
        g0 = next(i for i, x in enumerate(ser) if x)
        hv = g0 - affine.conformal_weight(rd, (lam,), 20)
        coef = ser[g0:g0 + 16]
        if lam == 10:                                    # the fixed point: two conjugate modules with equal characters
            assert all(x % 2 == 0 for x in coef)
            got[(hv, tuple(x // 2 for x in coef))] += 2
        else:
            got[(hv, tuple(coef))] += 1
    assert got == rows


@pytest.mark.parametrize("index,base,host", [(452, DROPPED, "E8+E8"), (166, "B08-00290/0,1,2", "E8+E8"), (167, "B08-00290/0,1,2", "D16+"),
                                              (570, "B12-01183/1,1,0,1", "E8+E8"), (571, "B12-01183/1,1,0,1", "D16+")])
def test_other_candidates_on_the_same_data_are_commutants(index, base, host):
    # the method does not exclude everything: these candidates are reproduced by an embedding
    res = gluing.verify(index, case=gluing.CASES[base] if base in gluing.CASES else gluing.DROPPED[base])
    match = [e for e in res["details"]["embeddings"] if e["outcome"] == "match"]
    assert not res["excluded"] and match and {e["host"] for e in match} == {host}
    assert all(e["n_1"] == data.candidate(index)["n_1"] for e in match)


# ---------------------------------------------------------------------------
# the kernels
# ---------------------------------------------------------------------------

def test_theta_series():
    th = series.theta_Dplus(np.zeros((0, 8), dtype=np.int64), 6)
    assert sorted(zip(th.g.tolist(), th.c.tolist())) == [(8 * n, c) for n, c in
                                                         enumerate([1, 240, 2160, 6720, 17520, 30240, 60480])]
    for chi in (1, -1):
        th = series.theta_Dplus(np.zeros((0, 16), dtype=np.int64), 3, chirality=chi)
        assert sorted(zip(th.g.tolist(), th.c.tolist())) == [(0, 1), (8, 480), (16, 61920), (24, 1050240)]
    # refined by a root: the weights of e8 under the sl2 of a root
    th = series.theta_Dplus(np.array([[2, 2, 0, 0, 0, 0, 0, 0]]), 1)
    assert {int(w) // 4: int(c) for g, w, c in zip(th.g, th.w[:, 0], th.c) if g == 8} == {-2: 1, -1: 56, 0: 126, 1: 56,
                                                                                         2: 1}
    assert commutant.host_character("E8", 3) == [1, 248, 4124, 34752]
    assert commutant.host_character("E8+E8", 2) == commutant.host_character("D16+", 2) == [1, 496, 69752]


def test_refined_theta_against_enumeration():
    rng = random.Random(1)
    H2 = np.array([e8.vectors_of_norm(4)[rng.randrange(2160)], e8.vectors_of_norm(6)[rng.randrange(6720)]])
    th = series.theta_Dplus(H2, 3)
    got = {(int(g) // 8, int(a) // 4, int(b) // 4): int(c) for g, (a, b), c in zip(th.g, th.w, th.c)}
    want = Counter()
    for n in (0, 2, 4, 6):
        for v in e8.vectors_of_norm(n):
            want[(n // 2, int(v @ H2[0]) // 4, int(v @ H2[1]) // 4)] += 1
    assert got == dict(want)


@pytest.mark.parametrize("series_,n,N", [("A", 1, 7), ("A", 2, 4), ("G2", None, 3), ("B", 2, 3)])
def test_macdonald_identity(series_, n, N):
    assert branching.macdonald_denominator(series_, n, N) == branching.denominator_by_product(series_, n, N)


def test_known_branchings_of_e8():
    # E7 x A1: V_E8 = (0, 0) + (56, 2)
    T = (("E7", None, 1), ("A", 1, 1))
    (d,) = e8.joint_cartan_data(T)
    B = commutant.e8_modules(T, d, 4)
    assert B == {(0,) * 8: [1, 0, 0, 0, 0], (0, 0, 0, 0, 0, 0, 1, 1): [0, 1, 0, 0, 0]}
    # the multiplicity spaces of E7 alone are the modules of A1 at level 1, those of A1 the modules of E7
    (d,) = e8.joint_cartan_data((("E7", None, 1),))
    B = commutant.e8_modules([("E7", None, 1)], d, 6)
    assert B[(0,) * 7] == affine.wzw_qseries("A", 1, (0,), 1, 6)
    assert B[(0, 0, 0, 0, 0, 0, 1)][1:] == affine.wzw_qseries("A", 1, (1,), 1, 5)
    (d,) = e8.joint_cartan_data((("A", 1, 1),))
    B = commutant.e8_modules([("A", 1, 1)], d, 6)
    assert B[(0,)] == affine.wzw_qseries("E7", None, (0,) * 7, 1, 6)
    assert B[(1,)][1:] == affine.wzw_qseries("E7", None, (0, 0, 0, 0, 0, 0, 1), 1, 5)
    # G2 at level 1: the commutant is F4 at level 1
    (d,) = e8.joint_cartan_data((("G2", None, 1),))
    B = commutant.e8_modules([("G2", None, 1)], d, 5)
    assert B[(0, 0)] == affine.wzw_qseries("F4", None, (0, 0, 0, 0), 1, 5)
    assert B[(1, 0)][1:] == affine.wzw_qseries("F4", None, (0, 0, 0, 1), 1, 4)


@pytest.mark.parametrize("blocks", [["A1,1", "A1,3", "A2,6"], ["A1,5", "A1,8", "E7,1"],
                                    ["A1,1", "A1,3", "G2,1", "G2,1"]])
def test_branchings_reconstruct_the_host(blocks):
    # sum_lambda B_lambda ch L(lambda) = ch H for every Cartan datum, in both hosts of central charge 16
    T = [partner.parse_block(b) for b in blocks]
    eng = gluing._Engine(T)
    N = 3
    embs = list(gluing.e16_embeddings(T)) + list(gluing.d16_embeddings(T))
    assert embs
    for emb in embs:
        B = eng.spaces(emb, N)
        assert commutant.reconstruction(T, B, N) == commutant.host_character(emb["host"], N)


# ---------------------------------------------------------------------------
# Cartan data in e8
# ---------------------------------------------------------------------------

def test_e8_lattice():
    assert [len(e8.vectors_of_norm(n)) for n in (2, 4, 6, 8)] == [240, 2160, 6720, 17520]
    assert e8.CARTAN.tolist() == [[int(affine.root_data("E8").gram[i][j]) for j in range(8)] for i in range(8)]
    assert len(e8.dominant_vectors_of_norm(2)) == 1 and len(e8.dominant_vectors_of_norm(8)) == 2
    # every vector of norm 8 is conjugate to one of the two dominant ones
    dom = {tuple(v) for v in e8.dominant_vectors_of_norm(8)}
    V = e8.vectors_of_norm(8)
    assert all(tuple(e8.dominant(V[t])) in dom for t in range(0, len(V), 97))


def test_lie_algebra_e8():
    # antisymmetry and the Jacobi identity for the brackets of root vectors used by sl2_triple_exists
    R, coords, _ = e8._root_table()

    def br(x, y):
        out = {}
        for a, ca in x.items():
            for b, cb in y.items():
                if isinstance(a, tuple) and isinstance(b, tuple):
                    continue
                if isinstance(a, tuple):
                    v = int(e8.SIMPLE2[a[1]] @ R[b]) // 4
                    out[b] = out.get(b, 0) + ca * cb * v
                elif isinstance(b, tuple):
                    v = int(e8.SIMPLE2[b[1]] @ R[a]) // 4
                    out[a] = out.get(a, 0) - ca * cb * v
                else:
                    r = e8.bracket_root_vectors(a, b)
                    if r is None:
                        continue
                    if r[0] == "h":
                        for i in range(8):
                            out[("h", i)] = out.get(("h", i), 0) + ca * cb * r[1] * coords[a][i]
                    else:
                        out[r[1]] = out.get(r[1], 0) + ca * cb * r[0]
        return {k: v for k, v in out.items() if v}

    def add(*ds):
        o = {}
        for d in ds:
            for k, v in d.items():
                o[k] = o.get(k, 0) + v
        return {k: v for k, v in o.items() if v}
    rng = random.Random(5)
    for _ in range(1500):
        a, b, c = [{rng.randrange(240): 1} if rng.random() < 0.85 else {("h", rng.randrange(8)): 1} for _ in range(3)]
        assert add(br(a, b), br(b, a)) == {}
        assert add(br(a, br(b, c)), br(b, br(c, a)), br(c, br(a, b))) == {}


def test_sl2_characteristics():
    # the computed neutral elements of sl2-triples among the weighted diagrams with labels 0, 1, 2 are Dynkin's 69
    assert len(set(e8.SL2_CHARACTERISTICS)) == 69
    found = {lab for lab in itertools.product(range(3), repeat=8) if any(lab) and e8.sl2_triple_exists(lab)}
    assert found == set(e8.SL2_CHARACTERISTICS)
    by = e8.sl2_characteristics_by_index()
    assert by[1] == {(0, 0, 0, 0, 0, 0, 0, 1)} and by[1240] == {(2,) * 8}
    assert by[28] == {(0, 0, 0, 0, 0, 0, 2, 2)} and len(by[20]) == 2 and 23 not in by
    # dominant vectors of norm 56 with a label 3 are not characteristics either
    labs = [tuple(int(x) for x in e8.labels(v)) for v in e8.dominant_vectors_of_norm(56)]
    assert len(labs) == 6 and [l for l in labs if e8.sl2_triple_exists(l)] == [(0, 0, 0, 0, 0, 0, 2, 2)]


def test_character_test():
    rng = random.Random(3)
    A2 = branching.cartan_matrix(affine.root_data("A", 2))
    G2 = branching.cartan_matrix(affine.root_data("G2"))
    V12, V6, V2 = e8.vectors_of_norm(12), e8.vectors_of_norm(6), e8.vectors_of_norm(2)
    for trial in range(600):
        if trial % 2:
            H, A = np.array([V12[rng.randrange(len(V12))], V12[rng.randrange(len(V12))]]), A2
        else:
            H, A = np.array([V6[rng.randrange(len(V6))], V2[rng.randrange(len(V2))]]), G2
        W = np.concatenate([(e8.roots() @ H.T) // 4, np.zeros((8, 2), dtype=np.int64)])
        slow = e8.character_decomposition(A, Counter(map(tuple, W.tolist()))) is not None
        assert e8.is_character(A, W) == slow


def test_joint_cartan_data_lists_every_orbit_once():
    # sl3 of index 2: every pair (h_1, h_2) of the lattice with the Gram matrix [[4, -2], [-2, 4]] is conjugate to
    # exactly one listed pair (all conditions other than the Gram matrix switched off)
    T = (("A", 2, 2),)
    listed = e8.joint_cartan_data(T, None, False)
    keys = [tuple(map(tuple, d[0].tolist())) for d in listed]
    assert len(set(keys)) == len(keys)
    V = e8.vectors_of_norm(4)
    rng = random.Random(2)
    seen = set()
    for _ in range(300):
        a = V[rng.randrange(len(V))]
        partners = V[(V @ a) == -8]
        b = partners[rng.randrange(len(partners))]
        c = tuple(tuple(int(x) for x in v) for v in e8.canonical([a, b]))
        assert c in keys
        seen.add(c)
    assert seen == set(keys)
    # counts for the pieces that occur: one regular E7 (with its A1), one G2 of index 1, two sl3 data of index 6
    assert len(e8.joint_cartan_data((("E7", None, 1), ("A", 1, 1)))) == 1
    assert len(e8.joint_cartan_data((("G2", None, 1),))) == 1
    assert len(e8.joint_cartan_data((("A", 2, 6),))) == 2
    assert len(e8.joint_cartan_data((("A", 1, 28),))) == 1 and len(e8.joint_cartan_data((("A", 1, 20),))) == 2
    assert e8.joint_cartan_data((("A", 1, 23),)) == [] and e8.joint_cartan_data((("E7", None, 1), ("A", 1, 2))) == []


# ---------------------------------------------------------------------------
# so(32)
# ---------------------------------------------------------------------------

def test_orthogonal_representations():
    for s, n in (("A", 1), ("A", 2), ("G2", None), ("B", 2), ("D", 4)):
        for p in so32.irreps(s, n, 32):
            assert p.dim == affine.weyl_dimension(affine.root_data(s, n), p.hw)
    by = {p.hw: p for p in so32.irreps("A", 1, 32)}
    assert (by[(1,)].index, by[(1,)].fs, by[(2,)].index, by[(2,)].fs) == (1, -1, 4, 1)
    by = {p.hw: p for p in so32.irreps("G2", None, 32)}
    assert (by[(1, 0)].dim, by[(1, 0)].index, by[(1, 0)].fs) == (7, 2, 1)
    # E7 at level 1 has no orthogonal representation of dimension 32 at all: only V_{E8+E8} hosts such a partner
    assert so32.irreps("E7", None, 32) == ()
    assert so32.orthogonal_representations([("A", 1, 5), ("A", 1, 8), ("E7", None, 1)]) == []
    T = [("A", 1, 1), ("A", 1, 3), ("G2", None, 1), ("G2", None, 1)]
    reps = so32.orthogonal_representations(T)
    assert len(reps) == 4
    assert len(so32.orthogonal_representations([("A", 1, 1), ("A", 1, 3), ("A", 2, 6)])) == 8
    for rep in reps:
        H2 = so32.coroot_coordinates(rep, T)
        G = (H2 @ H2.T) // 4
        want = np.zeros((6, 6), dtype=np.int64)
        want[0, 0], want[1, 1] = 2, 6
        want[2:4, 2:4] = e8.coroot_gram("G2", None, 1)
        want[4:6, 4:6] = e8.coroot_gram("G2", None, 1)
        assert np.array_equal(G, want)


# ---------------------------------------------------------------------------
# the partner
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("index", sorted(gluing.CASES, key=str))
def test_partner_certificate(index):
    case = gluing.CASES[index]
    cand = data.candidate(index)
    prt = partner.Partner(case["blocks"], case["generators"])
    cert = partner.certify(prt, cand["atlas_id"], cand["c"], case["host"])
    assert cert["certified"] and cert["rank_W"] == cand["rank"] and cert["bijection"][0] == 0
    assert prt.c + Fraction(cand["c"]) == case["host"]
    assert sum(s for _, s in prt.orbits()) == cand["rank"]
    # a wrong partner is not certified
    assert not partner.certify(prt, cand["atlas_id"], cand["c"], case["host"] + 8)["certified"]


def test_partner_structure():
    prt = partner.Partner(["A1,1", "A1,3", "A2,6"], [[[1], [3], [0, 6]]])
    assert len(prt.group) == 6
    assert [(comp, len(g)) for comp, g in prt.components()] == [([0, 1], 2), ([2], 3)]
    fixed = [(orb, s) for orb, s in prt.orbits() if s > 1]
    assert len(fixed) == 2 and all(s == 3 and orb[0][2] == (2, 2) for orb, s in fixed)
    # a wrong datum
    other = partner.Partner(["A1,28"], [[[28]]])
    assert not partner.certify(other, data.candidate(89)["atlas_id"], data.candidate(220)["c"], 8)["certified"]
    # Kac-Peterson S of A1 at level 1 and of G2 at level 1
    S = partner.block_data("A1,1")["S"]
    assert abs(complex(S[0][0]) - 2 ** -0.5) < 1e-30 and abs(complex(S[1][1]) + 2 ** -0.5) < 1e-30
    S = partner.block_data("G2,1")["S"]
    phi = (1 + 5 ** 0.5) / 2
    assert abs(complex(S[0][1]) / complex(S[0][0]) - phi) < 1e-12


# ---------------------------------------------------------------------------
# modules and matching
# ---------------------------------------------------------------------------

def test_refusal_conditions():
    prt = partner.Partner(["A1,28"], [[[28]]])
    N = 5
    # a table that passes on the computed range: only the vacuum space is non-zero up to L_0 = 5
    good = {(0,): [1, 10, 53, 245, 874, 2987]}
    mods = analysis.modules(prt, good, N)
    assert sum(m["stabilizer"] for m in mods) == 9
    with pytest.raises(analysis.Refused, match="monodromy"):
        analysis.modules(prt, {**good, (1,): [0, 1, 0, 0, 0, 0]}, N)
    with pytest.raises(analysis.Refused, match="larger than W"):             # h_10 = 1: a second vacuum
        analysis.modules(prt, {**good, (10,): [0, 1, 0, 0, 0, 0]}, N)
    with pytest.raises(analysis.Refused, match="differ"):                    # h_12 = 7/5, h_16 = 12/5
        analysis.modules(prt, {**good, (12,): [0, 0, 1, 0, 0, 0]}, N)
    analysis.modules(prt, {**good, (12,): [0, 0, 1, 4, 0, 0], (16,): [0, 0, 0, 1, 4, 0]}, N)
    with pytest.raises(analysis.Refused, match="negative branching"):
        analysis.modules(prt, {(0,): [1, -1, 0, 0, 0, 0]}, N)
    with pytest.raises(analysis.Refused, match="negative conformal weight"):
        analysis.modules(prt, {**good, (12,): [0, 1, 0, 0, 0, 0]}, N)


def test_matching_with_fixed_points():
    rows = [(Fraction(0), [1, 3, 5]), (Fraction(1, 2), [2, 4, 6]), (Fraction(1, 2), [1, 1, 1]),
            (Fraction(3, 2), [5, 5, 5])]
    mods = [{"orbit": [[0]], "stabilizer": 1, "h_lambda": Fraction(0),
             "values": {Fraction(0): 1, Fraction(1): 3, Fraction(2): 5}},
            {"orbit": [[1]], "stabilizer": 2, "h_lambda": Fraction(1, 2),
             "values": {Fraction(1, 2): 3, Fraction(3, 2): 5, Fraction(5, 2): 7}},
            {"orbit": [[2]], "stabilizer": 1, "h_lambda": Fraction(1, 2),
             "values": {Fraction(1, 2): 0, Fraction(3, 2): 5, Fraction(5, 2): 5}}]
    assert analysis.match(mods, rows) == [(0,), (1, 2), (3,)]
    assert analysis.match(mods, rows, split_ok=lambda m, r: False) is None
    mods[1]["values"][Fraction(5, 2)] = 8
    assert analysis.match(mods, rows) is None and "h = 1/2" in analysis.first_mismatch(mods, rows)
    assert fixedpoint._pack([6], [4, 4]) is False and fixedpoint._pack([6], [7, 1]) and fixedpoint._pack([], [1, 1])


def test_principal_system_and_weyl_orbits():
    # the neutral element of the principal sl2 of a regular A2: twice the highest root of the A2
    a, b = e8.SIMPLE2[0], e8.SIMPLE2[2]
    Pi, c = fixedpoint.principal_system(2 * (a + b))
    assert len(Pi) == 2 and c == [2, 2] and e8.ip(Pi[0], Pi[1]) == -1
    assert len(fixedpoint.orthogonal_lattice(Pi)) == 6
    # orbits of the Weyl group of A2 on the weights of 3 + 3bar + two zeros, in fundamental-weight coordinates
    gram = [[Fraction(2), Fraction(-1)], [Fraction(-1), Fraction(2)]]
    roots = [(2, -1), (-1, 2), (1, 1), (-2, 1), (1, -2), (-1, -1)]
    wts = {(1, 0): 1, (-1, 1): 1, (0, -1): 1, (0, 1): 1, (1, -1): 1, (-1, 0): 1, (0, 0): 2}
    assert sorted(len(o) for o in fixedpoint.weyl_orbits(wts, roots, gram)) == [3, 3]
