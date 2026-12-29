"""Orbifolds, commutants in orbifolds, mirror extensions and extensions of Heisenberg cosets (voaclass.orbifolds)."""
from collections import Counter
from fractions import Fraction as F

import pytest

from voaclass import affine, identify, orbifolds
from voaclass.gluing import branching as gluing_branching
from voaclass.orbifolds import blocks as bl
from voaclass.orbifolds import commutant, cosets, fixedpoint, inner, mirror
from voaclass.orbifolds import refined as rf

CANDIDATES = {
    78: "inner_orbifold", 147: "inner_orbifold", 197: "inner_orbifold", 198: "inner_orbifold",
    217: "inner_orbifold", 268: "inner_orbifold", 336: "inner_orbifold",
    372: "inner_orbifold", 394: "inner_orbifold", 503: "inner_orbifold", 571: "inner_orbifold",
    160: "so3_orbifold", 310: "so3_orbifold", 368: "so3_orbifold", 487: "so3_orbifold", 374: "s3_orbifold",
    492: "fixed_point_subalgebra", 493: "fixed_point_subalgebra",
    376: "orbifold_commutant", 549: "orbifold_commutant",
    398: "mirror_extension", 454: "mirror_extension",
    249: "u1_coset_extension", 365: "sl3_parafermion_extension",
}


def spec_of(index):
    return identify.identification(index)["spec"]


# ---------------------------------------------------------------------------
# the candidates
# ---------------------------------------------------------------------------

def test_the_candidates_of_this_family():
    assert set(orbifolds.candidates()) == set(CANDIDATES)
    assert {identify.FAMILIES[k] for k in orbifolds.KINDS} == {"orbifolds"}


@pytest.mark.parametrize("index", sorted(CANDIDATES))
def test_candidate_identified(index):
    res = identify.verify(index, 16)
    assert res["kind"] == CANDIDATES[index]
    assert res["identified"] is True, f"candidate {index} ({res['description']}) is not reproduced"


@pytest.mark.parametrize("index", [198, 310, 374, 493, 549, 454, 249])
def test_depth_does_not_change_the_coefficients(index):
    spec = spec_of(index)
    short = Counter((h, tuple(s)) for h, s in orbifolds.build(spec, 9))
    long = Counter((h, tuple(s[:9])) for h, s in orbifolds.build(spec, 21))
    assert short == long


def test_main_prints_one_line_per_candidate(capsys):
    from voaclass.orbifolds.__main__ import main
    assert main(["493", "454"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2 and all("identified on 16 coefficients" in line for line in out)


# ---------------------------------------------------------------------------
# refined affine characters
# ---------------------------------------------------------------------------

REFINED = [("A", 1, 3, (1,), (1,)), ("A", 2, 2, (1, 0), (1, 0)), ("A", 2, 2, (1, 1), (3, 7)),
           ("G2", None, 3, (0, 0), (1, 0)), ("G2", None, 2, (1, 0), (0, 1)), ("G2", None, 3, (1, 0), (2, 3)),
           ("B", 2, 3, (0, 2), (1, 0)), ("C", 3, 2, (0, 1, 0), (0, 1, 0)), ("A", 3, 1, (0, 1, 0), (1, 0, 1)),
           ("B", 4, 1, (0, 0, 0, 1), (0, 0, 0, 1)), ("F4", None, 1, (0, 0, 0, 1), (3, 6, 4, 3))]


@pytest.mark.parametrize("series,n,k,lam,f", REFINED)
def test_refined_character_sums_to_the_character(series, n, k, lam, f):
    N = 10
    levels = rf.projected_character(series, n, k, lam, f, N)
    assert [sum(d.values()) for d in levels] == affine.wzw_qseries(series, n, lam, k, N)
    assert all(c > 0 for d in levels for c in d.values())
    # the charges are symmetric (the Weyl group contains -1 or the module is paired with its dual of equal character)
    if series != "A" or n == 1:
        assert all(d.get(-e) == c for d in levels for e, c in d.items())


@pytest.mark.parametrize("series,n,k,lam", [("A", 1, 4, (2,)), ("A", 2, 3, (1, 1)), ("G2", None, 2, (0, 1)),
                                            ("B", 2, 2, (1, 0)), ("C", 3, 1, (0, 0, 1))])
def test_weight_multiplicities(series, n, k, lam):
    N = 6
    levels = rf.weight_multiplicities(series, n, k, lam, N)
    rd = affine.root_data(series, n)
    assert [sum(d.values()) for d in levels] == affine.wzw_qseries(series, n, lam, k, N)
    assert sum(levels[0].values()) == affine.weyl_dimension(rd, lam) and levels[0][tuple(lam)] == 1
    # invariance under the Weyl group, and agreement with the projections along singular and generic directions
    L = rf.lie(series, n)
    W, _ = L.weyl_group()
    for d in levels[:4]:
        for mu, c in d.items():
            assert all(d.get(tuple(int(x) for x in (list(mu) @ M))) == c for M in W)
    lazy = rf.weight_character(series, n, k, lam, N, sparse=True)
    assert all(lazy.mult(t, mu) == c for t in (0, 3, N) for mu, c in levels[t].items())
    assert lazy.mult(2, tuple(x + 1 for x in lam)) == levels[2].get(tuple(x + 1 for x in lam), 0)
    assert lazy.mult(1, (1000,) * L.rank) == 0 and lazy.mult(N + 1, tuple(lam)) == 0
    for f in ([1] + [0] * (L.rank - 1), [0] * (L.rank - 1) + [1], list(range(2, L.rank + 2))):
        proj = rf.projected_character(series, n, k, lam, f, N)
        for t in range(N + 1):
            want = Counter()
            for mu, c in levels[t].items():
                want[sum(a * b for a, b in zip(f, mu))] += c
            assert dict(want) == proj[t]


def test_frenkel_kac_for_sl2_level_one():
    # L(0) of sl2 at level 1 is the lattice vertex operator algebra of sqrt(2) Z: the weight 2m alpha/2 occurs
    # p(t - m^2) times at grade t
    p = bl.inverse_phi(12)
    levels = rf.weight_multiplicities("A", 1, 1, (0,), 11)
    for t, d in enumerate(levels):
        assert d == {(2 * m,): p[t - m * m] for m in range(-3, 4) if m * m <= t}


def test_zero_form_is_the_kac_peterson_character():
    for series, n, k, lam in [("A", 2, 2, (1, 0)), ("G2", None, 1, (1, 0)), ("B", 3, 1, (0, 0, 1))]:
        enc = rf.affine_encoded(series, n, k, lam, (0,) * rf.lie(series, n).rank, 8)
        assert [d.get(0, 0) for d in enc.levels()] == affine.wzw_qseries(series, n, lam, k, 8)


@pytest.mark.parametrize("series,n", [("A", 1), ("A", 2), ("B", 2), ("G2", None), ("C", 3)])
def test_denominator_is_macdonalds_identity(series, n):
    N = 5
    mine = {}
    for nu, terms in rf.denominator_terms(series, n, N).items():
        for g, c in terms:
            mine[(g, nu)] = mine.get((g, nu), 0) + c
    mine = {k: v for k, v in mine.items() if v}
    assert mine == {(g, nu): c for g, nu, c in gluing_branching.macdonald_denominator(series, n, N)}
    if (series, n) in (("A", 1), ("A", 2), ("G2", None)):
        assert mine == {(g, nu): c for g, nu, c in gluing_branching.denominator_by_product(series, n, 3)
                        } | {k: v for k, v in mine.items() if k[0] > 3}


def test_encoded_products_and_sums():
    B, N = 41, 4
    a = rf.affine_encoded("A", 1, 2, (0,), (1,), N, B)
    b = rf.affine_encoded("A", 1, 3, (1,), (1,), N, B)
    la, lb = a.levels(), b.levels()
    want = [Counter() for _ in range(N + 1)]
    for i in range(N + 1):
        for j in range(N + 1 - i):
            for e1, c1 in la[i].items():
                for e2, c2 in lb[j].items():
                    want[i + j][e1 + e2] += c1 * c2
    assert (a * b).levels() == [dict(w) for w in want]
    assert (a * b).coefficient(2, 1) == want[2][1]
    assert a.shifted(2).levels() == [{}, {}] + la[:3]
    assert (a + a.shifted(1)).levels()[1] == dict(Counter(la[1]) + Counter(la[0]))
    plain = rf.Encoded.from_series([1, 2, 3, 4, 5], B, N)
    assert (plain * a).levels()[1] == dict(Counter({e: 2 * c for e, c in la[0].items()}) + Counter(la[1]))
    with pytest.raises(ValueError):
        rf.affine_encoded("A", 1, 2, (0,), (1,), N, 5)                 # the base does not separate the grades


def test_cartan_elements():
    hw, h2 = rf.cartan_element("A", 1, [1], 2)
    assert hw == (F(1, 4),) and h2 == F(1, 8)
    # G2: alpha_1 is short; (h, alpha_1) = 1/3 gives k |h|^2 / 2 = 1 at level 3 (type 0 for the order 3)
    assert rf.cartan_element("G2", None, [1, 0], 3)[1] == F(2, 3)
    assert rf.cartan_element("G2", None, [0, 1], 2)[1] == F(1, 2)
    assert rf.pairing("A", 2, [1, 0], 1, [0, 1], 1) == F(1, 3)
    assert rf.parse("G2,3") == ("G2", None, 3) and rf.parse("A1,24") == ("A", 1, 24)
    mu = (3, -5, 2)
    assert rf.unpack(sum(c * x for c, x in zip((99, 9, 1), mu)), (99, 9, 1), (7, 5, 4)) == mu


# ---------------------------------------------------------------------------
# blocks and simple-current extensions
# ---------------------------------------------------------------------------

def test_blocks():
    ising = bl.block("M(4,3)")
    assert ising.c == F(1, 2) and sorted(ising.h(l) for l in ising.labels()) == [0, F(1, 16), F(1, 2)]
    assert ising.series((1, 1), 9) == [1, 0, 1, 1, 2, 2, 3, 3, 5]
    assert ising.act((1, 3), (1, 1)) == ising.canon((1, 3)) and ising.act((1, 3), (1, 2)) == (1, 2)
    u = bl.block("U1(10)")
    assert u.h(3) == F(9, 20) and u.h(7) == F(9, 20) and u.act(5, 7) == 2
    assert u.series(0, 6) == [1, 1, 2, 3, 5, 9]                       # 1 / phi, and two vectors of norm 10 at q^5
    a = bl.block("A2,1")
    assert sorted(a.currents()) == [(0, 0), (0, 1), (1, 0)] and a.act((1, 0), (1, 0)) == (0, 1)
    assert bl.block("G2,3").currents() == [(0, 0)]
    assert bl.phi(8) == [1, -1, -1, 0, 0, 1, 0, 1]
    assert bl.multiply(bl.phi(12), bl.inverse_phi(12), 12) == [1] + [0] * 11


def test_extension_of_sl2_level_4_is_sl3_level_1():
    # the conformal embedding A1,4 in A2,1: Ex(A1,4) has the three modules of A2,1; L(2) is a fixed point
    mods = bl.extension_modules(["A1,4"], [[[4]]])
    assert [(m["h"], m["stab"], m["copy"]) for m in mods] == [(0, 1, 0), (F(1, 3), 2, 0), (F(1, 3), 2, 1)]
    a2 = bl.block("A2,1")
    for m, lab in zip(mods, [(0, 0), (1, 0), (0, 1)]):
        assert bl.extension_character(["A1,4"], m["orbit"], 12) == (a2.h(lab), a2.series(lab, 12))
    with pytest.raises(ValueError):
        bl.extension_modules(["A1,3"], [[[3]]])                        # the current has weight 3/4
    assert len(bl.current_group(["A1,1", "A1,23"], [((1,), (23,))])) == 2


# ---------------------------------------------------------------------------
# inner orbifolds
# ---------------------------------------------------------------------------

def test_weight_one_spaces_of_inner_orbifolds():
    # G2,3 / Z3 has the weight-one Lie algebra D4 (dimension 28): the twisted sectors add 10 + 10 to the fixed A2
    out, order, K = inner.sectors(["G2,3"], [], {"G2,3": [[1, 0], 3]}, 4)
    assert (order, K) == (3, 2) and out[0]["h"] == 0 and out[0]["series"][:2] == [1, 28]
    assert len(out) == len(bl.block("G2,3").labels())
    # (G2,1 x G2,2) / Z3: V_1 = F4 as (8,1) + (1,8) + (6,3) + (6bar,3bar)
    out, order, K = inner.sectors(["G2,1", "G2,2"], [], {"G2,1": [[1, 0], 3], "G2,2": [[1, 0], 3]}, 3)
    assert out[0]["series"][:2] == [1, 52]


def test_inner_orbifold_does_not_depend_on_the_representatives_of_j():
    for keys, gens, h in [(["A1,8"], [[[8]]], {"A1,8": [[1], 2]}), (["G2,3"], [], {"G2,3": [[1, 0], 3]}),
                          (["A1,1", "A1,23"], [[[1], [23]]], {"A1,1": [[1], 3], "A1,23": [[1], 3]})]:
        a, order, _ = inner.sectors(keys, gens, h, 6)
        b, _, _ = inner.sectors(keys, gens, h, 6, js=list(range(1, order + 1)))
        assert [(m["h"], m["series"]) for m in a] == [(m["h"], m["series"]) for m in b]


def test_type_zero_is_required():
    with pytest.raises(ValueError, match="type 0"):
        inner.sectors(["A1,4"], [], {"A1,4": [[1], 2]}, 4)
    with pytest.raises(ValueError, match="type 0"):
        inner.so3_modules({"blocks": ["A1,4"], "generators": [[[4]]], "S": [0], "group": "K"}, 4)
    with pytest.raises(ValueError):
        inner.sectors(["M(4,3)"], [], {"M(4,3)": [[1], 2]}, 4)
    # the rotation by pi has type 0 on L_sl2(8) but order 4 on the modules of odd highest weight
    with pytest.raises(ValueError, match="not the identity on a module"):
        inner.sectors(["A1,8"], [], {"A1,8": [[1], 2]}, 4)
    out, order, K = inner.sectors(["A1,8"], [[[8]]], {"A1,8": [[1], 2]}, 4)
    assert (order, K, len(out)) == (2, 1, 4)                           # L(0) + L(8), L(2) + L(6), L(4) twice


def test_refined_modules_of_an_extension():
    # Ex(A1,4) = A2,1 refined by the Cartan element of sl2: the vacuum module has 8 currents with charges of sl3
    mods, D, K = inner.refined_modules(["A1,4"], [[[4]]], {"A1,4": [[1], 1]}, 3)
    assert D == 2 and K == 2
    assert mods[0][2][1] == {-4: 1, -2: 2, 0: 2, 2: 2, 4: 1}
    assert mods[1][2] == mods[2][2]                                    # the two copies of the fixed point


def test_klein_orbifold_fixed_points():
    # A1,24^D // K: no currents, and the two copies of the fixed point L(12) are the average 3, 16, 45, 126, 301
    mods = inner.so3_modules(spec_of(160), 6)
    assert Counter(m["status"] for m in mods) == {"formula": 6, "average": 2}
    assert mods[0]["h"] == 0 and mods[0]["series"][:2] == [1, 0]
    assert all(m["series"][:5] == [3, 16, 45, 126, 301] for m in mods if m["status"] == "average")
    # A1,32^D // K: the fixed point has exponent 0 and the copies differ by the constant 3
    mods = inner.so3_modules(spec_of(310), 6)
    const = sorted((m["h"], m["series"]) for m in mods if m["status"] == "constant")
    assert len(const) == 2 and const[1][0] == const[0][0] + 1
    assert const[0][1][:4] == [3, 6, 26, 72] and const[1][1][:3] == [6, 26, 72]
    # Ex(A1,1 x A1,23) // K: no fixed components
    assert {m["status"] for m in inner.so3_modules(spec_of(368), 4)} == {"formula"}


def test_s3_orbifold_of_a11_g23():
    # candidate 374: (A1,1 x G2,3) // S_3, twelve modules, n_1 = 24
    mods = inner.s3_modules(spec_of(374), 6)
    assert len(mods) == 12 and mods[0]["h"] == 0 and mods[0]["series"][:4] == [1, 24, 211, 1348]
    # the subalgebra A1,1 x U~^sigma, U~ = G2,3 // <g> (candidate 78) and sigma induced by w: the character of
    # U~^sigma = G2,3^{S_3} + G2,3(g)^{<g>} is (chi(N_3) + 2 chi(G2,3^w) - chi(G2,3)) / 2
    N = 6
    keys = ["G2,3"]

    def invariant(hspec):
        refined, D, _ = inner.refined_modules(keys, [], hspec, N)
        return [sum(m for e, m in lev.items() if e % D == 0) for lev in refined[0][2]][:N]
    fixed_w = invariant({"G2,3": [[0, 1], 2]})
    assert fixed_w[1] == 6                                         # so(4), the centralizer of the involution of g2
    chi = bl.extension_character(keys, bl.extension_modules(keys, [])[0]["orbit"], N)[1]
    n3 = inner.sectors(keys, [], {"G2,3": [[1, 0], 3]}, N)[0][0]["series"]
    assert n3[1] == 28                                             # U~_1 = so(8)
    fixed = [(x + 2 * b - c) // 2 for x, b, c in zip(n3, fixed_w, chi)]
    # 13 = dim so(3) + so(5): sigma is the outer involution of so(8) with that fixed algebra
    assert fixed == [1, 13, 84, 441, 1875, 7023]
    # V_1 = sl2 (A1,1) + 13 + 8 from L(1) x (U~^sigma)_J
    assert mods[0]["series"][1] == 3 + fixed[1] + 8


def test_s3_orbifold_conditions():
    g2 = {"blocks": ["G2,3"], "generators": [], "h3": {"G2,3": [[1, 0], 3]}, "h2": {"G2,3": [[0, 1], 2]}}
    with pytest.raises(ValueError, match="type 0"):               # the involution needs the A1,1 component
        inner.s3_modules(g2, 4)
    a2 = {"blocks": ["A2,3"], "generators": [], "h3": {"A2,3": [[1, 1], 3]}, "h2": {"A2,3": [[1, 0], 2]}}
    with pytest.raises(NotImplementedError):
        inner.s3_modules(a2, 4)


# ---------------------------------------------------------------------------
# fixed points of theta x inner
# ---------------------------------------------------------------------------

def test_theta_series():
    n = 12
    direct = [1] + [0] * (n - 1)
    for k in range(1, n):                                              # 1 / (1 + q^k)
        direct = bl.multiply(direct, [(-1) ** (t // k) if t % k == 0 else 0 for t in range(n)], n)
    assert fixedpoint.theta_trace(n) == direct
    assert fixedpoint.twisted_heisenberg(9) == [1, 1, 1, 2, 2, 3, 4, 5, 6]     # partitions into odd parts


def test_inner_trace_and_flow_of_sl2():
    # exp(i pi J^3_0) on L(0) of sl2 at level 1 = V_{sqrt(2) Z}: the sign (-1)^m on the charge 2m
    p = bl.inverse_phi(10)
    want = [sum((-1) ** m * p[t - m * m] for m in range(-3, 4) if m * m <= t) for t in range(10)]
    assert fixedpoint.inner_trace("A1,1", (0,), [1], 10) == want
    # Delta(alpha / 4) L(0) at level 1: L_0 -> L_0 + m / 2 + 1 / 16 on the charge 2m; lowest weight 0 - 1/4 + ... = 1/16
    flow = fixedpoint.flowed("A1,1", (0,), [1], 3)
    assert min(flow) == F(1, 16) and all((4 * (w - F(1, 16))).denominator == 1 for w in flow)
    assert sum(c for w, c in flow.items() if w == F(1, 16)) == 1


def test_fixed_point_subalgebra_sectors():
    spec = spec_of(493)
    mods = fixedpoint.modules(spec["blocks"], spec["generators"], {"A1,3": [[1], 2]}, 8)
    assert Counter(s.split()[0] for _, _, s in mods) == {"untwisted": 8, "twisted": 4}
    vac = min(mods, key=lambda m: m[0])
    assert vac[0] == 0 and vac[1][:2] == [1, 1]                        # n_1 = 1: the fixed current
    with pytest.raises(ValueError):
        fixedpoint.fixed_point_subalgebra(dict(spec, involution={"A1,3": [[1], 2]}), 4)


# ---------------------------------------------------------------------------
# branching and commutants
# ---------------------------------------------------------------------------

def _reconstruct(levels, sub, depth):
    """sum_eta ch L(eta) B_eta as a series in q (the weights forgotten)."""
    keys = [commutant.factor_key(s, r, lev) for s, r, lev, _ in sub]
    tot = [0] * (depth + 1)
    for eta, acc in commutant.branch(levels, sub, depth).items():
        ser = bl.product_series(keys, eta, depth + 1)
        for g, c in acc.items():
            for t in range(depth + 1 - g):
                tot[g + t] += c * ser[t]
    return tot


@pytest.mark.parametrize("big,lam,sub", [
    ("G2,3", (1, 0), [("A", 2, 3, [[0, 1], [1, 1]])]),                # the long-root sl3
    ("G2,1", (0, 0), [("A", 1, 1, [[0, 1]])]),                         # a long-root sl2
    ("B2,2", (0, 1), [("A", 1, 2, [[1, 0]]), ("A", 1, 2, [[1, 1]])]),  # so(4) in so(5)
    ("A2,2", (1, 1), [("A", 1, 2, [[1, 1]])]),
])
def test_branching_reconstructs_the_character(big, lam, sub):
    series, n, k = rf.parse(big)
    depth = 7
    sub = [(s, r, lev, [[F(x) for x in c] for c in crs]) for s, r, lev, crs in sub]
    levels = rf.weight_multiplicities(series, n, k, lam, depth)
    assert _reconstruct(levels, sub, depth) == affine.wzw_qseries(series, n, lam, k, depth)


def test_goddard_kent_olive():
    # sl2_1 x sl2_1 > sl2_2 (diagonal): the multiplicity spaces are the modules of the Ising model
    src = mirror.DiagonalSource(["A1,1", "A1,1"], [], (0, 1))
    ising = bl.block("M(4,3)")
    got = {}
    for w in src.labels():
        for eta, acc in src.branching(w, 9).items():
            h0 = min(acc)
            got[(w, eta)] = (h0 - bl.block("A1,2").h(eta[0]), [acc.get(h0 + t, 0) for t in range(8)])
    assert got[(((0,), (0,)), ((0,),))] == (0, ising.series((1, 1), 8))
    assert got[(((0,), (0,)), ((2,),))] == (F(1, 2), ising.series((1, 3), 8))
    assert got[(((0,), (1,)), ((1,),))] == (F(1, 16), ising.series((1, 2), 8))
    assert len(got) == 6


def test_orbifold_refined_by_weights_agrees_with_the_sectors():
    out, _, _ = inner.sectors(["G2,3"], [], {"G2,3": [[1, 0], 3]}, 6)
    ref = commutant.refined_orbifold("G2,3", [1, 0], 3, 5)
    assert sorted((m["h"], m["series"]) for m in out) == \
        sorted((w0, [sum(d.values()) for d in levels]) for w0, levels in ref.values())
    # the 28 currents of G2,3 / Z3 form the roots of D4 and a Cartan subalgebra of rank 2 in these coordinates
    assert sum(ref[(0, 0)][1][1].values()) == 28 and ref[(0, 0)][1][1][(0, 0)] == 4


def test_commutants_in_the_orbifold_of_g2_level_3():
    for index, c_sub in ((376, 1), (549, F(14, 5))):
        spec = spec_of(index)
        mods = commutant.commutant_modules(spec["base"], spec["h"][0], spec["h"][1], commutant.factors(spec["sub"]), 6)
        assert len(mods) == 12 and min(h for h, _, _ in mods) == 0
        # c = 6 - c(H): the candidate has this central charge
        assert F(identify.data.candidate(index)["c"]) == 6 - c_sub
    with pytest.raises(ArithmeticError):
        commutant.branch([{(1, 0): 1}], [("A", 1, 1, [[F(1, 2), 0]])], 1)


# ---------------------------------------------------------------------------
# mirror extensions
# ---------------------------------------------------------------------------

def test_conformal_embeddings_from_characters():
    assert mirror.decompose("A2,1", ["A1,4"]) == {(0, 0): {((0,),): 1, ((4,),): 1}, (0, 1): {((2,),): 1},
                                                  (1, 0): {((2,),): 1}}
    f4 = mirror.decompose("F4,1", ["G2,1", "A1,8"])
    assert f4[(0, 0, 0, 0)] == {((0, 0), (0,)): 1, ((0, 0), (8,)): 1, ((1, 0), (4,)): 1}
    assert f4[(0, 0, 0, 1)] == {((0, 0), (4,)): 1, ((1, 0), (2,)): 1, ((1, 0), (6,)): 1}
    a5 = mirror.decompose("A5,1", ["A2,5"], [[[0, 1, 0, 0, 0], [[5, 0]]]])
    assert a5[(0, 0, 0, 0, 0)] == {((0, 0),): 1, ((2, 2),): 1}
    assert all(sum(row.values()) >= 1 for row in a5.values()) and len(a5) == 6
    with pytest.raises(ValueError):
        mirror.decompose("A2,1", ["A1,1"])                             # not a conformal embedding


def test_trivial_mirror_extension_is_the_source():
    # E = H: the mirror extension of W along the identity is W
    spec = {"kind": "mirror_extension",
            "source": {"type": "su2_diagonal", "blocks": ["A1,1", "A1,3"], "generators": [], "diagonal": [0, 1]},
            "extension": {"parent": "A1,4", "children": ["A1,4"]}}
    got = Counter((h, tuple(s)) for h, s in orbifolds.build(spec, 8))
    mods = bl.extension_modules(["A1,1", "A1,3"], [])
    want = Counter()
    for m in mods:
        h, s = bl.extension_character(["A1,1", "A1,3"], m["orbit"], 8)
        want[(h, tuple(s))] += 1
    assert got == want
    assert len(mods) == 8
    with pytest.raises(ValueError):
        orbifolds.build(dict(spec, extension={"parent": "A2,1", "children": ["A1,1"]}), 4)
    # in an extension W the decomposition of E must be invariant under the currents: A1,4 alone is not
    extended = dict(spec, source=dict(spec["source"], generators=[[[1], [3]]]))
    with pytest.raises(NotImplementedError):
        orbifolds.build(extended, 4)


# ---------------------------------------------------------------------------
# Heisenberg cosets
# ---------------------------------------------------------------------------

def test_parafermions_of_sl2_level_2_are_the_ising_model():
    ising = bl.block("M(4,3)")
    comps, K = cosets.coset_modules("A1,2", [2], 1, 8)
    assert K == 4 and len(comps) == 6
    want = Counter({(ising.h(l), tuple(ising.series(l, 8))): 2 for l in ising.labels()})
    assert Counter((h, tuple(s)) for h, s in comps.values()) == want
    mods = cosets.u1_extension_modules("A1,2", [2], 1, [0], 8)
    assert Counter((h, tuple(s)) for h, s, _ in mods) == Counter({k: 1 for k in want})
    with pytest.raises(ValueError):
        cosets.coset_modules("A1,2", [1], 1, 4)                        # k |h|^2 = 1 is odd


def test_u1_coset_extension_of_c3_level_3():
    spec = spec_of(249)
    mods = orbifolds.build(spec, 4)
    assert len(mods) == 10 and min(mods)[0] == 0 and min(mods)[1][:2] == [1, 8]      # V_1 = sl3
    with pytest.raises(ValueError):
        orbifolds.build(dict(spec, lattice=20), 4)
    with pytest.raises(ValueError):
        orbifolds.build(dict(spec, extension=[0, 5]), 4)


def test_sl3_parafermions():
    mods = cosets.sl3_parafermion_modules(7, (1, 3), 5)
    # c = 18/5, twelve modules, no currents and dim V_2 = 3 + 6
    assert len(mods) == 12
    vac = min(mods, key=lambda m: m[0])
    assert vac[0] == 0 and vac[1][:3] == [1, 0, 9]
    with pytest.raises(ValueError):
        cosets.sl3_parafermion_modules(7, (1, 1), 4)                   # norm 2, not isotropic mod 7
    with pytest.raises(NotImplementedError):
        cosets.sl3_parafermion_modules(3, (1, 2), 4)
