"""Stage A, steps 1 to 5 (voaclass.stage_a: xi, spaces, weight2, select, symmetry, partners, mlde, exclude, run)."""
import json
from fractions import Fraction as F

import pytest

from voaclass import data as paperdata
from voaclass.moments.lp import solve_affine
from voaclass.stage_a import atlas, exclude, mlde, partners, run, select, spaces, symmetry, weight2, xi

W = atlas.window()


def reduced(atlas_id, prec=384):
    return xi.Reduced(W[atlas_id], prec=prec)


def space_of(atlas_id, depth=34):
    R = reduced(atlas_id)
    fm, fm2 = spaces.load(atlas_id, R)
    return R, fm, fm2, xi.CharacterSpace(R, fm, depth=depth)


# --- step 1: the fundamental matrix -----------------------------------------------------------------------------------

def test_series_f_and_g():
    f, g = xi.fg_series(4)
    assert f[:3] == (1, 720 - 984 + 264, 338328) and g[:3] == (0, 1, 240)     # (j - 984) Delta / E10 and Delta / E10
    assert xi.euler_phi(7) == [1, -1, -1, 0, 0, 1, 0, 1]


def test_fundamental_matrix_is_recomputed_for_the_lee_yang_datum_of_f4():
    """B02-00000 at c = 26/5 is the datum of F4,1: chi_00 = 52 = dim F4 and the two characters of F4,1 come out of Xi."""
    R = xi.Reduced(W["B02-00000"])
    fm = xi.fundamental_matrix(R)
    assert fm.ok and fm.rule == "standard" and fm.s == [0, 1]
    assert fm.Lam == [F(-13, 60), F(-37, 60)] and fm.chi == [[52, 3774], [26, -296]]
    assert all(fm.checks.values()) and xi.residual(R, fm) < 1e-60
    stored = spaces.records()["B02-00000"]
    assert stored["Lambda"] == [str(x) for x in fm.Lam] and stored["chi"] == [[str(x) for x in r] for r in fm.chi]
    sp = xi.CharacterSpace(R, fm, depth=6)
    assert sp.coords == [] and sp.rows((), 4) == [[1, 52, 377, 1976, 7852], [26, 299, 1702, 7475, 27300]]


def test_a_non_standard_exponent_is_recomputed():
    """B06-00001 (c = 8/3): the standard exponents do not have the bijective trace; rows are lowered."""
    R = xi.Reduced(W["B06-00001"])
    mult = xi.multiplicities(R)
    assert mult == ((2, 4), (2, 1, 3)) or sum(mult[0]) == 6
    fm = xi.fundamental_matrix(R)
    stored = spaces.records()["B06-00001"]
    assert fm.ok and fm.rule != "standard" and stored["Lambda"] == [str(x) for x in fm.Lam]
    assert stored["chi"] == [[str(x) for x in r] for r in fm.chi]
    assert sum(fm.Lam) == xi.trace_target(mult)


def test_the_riemann_hilbert_equations_reject_a_wrong_chi():
    R = xi.Reduced(W["B02-00000"], prec=256)
    mult = xi.multiplicities(R)
    assert all(xi.rh_checks([F(-13, 60), F(-37, 60)], [[52, 3774], [26, -296]], mult).values())
    assert not all(xi.rh_checks([F(-13, 60), F(-37, 60)], [[52, 3774], [26, -295]], mult).values())


def test_stored_spaces_cover_the_window_and_a_sample_verifies_exactly():
    recs = spaces.records()
    assert sorted(recs) == sorted(W) and len(recs) == 542
    assert all(not r.get("failure") and r["residual"] < 1e-60 and r["weight2"]["residual"] < 1e-60 for r in recs.values())
    assert all(all(r["rh_checks"].values()) and all(r["weight2"]["rh_checks"].values()) for r in recs.values())
    for atlas_id in sorted(recs)[::45]:
        R = reduced(atlas_id)
        fm, fm2 = spaces.load(atlas_id, R)                       # exact Riemann-Hilbert equations, traces, S relation
        assert fm.ok and fm2.ok


def test_load_refuses_a_tampered_record():
    R = reduced("B02-00000")
    rec = json.loads(json.dumps(spaces.records()["B02-00000"]))
    rec["chi"][1][1] = "-295"
    with pytest.raises(ValueError):
        spaces._verified(rec, R, "B02-00000", "characters")


# --- the weight-two space ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("atlas_id, a", [("B02-00000", ()), ("B06-00001", (1, 1, 1))])
def test_the_derivative_of_a_character_vector_is_a_weight_two_form(atlas_id, a):
    R, fm, fm2, sp = space_of(atlas_id, depth=14)
    w = weight2.space(R, 12, fm=fm2)
    rows = sp.rows(a, 13)
    grid = [([0] * int(h) + [int(x) for x in r])[:12] for r, h in zip(rows, R.h)]
    D = [[(w["exponents"][r] + n) * grid[r][n] for n in range(12)] for r in range(R.d)]
    eqs = [([b[r][n] for b in w["basis"]], D[r][n]) for r in range(R.d) for n in range(12)]
    assert solve_affine(eqs, w["dim"]) is not None
    assert all(len(b) == R.d and len(b[0]) == 12 for b in w["basis"])


# --- steps 2 and 3: box, selection, orbits, gluing -----------------------------------------------------------------------

def test_automorphisms():
    assert symmetry.automorphisms(W["B02-00000"]) == [[0, 1]]
    auts = symmetry.automorphisms(W["B10-00303"])
    assert len(auts) == 2 and auts[0] == list(range(10))
    d = W["B10-00303"]
    for s in auts:
        assert all(d.S[s[a]][s[b]] == d.S[a][b] for a in range(10) for b in range(10))
        assert all(d.spins[s[a]] == d.spins[a] for a in range(10))
    assert symmetry.orbit((0, 1, 2), [(0, 1, 2), (0, 2, 1)]) == [(0, 1, 2), (0, 2, 1)]
    assert symmetry.representative((0, 2, 1), [(0, 1, 2), (0, 2, 1)]) == (0, 1, 2)


def test_j_and_the_dimensions_of_schellekens_list():
    assert partners.j_series(5) == [1, 0, 196884, 21493760, 864299970]
    assert len(partners.SCHELLEKENS_DIMS) == 30 and partners.SCHELLEKENS_DIMS[:3] == (0, 24, 36)
    assert 744 in partners.SCHELLEKENS_DIMS and 1128 in partners.SCHELLEKENS_DIMS and 488 not in partners.SCHELLEKENS_DIMS
    assert exclude.j_third(4) == [1, 248, 4124, 34752]


def test_box_selection_and_gluing_on_one_datum():
    """B10-00303 at c = 48/17: ten admissible points in six orbits; the partner at 360/17 keeps three of them."""
    atlas_id = "B10-00303"
    R, fm, fm2, sp = space_of(atlas_id)
    aff = select.Affine(sp, 30)
    box = select.lp_box(sp, aff)
    assert box == [(0, 3), (0, 3), (0, 3)]
    sel = select.select(sp, aff, box)
    assert sel.complete and len(sel.points) == 10 and all(sum(p) == 3 for p in sel.points)
    assert all(aff.admissible(p) for p in sel.points) and not aff.admissible((4, 0, -1))
    d = W[atlas_id]
    auts = symmetry.automorphisms(d)
    orbs = select.orbits(sel.points, symmetry.coordinate_permutations(sp, auts))
    assert orbs == [((0, 0, 3), 2), ((0, 1, 2), 2), ((1, 0, 2), 2), ((1, 1, 1), 1), ((2, 0, 1), 2), ((3, 0, 0), 1)]
    (p,) = run.partner_records()[atlas_id]
    assert F(p["c"]) + d.c == 24
    out = {}
    for a, _ in orbs:
        rows = [[int(x) for x in r] for r in sp.rows(a, 8)]
        status, details = partners.glue(d, R, rows, p, auts)
        out[a] = (status, sorted(x["glued"][1] for x in details))
    assert out[(0, 0, 3)] == ("glue", [360]) and out[(1, 1, 1)] == ("glue", [744]) and out[(3, 0, 0)] == ("glue", [1128])
    assert out[(0, 1, 2)] == ("not modular", [488, 616])
    assert out[(1, 0, 2)][0] == out[(2, 0, 1)][0] == "not modular"


def test_the_box_is_proved_and_complete_on_a_small_space():
    """Every integer point with non-negative integral multiplicities lies in the box: brute force around it."""
    R, fm, fm2, sp = space_of("B06-00001")
    aff = select.Affine(sp, 30)
    box = select.lp_box(sp, aff)
    sel = select.select(sp, aff, box)
    brute = [(x, y, z) for x in range(-2, 7) for y in range(-2, 7) for z in range(-2, 7)
             if sp.satisfies_constraints((x, y, z)) and aff.admissible((x, y, z))]
    assert sorted(sel.points) == sorted(brute) and len(brute) == 10


# --- step 4: the modular differential equation ----------------------------------------------------------------------------

def test_mlde_verifies_a_vector_and_detects_a_wrong_coefficient():
    R, fm, fm2, sp = space_of("B02-00000")
    rows = sp.rows((), 32)
    res = mlde.check(rows, R.h, W["B02-00000"].c, depth=30)
    assert res["status"] == "verified" and res["n"] == 2 and res["ell"] == 0 and res["K"] == 1
    bad = [list(r) for r in rows]
    bad[1][20] += 1
    assert mlde.check(bad, R.h, W["B02-00000"].c, depth=30)["status"] == "mismatch"


def test_mlde_with_equal_characters_and_a_weight_one_row():
    R, fm, fm2, sp = space_of("B10-00303")
    for a in ((1, 1, 1), (0, 0, 3)):
        res = mlde.check(sp.rows(a, 32), R.h, W["B10-00303"].c, depth=30)
        assert res["status"] == "verified", res


# --- step 5: the exclusion tests -----------------------------------------------------------------------------------------------

def test_candidate_algebras():
    cands, complete = exclude.candidates(3, F(8, 3))
    assert complete and {exclude.label(f, u) for f, u in cands} >= {"A1,1", "A1,2", "A1,16"}
    assert "u(1)^3" not in {exclude.label(f, u) for f, u in cands}                    # c' would be negative
    cands, complete = exclude.candidates(248, 8)
    assert complete and [exclude.label(f, u) for f, u in cands] == ["E8,1"]
    assert exclude.candidates(2, F(3, 2)) == ([], True)                               # u(1)^2 needs c >= 2


def test_cheap_current_algebra_test():
    R, fm, fm2, sp = space_of("B08-00138", depth=14)
    d = W["B08-00138"]
    h, g = exclude.grid(R, sp.rows((2,), 12))
    cert = exclude.cheap(d.c, h, g)
    assert cert is not None and cert["n1"] == 5 and all(c[1] in ("central charge", "vacuum", "top") for c in cert["candidates"])
    h, g = exclude.grid(R, sp.rows((1,), 12))
    assert exclude.cheap(d.c, h, g) is None
    falling = [list(r) for r in g]
    falling[1][5] = falling[1][4] - 1
    assert "fall" in exclude.cheap(d.c, h, falling)["reason"]


def test_current_algebra_check():
    """The current-algebra test (unitary coset central charge and need2) on one datum."""
    R, fm, fm2, sp = space_of("B08-00138", depth=14)
    d = W["B08-00138"]
    h, g = exclude.grid(R, sp.rows((2,), 12))
    cert = exclude.current_algebra(d.c, g)
    assert cert is not None and cert["n1"] == 5 and cert["n2"] == g[0][2]
    h, g = exclude.grid(R, sp.rows((1,), 12))
    assert exclude.current_algebra(d.c, g) is None


def test_second_moment_test_and_the_verdict():
    R, fm, fm2, sp = space_of("B06-00001", depth=14)
    d = W["B06-00001"]
    basis = weight2.space(R, 12, fm=fm2)["basis"]
    assert exclude.verdict(d, R, sp.rows((1, 1, 1), 12), basis)["verdict"] == "consistent"
    assert exclude.verdict(d, R, sp.rows((0, 0, 3), 12), basis)["verdict"] == "consistent"
    v = exclude.verdict(d, R, sp.rows((0, 1, 2), 12), basis)
    assert v["verdict"] == "excluded" and v["test"] == "second moment" and v["certificate"]["n1"] == 3
    assert v["cross_checks"] == {"cheap": False, "lagrangian": False}


def test_lagrangian_algebras_are_validated():
    c8 = [d for d in W.values() if d.c == 8 and d.condensable]
    assert c8
    n_alg = 0
    for d in c8[:6]:
        R = xi.Reduced(d, prec=128)
        algs = exclude.lagrangian_algebras(d, R)
        n_alg += len(algs)
        for n in algs:
            assert n[0] == 1 and all(d.spins[a] == 0 for a in range(d.rank) if n[a])
    assert n_alg > 0
    # E8 itself: with the algebra 1 + (a spin-0 object) the extension must have the character of V_E8
    d = W["B04-00010"]
    R, fm, fm2, sp = space_of("B04-00010", depth=14)
    for v in [x for x in selection()["B04-00010"]["vectors"] if x["verdict"] == "consistent"]:
        assert exclude.lagrangian(d, R, [[int(x) for x in r] for r in sp.rows(tuple(v["a"]), 12)]) is None


# --- the outputs -----------------------------------------------------------------------------------------------------------------

def selection():
    with open(run.SELECTION) as f:
        return {r["atlas_id"]: r for r in json.load(f)["data"]}


def candidates():
    with open(run.CANDIDATES) as f:
        return json.load(f)["candidates"]


def test_one_datum_is_reproduced_from_scratch():
    stored = selection()["B10-00303"]
    fresh = run.process("B10-00303")
    for key in ("coordinates", "box", "points", "partners", "dropped", "vectors"):
        assert json.loads(json.dumps(fresh[key])) == stored[key], key


def test_counts_of_stage_a():
    with open(run.SELECTION) as f:
        s = json.load(f)["summary"]
    assert s["data"] == 542 and s["failures"] == 0
    assert s["data_with_admissible_point"] == 446 and s["admissible_points"] == 971 and s["dropped_by_gluing"] == 38
    assert s["selected_vectors"] == 696
    assert s["by_verdict"] == {"consistent": 608, "current algebra": 13, "second moment": 70, "weight-one structure": 5}
    assert s["candidates"] == 608 and s["data_with_candidate"] == 435 and s["data_without_candidate"] == 107
    assert s["mlde"] == {"verified": 696, "unchecked": 0}
    cands = candidates()
    removed = json.load(open(run.CANDIDATES))["removed"]
    # 608 vectors pass stage A: the 596 candidates (numbered 1..596) and the twelve that stage B excludes (named by key)
    assert len(cands) == 608 and sorted(c["index"] for c in cands if c["index"] is not None) == list(range(1, 597))
    assert sum(1 for c in cands if c["index"] is None) == 12 and all("key" in c for c in cands if c["index"] is None)
    assert len(removed) == 5 and all(x["index"] is None and x["key"] for x in removed)
    assert len({c["atlas_id"] for c in cands}) == 435
    sel = selection()
    assert sum(1 for r in sel.values() for v in r["vectors"] if v["verdict"] == "consistent") == 608
    consistent = [(r["atlas_id"], tuple(v["a"])) for r in sel.values() for v in r["vectors"] if v["verdict"] == "consistent"]
    assert len(run.numbers()) == 596 and sum(1 for k in consistent if k in run.numbers()) == 596   # the twelve others: keys
    assert sum(v["orbit"] for r in sel.values() for v in r["vectors"]) == 929             # as tables: 663 + 5 + 13 + 248
    assert sum(c["arrangements"] for c in cands) == 663
    # every candidate with currents carries the current algebras left by stage A, at least one
    assert all(c["left"] for c in cands if c["n_1"] > 0) and all("left" not in c for c in cands if c["n_1"] == 0)
    for c in cands:
        assert len(c["characters"]) == c["rank"] and all(len(x) == 16 and x[0] > 0 for x in c["characters"])
        assert c["characters"][0][0] == 1 and c["characters"][0][1] == c["n_1"] and c["h"][0] == "0"


def test_the_candidates_of_the_paper_are_those_of_stage_a():
    """data/candidates.json (the list every later step works on) is the list of stage A, number by number, without the twelve
    that stage B excludes: the same datum, central charge, weights, characters and number of arrangements; the 17 vectors
    without a number (data.removed()) are those of stage A with a key.  One excluded candidate and two of the twelve are
    removed from the weight-one structure by a further argument (Section sec:branching)."""
    paper = paperdata.candidates()
    every = candidates()
    mine = [c for c in every if c["index"] is not None]
    assert len(paper) == len(mine) == 596
    keys = ("index", "atlas_id", "atlas_name", "rank", "c", "n_1", "h", "conjugate", "arrangements", "characters")
    for a, b in zip(paper, mine):
        assert all(a[k] == b[k] for k in keys)
    theirs = json.load(open(run.CANDIDATES))["removed"]
    named = {x["key"]: x for x in [c for c in every if c["index"] is None] + theirs}
    assert len(paperdata.removed()) == len(named) == 17
    assert all(a[k] == named[a["key"]][k] for a in paperdata.removed() for k in keys[1:])
    assert all((x["rank"], x["atlas_id"], x["n_1"], x["characters"]) < (y["rank"], y["atlas_id"], y["n_1"], y["characters"])
               for x, y in zip(mine, mine[1:]))
    for c in mine[::37]:                                       # the stored arrangement is the lexicographically smallest
        d = W[c["atlas_id"]]
        h, chars = run.canonical_arrangement(d, [F(x) for x in c["h"]], c["characters"])
        assert [str(x) for x in h] == c["h"] and chars == c["characters"]
    excluded = paperdata._load("exclusions.json")["excluded"]
    branching = sorted((k for k, v in excluded.items() if v == "sec:branching"), key=lambda k: (not k.isdigit(), k))
    branching = [int(k) if k.isdigit() else k for k in branching]                  # the weight-one structure fails
    assert len(excluded) == 22 and branching == [196, "B09-00082/3,4", "B12-01183/1,2,0,0"]
    byn = {**{c["index"]: c for c in mine}, **named}
    five = ["B09-00272/1", "B12-00057/1,1,1", "B12-00061/0,0,3", "B12-00084/1", "B12-00200/0,0,1"]
    assert [(byn[i]["atlas_id"], byn[i]["c"], byn[i]["n_1"]) for i in branching + five] == [
        ("B09-00082", "7", 7), ("B09-00082", "7", 14), ("B12-01183", "118/15", 55), ("B09-00272", "28/5", 22),
        ("B12-00057", "8", 23), ("B12-00061", "8", 10), ("B12-00084", "106/25", 4), ("B12-00200", "70/9", 19)]
    assert [byn[i]["left"] for i in branching] == [["u(1)^7"], ["G2,4"], ["B5,1"]]


def test_dropped_vectors():
    """The 38 vectors that the gluing test drops are recorded with their characters; two of them are the vectors that the
    embedding arguments of voaclass.gluing and voaclass.gluing24 exclude independently."""
    drop = paperdata.dropped()
    sel = selection()
    assert len(drop) == 38 == sum(len(r["dropped"]) for r in sel.values())
    assert len({v["key"] for v in drop}) == 38 and all("index" not in v for v in drop)
    v = paperdata.candidate("B10-00303/0,1,2")
    assert (v["n_1"], v["N"], v["index"]) == (0, [488, 616], "B10-00303/0,1,2") and "D8,3" in v["partner"]
    v = paperdata.candidate("B12-00579/1,1,1")
    assert (v["n_1"], v["N"]) == (14, [528]) and v["partner"] == "F4,1 x [SU(3)_2 x (E6)_2]/Z_3"
    assert not set(partners.SCHELLEKENS_DIMS) & {488, 616, 528}
    keys = {(c["atlas_id"], tuple(map(tuple, c["characters"]))) for c in candidates()}
    assert all((v["atlas_id"], tuple(map(tuple, v["characters"]))) not in keys for v in drop)
