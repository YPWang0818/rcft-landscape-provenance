"""Exclusions by the gluing principle with a holomorphic host of central charge 8 or 16.

The argument.  Let X be a modular datum at central charge c and let W be a vertex operator algebra whose modular data
are the complex conjugates of X at central charge c~ = 8 - c or 16 - c.  If V is a strongly rational vertex operator
algebra with the modular data X, and the modular data determine the modular tensor category (the standing assumption
of the gluing principle), then Rep V and Rep W are braid-reversed equivalent and V (x) W extends to a holomorphic
vertex operator algebra H of central charge 8 or 16, with V = Com_H(W) and W = Com_H(V) (Moeller-Rayhaun I,
arXiv:2408.07117, Prop. 3.8; Creutzig-Kanade-McRae, arXiv:1906.00119).  By Dong-Mason H is V_E8 at c = 8, and
V_{E8+E8} or V_{D16+} at c = 16.  Here W = Ex_G(g^) is a simple-current extension of an affine vertex operator
algebra, so V is the commutant of an embedding of g^ into H whose double commutant is W.

For a candidate character vector on X this package

  1. certifies the partner: c_W = c(H) - c, and the fusion rules and conformal weights of W are those of the
     conjugate datum (`partner.certify`);
  2. lists every embedding of g^ in H up to automorphisms of H, as Cartan data (`e8.joint_cartan_data`: a superset
     of the embeddings into e8, per copy and per distribution of the Dynkin indices over the two copies;
     `so32.orthogonal_representations`: all embeddings into so(32), with both spinor cosets);
  3. computes, for each, the multiplicity spaces B_lambda of H exactly (`commutant`), tests the necessary
     conditions for Com(Com(W)) = W and compares the resulting modules with the rows of the candidate
     (`analysis`); where the commutant has fixed points and its characters only determine sums of rows, the
     weight-one Lie algebra of the commutant decides the split (`fixedpoint`).

The candidate is excluded when no embedding survives.  `verify(index)` runs this for the candidates of `CASES`;
`python -m voaclass.gluing [index ...]` prints one line per candidate.
"""
import itertools
import time
from fractions import Fraction as F
from math import ceil, floor

from .. import data
from . import analysis, commutant, e8, partner as _partner, so32

ARGUMENT = "gluing principle: no embedding of the partner W of the conjugate datum into a holomorphic vertex " \
           "operator algebra of central charge %d has the candidate as its commutant"

# candidate number -> central charge of the host, the affine blocks of the partner and the generators of its
# simple-current group (one label per block)
CASES = {
    220: {"host": 8, "blocks": ["A1,28"], "generators": [[[28]]]},
    "B08-00290/0,1,2": {"host": 16, "blocks": ["A1,1", "A1,3", "G2,1", "G2,1"], "generators": [[[1], [3], [0, 0], [0, 0]]]},
    "B12-01183/1,1,0,1": {"host": 16, "blocks": ["A1,1", "A1,3", "A2,6"], "generators": [[[1], [3], [0, 6]]]},
    "B12-01183/2,0,0,1": {"host": 16, "blocks": ["A1,1", "A1,3", "A2,6"], "generators": [[[1], [3], [0, 6]]]},
    # positive control: this candidate is the commutant in V_E8 of an sl2 of Dynkin index 20
    # (the principal sl2 of a regular A4: neutral element 4 a1 + 4 a2 + 6 a3 + 6 a4 in Bourbaki's simple roots)
    89: {"host": 8, "blocks": ["A1,20"], "generators": [[[20]]], "control": True,
         "control_coroot": [4, 4, 6, 6, 0, 0, 0, 0]},
}

# a vector that stage A drops by its gluing test at c + c~ = 24 (data/stage_a/dropped.json; not a candidate), which the
# argument of this module excludes independently; its partner also serves the candidate on the same datum
DROPPED = {
    "B12-00579/1,1,1": {"host": 16, "blocks": ["A1,5", "A1,8", "E7,1"],
                        "generators": [[[0], [8], [0, 0, 0, 0, 0, 0, 0]], [[5], [0], [0, 0, 0, 0, 0, 0, 1]]]},
}


def candidate_rows(cand):
    """[(h, coefficients)] of a candidate: the lowest conformal weight of every module and the coefficients of
    q^(h - c/24 + n), n = 0, 1, ... of its character."""
    return [(F(h), list(coef)) for h, coef in zip(cand["h"], cand["characters"])]


def depths(prt, rows, full=False):
    """(N_decide, N_full): L_0-grades of H through which the multiplicity spaces are computed.  N_decide reaches two
    coefficients beyond the lowest state of every row in every orbit; N_full reaches all stored coefficients."""
    hmax = max(h for h, _ in rows)
    top = max(min(prt.h(l) for l in orb) for orb, _ in prt.orbits())
    n_coef = min(len(c) for _, c in rows)
    return ceil(top + hmax) + 2, floor(top + hmax) + n_coef - 1


def e8_embeddings(targets, sl2_test="computed"):
    """The Cartan data of the embeddings of g = prod g_f (targets = [(series, n, level)]) into e8, up to W(E8)."""
    for d in e8.joint_cartan_data(tuple(targets), sl2_test):
        yield {"host": "E8", "coroots": d}


def e16_embeddings(targets, sl2_test="computed"):
    """The Cartan data of the embeddings of g into e8 + e8 up to W(E8) x W(E8) and the exchange of the copies: every
    simple factor of level k is diagonal with Dynkin indices (i_a, i_b), i_a + i_b = k, in the two copies (an index
    0 means no component), and for every distribution of the indices the Cartan data of the two copies are listed
    independently.  Of a distribution and its mirror image only one is taken."""
    choices = [[(i, k - i) for i in range(k + 1)] for _, _, k in targets]
    for split in itertools.product(*choices):
        if tuple((b, a) for a, b in split) > tuple(split):
            continue
        fa = [f for f, (a, b) in enumerate(split) if a]
        fb = [f for f, (a, b) in enumerate(split) if b]
        Ta = tuple((targets[f][0], targets[f][1], split[f][0]) for f in fa)
        Tb = tuple((targets[f][0], targets[f][1], split[f][1]) for f in fb)
        if sum(commutant.ranks(Ta)) > 8 or sum(commutant.ranks(Tb)) > 8:
            continue
        da = e8.joint_cartan_data(Ta, sl2_test)
        if not da:
            continue
        db = e8.joint_cartan_data(Tb, sl2_test)
        for A, B in itertools.product(da, db):
            yield {"host": "E8+E8", "split": [list(s) for s in split],
                   "a": {f: (split[f][0], A[t]) for t, f in enumerate(fa)},
                   "b": {f: (split[f][1], B[t]) for t, f in enumerate(fb)}}


def d16_embeddings(targets):
    """The embeddings of g into so(32) up to SO(32): the orthogonal representations of dimension 32 with the right
    Dynkin indices, each with both spinor cosets of D16 (one suffices when the representation has a zero weight:
    the reflection in that coordinate is then an element of O(32) \\ SO(32) commuting with the Cartan datum)."""
    for rep in so32.orthogonal_representations(list(targets)):
        H2 = so32.coroot_coordinates(rep, list(targets))
        zero = any(not H2[:, i].any() for i in range(16))
        for chi in ((+1,) if zero else (+1, -1)):
            yield {"host": "D16+", "representation": so32.describe(rep), "H2": H2, "chirality": chi}


def _describe(emb):
    out = {"host": emb["host"]}
    if emb["host"] == "E8":
        out["coroots"] = [[[int(x) for x in e8.to_root_coordinates(h)] for h in cr] for cr in emb["coroots"]]
    elif emb["host"] == "E8+E8":
        out["split"] = emb["split"]
        for side in "ab":
            out[side] = {str(f): [[int(x) for x in e8.to_root_coordinates(h)] for h in cr]
                         for f, (_, cr) in emb[side].items()}
    else:
        out["representation"] = emb["representation"]
        out["chirality"] = emb["chirality"]
    return out


class _Engine:
    """The multiplicity spaces of an embedding at a given depth (one cache of copy series per depth)."""

    def __init__(self, targets):
        self.targets = list(targets)
        self._two = {}

    def spaces(self, emb, N, flavour=None):
        """The multiplicity spaces B_lambda[0..N] of the embedding `emb` (a dictionary from one of the
        `*_embeddings` generators), graded by the charges of the vectors `flavour` when given."""
        if emb["host"] == "E8":
            return commutant.e8_modules(self.targets, emb["coroots"], N, flavour)
        if emb["host"] == "E8+E8":
            if N not in self._two:
                self._two[N] = commutant.TwoCopies(self.targets, N)
            return self._two[N].modules(emb["a"], emb["b"], flavour)
        return commutant.d16_modules(self.targets, emb["H2"], emb["chirality"], N, flavour)


def analyse_embedding(engine, prt, emb, rows, N_list):
    """The outcome for one embedding: {"outcome": "refused" | "mismatch" | "match", "reason", "depth", ...}.
    The depths of N_list are tried in turn; "refused" and "mismatch" are final at the depth where they occur."""
    out = _describe(emb)
    for N in N_list:
        out["depth"] = N
        try:
            B = engine.spaces(emb, N)
            mods = analysis.modules(prt, B, N)
        except analysis.Refused as exc:
            out.update(outcome="refused", reason=str(exc))
            return out
        except ArithmeticError as exc:
            out.update(outcome="refused", reason=f"inconsistent Cartan datum: {exc}")
            return out
        vac = next(m for m in mods if [0] * len(m["orbit"][0]) in m["orbit"])
        out["n_1"] = vac["values"].get(F(1))
        out["modules"] = "%d + %d fixed points" % (sum(1 for m in mods if m["stabilizer"] == 1),
                                                   sum(1 for m in mods if m["stabilizer"] > 1))
        assign = analysis.match(mods, rows)
        if assign is None:
            out.update(outcome="mismatch", reason=analysis.first_mismatch(mods, rows))
            return out
        out.update(outcome="match", assignment=[list(a) for a in assign], _mods=mods)
    return out


def verify(index, sl2_test="computed", full=None, case=None):
    """The gluing-principle test for the candidate `index` (a key of CASES, or of DROPPED).

    Returns {"candidate", "argument", "excluded", "details", "seconds"}.  `excluded` is True when the partner is
    certified and every embedding into every host is refused (a necessary condition for Com(Com(W)) = W fails),
    gives modules that are not the rows of the candidate, or has fixed points whose splitting, forced by the
    weight-one Lie algebra, is not that of the candidate.  details["embeddings"] lists the outcome of each.

    sl2_test: how the condition (C4) of `e8` is decided ("computed", "table", or None to drop it, which enlarges the
    list of Cartan data).  full = True compares all stored coefficients of a matching embedding
    (the default for the positive control).  `case` runs the test for a candidate that is not in CASES, with the
    partner of another candidate on the same modular datum."""
    from . import fixedpoint
    t0 = time.time()
    case = (CASES[index] if index in CASES else DROPPED[index]) if case is None else case
    cand = data.candidate(index)
    rows = candidate_rows(cand)
    prt = _partner.Partner(case["blocks"], case["generators"])
    cert = _partner.certify(prt, cand["atlas_id"], cand["c"], case["host"])
    targets = prt.targets
    N1, N2 = depths(prt, rows)
    if full is None:
        full = bool(case.get("control"))
    N_list = [N1, N2] if full else [N1]
    engine = _Engine(targets)
    if case["host"] == 8:
        embs = list(e8_embeddings(targets, sl2_test))
        hosts = ["E8"]
    else:
        embs = list(e16_embeddings(targets, sl2_test)) + list(d16_embeddings(targets))
        hosts = ["E8+E8", "D16+"]
    results = []
    for emb in embs:
        res = analyse_embedding(engine, prt, emb, rows, N_list)
        mods = res.pop("_mods", None)
        if res["outcome"] == "match" and any(m["stabilizer"] > 1 for m in mods) and not case.get("control"):
            res["fixed_points"] = fixedpoint.decide(engine, prt, emb, rows, res["depth"])
            if res["fixed_points"]["status"] == "excluded":
                res["outcome"] = "fixed-point split"
                res["reason"] = res["fixed_points"]["reason"]
        results.append(res)
    counts = {}
    for r in results:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    matches = [r for r in results if r["outcome"] == "match"]
    excluded = bool(cert["certified"]) and not matches
    details = {"atlas_id": cand["atlas_id"], "c": cand["c"], "partner": cert, "hosts": hosts,
               "depth": N_list, "n_embeddings": len(results), "outcomes": counts,
               "sl2_test": sl2_test, "embeddings": results}
    if case.get("control"):
        details["reproduced"] = bool(matches)
        details["coefficients_compared"] = min(len(c) for _, c in rows) if full else None
        if case.get("control_coroot") and matches:
            want = e8.canonical([e8.from_root_coordinates(case["control_coroot"])])[0]
            details["control_embedding_matches"] = any(
                [int(x) for x in e8.to_root_coordinates(want)] == m["coroots"][0][0] for m in matches)
    return {"candidate": index, "argument": ARGUMENT % case["host"], "excluded": excluded, "details": details,
            "seconds": round(time.time() - t0, 3)}
