"""Tests on the weight-one currents of a candidate character vector, and the exclusions built on them.

    current_algebras(index)     the reductive Lie algebras with levels that the second-moment test and the exact branching
                                test leave for V_1 (voaclass.moments.second, voaclass.moments.branching)
    verify(index)               the exclusion of a candidate of this family:
                                {"candidate", "argument", "excluded", "details", "seconds"}

The arguments (candidate numbers of data/candidates.json):

    branching          the vectors B09-00082/3,4, B09-00272/1, B12-00057/1,1,1, B12-00061/0,0,3, B12-00084/1,
                       B12-00200/0,0,1, B12-01183/1,2,0,0.  Every algebra that the second-moment test leaves is removed by
                       the branching test (central charge of the commutant outside the unitary series, the vacuum row, a
                       lowest space, or a row with an exact Farkas certificate).  These are the candidates of stage A that
                       the branching test, which stage A does not run, removes.
    current algebras   Nos. 196, 393, 395 and the vectors B12-00200/3,0,0, B12-00200/4,0,0.  Every algebra that the second-moment test leaves is removed by one of:
                       the branching test; rank V_1 = c on a datum that is not pointed (Dong-Mason: rank V_1 = c forces a
                       lattice VOA, whose modules are all simple currents); the fourth-moment test (voaclass.moments.fourth).
                       `details["algebras"]` says which argument removes which algebra.
    tensor splitting   the vector B12-00547/1,2,0.  Only V_1 = A1,1 + A1,1 is left; the su(2)_1 branching shows V = L_sl2(1,0) (x) C, and the
                       characters of C fail the second-moment test on the factor datum (voaclass.moments.splitting).
    global dimension   No. 489.  Only V_1 = u(1)^2 is left (c' = 6/7); then det L = D^2(V) |G|^2 / D^2(W) is never an integer
                       (voaclass.moments.dimension).
    semion orbifold    No. 373.  The computational inputs of an argument whose structural part is in the paper: only
                       V_1 = A4,1 is left, a root sl_2 has a 9-dimensional centralizer in sl_5, and 9 is not the dimension
                       of the fixed subalgebra of an involution of the weight-one algebras of the VOAs on the factor datum
                       (voaclass.moments.involutions).
"""
import time
from fractions import Fraction as F

from .. import data
from . import branching, dimension, fourth, involutions, second, splitting, tables

CANDIDATES = {"B09-00082/3,4": "branching", "B09-00272/1": "branching", "B12-00057/1,1,1": "branching", "B12-00061/0,0,3": "branching", "B12-00084/1": "branching", "B12-00200/0,0,1": "branching",
              "B12-01183/1,2,0,0": "branching", 196: "current algebras", 393: "current algebras", 395: "current algebras",
              "B12-00200/3,0,0": "current algebras", "B12-00200/4,0,0": "current algebras", "B12-00547/1,2,0": "tensor splitting", 489: "global dimension",
              373: "semion orbifold"}


def _plain(x):
    """Fractions -> strings, tuples -> lists, keys -> strings (for JSON)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, F):
        return str(x)
    return x


def current_algebras(index, with_branching=True, n_levels=tables.N_LEVELS):
    """
    The current algebras a candidate allows.

    Second-moment test (voaclass.moments.second, conditions (a)-(d)): with M_2 the weight-2 forms of the datum,
    T = F + E_2 chi, 0 <= T_{i,n} <= 24 (h_i + n) d_{i,n}, T_{0,0} = 0 must be solvable with F in M_2; a simple ideal g_j of
    level k_j needs T_{0,1} = 24 h^vee_j / k_j and sl_2 second moments (k_j / 6) T_{i,n} for the coroot of a long root; a centre
    needs T_{0,1} = 0 feasible; V_1 has dimension n_1, rank <= c and Sugawara central charge <= c.
    Branching test (voaclass.moments.branching), for each algebra left, with c' = c - c_Sugawara: c' < 1 must be 0 or in the
    unitary series; the characters must be non-negative combinations of the characters of the affine VOA times those of the
    Heisenberg and Virasoro parts (decisive for c' < 1 without centre).

    Returns {"candidate", "n_1", "c", "applies" (False for n_1 = 0, or when the weight-2 space fails its checks), "levels",
    "feasible", "t1": proved interval of T_{0,1}, "ideals": per simple type the proved level bound and the levels tested,
    "abelian", "second_moment": the algebras left by the second-moment test, "branching": one record per algebra,
    "algebras": those left by both tests, "excluded": True when n_1 > 0 and no algebra is left (every removal is proved in
    exact arithmetic), "farkas_certificate": {(row, level, side): coefficient} when the linear program is infeasible,
    "timing": seconds per step}.
    """
    tab = tables.table(index)
    out = {"candidate": index, "n_1": tab["n1"], "c": str(tab["c"]), "levels": n_levels}
    if tab["n1"] == 0:
        return {**out, "applies": False, "why": "n_1 = 0", "excluded": False, "algebras": [], "timing": {}}
    t0 = time.time()
    w2 = tables.forms(tab["atlas_id"], tab["c"], 2)
    chk = tables.check_forms(tab, n_levels)
    timing = {"weight-2 forms": round(time.time() - t0, 2)}
    if not chk["ok"]:
        return {**out, "applies": False, "why": "; ".join(chk["failed"]), "excluded": False, "algebras": None, "timing": timing}
    rows = [r[:n_levels] for r in tab["rows"]]
    log = []
    t0 = time.time()
    res = second.current_algebras(tables.basis(w2, n_levels), rows, tab["h_rows"], tab["c"], n_levels, log=log)
    timing["second-moment test"] = round(time.time() - t0, 2)
    out.update(applies=True, dim_M2=w2["dim"], feasible=res["feasible"],
               t1=None if res["t1"] is None else [str(x) for x in res["t1"]], ideals=_plain(log),
               abelian=bool(res["abelian"]), second_moment=res["algebras"], truncated=res["truncated"],
               farkas_certificate=None if not res.get("certificate") else
               {str(res["tags"][k]): str(v) for k, v in res["certificate"].items()})
    left = res["algebras"]
    if with_branching:
        t0 = time.time()
        br = branching.branch_table(tab["c"], tab["h_rows"], tab["rows"], res["algebras"])
        timing["branching test"] = round(time.time() - t0, 2)
        out["branching"] = br["algebras"]
        out["branching_levels"] = br["levels"]
        left = [a["algebra"] for a in br["algebras"] if a["status"] != "excluded"]
    out["algebras"] = left
    out["excluded"] = bool(not left and not res["truncated"])
    out["timing"] = timing
    return out


def _label(algebra):
    return " + ".join(algebra)


def remaining_algebras(index, n_levels=tables.N_LEVELS, deeper=True, with_fourth=True):
    """
    Every algebra the second-moment test leaves for a candidate, with the argument that removes it (or None):

      "branching"       the branching test: central charge of the commutant outside the unitary series, vacuum, top space,
                        or a row with an exact Farkas certificate;
      "lattice rank"    rank V_1 = c on a datum that is not pointed (Dong-Mason; branching.lattice_rank_excludes);
      "second moment"   for a simple ideal: no table Tr H^2 of sl_2 second moments with the unitarity bounds on the spins and
                        the affine sl_2 branching (voaclass.moments.fourth, first stage);
      "fourth moment"   for a simple ideal: no admissible table Tr H^2 extends to a table Tr H^4 (weight-4 forms).

    Returns (records, info): records = [{"algebra", "c_prime", "removed_by", "detail", ...}], info = the dictionary of
    `current_algebras` plus timings.  With deeper = True an algebra removed by the lattice-rank argument is also put to the
    branching test on 24 levels of the continued character vector (voaclass.vvmf.api.continue_candidate), as an independent
    check that does not use the theorem; its outcome is recorded under "deeper_branching".  with_fourth = False skips the
    fourth-moment test (and the computation of the weight-4 forms).
    """
    tab = tables.table(index)
    ca = current_algebras(index, n_levels=n_levels)
    timing = ca.pop("timing")
    if not ca["applies"]:
        return [], {**ca, "timing": timing}
    pointed = tables.is_pointed(tab["datum"])
    records, pending = [], []
    for b in ca["branching"]:
        rec = {"algebra": _label(b["algebra"]), "c_prime": b["c_prime"], "removed_by": None, "detail": ""}
        if b["status"] == "excluded":
            rec.update(removed_by="branching", detail=f"{b['reason']}: {b['detail']}")
            if b.get("certificate"):
                rec.update(row=b["row"], certificate=b["certificate"])
        elif branching.lattice_rank_excludes(b["algebra"], tab["c"], pointed):
            rec.update(removed_by="lattice rank",
                       detail=f"rank V_1 = c = {tab['c']} forces a lattice VOA, and the datum is not pointed")
            if deeper:
                t1 = time.time()
                rec["deeper_branching"] = _deeper_branching(index, b["algebra"])
                timing["continuation and deeper branching"] = round(time.time() - t1, 2)
        elif with_fourth and any(not p.startswith("u(1)^") for p in b["algebra"]):
            pending.append((b["algebra"], rec))
        records.append(rec)
    if pending:
        t1 = time.time()
        chk = tables.check_forms(tab, n_levels, weights=(2, 4))
        if chk["ok"]:
            w2 = tables.forms(tab["atlas_id"], tab["c"], 2)
            w4 = tables.forms(tab["atlas_id"], tab["c"], 4)
            t2 = time.time()
            res = fourth.fourth_moment_test(tables.basis(w2, n_levels), tables.basis(w4, n_levels), tab["rows"],
                                            tab["h_rows"], [a for a, _ in pending], n_levels)
            timing["weight-4 forms"] = round(t2 - t1, 2)
            timing["fourth-moment test"] = round(time.time() - t2, 2)
            ca["dim_M4"] = w4["dim"]
            for (alg, rec), r in zip(pending, res):
                if r["status"] == "excluded":
                    rec.update(removed_by=r["stage"], ideal=r["factor"], detail=r["why"], evidence=_plain(r["evidence"]))
                else:
                    rec.update(fourth_moment=r["status"], detail=r["why"])
        else:
            for _, rec in pending:
                rec["detail"] = "the weight-4 space fails its checks: " + "; ".join(chk["failed"])
    return records, {**ca, "pointed": pointed, "timing": timing}


def _deeper_branching(index, algebra, n_out=24):
    """The branching test of one algebra on n_out levels of the continued character vector (the unique vector-valued modular
    function with the stored leading coefficients; the continuation is numerical, accepted when integral)."""
    from ..vvmf import api
    cand = data.candidate(index)
    cont = api.continue_candidate(cand, n_known=3, n_out=n_out)
    if not cont["integral"]:
        return {"status": "untested", "why": "the continuation is not integral"}
    tab = tables.table(index)
    _, reps, h_rows = tables.reduced(tab["datum"])
    rows = [cont["series"][i] for i in reps]
    if any(rows[r][:len(tab["rows"][r])] != tab["rows"][r] for r in range(len(rows))):
        return {"status": "untested", "why": "the continuation does not reproduce the stored coefficients"}
    b = branching.branch_algebra(tab["c"], h_rows, rows, algebra)
    return {"levels": n_out, "status": b["status"], "reason": b.get("reason"), "row": b.get("row"),
            "certificate": b.get("certificate"), "detail": b.get("detail")}


def _base(index, with_fourth):
    records, info = remaining_algebras(index, with_fourth=with_fourth)
    details = {"n_1": info["n_1"], "c": info["c"], "atlas_id": tables.table(index)["atlas_id"],
               "second_moment": {k: info.get(k) for k in ("applies", "levels", "dim_M2", "feasible", "t1", "ideals", "abelian",
                                                           "truncated", "farkas_certificate", "why")},
               "algebras": records, "timing": info["timing"]}
    tab = tables.table(index)
    if info["applies"]:
        details["forms"] = {}
        for w in (2, 4) if "dim_M4" in info else (2,):
            sp = tables.forms(tab["atlas_id"], tab["c"], w)
            details["forms"][f"weight {w}"] = {"dim": sp["dim"], "gap_orders": round(sp["gap"], 1), "accepted": sp["ok"]}
    left = [r["algebra"] for r in records if r["removed_by"] is None]
    done = bool(info["applies"] and not info.get("truncated") and not left)
    return details, left, done


def verify(index):
    """
    The exclusion of candidate `index` by the argument of this family (module docstring):
    {"candidate", "argument", "excluded", "details", "seconds"}.  `details["algebras"]` lists every algebra the second-moment
    test leaves with the argument that removes it; `details["left"]` the algebras no test removes.  For a candidate outside
    the family the generic tests are run ("current algebras"), and "excluded" says whether they remove every algebra.
    """
    t0 = time.time()
    argument = CANDIDATES.get(index, "current algebras")
    details, left, done = _base(index, with_fourth=(argument == "current algebras"))
    details["left"] = left
    excluded = done
    if argument == "current algebras":
        used = sorted({r["removed_by"] for r in details["algebras"] if r["removed_by"]})
        details["arguments_used"] = used
    elif argument == "branching":
        excluded = bool(done and details["algebras"] and all(r["removed_by"] == "branching" for r in details["algebras"]))
    elif argument == "tensor splitting":
        t1 = time.time()
        if left == ["A1,1 + A1,1"]:
            sp = splitting.tensor_split(index)
            details["splitting"] = _plain(sp)
            excluded = bool(sp["excluded"])
        else:
            details["why"] = "the tests do not leave exactly V_1 = A1,1 + A1,1"
        details["timing"]["tensor splitting"] = round(time.time() - t1, 2)
    elif argument == "global dimension":
        tab = tables.table(index)
        if len(left) == 1 and left[0].startswith("u(1)^"):
            r = int(left[0][5:])
            gd = dimension.lattice_determinants(tab["datum"], tab["c"], r)
            details["global_dimension"] = gd
            details["structure"] = ("V_1 = u(1)^r: V is an extension of V_L (x) W by a group G of simple currents, L an even "
                                    "lattice of rank r, W a VOA of central charge c - r < 1 without currents (an extension of "
                                    "the Virasoro VOA); det L = D^2(V) |G|^2 / D^2(W) must be an integer.  This structure is "
                                    "argued in the paper; computed here: D^2(V), D^2(W), the bound on |G| and the "
                                    "non-integrality, in ball arithmetic.")
            excluded = bool(gd is not None and gd["excluded"])
        else:
            details["why"] = "the tests do not leave exactly V_1 = u(1)^r"
    elif argument == "semion orbifold":
        t1 = time.time()
        so = _semion_inputs(index, left)
        details["semion_orbifold"] = so
        excluded = bool(so["excluded"])
        details["timing"]["semion inputs"] = round(time.time() - t1, 2)
    return {"candidate": index, "argument": argument, "excluded": bool(excluded), "details": details,
            "seconds": round(time.time() - t0, 2)}


def _semion_inputs(index, left):
    """
    The computational inputs of the semion-orbifold argument for a candidate on a datum semion (x) D whose V_1 is a simple
    Lie algebra g of level 1 containing a root sl_2 of level 1:
      1. `left`: the tests leave exactly one algebra, g at level 1 (simply laced, so every root sl_2 has level 1);
      2. the centralizer of a root sl_2 in g and its dimension;
      3. the candidates on the factor datum D at central charge c - 1, the simple algebra each allows for its weight-one
         space, and the dimensions of the fixed subalgebras of all involutions of these algebras.
    The argument of the paper: V is not L_sl2(1,0) (x) C because the root sl_2 is not an ideal of g, and otherwise the
    centralizer is the fixed subalgebra (U_1)^sigma of an involution sigma of a VOA U on D with c(U) = c - 1.  "excluded" is
    True when the dimension of the centralizer is none of the dimensions of 3.
    """
    tab = tables.table(index)
    out = {"left": left, "excluded": False,
           "structural_part": "in the paper: either V = L_sl2(1,0) (x) C, or the centralizer of the level-one sl_2 in V_1 is "
                              "the fixed subalgebra of an involution of the weight-one Lie algebra of a VOA on the factor "
                              "datum at central charge c - 1; such a VOA has the characters of one of the candidates on "
                              "that datum, and its weight-one algebra is one that the tests leave for that candidate"}
    if len(left) != 1 or " + " in left[0]:
        return {**out, "why": "the tests do not leave a single simple algebra"}
    (series, n, level), = branching.parse_algebra([left[0]])[0]
    if level != 1 or series not in ("A", "D", "E6", "E7", "E8"):
        return {**out, "why": "not a simply-laced algebra at level 1"}
    cen = involutions.root_sl2_centralizer(series, n)
    out["root_sl2_centralizer"] = {"algebra": left[0], **cen}
    fac = splitting.semion_factor(tab["datum"])
    if fac is None:
        return {**out, "why": "the datum is not semion (x) D"}
    _, D, _ = fac
    N = data.fusion_tensor(tab["datum"])
    found = splitting.find_datum([[[N[x][y][z] for z in D] for y in D] for x in D],
                                 [tab["datum"]["spins"][x] for x in D], tab["c"] - 1)
    if len(found) != 1:
        return {**out, "why": f"{len(found)} data match the centralizer of the semion"}
    atlas_id = found[0][0]
    out["factor_datum"] = atlas_id
    out["factor_candidates"] = []
    dims = set()
    ok = True
    for cand in data.candidates():
        if cand["atlas_id"] != atlas_id or F(cand["c"]) != tab["c"] - 1:
            continue
        ca = current_algebras(cand["index"])
        rec = {"candidate": cand["index"], "n_1": cand["n_1"], "algebras": [_label(a) for a in (ca["algebras"] or [])]}
        if cand["n_1"] == 0:                              # no currents: the fixed subalgebra is 0
            dims.add(0)
            out["factor_candidates"].append(rec)
            continue
        for alg in ca["algebras"] or []:
            facs, n_u1 = branching.parse_algebra(alg)
            if len(facs) != 1 or n_u1:
                ok = False
                continue
            s2, n2, _ = facs[0]
            if s2 == "G2":
                fixed = sorted(involutions.inner_involution_dimensions("G2"))          # all automorphisms of g2 are inner
            elif s2 == "D":
                fixed = sorted(involutions.orthogonal_involution_dimensions(2 * n2))
            elif s2 == "B":
                fixed = sorted(involutions.orthogonal_involution_dimensions(2 * n2 + 1))
            else:
                ok = False
                continue
            rec.setdefault("involution_fixed_dimensions", {})[_label(alg)] = fixed
            dims.update(fixed)
        if not ca["applies"]:
            ok = False
        out["factor_candidates"].append(rec)
    out["fixed_dimensions"] = sorted(dims)
    out["excluded"] = bool(ok and out["factor_candidates"] and cen["dim"] not in dims)
    return out
