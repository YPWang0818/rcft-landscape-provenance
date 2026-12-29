"""Tensor splitting of a level-one sl_2.

Let V be a VOA whose V_1 contains an sl_2 of level 1; it generates A = L_{sl_2}(1, 0), the lattice VOA of sqrt(2) Z, whose
modules L(0), L(1) form the semion category.  With C = Com_V(A),

    V = L(0) (x) C  +  L(1) (x) B_1,

and the characters of the two multiplicity spaces follow from the vacuum character of V and the trace Tr H_0^2 of the coroot
(voaclass.moments.second.level_one_branching), which the second-moment test determines.  If B_1 = 0 then V = A (x) C: C is a
strongly rational VOA of central charge c - 1 with Rep(V) = semion (x) Rep(C), every module of V is L(l) (x) C_j, and Rep(C)
is the centralizer of the semion in the datum of V -- the simple objects x with trivial monodromy with the simple current s
of spin 1/4.  The characters of the modules of C are then the multiplicity spaces b_0 of the rows of those objects, and C must
itself pass every test on its own datum.
"""
from fractions import Fraction as F
from itertools import permutations

from .. import data
from . import second, tables


def semion_factor(datum):
    """
    The decomposition of a datum as semion (x) D: (s, D, partner) with s the simple current of order 2 and spin 1/4, D the
    list of the simple objects that centralize s (theta_{s x} = theta_s theta_x) and partner[x] = s (x) x.  Checked exactly:
    D is closed under fusion, and x -> s (x) x maps D onto its complement and adds 1/4 to the spins.  None when the datum has
    no such s, or more than one.
    """
    N = data.fusion_tensor(datum)
    r = datum["rank"]
    h = [F(x) % 1 for x in datum["spins"]]
    cand = [a for a in range(1, r) if N[a][a][0] == 1 and sum(N[a][a]) == 1 and h[a] == F(1, 4)]
    if len(cand) != 1:
        return None
    s = cand[0]
    partner = [next(z for z in range(r) if N[s][x][z]) for x in range(r)]
    D = [x for x in range(r) if (h[partner[x]] - h[s] - h[x]) % 1 == 0]
    if 2 * len(D) != r or sorted(D + [partner[x] for x in D]) != list(range(r)):
        return None
    if any(N[x][y][z] for x in D for y in D for z in range(r) if z not in D):
        return None
    return s, D, partner


def find_datum(fusion, spins, c):
    """The data of data/modular_data.json with the given fusion rules N[i][j][k], spins mod 1 and central charge mod 8:
    [(atlas_id, [bijections p: object i -> object p[i] of the Atlas record])]."""
    r = len(spins)
    spins = [F(x) % 1 for x in spins]
    out = []
    for d in data.all_data():
        if d["rank"] != r or (F(d["c"]) - F(c)) % 8 != 0:
            continue
        hs = [F(x) % 1 for x in d["spins"]]
        if sorted(hs) != sorted(spins):
            continue
        M = data.fusion_tensor(d)
        perms = []
        for p in permutations(range(r)):
            if p[0] != 0 or any(hs[p[i]] != spins[i] for i in range(r)):
                continue
            if all(fusion[i][j][k] == M[p[i]][p[j]][p[k]] for i in range(r) for j in range(r) for k in range(r)):
                perms.append(list(p))
        if perms:
            out.append((d["atlas_id"], perms))
    return out


def tensor_split(index, n_levels=tables.N_LEVELS):
    """
    The splitting of candidate `index` under a level-one sl_2, and the second-moment test of the commutant.

    1. The second-moment table Tr H^2 of the coroot of an ideal sl_2 of level 1 (h^vee = 2, k = 1): it must exist and be unique.
    2. The exact su(2)_1 branching of every row.  The vacuum row must have b_1 = 0 (so V = A (x) C); then the rows of the
       objects that centralize the semion must have b_1 = 0 and the others b_0 = 0, and the row of s (x) x must have the b_1
       that equals the b_0 of x (checked; these hold when V = A (x) C).
    3. C: central charge c - 1, modules indexed by the centralizer D of the semion, characters b_0.  D is identified with a
       datum of the list (fusion rules, spins, central charge mod 8), and the second-moment test is run on C for every such
       identification (they differ by automorphisms of the datum).

    Returns {"split": bool, "unique_moments", "factor_datum", "c_factor", "characters": {object of D: [weight, coefficients]},
    "n1_factor", "tests": [{"bijection", "algebras", "feasible", "t1", "ideals", ...}], "excluded": True when V = A (x) C is
    forced by the table and C fails the second-moment test for every identification (or when the rows contradict the
    splitting that the vacuum row forces)}.
    """
    tab = tables.table(index)
    d = tab["datum"]
    w2 = tables.forms(tab["atlas_id"], tab["c"], 2)
    chk = tables.check_forms(tab, n_levels)
    out = {"split": False, "excluded": False, "forms_ok": chk["ok"]}
    if not chk["ok"]:
        return {**out, "why": f"the weight-2 space is not accepted: {chk['failed']}"}
    nl = min(len(w2["basis"][0][0]), min(len(r) for r in tab["rows"]))
    basis = tables.basis(w2, nl)
    rows = [r[:nl] for r in tab["rows"]]
    s = second.sl2_test(basis, rows, tab["h_rows"], 2, 1, nl)
    out["unique_moments"] = bool(s.get("ok") and s.get("unique"))
    if not out["unique_moments"]:
        return {**out, "why": f"the second moments of a level-one sl2 do not exist or are not unique ({s.get('why')})"}
    b = second.level_one_branching(rows, s["moments"], tab["h_rows"])
    if isinstance(b, dict):
        return {**out, "why": f"no su(2)_1 branching: {b['bad']}", "excluded": True, "no_branching": True}
    if b[0][1]:
        return {**out, "why": "the vacuum module has an L(1) component"}
    fac = semion_factor(d)
    if fac is None:
        return {**out, "why": "the datum is not semion (x) D with a unique semion"}
    sem, D, partner = fac
    row_of, reps, _ = tables.reduced(d)
    # modules of V: L(0) (x) C_x for x in D, L(1) (x) C_x for s (x) x
    bad = []
    for x in D:
        b0, b1 = b[row_of[x]]
        p0, p1 = b[row_of[partner[x]]]
        # b_0 of x is known up to the weight h_x + nl - 1, b_1 of s (x) x up to h_{s x} + nl - 1 - 1/4: compare below both
        top = min(tab["h_rows"][row_of[x]] + nl - 1, tab["h_rows"][row_of[partner[x]]] + nl - 1 - F(1, 4))
        if b1 or p0 or {w: m for w, m in p1.items() if w <= top} != {w: m for w, m in b0.items() if w <= top}:
            bad.append(x)
    out.update(split=True, semion=sem, centralizer=D, consistent=not bad)
    if bad:
        return {**out, "excluded": True, "why": f"V = A (x) C is forced by the vacuum row, but the rows of the objects {bad} "
                                                f"and their semion partners are not L(0) (x) C_x and L(1) (x) C_x"}
    # the character vector of C on D
    N = data.fusion_tensor(d)
    fusion = [[[N[x][y][z] for z in D] for y in D] for x in D]
    spins = [F(d["spins"][x]) % 1 for x in D]
    c_fac = tab["c"] - 1
    weights, chars = [], []
    for x in D:
        b0 = b[row_of[x]][0]
        w0 = min(b0)
        top = tab["h_rows"][row_of[x]] + nl - 1
        weights.append(w0)
        chars.append([b0.get(w0 + i, 0) for i in range(int(top - w0) + 1)])
    depth = min(len(x) for x in chars)
    chars = [x[:depth] for x in chars]
    out.update(c_factor=str(c_fac), n1_factor=chars[0][1],
               characters={str(x): [str(w), ch] for x, w, ch in zip(D, weights, chars)})
    found = find_datum(fusion, spins, c_fac)
    if len(found) != 1:
        return {**out, "why": f"{len(found)} data of the list match the centralizer of the semion"}
    atlas_id, perms = found[0]
    fd = data.datum(atlas_id)
    f2 = tables.forms(atlas_id, c_fac, 2)
    out.update(factor_datum=atlas_id, tests=[])
    ok_all = f2["ok"]
    for p in perms:
        inv = [p.index(j) for j in range(len(p))]
        crow, ch = tables.rows_of(fd, [weights[inv[j]] for j in range(len(p))], [chars[inv[j]] for j in range(len(p))])
        ctab = {"atlas_id": atlas_id, "c": c_fac, "rows": crow, "h_rows": ch}
        chk = tables.check_forms(ctab, min(n_levels, depth))
        log = []
        res = second.current_algebras(tables.basis(f2, n_levels), [r[:n_levels] for r in crow], ch, c_fac,
                                      min(n_levels, depth), log=log)
        gone = bool(crow[0][1] > 0 and not res["algebras"] and not res["truncated"])
        out["tests"].append({"bijection": p, "forms_ok": chk["ok"], "feasible": res["feasible"],
                             "t1": None if res["t1"] is None else [str(v) for v in res["t1"]],
                             "factors": [[a[0], a[2]] for a in res["factors"]], "abelian": bool(res["abelian"]),
                             "ideals": log,
                             "algebras": res["algebras"], "excluded": gone,
                             "farkas_certificate": None if not res.get("certificate") else
                             {f"{res['tags'][k]}": str(v) for k, v in res["certificate"].items()}})
        # the weight-2 space of the factor datum must be accepted; chi_C itself need not pass the membership check
        ok_all = ok_all and gone
    out["excluded"] = bool(ok_all and perms)
    if out["excluded"]:
        out["why"] = ("V = L_sl2(1,0) (x) C, and the characters of C admit no current algebra of dimension "
                      f"{chars[0][1]} on the factor datum {atlas_id} at c = {c_fac}")
    return out
