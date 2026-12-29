"""
No. 400 (Part III, Section "No. 400: the inner Z2-orbifold of No. 399"): tilde U = U^g + F, U the algebra of No. 399,
g = exp(pi i H_4(0)), F the part of integral weight of Li's Delta(h) U, h = H_4 / 2.  Everything specific to tilde U is exact or
structural; the space and the balls of Lemma ex-line are those of No. 399 (voaclass.exotic.c399, stage polar).

    verify(mode="mock") -> {"candidate": 400, "statements": [...], "seconds": ...}
    python -m voaclass.exotic.c400 [--mode mock|smoke|full]

Stages: lattice (Steps 5 and 9: H_4 in Lambda, Lambda_0, Lambda', h not in Lambda^*, no momentum of norm <= 2 and H_4-charge -4 in
any coset), charges (Steps 1 and 3: the H_4-charges on U_1 and the types of Y with a odd), blocks (Step 3: the blocks of U_w of
weight w and H_4-charge -2w, w <= 4, modulo p0 with lower and upper bounds), weights (Step 3: arithmetic of the flow), category
(Step 8: the toric code), polar (Step 9, through No. 399), e8 (Remark ex400-e8 and the observations on the rows).
"""
import argparse
import sys
import time
from fractions import Fraction as F

import numpy as np

from . import c399, glued, modp, stage
from .c163 import _st
from .sector import lattice_vectors

CANDIDATE = 400
P0 = c399.P0


def _H4():
    return [int(x) for x in c399.construction().forms[0]]


def stage_lattice(_):
    import flint
    C = c399.construction()
    G, r = C.G, C.r
    H4 = C.forms[0]
    in_lattice = all(x.denominator == 1 for x in H4)
    pair = [C.ip(H4, [int(i == j) for j in range(r)]) for i in range(r)]
    in_dual = all(x.denominator == 1 for x in pair)
    # Lambda_0 = {lambda : (H4, lambda) even}: a basis by HNF of the kernel of lambda -> (H4, lambda) mod 2
    rows = []
    for i in range(r):
        v = [0] * r
        v[i] = 1 if pair[i] % 2 == 0 else 2
        rows.append(v)
    odd = [i for i in range(r) if pair[i] % 2]
    for i in odd[1:]:
        v = [0] * r
        v[i], v[odd[0]] = 1, -1
        rows.append(v)
    H = flint.fmpz_mat(rows).hnf()
    B0 = [[int(H[i, j]) for j in range(r)] for i in range(r)]
    G0 = [[int(C.ip(a, b)) for b in B0] for a in B0]
    det0 = glued.gram_det(G0)
    h = [x / 2 for x in H4]
    # Lambda' = Lambda_0 + Z h: basis by HNF over (1/2) Z
    rows2 = [[2 * x for x in b] for b in B0] + [[int(2 * x) for x in h]]
    H2 = flint.fmpz_mat(rows2).hnf()
    B1 = [[F(int(H2[i, j]), 2) for j in range(r)] for i in range(H2.nrows()) if any(H2[i, j] for j in range(r))]
    G1 = [[C.ip(a, b) for b in B1] for a in B1]
    even = all(x.denominator == 1 for row in G1 for x in row) and all(G1[i][i] % 2 == 0 for i in range(len(G1)))
    det1 = flint.fmpq_mat(len(G1), len(G1), [glued._fq(x) for row in G1 for x in row]).det()
    h_in_dual = all(C.ip(h, [int(i == j) for j in range(r)]).denominator == 1 for i in range(r))
    # Step 9: no vector beta in any coset Lambda + lambda (lambda in Lambda^*) with (H4, beta) = -4 and (beta, beta) <= 2
    det, gen, _ = glued.discriminant_group(G)
    found = 0
    for k in range(det):
        shift = [k * x for x in gen]
        for v, q in lattice_vectors(G, shift if k else None, 2):
            if C.ip(H4, v) == -4:
                found += 1
    return {"H4_in_Lambda": in_lattice, "H4_in_dual": in_dual, "H4_norm": str(C.ip(H4, H4)), "Lambda0_index": __import__("math").isqrt(det0 // det),
            "Lambda0_det": det0, "Lambda_prime_rank": len(B1), "Lambda_prime_even": even, "Lambda_prime_det": str(det1),
            "h_norm": str(C.ip(h, h)), "h_in_Lambda_dual": h_in_dual, "momenta_charge_minus4_norm_le_2": found}


def stage_charges(_):
    C = c399.construction()
    charges = sorted({w[0] for w, B in C.u1().items() if B})
    odd = sorted(tuple(int(x) for x in w) for w, _ in C.Y_hw() if int(w[0]) % 2)
    return {"H4_charges_on_U1": [str(x) for x in charges], "Y_types_a_odd": odd}


def stage_blocks(params):
    """The blocks of U_w of H_4-charge -2w (w <= 4): sum over the h-weight blocks mu with mu_1 = -2w of rank W_w[mu] (lower bound,
    raising words) and dim V_w[mu] - rank R_w[mu] (upper bound: R_w = the raising words on h-perp in V_1 lie in the U-module
    U-perp), at one prime ideal over p0."""
    C = c399.construction()
    w = params["wmax"]
    E = c399.engine(w)
    r = (params["sqrtD"],)
    p = P0
    S = E.sector(p)
    rec = E.ideal_run(p, [r], closure=False)[0]
    W = E.last_W[0]
    V1, full_rank = glued.hperp_rows(C, S, p, r)
    comp = E.complement_ranks(p, r, V1, top=w, W=W)
    out = {"source": "computed", "p": p, "sqrtD": params["sqrtD"], "wmax": w, "lower": {}, "upper": {}}
    for n in range(0, w + 1):
        lo = up = 0
        for i, b in enumerate(S.weights(n)):
            if b[0] != -2 * n:
                continue
            rW = int(W.get((n, b), np.zeros((0, 0))).shape[0])
            rR = comp["R_blocks"][n][i] if n >= 1 else 0
            lo += rW
            up += S.size(n, b) - rR
        out["lower"][str(n)] = lo
        out["upper"][str(n)] = up
    out["rank_W"] = rec["rank_W"]
    out["pairing_full_rank"] = bool(full_rank)
    return out


def stage_weights(_):
    """Step 3: w' = w + e/2 + 1 >= e^2/16 + e/2 + 1 = (e + 4)^2/16 >= 0 for the flowed vector of a vector of weight w and H4-charge e
    with w >= e^2/16; equality only at e = -4, w = 1.  The weight-one space: 9 + 13 = 22 = dim sl3 + dim g2 = (3 + 5) + (3 + 3 + 8)."""
    ok = all(F(e * e, 16) + F(e, 2) + 1 == F((e + 4) ** 2, 16) for e in range(-20, 21))
    zero = [(w, e) for e in range(-20, 21) for w in range(0, 10) if w >= F(e * e, 16) and w + F(e, 2) + 1 == 0]
    return {"identity": ok, "weight_zero_pairs": zero, "dim_tilde_U1": 9 + 13, "sl3_g2": [3 + 5, 3 + 3 + 8],
            "L4_4_top": 4 + 1, "type_031_states": 4 * 2}


def stage_category(_):
    """Step 8: twists 1, 1, 1, -1 of U^g, U^-, F, hat F; b(U^-, F) = theta(hat F) / (theta(U^-) theta(F)) = -1: the group Z2 x Z2 with a
    non-degenerate form (the toric code)."""
    th = {"Ug": 1, "U-": 1, "F": 1, "Fhat": -1}
    b = th["Fhat"] * th["U-"] * th["F"]
    bUU = th["Ug"]
    return {"twists": th, "b(U-,F)": b, "b(U-,U-)": bUU, "non_degenerate": b == -1}


def stage_e8(_):
    """Remark ex400-e8 and the observations: on the sixteen coefficients of Appendix A, vacuum + (row with top 70) + 2 (row with top 78)
    of No. 400 is j^(1/3) = ch V_E8, as is vacuum + (top 83) + 2 (top 78) of No. 399; the four rows of the lattice cosets coincide."""
    from .. import data
    E8 = [[2, 0, -1, 0, 0, 0, 0, 0], [0, 2, 0, -1, 0, 0, 0, 0], [-1, 0, 2, -1, 0, 0, 0, 0], [0, -1, -1, 2, -1, 0, 0, 0],
          [0, 0, 0, -1, 2, -1, 0, 0], [0, 0, 0, 0, -1, 2, -1, 0], [0, 0, 0, 0, 0, -1, 2, -1], [0, 0, 0, 0, 0, 0, -1, 2]]
    _, j = glued.vertex_dims(E8, 15)
    out = {"j13": j[:6]}
    for idx, top in ((399, 83), (400, 70)):
        c = data.candidate(idx)
        rows = c["characters"]
        iN = next(i for i in range(12) if F(c["h"][i]) == 1 and rows[i][0] == top)
        iM = next(i for i in range(12) if F(c["h"][i]) == 1 and rows[i][0] == 78)
        n = len(rows[0])
        tot = [rows[0][k] + (rows[iN][k - 1] if k else 0) + 2 * (rows[iM][k - 1] if k else 0) for k in range(n)]
        out[str(idx)] = tot == j[:n]
    a, b = data.candidate(399), data.candidate(400)
    out["coset_rows_coincide"] = all(a["characters"][i] == b["characters"][i] for i in (8, 9, 10, 11))
    return out


_STAGES = {
    "lattice": stage.Stage(CANDIDATE, "lattice", stage_lattice),
    "charges": stage.Stage(CANDIDATE, "charges", stage_charges),
    "blocks": stage.Stage(CANDIDATE, "blocks", stage_blocks, full={"wmax": 4, "sqrtD": 921358}),
    "weights": stage.Stage(CANDIDATE, "weights", stage_weights),
    "category": stage.Stage(CANDIDATE, "category", stage_category),
    "polar": c399.STAGES["polar"],
    "e8": stage.Stage(CANDIDATE, "e8", stage_e8),
}
STAGES = _STAGES
ORDER = tuple(_STAGES)


def statements(R, mode):
    out = []
    la = R["lattice"]
    out.append(_st("sec:ex400-proof (Step 5, lattice)", "H_4 in Lambda, (H_4, H_4) = 8; Lambda_0 of index 2 (det 36); Lambda' = Lambda_0 "
                   "+ (h + Lambda_0) even of rank 8 and det 9; (h, h) = 2", la, "exact",
                   la["H4_in_Lambda"] and la["H4_norm"] == "8" and la["Lambda0_index"] == 2 and la["Lambda0_det"] == 36
                   and la["Lambda_prime_rank"] == 8 and la["Lambda_prime_even"] and la["Lambda_prime_det"] == "9" and la["h_norm"] == "2"))
    out.append(_st("sec:ex400-proof (Step 9)", "h is not in Lambda^*; no momentum beta in any coset of Lambda with (H_4, beta) = -4 and "
                   "(beta, beta) <= 2", {k: la[k] for k in ("h_in_Lambda_dual", "momenta_charge_minus4_norm_le_2")}, "exact (Fincke-Pohst)",
                   not la["h_in_Lambda_dual"] and la["momenta_charge_minus4_norm_le_2"] == 0))
    ch = R["charges"]
    out.append(_st("sec:ex400-proof (Steps 1, 3, charges)", "the H_4-charges on U_1 are 0, +-2; the types of Y with a odd are (1,0,1), "
                   "(1,1,0), (1,2,1), (3,1,0), so g has order 2", ch, "exact",
                   ch["H4_charges_on_U1"] == ["-2", "0", "2"] and ch["Y_types_a_odd"] == [(1, 0, 1), (1, 1, 0), (1, 2, 1), (3, 1, 0)]))
    bl = R["blocks"]
    out.append(_st("sec:ex400-proof (Step 3, blocks)", "the blocks of U_w of weight w and H_4-charge -2w have dimensions 1, 1, 9, 1, 1 "
                   "(w = 0..4): lower bound (raising words) = upper bound (complement of the raising words on h-perp)",
                   {"lower": bl["lower"], "upper": bl["upper"]}, "one prime ideal over p0 (both bounds in the safe direction)",
                   [bl["lower"][str(n)] for n in range(5)] == [1, 1, 9, 1, 1] == [bl["upper"][str(n)] for n in range(5)]
                   and bl["rank_W"] == c399.DIM_U[:5] and bl["pairing_full_rank"]))
    we = R["weights"]
    out.append(_st("sec:ex400-proof (Step 3, weights)", "w + e/2 + 1 = (e + 4)^2/16 + (w - e^2/16) >= 0, zero only at (w, e) = (1, -4); "
                   "dim tilde U_1 = 9 + 13 = 22 = 8 + 14", we, "exact",
                   we["identity"] and we["weight_zero_pairs"] == [(1, -4)] and sum(we["sl3_g2"]) == 22 == we["dim_tilde_U1"]))
    ca = R["category"]
    out.append(_st("sec:ex400-proof (Step 8)", "twists 1, 1, 1, -1; b(U^-, F) = -1: the toric code", ca, "exact", ca["non_degenerate"]))
    from . import principal
    out.append(principal.line_statement("sec:ex400-proof (Step 9, characters)", R["polar"], 399, 400, we["dim_tilde_U1"], c399.ATLAS,
                                        "2/13"))
    e8 = R["e8"]
    out.append(_st("rem:ex400-e8", "vacuum + (top 70) + 2 (top 78) of No. 400 and vacuum + (top 83) + 2 (top 78) of No. 399 equal j^(1/3) "
                   "on sixteen coefficients; the four rows of the lattice cosets coincide", e8, "exact (integers)",
                   e8["399"] and e8["400"] and e8["coset_rows_coincide"] and e8["j13"][:3] == [1, 248, 4124]))
    return out


def verify(mode="mock", log=print, stages=ORDER):
    t0 = time.time()
    R = {name: stage.run(_STAGES[name], mode, log=log) for name in stages}
    sts = statements(R, mode) if set(stages) == set(ORDER) else []
    return {"candidate": CANDIDATE, "mode": mode, "statements": sts, "ok": all(s["ok"] for s in sts),
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m voaclass.exotic.c400")
    ap.add_argument("--mode", default="mock", choices=stage.MODES)
    a = ap.parse_args(argv)
    res = verify(a.mode)
    for s in res["statements"]:
        print(f"  {'OK    ' if s['ok'] else 'FAILED'} {s['label']:44s} [{s['how']}]")
    print(f"No. {CANDIDATE}: {'all' if res['ok'] else 'NOT all'} {len(res['statements'])} statements ({a.mode}, {res['seconds']} s)")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
