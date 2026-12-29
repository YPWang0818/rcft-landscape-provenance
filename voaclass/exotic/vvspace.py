"""
Certified spaces V(rho; e) of weight-0 vector-valued modular functions for the identification steps of Part III (the planes of
Nos. 297/298/401, 399/400, the line of No. 269, the two data of No. 333), through voaclass.vvmf.certify (ball arithmetic, the
truncation and aliasing errors bounded): no null space read off numerically, no rational recognised.

    sp = space(atlas_id, c, h, free_objects, N=20, prec=256)
        dim V <= len(free_objects), every element determined by the constant terms of the rows of free_objects (certified when
        sp["certified"]); sp["enclose"]({object: value}) -> {(object, level): acb ball} for levels < N
    match_rows(sp, enc, index)  -> {"ok", "checked", "max_radius"}: every stored coefficient of candidate `index` (shifted by its
        lowest weights against h) is the only integer in its ball
    integer_of(ball)            -> the integer that is the only one in the ball, else None

Lemma ex-line (Section 30, "the last integer").  The chosen coefficients are the constant terms of the vacuum row and of the row
of one object j; for the characters of the algebra U they are (1, l), l >= 0 the dimension of the weight space h_j = e_j of M_j.
The centres of the balls of `enclose` are linear in the chosen values and the error (certify.enclose: kappa max(|u_free|,
|M^-1 v| / (1 - kappa))) is a seminorm of them, so every coefficient of U's characters lies in ball(1, 0) + l ball(0, 1).

    line(sp, j, X, Xp)          -> the record of the lemma's hypotheses for the candidates X (chosen values (1, 0)) and Xp
                                   ((1, 1)): radii {X0, X1} of the balls for (1, 0) and (0, 1) (the largest radius of a
                                   coefficient a of order < N in any row), every stored coefficient of X the only integer in
                                   ball(1, 0), of Xp in ball(1, 0) + ball(0, 1), the currents n_1, n_1' of X, Xp
    check_line(rec, X, Xp)      -> raises AssertionError unless the record satisfies the hypotheses (radii sum < 1/5, both
                                   matches, n_1' >= n_1 + 11; the currents recomputed from the candidates)
    ell_from_currents(n1, n1p, dim_u1) -> the only integer l >= 0 with |dim U_1 - n_1 - l (n_1' - n_1)| < (2 + 3 l)/5 (raises
                                   if there is none or more than one): l = 0 when dim U_1 = n_1, l = 1 when dim U_1 = n_1'
"""
from fractions import Fraction as F


def space(atlas_id, c, h, free_objects, N=20, prec=256):
    from .. import data
    from ..vvmf import api, certify
    d = data.datum(atlas_id)
    row_of, _ = api.reduced_rows(d)
    exps = [F(x) - F(c) / 24 for x in h]
    S = data.modular_S(d, prec)
    free = [(row_of[i], 0) for i in free_objects]
    res = certify.dimension_bound(S, exps, row_of, len(free), free=free, N=N, prec=prec)

    def enclose(values):
        ball = certify.enclose(res, {(row_of[i], 0): v for i, v in values.items()})
        return {(i, t): ball[(row_of[i], t)] for i in range(d["rank"]) for t in range(N)}
    pub = {k: v for k, v in certify.public(res).items() if k in ("certified", "d", "N", "prec", "kappa_log10")}
    return {"certified": bool(res["certified"]), "public": pub, "rank": d["rank"], "h": [F(x) for x in h], "N": N,
            "enclose": enclose if res["certified"] else None}


def integer_of(ball):
    from ..vvmf import certify
    m = round(float(ball.real.mid()))
    return m if certify.integer_in(ball, m) else None


def row_shift(h_candidate, h_bound):
    """The number of levels by which a candidate's row starts above the exponent of the space: h_candidate - h_bound,
    which must be a non-negative integer (None otherwise: the row does not belong to this space)."""
    d = F(h_candidate) - F(h_bound)
    return int(d) if d.denominator == 1 and d >= 0 else None


def max_radius(enc):
    """The largest radius (real or imaginary part) of the balls of an enclosure {(row, level): acb}."""
    return max((max(float(z.real.rad()), float(z.imag.rad())) for z in enc.values()), default=0.0)


def add(enc_a, enc_b, prec=256):
    """The ball sums of two enclosures {(row, level): acb} with the same keys (ball arithmetic: the radii add)."""
    from flint import ctx
    if set(enc_a) != set(enc_b):
        raise ValueError("the enclosures have different keys")
    old = ctx.prec
    ctx.prec = prec
    try:
        return {k: enc_a[k] + enc_b[k] for k in enc_a}
    finally:
        ctx.prec = old


def match_rows(sp, enc, index):
    """Is every stored coefficient of candidate `index` the only integer in its ball of the enclosure `enc` (every row, all
    stored coefficients: "ok" requires checked == total)?  A row whose lowest weight is not the exponent of the space plus a
    non-negative integer does not match."""
    from .. import data
    from ..vvmf import certify
    cand = data.candidate(index)
    ok, checked, radius = True, 0, 0.0
    for i in range(sp["rank"]):
        shift = row_shift(cand["h"][i], sp["h"][i])
        if shift is None:
            return {"ok": False, "checked": 0, "max_radius": None,
                    "reason": f"lowest weight of row {i} is not the exponent plus a non-negative integer"}
        ch = [0] * shift + [int(x) for x in cand["characters"][i]]
        for t in range(min(len(ch), sp["N"])):
            z = enc[(i, t)]
            radius = max(radius, float(z.real.rad()), float(z.imag.rad()))
            ok = ok and certify.integer_in(z, ch[t])
            checked += t >= shift
    total = sum(len(x) for x in cand["characters"])
    return {"ok": bool(ok and checked == total), "checked": checked, "max_radius": radius}


LINE_RADIUS = F(1, 5)      # the sum of the two radii must be below this (Lemma ex-line)
LINE_GAP = 11              # n_1' - n_1 must be at least this


def currents(index):
    """n_1 of a candidate: the coefficient of q^(1 - c/24) of its vacuum row (stored from q^(-c/24))."""
    from .. import data
    cand = data.candidate(index)
    if F(cand["h"][0]) != 0:
        raise ValueError(f"candidate {index}: the vacuum row does not begin at weight 0")
    return int(cand["characters"][0][1])


def line(sp, j, X, Xp):
    """The hypotheses of Lemma ex-line on a certified space sp (dim <= 2 with the constant terms of rows 0 and j free): the balls
    for the chosen values (1, 0) and (0, 1), their largest radii (all rows, all levels < N, coefficients a), every stored
    coefficient of candidate X the only integer in ball(1, 0) and of candidate Xp in ball(1, 0) + ball(0, 1), and the currents.
    Returns (record, B10, B01)."""
    B10, B01 = sp["enclose"]({0: 1, j: 0}), sp["enclose"]({0: 0, j: 1})
    r10, r01 = max_radius(B10), max_radius(B01)
    mX, mXp = match_rows(sp, B10, X), match_rows(sp, add(B10, B01), Xp)
    rec = {"chosen": [[0, 0], [j, 0]], "radii": {"X0": r10, "X1": r01}, "radii_sum": r10 + r01,
           "radii_sum_below_1_5": F(r10) + F(r01) < LINE_RADIUS, "candidates": [X, Xp],
           "matches": {str(X): mX, str(Xp): mXp}, "currents": [currents(X), currents(Xp)]}
    return rec, B10, B01


def check_line(rec, X, Xp):
    """Raise AssertionError unless `rec` (a record with the fields of `line`, and "dim", "certified") satisfies the hypotheses of
    Lemma ex-line for the candidates X and Xp: dim <= 2 certified, radii {X0, X1} with exact sum < 1/5, every stored coefficient
    of X in ball(1, 0) and of Xp in ball(1, 0) + ball(0, 1) (each the only integer there, all of them checked), and
    n_1' >= n_1 + 11 for the currents recomputed from the candidates."""
    from .. import data
    if not (rec.get("dim") == 2 and rec.get("certified", {}).get("certified")):
        raise AssertionError("the space is not certified to have dim <= 2")
    r = rec.get("radii") or {}
    if not (isinstance(r.get("X0"), float) and isinstance(r.get("X1"), float) and r["X0"] >= 0 and r["X1"] >= 0):
        raise AssertionError("the radii of the balls for (1, 0) and (0, 1) are missing")
    if not F(r["X0"]) + F(r["X1"]) < LINE_RADIUS:
        raise AssertionError(f"the radii {r['X0']} + {r['X1']} are not below 1/5")
    if rec.get("candidates") != [X, Xp]:
        raise AssertionError(f"the record is for the candidates {rec.get('candidates')}, not {[X, Xp]}")
    for idx, ball in ((X, "ball(1, 0)"), (Xp, "ball(1, 0) + ball(0, 1)")):
        m = rec.get("matches", {}).get(str(idx)) or {}
        total = sum(len(x) for x in data.candidate(idx)["characters"])
        if not (m.get("ok") and m.get("checked") == total):
            raise AssertionError(f"a stored coefficient of No. {idx} is not the only integer in its {ball}")
        if not (m.get("max_radius") is not None and m["max_radius"] <= (r["X0"] + r["X1"]) * (1 + 2.0 ** -20)):
            raise AssertionError(f"the balls used for No. {idx} are wider than the recorded radii")      # (rounding of the sum)
    n1, n1p = currents(X), currents(Xp)
    if rec.get("currents") != [n1, n1p]:
        raise AssertionError(f"the recorded currents {rec.get('currents')} are not those of the candidates, {[n1, n1p]}")
    if not n1p >= n1 + LINE_GAP:
        raise AssertionError(f"n_1' = {n1p} < n_1 + 11 = {n1 + LINE_GAP}")


def ell_from_currents(n1, n1p, dim_u1):
    """The integer l >= 0 of Lemma ex-line from dim U_1: with radii summing to < 1/5 the lemma gives
    |dim U_1 - n_1 - l (n_1' - n_1)| < (2 + 3 l)/5.  The left side grows like (n_1' - n_1) l >= 11 l, the right like 3 l / 5, so
    only l <= L = (|dim U_1 - n_1| + 1) / (n_1' - n_1 - 3/5) can satisfy it; every such l is tested exactly.  Returns the only
    solution; raises ValueError if there is none or more than one."""
    D = F(n1p - n1)
    if not D > F(3, 5):
        raise ValueError("n_1' - n_1 must exceed 3/5")
    top = int((abs(F(dim_u1 - n1)) + 1) / (D - F(3, 5))) + 1
    sols = [l for l in range(top + 1) if abs(F(dim_u1 - n1) - l * D) < F(2 + 3 * l, 5)]
    if len(sols) != 1:
        raise ValueError(f"dim U_1 = {dim_u1} does not single out l: {sols}")
    return sols[0]
