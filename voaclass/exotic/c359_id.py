"""
No. 359, the identification of the datum (paragraphs "The modules from above" and "The identification, given rationality", step
(10) of the certificate): the arithmetic that makes the lowest weights exact, the data with these twists, and the spaces of
weight-zero vector-valued modular functions that leave only B12-00057 and No. 359.

    st_recognition()    h <= 15 (Wronskian identity), denominators <= 144 (the spins of the 542 records, Hypothesis atlas) and
                        <= 9 (the list), and the numerator bound of a difference that is divisible by p (exact)
    st_datum()          the data of rank <= 12 with positive quantum dimensions (the 614 of data/modular_data_rank12.json, the
                        complete list of the Anyon Atlas) with c = 0 mod 8 and every spin congruent to a lowest weight of the list
    st_polar(params)    for each of them the space V of weight-zero vector-valued modular functions whose non-vacuum components have
                        the smallest positive exponents allowed by the spins (every polar coefficient free; conjugate objects share
                        a row), and for B12-00057 also the space with the exponents of the list; the C solver of voaclass.vvmf at
                        `prec` bits, the basis recognized as rational series (the dimension found is a numerical null space, the
                        eigenvalues of a Gram matrix below a gap; the gap is recorded).  The upper bound dim V <= d is certified in
                        ball arithmetic (voaclass.vvmf.certify: a non-singular minor of the Hejhal system with the truncation and
                        aliasing errors bounded), with the d free coefficients the vacuum coefficients of q^0 (and q^1): an F in V
                        is determined by them.  Given the bound, the exclusions are exact arithmetic on the recognized bases and
                        the vacuum row 1 + 16q + 89q^2 + 640q^3 + 3549q^4; independently, the same minor encloses every coefficient
                        of the F with vacuum coefficients 1 (and 16) in balls, which exclude the vacuum row (B01-00000: q^1,
                        B09-00139: q^1, B09-00161: q^2) or contain exactly the integers of No. 359 (B12-00057: a second
                        certificate with enc_N = 20 levels encloses every stored coefficient, 16 per character, through q^15 above
                        each lowest weight; beyond them No. 359 is this certified element of V).
"""
import math
from fractions import Fraction as F

from . import vvspace

LIST = [F(0), F(2, 9), F(2, 7), F(3, 7), F(5, 9), F(4, 7), F(5, 7), F(6, 7), F(8, 9), F(1), F(8, 7)]
VACUUM = [1, 16, 89, 640, 3549]
P, P2 = 2097097, 2097031


def st_recognition(params=None):
    """Step (10): a lowest weight h in [0, 15] (Wronskian) whose denominator is that of a spin of one of the 542 records (Hypothesis
    atlas; at most 144) and a value h_i of the list (denominators at most 9) with the same residue modulo p are equal."""
    from .. import data
    d_max, c = 12, F(8)
    # sum_j alpha_j = d(d-1)/12 - l/6 with l >= 0 and alpha_j >= -c/24 = -1/3: one alpha_j <= d(d-1)/12 + (d-1)/3
    h_bound = max(F(d * (d - 1), 12) + F(d - 1, 3) + c / 24 for d in range(1, d_max + 1))
    den_h = max(F(s).denominator for r in data.all_data() for s in r["spins"])
    den_list = max(x.denominator for x in LIST)
    # h = a/b, h_i = a'/b' in [0, h_bound]: |a b' - a' b| <= h_bound b b'; divisible by p when the residues agree, so 0 when < p
    num_bound = int(h_bound * den_h * den_list)
    return {"h_bound": str(h_bound), "h_bound_le_15": h_bound <= 15, "records": len(data.all_data()), "spin_denominator_max": den_h,
            "list_denominator_max": den_list, "difference_numerator_bound": num_bound, "p": P, "numerator_bound_below_p": num_bound < P}


def _smallest_positive(s):
    x = F(s) % 1
    return x if x > 0 else F(1)


def st_datum(params=None):
    from .. import data
    mods = {x % 1 for x in LIST}
    hits = []
    for d in data.all_data_rank12():
        if F(d["c"]) % 8 == 0 and all(F(s) % 1 in mods for s in d["spins"]):
            hits.append({"atlas_id": d["atlas_id"], "rank": int(d["rank"]), "c": str(d["c"]), "spins": d["spins"]})
    return {"n_data": len(data.all_data_rank12()), "hits": hits}


def _space(d, h, prec, n_out):
    from .. import data
    from ..vvmf import api, engine as ve
    row_of, reps = api.reduced_rows(d)
    c = F(d["c"])
    exps = [x - c / 24 for x in h]
    S = data.modular_S(d, prec)
    sp = ve.solution_space(S, exps, row_of, n_terms=n_out + 14, n_out=n_out, prec=prec)
    ev = sorted(sp["eigenvalues"])
    dim = sp["dim"]
    logs = [math.log10(x) if x > 0 else -1e6 for x in ev]
    gap = {"largest_null_log10": logs[dim - 1] if dim else None, "smallest_nonnull_log10": logs[dim] if dim < len(logs) else None}
    return sp, row_of, gap


def _exclusion(sp, row_of):
    """X = a X_0 + b X_1 on the vacuum row: a from q^0, b from q^1 (or none), the first coefficient that differs."""
    i0 = row_of[0]
    rows = [b[i0][:6] for b in sp["basis"]]
    if any(x is None for r in rows for x in r[:5]):
        return {"recognized": False}
    if len(rows) == 1:
        a = F(VACUUM[0]) / rows[0][0]
        X = [a * x for x in rows[0]]
        coef = [str(a)]
    else:
        # the echelon basis: solve on the coefficients of q^0, q^1
        (a0, a1), (b0, b1) = rows[0][:2], rows[1][:2]
        det = a0 * b1 - a1 * b0
        if det == 0:
            return {"recognized": True, "singular": True}
        a = (F(VACUUM[0]) * b1 - F(VACUUM[1]) * b0) / det
        b = (a0 * F(VACUUM[1]) - a1 * F(VACUUM[0])) / det
        X = [a * x + b * y for x, y in zip(rows[0], rows[1])]
        coef = [str(a), str(b)]
    first = next((n for n in range(5) if X[n] != VACUUM[n]), None)
    return {"recognized": True, "basis_vacuum_rows": [[str(x) for x in r[:5]] for r in rows], "coefficients": coef,
            "vacuum_row": [str(x) for x in X[:5]], "first_difference": first,
            "differs": None if first is None else [str(X[first]), VACUUM[first]], "matches": first is None}


def st_polar(params):
    from .. import data
    prec, n_out = params.get("prec", 640), params.get("n_out", 8)
    out = {}
    for hit in st_datum()["hits"]:
        d = data.datum_rank12(hit["atlas_id"])
        h = [F(0)] + [_smallest_positive(s) for s in d["spins"][1:]]
        sp, row_of, gap = _space(d, h, prec, n_out)
        rec = {"exponents_h": [str(x) for x in h], "dim": sp["dim"], "eigenvalues_log10": [round(math.log10(x), 1) if x > 0 else None
                                                                                             for x in sorted(sp["eigenvalues"])],
               "gap": gap, "how": "numerical null space of the Gram matrix (gap in the spectrum), basis recognized as rationals"}
        rec.update(_exclusion(sp, row_of))
        rec["certified"] = _certify(d, h, sp["dim"], row_of, params, n_out)
        if d["atlas_id"] == "B12-00057":
            rec["rows_are_No_359"] = _matches_candidate(d, sp, row_of, h, rec)
            hl = [F(0)] + [next(x for x in LIST[1:] if x % 1 == F(s) % 1) for s in d["spins"][1:]]
            sp2, row2, gap2 = _space(d, hl, prec, n_out)
            rec["list_exponents"] = {"exponents_h": [str(x) for x in hl], "dim": sp2["dim"], "gap": gap2}
            rec["list_exponents"].update(_exclusion(sp2, row2))
            rec["list_exponents"]["certified"] = _certify(d, hl, sp2["dim"], row2, params, n_out)
        out[d["atlas_id"]] = rec
    return out


def _certify(d, h, dim, row_of, params, n_out):
    """The certified bound dim V <= dim (free: the vacuum coefficients of q^0, ..., q^(dim-1)), the bound dim - 1 that must fail,
    and the enclosures of the F in V whose vacuum row begins 1, 16: the first vacuum coefficient that the balls exclude, or
    (B12-00057, _stored_enclosure) whether every stored coefficient of No. 359 is the only integer in its ball."""
    from .. import data
    from ..vvmf import certify
    N, prec = params.get("cert_N", 16), params.get("cert_prec", 256)
    c = F(d["c"])
    exps = [x - c / 24 for x in h]
    S = data.modular_S(d, prec)
    r0 = row_of[0]
    res = certify.dimension_bound(S, exps, row_of, dim, free=[(r0, m) for m in range(dim)], N=N, prec=prec)
    out = {k: v for k, v in certify.public(res).items() if k in ("certified", "d", "free", "unknowns", "equations", "N", "J", "y0",
                                                                 "prec", "inv_norm", "kappa_log10", "seconds", "reason")}
    low = certify.dimension_bound(S, exps, row_of, dim - 1, free=[(r0, m) for m in range(dim - 1)], N=N, prec=prec) if dim else None
    out["smaller_bound_fails"] = None if low is None else not low["certified"]
    if not res["certified"]:
        return out
    enc = certify.enclose(res, {(r0, m): VACUUM[m] for m in range(dim)})
    first = next((m for m in range(dim, len(VACUUM)) if certify.excludes(enc[(r0, m)], VACUUM[m])), None)
    out["vacuum_balls"] = [enc[(r0, m)].real.str(12, radius=True) for m in range(len(VACUUM) + 1)]
    out["first_excluded"] = first
    if d["atlas_id"] == "B12-00057":
        out.update(_stored_enclosure(d, h, dim, row_of, exps, params))
    return out


def _stored_enclosure(d, h, dim, row_of, exps, params):
    """B12-00057: the F in V with vacuum coefficients 1 (and 16 when dim = 2), enclosed by a certificate with enc_N levels (default 20: the stored
    coefficients of No. 359 reach q^16 in V for the object whose lowest weight is one above its exponent's), compared with
    every stored coefficient of No. 359 (16 per character): each ball must contain exactly that integer."""
    from .. import data
    from ..vvmf import certify
    N, prec = params.get("enc_N", 20), params.get("enc_prec", 256)
    r0 = row_of[0]
    free = [(r0, m) for m in range(dim)]
    res = certify.dimension_bound(data.modular_S(d, prec), exps, row_of, dim, free=free, N=N, prec=prec)
    out = {"enclosure": {k: v for k, v in certify.public(res).items() if k in ("certified", "d", "N", "prec", "kappa_log10")}}
    if not res["certified"]:
        out["rows_are_No_359"] = False
        return out
    enc = certify.enclose(res, {q: VACUUM[q[1]] for q in free})
    cand = data.candidate(359)
    ok, checked, radius, top = True, 0, 0.0, 0
    for i in range(d["rank"]):
        shift = vvspace.row_shift(cand["h"][i], h[i])          # a fractional or negative shift: the row is not in the space
        if shift is None:
            ok = False
            continue
        ch = [0] * shift + [int(x) for x in cand["characters"][i]]
        if len(ch) > N:
            ok = False
            continue
        for t in range(len(ch)):
            z = enc[(row_of[i], t)]
            radius = max(radius, float(z.real.rad()), float(z.imag.rad()))
            ok = ok and certify.integer_in(z, ch[t])
            checked += t >= shift
        top = max(top, len(ch) - 1)
    out["enclosure"].update(stored_coefficients=checked, levels=top + 1, max_radius=radius)
    out["rows_are_No_359"] = ok and checked == sum(len(x) for x in cand["characters"])
    return out


def _matches_candidate(d, sp, row_of, h, rec):
    from .. import data
    if not rec.get("matches"):
        return False
    cand = data.candidate(359)
    a, b = (F(x) for x in rec["coefficients"])
    X = [[a * x + b * y if x is not None and y is not None else None for x, y in zip(r0, r1)] for r0, r1 in zip(*sp["basis"])]
    for i in range(d["rank"]):
        shift = vvspace.row_shift(cand["h"][i], h[i])          # a fractional or negative shift: the row is not in the space
        if shift is None:
            return False
        ch = [0] * shift + [int(x) for x in cand["characters"][i]]
        row = X[row_of[i]]
        m = min(len(row), len(ch))
        if any(row[t] is None or row[t] != ch[t] for t in range(m)):
            return False
    return True
