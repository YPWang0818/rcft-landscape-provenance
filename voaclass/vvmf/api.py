"""Modular functions and forms attached to the data of the paper.

    continue_candidate(cand, n_known=3, n_out=16)   the unique weight-0 vector-valued modular function that begins with the first
                                                    n_known coefficients of every character of a candidate
    forms(atlas_id, c, weight, n_out=16)            a basis of the vector-valued modular forms of that weight with the exponents
                                                    h_i - c/24 (h_i in [0, 1)) of a datum
    forms_dimension_bound(atlas_id, c, d, h=None)   certify dim <= d for the weight-0 space of forms (h_i default: spins in [0, 1)),
                                                    ball arithmetic (voaclass.vvmf.certify)
Rows are indexed by the simple objects of the datum (conjugate modules have equal rows, so one row serves both).
"""
from fractions import Fraction

from .. import data
from . import engine


def reduced_rows(d):
    """(row_of, reps): conjugate objects share a row."""
    conj = data.conjugation(d)
    reps = [i for i in range(d["rank"]) if conj[i] >= i]
    return [reps.index(min(i, conj[i])) for i in range(d["rank"])], reps


def continue_candidate(cand, n_known=3, n_out=16, prec=640):
    """{"series": coefficients of q^(h_i mod 1 - c/24 + n) per simple object, "integral", "first_negative", "max_frac"}."""
    d = data.datum(cand["atlas_id"])
    row_of, reps = reduced_rows(d)
    c = Fraction(cand["c"])
    h = [Fraction(x) for x in d["spins"]]
    rows = []
    for i in reps:
        shift = int(Fraction(cand["h"][i]))                # floor of the lowest weight: leading zeros
        rows.append(([0] * shift + list(cand["characters"][i]))[:n_known])
    S = data.modular_S(d, prec)
    res = engine.continue_tables(S, c, h, row_of, [rows], n_terms=n_out + 14, n_out=n_out + 6, prec=prec)[0]
    frac = max(res["frac_by_level"][:n_out])
    return {"series": [[int(x) for x in res["series"][row_of[i]][:n_out]] for i in range(d["rank"])],
            "max_frac": float(frac), "integral": bool(frac < 1e-3), "first_negative": res["first_negative"]}


def forms(atlas_id, c, weight, n_out=16, prec=640):
    """The space of forms of weight `weight` for the representation of the datum with exponents h_i - c/24."""
    d = data.datum(atlas_id)
    row_of, reps = reduced_rows(d)
    c = Fraction(c)
    exps = [Fraction(x) - c / 24 for x in d["spins"]]
    S = data.modular_S(d, prec)
    return engine.solution_space(S, exps, row_of, n_terms=n_out + 14, n_out=n_out, prec=prec, weight=weight)


def forms_dimension_bound(atlas_id, c, d, h=None, free=None, N=16, prec=256, d_obj=None):
    """Try to certify that the weight-0 space with exponents h_i - c/24 (default h_i = spin in [0, 1)) has dimension <= d
    (voaclass.vvmf.certify.dimension_bound; free positions (row, level) as there).  d_obj: the datum dict (else looked up
    among the data of the paper).  Returns the result with the ball matrices under "certificate"."""
    from . import certify
    d_ = d_obj or data.datum(atlas_id)
    row_of, _ = reduced_rows(d_)
    c = Fraction(c)
    h = [Fraction(x) % 1 for x in d_["spins"]] if h is None else [Fraction(x) for x in h]
    S = data.modular_S(d_, prec)
    return certify.dimension_bound(S, [x - c / 24 for x in h], row_of, d, free=free, N=N, prec=prec)
