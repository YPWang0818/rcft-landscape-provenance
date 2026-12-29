"""Complete anisotropy of a modular datum (Section "The ambient lattice and the categories": the categories of Nos. 341, 359
and 360 have no condensable algebra other than the unit, so no lattice algebra extends U).

A condensable (connected commutative separable) algebra A = sum_i m_i X_i of a unitary modular category consists of objects of
twist 1, has m_0 = 1 and d_A^2 <= dim C (dim C_A = dim C / d_A >= d_A).  By (F5) with M = A the vector S b_A (b_A = (m_i),
S unitary) is a combination with positive coefficients d_M' / D_loc of the vectors b_M' of the local A-modules, so it is real
and componentwise non-negative.  The test enumerates every A = 1 + sum m_i X_i over the objects X_i != 1 of twist 1 with
d_A^2 <= dim C (all multiplicities, self-dual or not) and asks for an entry of S b_A whose real part is negative, in ball
arithmetic (S from the balancing equation and the certified quantum dimensions of voaclass.data, 256 bits): a refuted A is
proved not to be condensable.  The test is necessary only: an A that is not refuted need not be condensable.

    anisotropy(atlas_id)  ->  {"datum", "dim_C", "twist_one", "tested", "refuted", "not_refuted", "margin", "anisotropic"}
        margin = the least, over the refuted A, of -(the smallest certified upper bound of a real part), i.e. every refuted A
        has an entry with real part <= -margin
    controls()            ->  the same for B10-00224 (No. 297: 1 + N is condensable) and B12-00281 (No. 399: the lattice
                              extension), where the test must leave a non-trivial A
"""
import itertools
from fractions import Fraction as F

ANISOTROPIC = {341: "B11-00120", 359: "B12-00057", 360: "B12-00061"}
CONTROLS = ("B10-00224", "B12-00281")


def _datum(atlas_id):
    from .. import data
    try:
        return data.datum(atlas_id)
    except KeyError:
        return data.datum_rank12(atlas_id)


def anisotropy(atlas_id, prec=256):
    from flint import acb, arb, ctx
    from .. import data
    d = _datum(atlas_id)
    r = d["rank"]
    old = ctx.prec
    ctx.prec = prec
    try:
        dim = data.quantum_dimensions(d, prec)
        S = data.modular_S(d, prec)
        D2 = sum((x * x for x in dim), arb(0))
        ones = [i for i in range(1, r) if F(d["spins"][i]) % 1 == 0]
        # m_i <= D / d_i (d_A >= 1 + m_i d_i, d_i >= 1); the enumeration is a superset, cut below by the balls
        mmax = [int(float((D2.sqrt() / dim[i]).upper())) for i in ones]
        tested, refuted, kept, margin = 0, 0, [], None
        for ms in itertools.product(*[range(m + 1) for m in mmax]):
            if not any(ms):
                continue
            dA = arb(1) + sum((m * dim[i] for i, m in zip(ones, ms)), arb(0))
            if dA * dA > D2:                                       # certified d_A^2 > dim C: not a candidate
                continue
            tested += 1
            b = [0] * r
            b[0] = 1
            for i, m in zip(ones, ms):
                b[i] = m
            v = [sum((S[a][j] * b[j] for j in range(r) if b[j]), acb(0)) for a in range(r)]
            neg = [float(x.real.upper()) for x in v if x.real < 0]          # certified negative real parts
            if neg:
                refuted += 1
                worst = -min(neg)                                          # this A has an entry with real part <= -worst
                margin = worst if margin is None else min(margin, worst)
            else:
                kept.append({"multiplicities": {str(i): m for i, m in zip(ones, ms)}, "d_A": float(dA.mid()),
                             "S_b_A_real": [float(x.real.mid()) for x in v]})
    finally:
        ctx.prec = old
    return {"datum": atlas_id, "dim_C": str(D2), "twist_one": ones, "max_multiplicity": mmax, "tested": tested, "refuted": refuted,
            "not_refuted": kept, "margin": margin, "anisotropic": tested == refuted and tested > 0}


def controls():
    """The test on two data with a known condensable algebra: something must be left."""
    return {a: anisotropy(a) for a in CONTROLS}


def stage(candidate):
    """The light stage of Nos. 341, 359, 360: the datum of the candidate and the two controls."""
    def compute(_):
        return {"candidate": anisotropy(ANISOTROPIC[candidate]), "controls": controls()}
    return compute


def check(rec, atlas_id):
    """The datum is completely anisotropic (every candidate algebra refuted, with a positive margin) and each control leaves at
    least one candidate algebra."""
    c = rec["candidate"]
    return bool(c["datum"] == atlas_id and c["anisotropic"] and c["margin"] is not None and c["margin"] > 0
                and all(rec["controls"][a]["not_refuted"] for a in CONTROLS))


def statement(rec, atlas_id, label):
    c = rec["candidate"]
    return {"label": label, "claim": f"{atlas_id} is completely anisotropic: for every A = 1 + sum m_i X_i over its objects of twist 1 "
            "with d_A^2 <= dim C some entry of S b_A has negative real part, so no condensable algebra but the unit (no lattice "
            "algebra extends U); the controls B10-00224 and B12-00281 keep a non-trivial A",
            "value": {"twist_one": c["twist_one"], "tested": c["tested"], "refuted": c["refuted"], "margin": c["margin"],
                      "controls_not_refuted": {a: len(rec["controls"][a]["not_refuted"]) for a in CONTROLS}},
            "how": "ball arithmetic (S from the balancing equation, certified quantum dimensions, 256 bits)",
            "ok": check(rec, atlas_id)}
