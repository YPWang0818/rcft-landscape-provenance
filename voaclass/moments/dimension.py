"""Global dimensions, in certified ball arithmetic (python-flint).

For a strongly rational VOA V the global dimension of its module category is D^2(V) = sum_i d_i^2 = 1 / S_00^2.  It is
multiplicative for tensor products, D^2(V_L) = det L = |L^*/L| for the lattice VOA of an even lattice L, and an extension
V of U by a group G of simple currents has D^2(V) = D^2(U) / |G|^2.

If V_1 = u(1)^r, then V contains V_L (x) W with L an even lattice of rank r and W = Com_V(V_L) a VOA of central charge c - r
without currents, and V is an extension of V_L (x) W by a group G of simple currents (the pairs (lambda, W_lambda) that occur
in V; G embeds in L^*/L and in the group of simple currents of W).  Hence

        det L = D^2(V) |G|^2 / D^2(W)

must be a positive integer.  For c - r = 1 - 6/(m(m+1)) < 1 the VOA W is an extension of the Virasoro VOA L(c_m, 0); those
are L(c_m, 0) itself and, when h_{m-1,1} = (m-1)(m-2)/4 is an integer, its extension by the simple current of that weight
(for m = 6: the VOA of the tricritical 3-state Potts model; there is no other extension at c = 6/7).
"""
from fractions import Fraction as F

from .. import data
from .series import minimal_series_index, minimal_weight


def datum_global_dimension(datum, prec=256):
    """D^2 = sum_i d_i^2 of a modular datum as a ball (the d_i from voaclass.data.quantum_dimensions: a certified enclosure
    of the Perron-Frobenius eigenvector of the fusion matrices)."""
    from flint import arb, ctx
    dims = data.quantum_dimensions(datum, prec)
    old = ctx.prec
    ctx.prec = prec + 64
    try:
        return sum((x * x for x in dims), arb(0))
    finally:
        ctx.prec = old


def minimal_model_modules(m, prec=256):
    """[(r, s, h, d)] of the unitary minimal model M(m+1, m), one representative with r + s minimal per class
    (r, s) ~ (m - r, m + 1 - s); d = sin(pi r/m) sin(pi s/(m+1)) / (sin(pi/m) sin(pi/(m+1))) is the quantum dimension (a ball)."""
    from flint import arb, ctx
    old = ctx.prec
    ctx.prec = prec + 64
    try:
        out, seen = [], set()
        for r in range(1, m):
            for s in range(1, m + 1):
                if (m - r, m + 1 - s) in seen:
                    continue
                seen.add((r, s))
                d = (arb(r) / m).sin_pi() * (arb(s) / (m + 1)).sin_pi() / ((arb(1) / m).sin_pi() * (arb(1) / (m + 1)).sin_pi())
                out.append((r, s, minimal_weight(m, r, s), d))
        return out
    finally:
        ctx.prec = old


def virasoro_extensions(m, prec=256):
    """
    The global dimensions of the VOAs W that extend the Virasoro VOA L(c_m, 0) by simple currents:
    [{"name", "D2": ball, "modules": number of irreducible modules, "max_currents": an upper bound on the order of the group of
      simple currents of W (the number of modules whose dimension ball contains 1; the others are certified not invertible)}].

    L(c_m, 0): D^2 = sum_{(r,s)} d_{r,s}^2.  Its simple current J = (m-1, 1) ~ (1, m) acts by (r, s) -> (m - r, s); when h_J is an
    integer the extension W = L(c_m, 0) + L(c_m, h_J) has as modules the J-orbits of the fields that are local with respect to
    J (h_{J x} - h_x an integer), an orbit of two fields giving one module of dimension d_x and a fixed field two modules of
    dimension d_x / 2; D^2(W) = D^2 / 4, which is checked against the sum over this list.
    """
    from flint import arb, ctx
    old = ctx.prec
    ctx.prec = prec + 64
    try:
        mods = minimal_model_modules(m, prec)
        one = arb(1)
        D2 = sum((d * d for _, _, _, d in mods), arb(0))
        out = [{"name": f"L({1 - F(6, m * (m + 1))},0)", "D2": D2, "modules": len(mods),
                "max_currents": sum(1 for x in mods if x[3].overlaps(one))}]
        hJ = minimal_weight(m, m - 1, 1)
        if hJ.denominator == 1:
            def canon(r, s):
                return min((r, s), (m - r, m + 1 - s))
            dim = {(r, s): d for r, s, _, d in mods}
            ext, done = [], set()
            for r, s, h, d in mods:
                if (r, s) in done:
                    continue
                img = canon(m - r, s)
                done.update({(r, s), img})
                if (minimal_weight(m, m - r, s) - h) % 1 != 0:
                    continue                                       # not local
                ext += [d / 2, d / 2] if img == (r, s) else [d]
            D2e = sum((x * x for x in ext), arb(0))
            if not D2e.overlaps(D2 / 4):
                raise ArithmeticError("the global dimension of the extension is not D^2 / 4")
            out.append({"name": f"L({1 - F(6, m * (m + 1))},0) + L({1 - F(6, m * (m + 1))},{hJ})", "D2": D2e, "modules": len(ext),
                        "max_currents": sum(1 for x in ext if x.overlaps(one))})
        return out
    finally:
        ctx.prec = old


def contains_no_integer(x):
    """Is it certain that the ball x contains no integer?"""
    return not x.contains_integer()


def lattice_determinants(datum, c, r, prec=256):
    """
    For V_1 = u(1)^r on a datum with central charge c and c - r in the unitary series below 1: the values
    det L = D^2(V) g^2 / D^2(W) for every W of `virasoro_extensions` and every possible order g of G (1 <= g <= max_currents).
    Returns {"D2_V": str, "cases": [{"W", "D2_W", "order_G", "det_L": str, "integer_possible": bool}], "excluded": True when
    no case can be an integer (certified: the ball contains no integer)}; None when c - r is not such a central charge.
    """
    from flint import ctx
    m = minimal_series_index(F(c) - r)
    if m is None:
        return None
    D2V = datum_global_dimension(datum, prec)
    old = ctx.prec
    ctx.prec = prec + 64
    try:
        cases = []
        for W in virasoro_extensions(m, prec):
            for g in range(1, W["max_currents"] + 1):
                det = D2V * g * g / W["D2"]
                cases.append({"W": W["name"], "D2_W": W["D2"].str(20, radius=False), "order_G": g,
                              "det_L": det.str(20, radius=False), "radius": float(det.rad()),
                              "integer_possible": not contains_no_integer(det)})
        return {"m": m, "D2_V": D2V.str(20, radius=False), "cases": cases,
                "excluded": all(not x["integer_possible"] for x in cases)}
    finally:
        ctx.prec = old
