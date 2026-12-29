"""No VOA has the vector B10-00303/0,1,2: the datum determines the category (`fusion_check`, voaclass.gluing.category; type D,
levels k = 24, 32, 40 here), so such a VOA would glue to a holomorphic one.

`dimension_exclusion()`: the holomorphic VOA glued from a VOA with the dropped vector would have dim H_1 = 488 or 616, and no simple
Lie algebra of at most that dimension has a dual Coxeter number divisible as the level condition demands."""
from fractions import Fraction

from .. import data
from . import so16

LEVELS = {"B08-00280": 24, "B10-00303": 32, "B12-00772": 40}

__all__ = ["LEVELS", "fusion_check", "dimension_exclusion", "simple_algebras"]


def fusion_check(atlas_id):
    """The certificate of voaclass.gluing.category for a datum of LEVELS: one factor, of type D at the expected level."""
    from ..gluing import category
    out = category.certificate(atlas_id)
    (f,) = out["factors"]
    return {**out, "ok": out["ok"] and (f["type"], f.get("k")) == ("D", LEVELS[atlas_id])}


def simple_algebras(max_dim):
    """(name, dimension, dual Coxeter number) of the simple Lie algebras of dimension <= max_dim."""
    out = [("G2", 14, 4), ("F4", 52, 9), ("E6", 78, 12), ("E7", 133, 18), ("E8", 248, 30)]
    for n in range(1, max_dim):
        out += [(f"A{n}", n * (n + 2), n + 1)]
        if n >= 2:
            out += [(f"B{n}", n * (2 * n + 1), 2 * n - 1), (f"C{n}", n * (2 * n + 1), n + 1)]
        if n >= 4:
            out += [(f"D{n}", n * (2 * n - 1), 2 * n - 2)]
    return [a for a in out if a[1] <= max_dim]


def dimension_exclusion(key="B10-00303/0,1,2"):
    v = data.candidate(key)
    spins = [Fraction(s) for s in data.datum("B10-00303")["spins"]]
    h, tops = [Fraction(x) for x in v["h"]], [c[0] for c in v["characters"]]
    mods = so16.partner_modules()
    dim = lambda m: sum(so16.dimension(so16.orthogonal(w)) for w, hw in zip(m["weights"], m["h"]) if hw == m["h_min"])  # noqa: E731
    (vac,) = [m for m in mods if m["h_min"] == 0]
    adjoint = so16.dimension(so16.orthogonal((0, 1) + (0,) * 6))
    base, options = v["n_1"] + adjoint, [0]
    # objects grouped by twist: within a twist every matching of the modules is allowed
    import itertools
    for s in sorted(set(spins)):
        rows = [i for i, t in enumerate(spins) if t == s and i]
        partners = [m for m in mods if (m["h_min"] + s).denominator == 1 and m is not vac]
        assert len(rows) == len(partners)
        gains = {sum(tops[i] * dim(m) for i, m in zip(rows, p) if h[i] + m["h_min"] == 1) for p in itertools.permutations(partners)}
        assert all(h[i] + m["h_min"] >= 1 for i in rows for m in partners)
        options = [o + g for o in options for g in sorted(gains)]
    totals = sorted({base + o for o in options})
    possible = {T: [a for a in simple_algebras(T) if (Fraction(a[2] * 24, T - 24)).denominator == 1] for T in totals}
    return {"candidate": key, "dim_H1": totals, "simple_ideals": possible,
            "excluded": all(T not in (0, 24) and not p for T, p in possible.items())}
