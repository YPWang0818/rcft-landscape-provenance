"""From the multiplicity spaces of an embedding to the modules of the commutant, and the comparison with a candidate.

Let W = Ex_G(g^) be the partner and iota an embedding of g^ in the holomorphic vertex operator algebra H, with
H = sum_lambda L(lambda) (x) B_lambda.  Suppose V = Com_H(iota W) and Com_H(V) = iota W with V strongly rational.  Then
H = sum_i W_i (x) V_{phi(i)} for a bijection phi of the irreducible modules (Moeller-Rayhaun I, Prop. 3.8 and the
references there), and W_i restricted to g^ is the sum of the L(lambda) over a G-orbit of labels with trivial
monodromy, an orbit with stabilizer of order s belonging to s modules W_i.  Hence

  (N1) B_lambda = 0 unless lambda has trivial monodromy with G;
  (N2) B_lambda depends only on the G-orbit of lambda;
  (N3) B_lambda has a state of conformal weight 0 (L_0 = h_lambda in H) only for lambda in the orbit of 0, where
       there is exactly one (a second vacuum-like vector would lie in the double commutant);
  (N4) the modules of V are the B_lambda, one per orbit, and an orbit with stabilizer of order s gives a B_lambda
       that is the sum of s modules of V.

`modules` checks (N1)-(N3) on the computed grades (a violation is a proof that the embedding does not have double
commutant W) and returns the modules of (N4); `match` decides whether they can be the rows of a candidate.
"""
from fractions import Fraction as F


class Refused(Exception):
    """The embedding violates a necessary condition for Com(Com(W)) = W."""


def _flat(lam):
    return tuple(x for part in lam for x in part)


def modules(partner, B, N):
    """The modules of the commutant from B = {flat labels: [B[0..N]]}: a list of dictionaries
    {"orbit", "stabilizer", "h_lambda" (smallest affine weight in the orbit), "values": {x: multiplicity}} where x
    runs over the conformal weights g - h_lambda (g = 0..N) of the commutant module, zeros included.
    Raises Refused when (N1), (N2) or (N3) fails on the computed range."""
    zero = [0] * (N + 1)
    for row, ser in B.items():
        if any(x < 0 for x in ser):
            raise Refused("negative branching multiplicity: not the Cartan datum of a subalgebra")
    known = set()
    out = []
    vac_orbit = set(partner.group)
    for lam in partner.labels():
        flat = _flat(lam)
        if not partner.is_local(lam):
            if any(B.get(flat, zero)):
                raise Refused(f"B_{flat} != 0 for a label with non-trivial monodromy: W does not extend the embedding")
            known.add(flat)
    for orb, stab in partner.orbits():
        sers = {}
        for lam in orb:
            flat = _flat(lam)
            known.add(flat)
            h = partner.h(lam)
            ser = B.get(flat, zero)
            vals = {g - h: ser[g] for g in range(N + 1)}
            if any(v and x < 0 for x, v in vals.items()):
                raise Refused(f"B_{flat} has a state of negative conformal weight")
            if vals.get(F(0), 0) and lam not in vac_orbit:
                raise Refused(f"B_{flat} contains a vacuum-like vector outside the current group: "
                              "Com(Com) is larger than W")
            sers[lam] = (h, vals)
        lam0 = min(orb, key=lambda l: (sers[l][0], l))
        h0, v0 = sers[lam0]
        for lam in orb:
            h, vals = sers[lam]
            for x, v in vals.items():
                if x in v0 and v0[x] != v:
                    raise Refused(f"B_{_flat(lam)} and B_{_flat(lam0)} differ: W is not the double commutant")
        if lam0 in vac_orbit and v0.get(F(0), 0) != 1:
            raise Refused("the vacuum multiplicity space does not start with 1")
        out.append({"orbit": [list(_flat(l)) for l in orb], "stabilizer": stab, "h_lambda": h0, "values": v0})
    extra = [row for row in B if row not in known and any(B[row])]
    if extra:
        raise Refused(f"B_{extra[0]} != 0 for a weight that is not a label of the partner")
    return out


def lowest_weight(mod):
    """The lowest conformal weight with a state in the computed range of a module from `modules` (None: no state)."""
    xs = [x for x, v in mod["values"].items() if v]
    return min(xs) if xs else None


def _compatible(mod, rows, cand_rows):
    """Do the candidate rows `rows` (numbers) add up to the module on every computed weight?  The rows must have
    weights congruent to those of the module modulo 1; a coefficient beyond the stored ones is not tested."""
    vals = mod["values"]
    x_any = next(iter(vals))
    for r in rows:
        if (cand_rows[r][0] - x_any).denominator != 1:
            return False
    for x, v in vals.items():
        tot, unknown = 0, False
        for r in rows:
            h, coef = cand_rows[r]
            n = x - h
            if n < 0:
                continue
            if n >= len(coef):
                unknown = True
                break
            tot += coef[int(n)]
        if not unknown and tot != v:
            return False
    return True


def match(mods, cand_rows, split_ok=None):
    """An assignment of the candidate rows to the modules (an orbit with stabilizer s takes s rows whose characters
    add up to its multiplicity space) that agrees on every computed coefficient, or None when there is none.
    cand_rows = [(h, coefficients)]; split_ok(module, rows) may impose further necessary conditions on the rows
    given to a fixed point.  Returns a list of row tuples in the order of `mods`."""
    import itertools
    P = len(cand_rows)
    if sum(m["stabilizer"] for m in mods) != P:
        return None
    order = sorted(range(len(mods)), key=lambda i: (mods[i]["stabilizer"], i))
    options = []
    for i in order:
        m = mods[i]
        opts = [rows for rows in itertools.combinations(range(P), m["stabilizer"])
                if _compatible(m, rows, cand_rows) and (split_ok is None or m["stabilizer"] == 1
                                                         or split_ok(m, rows))]
        if not opts:
            return None
        options.append(opts)
    assign = [None] * len(mods)

    def rec(t, used):
        if t == len(order):
            return True
        for rows in options[t]:
            if used.isdisjoint(rows):
                assign[order[t]] = rows
                if rec(t + 1, used | set(rows)):
                    return True
        return False
    return assign if rec(0, frozenset()) else None


def first_mismatch(mods, cand_rows):
    """A short description of why no assignment exists (for the record): the modules without any compatible rows."""
    import itertools
    P = len(cand_rows)
    if sum(m["stabilizer"] for m in mods) != P:
        return f"{sum(m['stabilizer'] for m in mods)} modules, the candidate has {P}"
    bad = []
    for m in mods:
        if not any(_compatible(m, rows, cand_rows) for rows in itertools.combinations(range(P), m["stabilizer"])):
            h = lowest_weight(m)
            lead = [v for x, v in sorted(m["values"].items()) if h is not None and x >= h][:3]
            bad.append(f"h = {h}: {lead}")
    if bad:
        return "no row of the candidate for the module(s) " + "; ".join(bad[:3])
    return "the modules cannot be assigned to distinct rows"
