"""What the theorems leave open in the identifications by lattice orbifolds, and why it does not matter.

`momenta(spec)`   The conformal weights of an irreducible g-twisted V_L-module, g an involution, lie in m/16 + |nu|^2/2 + Z/2 for a class
    nu of (N^* + beta) / pi_N(L), but the theorems do not say which classes occur.  Every distribution of the twisted modules over the
    classes is tried (only the class of |nu|^2/2 modulo 1/2 matters), and the multiset of all weights modulo 1 is compared with the
    twists of the 542 modular data.  -> {"choices", "data": {atlas id: number of choices}, "none": the choices on no datum}.
`lift_relations(spec)`   For a "lattice_s3" specification: the lifts of sigma and tau generate S_3 in Aut(V_L).  With E the strictly upper
    triangular part of the Gram matrix, eps(a, b) = a^T E b is a cocycle; for an isometry g0 let D = g0^T E g0 - E, symmetric modulo 2
    with even diagonal, q(a) = sum_{i <= j} D_ij a_i a_j.  Then e^a -> e(phi(a)) e^(g0 a), phi(a) = (beta, g0 a) + q(a)/2, is an automorphism of V_L;
    it is exp(2 pi i beta(0)) times a standard lift when q is even on the fixed lattice.  The phase of a word whose isometry is 1 is
    additive, so the word is the identity when its phase is integral on a basis: sigma^3, tau^2, (sigma tau)^2.
"""
import collections
import itertools
from fractions import Fraction as F

from . import theta as th
from .involution import Involution, _matvec, untwisted_modules


def _classes(inv):
    """The classes of |nu|^2/2 modulo 1/2."""
    if not inv.k:
        return {F(0)}
    gram, shifts = inv.twisted_classes()
    return {th.theta_series(gram, s, 2, step=2)[0] % F(1, 2) for s in shifts}


def momenta(spec):
    from . import _vector, central_charge, modules
    from .. import data
    if spec["kind"] == "lattice_orbifold":
        inv = Involution(spec["gram"], spec["g0"], _vector(spec, "beta"))
        rest, s = untwisted_modules(inv, 2)
        rest = [F(h) for h, _, _ in rest]
    elif spec["kind"] == "lattice_s3":
        inv = Involution(spec["gram"], spec["tau"], _vector(spec, "beta_tau"))
        s = sum(1 for lam in inv.L.cosets() if inv.stable(lam))
        rest = [F(h) for h, _, lab in modules(spec, 2) if not lab.startswith("T")]
    else:
        raise KeyError(spec["kind"])
    known = collections.defaultdict(list)
    for d in data.all_data():
        known[(F(d["c"]), tuple(sorted(F(x) % 1 for x in d["spins"])))].append(d["atlas_id"])
    hits, none, count = collections.Counter(), [], 0
    for pick in itertools.combinations_with_replacement(sorted(_classes(inv)), s):
        count += 1
        tw = [F(inv.m, 16) + h + e for h in pick for e in (0, F(1, 2))]
        ids = known.get((central_charge(spec), tuple(sorted(h % 1 for h in rest + tw))), [])
        hits.update(ids)
        if not ids:
            none.append([str((F(inv.m, 16) + h) % F(1, 2)) for h in pick])
    return {"choices": count, "data": dict(hits), "none": none}


def _lift(G, g0, beta):
    r = len(G)
    E = [[G[i][j] if i < j else 0 for j in range(r)] for i in range(r)]
    D = [[sum(g0[a][i] * E[a][b] * g0[b][j] for a in range(r) for b in range(r)) - E[i][j] for j in range(r)] for i in range(r)]
    if any((D[i][j] - D[j][i]) % 2 for i in range(r) for j in range(r)) or any(D[i][i] % 2 for i in range(r)):
        raise ArithmeticError("the lift does not exist in this form")
    q = lambda a: sum(D[i][j] * a[i] * a[j] for i in range(r) for j in range(i, r))                       # noqa: E731
    fixed = th.integer_kernel([[g0[j][i] - int(i == j) for j in range(r)] for i in range(r)])
    if any(q(v) % 2 for v in fixed) or any(sum(D[i][j] * a[i] * b[j] for i in range(r) for j in range(r)) % 2 for a in fixed for b in fixed):
        raise ArithmeticError("the lift is not standard on the fixed lattice")

    def act(phase, a):
        b = _matvec(g0, a)
        return phase + sum(beta[i] * G[i][j] * b[j] for i in range(r) for j in range(r)) + F(q(a), 2), b
    return act


def lift_relations(spec):
    """True when sigma^3 = tau^2 = (sigma tau)^2 = 1 holds for the lifts (raises ArithmeticError when a lift is not of the form above)."""
    from . import _vector
    G = [[int(x) for x in row] for row in spec["gram"]]
    r = len(G)
    zero = [F(0)] * r
    sig = _lift(G, spec["sigma"], _vector(spec, "beta_sigma") or zero)
    tau = _lift(G, spec["tau"], _vector(spec, "beta_tau") or zero)
    for word in ([sig] * 3, [tau] * 2, [sig, tau] * 2):
        for i in range(r):
            a = [int(i == j) for j in range(r)]
            phase, b = F(0), a
            for g in word:
                phase, b = g(phase, b)
            if b != a or phase.denominator != 1:
                return False
    return True
