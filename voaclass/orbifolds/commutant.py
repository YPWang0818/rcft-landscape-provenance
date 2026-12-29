"""Branching under affine subalgebras, and commutants in inner orbifolds (kind "orbifold_commutant").

Branching.  Let M be a module of a vertex operator algebra W that contains the affine vertex operator algebra
H = L_{h_1}(k_1) x ... x L_{h_s}(k_s), and suppose the character of M is known refined by a torus that contains the
Cartan subalgebra of H: levels[t] = {w: multiplicity} with w a tuple of integers, and the Dynkin labels of the weight
of H are the linear forms `coroots` of w.  M = sum_eta L(eta) (x) B_eta over the integrable weights eta of H, and by the
Weyl-Kac formula the affine denominator D_H (Macdonald's identity) turns ch L(eta) into the alternating sum of the
monomials of weight w(eta + rho^) - rho^ over the affine Weyl group, of which only w = 1 is integrable.  Hence

    number of H-highest-weight vectors of weight eta and grade t  =  coefficient of q^t x^eta in  ch M . D_H.

The B_eta are modules of the commutant Com_W(H); `branch` returns their graded dimensions.

Commutants in an inner orbifold.  W = L_g(k)^orb for g = exp(2 pi i h_0) of type 0 (voaclass.orbifolds.inner) has the
modules N(lambda) = sum_j (Delta(j h) L(lambda)) restricted to h_0 = -j K / 2 mod 1, K = k (h, h).  The Cartan
subalgebra t of g lies in W_1, and Li's Delta-operator shifts the t-weights as well: a state of weight mu and grade t
of L(lambda) gives in the j-th sector a state of

    L_0 = h_lambda + t + j (h, mu) + j^2 K / 2,          weight  mu + j k h

(Delta(h) = z^(h_0) exp(sum_{m >= 1} h_m (-z)^(-m) / (-m)) conjugates a_0 to a_0 + k (a, h) for a in t).  So the
characters of the modules of W refined by t are known exactly, although W_1 may be larger than the fixed points of g
in the Lie algebra (the twisted sectors supply further roots).  An affine subalgebra H of W whose Cartan subalgebra
lies in t is given by its simple coroots as linear forms on the Dynkin labels of g, and `commutant_modules` branches
every N(lambda) under it.

What is not established by the computation: that the given coroots are those of an affine subalgebra of W at the
stated level (a statement about the Lie algebra W_1, argued separately), and that Com_W(H) is strongly rational with
one simple module per pair (module of W, module of H) -- this is the statement that (H, Com_W(H)) is a dual pair in W
whose gluing is the whole of Rep H.  The computation checks that every pair occurs, with non-negative multiplicities.

    branch(levels, sub, depth)                       {eta: {grade: multiplicity}}
    refined_orbifold(key, s, order, depth)           {lambda: (lowest weight, levels)}
    commutant_modules(key, s, order, sub, n)         [(h, [a_0..a_{n-1}], (lambda, eta))]
"""
import itertools
import math
from fractions import Fraction as F

from .. import affine
from . import blocks as bl
from . import refined as rf


def factors(sub):
    """The simple factors of a subalgebra given as a list of {"series", "n", "level", "coroots"}: tuples
    (series, n, level, coroots as Fractions)."""
    return [(f["series"], f["n"], int(f["level"]), [[F(x) for x in c] for c in f["coroots"]]) for f in sub]


def factor_key(series, n, level):
    """The key of the affine block of a factor."""
    return f"{series},{level}" if n is None else f"{series}{n},{level}"


def _denominator(sub, depth):
    """{nu: [(grade, coefficient)]}: the product of the affine denominators of the factors through q^depth, nu the
    concatenated Dynkin labels."""
    D = {(): {0: 1}}
    for series, n, _, _ in sub:
        Df = rf.denominator_terms(series, n, int(depth))
        new = {}
        for nu1, d1 in D.items():
            for nu2, terms in Df.items():
                acc = new.setdefault(nu1 + nu2, {})
                for g1, c1 in d1.items():
                    for g2, c2 in terms:
                        if g1 + g2 <= depth:
                            acc[g1 + g2] = acc.get(g1 + g2, 0) + c1 * c2
        D = new
    return {nu: [(g, c) for g, c in d.items() if c] for nu, d in D.items()}


def branch(levels, sub, depth):
    """{eta: {grade of the highest-weight vectors: multiplicity}}: the multiplicity spaces of the modules
    L(eta) = prod_i L_{k_i}(eta_i) of H = prod sub in a module with the refined character `levels` (levels[t] = {w:
    multiplicity} at grade t); sub = [(series, n, level, coroots)], each coroot a linear form on w with rational
    coefficients whose values must be integers.  eta is a tuple of label tuples, one per factor.  Exact for the grades
    <= depth when the levels are complete up to there."""
    depth = int(depth)
    forms = [c for _, _, _, crs in sub for c in crs]
    scale = math.lcm(*[x.denominator for c in forms for x in c])
    iforms = [[int(x * scale) for x in c] for c in forms]
    ranks = [rf.lie(s, n).rank for s, n, _, _ in sub]
    D = _denominator(sub, depth)
    targets = [tuple(x for lab in combo for x in lab) for combo in
               itertools.product(*[affine.level_weights(rf.lie(s, n).rd, lev) for s, n, lev, _ in sub])]
    # the character projected to the weights of H: {mu: {grade: multiplicity}}
    proj, image = {}, {}
    for t, level in enumerate(levels[:depth + 1]):
        for w, m in level.items():
            mu = image.get(w)
            if mu is None:
                v = [sum(c[i] * w[i] for i in range(len(w))) for c in iforms]
                if any(x % scale for x in v):
                    raise ArithmeticError(f"the weight {w} has a non-integral pairing with the subalgebra")
                mu = image[w] = tuple(x // scale for x in v)
            d = proj.setdefault(mu, {})
            d[t] = d.get(t, 0) + m
    out = {}
    for tg in targets:
        acc = out[tg] = {}
        for nu, terms in D.items():
            hit = proj.get(tuple(x - y for x, y in zip(tg, nu)))
            if hit:
                for g, c in terms:
                    for t, cnt in hit.items():
                        if t + g <= depth:
                            acc[t + g] = acc.get(t + g, 0) + c * cnt
    res = {}
    for tg, acc in out.items():
        acc = {g: c for g, c in acc.items() if c}
        if not acc:
            continue
        if any(c < 0 for c in acc.values()):
            raise ArithmeticError(f"a negative branching multiplicity at {tg}")
        labs, o = [], 0
        for r in ranks:
            labs.append(tuple(tg[o:o + r]))
            o += r
        res[tuple(labs)] = acc
    return res


_ORBIFOLDS = {}


def refined_orbifold(key, s, order, depth):
    """The modules N(lambda) of the orbifold of the affine vertex operator algebra `key` by exp(2 pi i h_0),
    (h, alpha_j) = s_j / order, refined by the Cartan subalgebra of g: {lambda: (w0, levels)} with levels[t] = {weight:
    multiplicity} at L_0 = w0 + t, the weights in Dynkin labels of g, shifted by j k h in the j-th sector; complete
    for t <= depth.  (The last result is kept: several commutants in one orbifold share it.)"""
    ckey = (key, tuple(int(x) for x in s), int(order), int(depth))
    if ckey not in _ORBIFOLDS:
        _ORBIFOLDS.clear()
        _ORBIFOLDS[ckey] = _refined_orbifold(key, s, order, depth)
    return _ORBIFOLDS[ckey]


def _refined_orbifold(key, s, order, depth):
    b = bl.block(key)
    L = rf.lie(b.type, b.n)
    hw, h2 = rf.cartan_element(b.type, b.n, [int(x) for x in s], int(order))
    K = b.k * h2
    n_g = math.lcm(*[F(int(x), int(order)).denominator for x in s])          # the order of g on L_g(k)
    if (n_g * K / 2).denominator != 1:
        raise ValueError("the automorphism is not of type 0")
    # the shift of the Dynkin labels by k h: (k h, alpha_i^vee) = k (s_i / order) 2 / (alpha_i, alpha_i)
    shift = [F(b.k * int(s[i]), int(order)) * 2 / L.rd.gram[i][i] for i in range(L.rank)]
    js = [j - n_g if j > n_g // 2 else j for j in range(n_g)]
    jmax = max(abs(j) for j in js)
    if any((j * x).denominator != 1 for j in js for x in shift):
        raise ValueError("the spectral flow does not preserve the weight lattice")
    hmax = max(b.h(l) for l in b.labels())
    N = int(math.ceil((jmax * math.sqrt(float(K) / 2) + math.sqrt(float(hmax) + depth + 2)) ** 2)) + 1
    out = {}
    # integers only: e = (h, mu) = E / Dh, K / 2 = p / q; a state is kept in the j-th sector when u = e + j K / 2 is an
    # integer, and then lies at L_0 = h_lambda + t + j u
    Dh = math.lcm(*[x.denominator for x in hw])
    hwI = [int(x * Dh) for x in hw]
    p, q = (K / 2).numerator, (K / 2).denominator
    jshift = {j: [int(j * x) for x in shift] for j in js}
    for lam in b.labels():
        chi = rf.weight_multiplicities(b.type, b.n, b.k, lam, N)
        hM = b.h(lam)
        where = {}                                  # mu -> [(j u, shifted weight)] over the sectors that keep mu
        tot = {}
        for t, d in enumerate(chi):
            for mu, c in d.items():
                hits = where.get(mu)
                if hits is None:
                    E = sum(x * y for x, y in zip(mu, hwI))
                    hits = where[mu] = [(j * ((E * q + j * p * Dh) // (Dh * q)),
                                         tuple(x + y for x, y in zip(mu, jshift[j])))
                                        for j in js if (E * q + j * p * Dh) % (Dh * q) == 0]
                for dw, nu in hits:
                    k2 = (t + dw, nu)
                    tot[k2] = tot.get(k2, 0) + c
        if not tot:
            raise ValueError(f"exp(2 pi i h_0)^n is not the identity on the module {lam}")
        t0 = min(t for t, _ in tot)
        w0 = hM + t0
        reliable = (math.sqrt(float(hM) + N + 1) - jmax * math.sqrt(float(K) / 2)) ** 2
        if reliable < float(w0) + depth + 0.5:
            raise ArithmeticError("the internal depth is too small")
        tot = {(hM + t, mu): c for (t, mu), c in tot.items() if t - t0 <= depth}
        levels = [dict() for _ in range(depth + 1)]
        for (w, mu), c in tot.items():
            t = int(w - w0)
            if t <= depth:
                levels[t][mu] = levels[t].get(mu, 0) + c
        out[lam] = (w0, levels)
    return out


def commutant_modules(key, s, order, sub, n):
    """[(h, [a_0..a_{n-1}], (lambda, eta))]: the multiplicity spaces of H = prod sub in the modules N(lambda) of the
    inner orbifold W of `key`, i.e. the modules of Com_W(H); sub = [(series, n, level, coroots)] with the coroots as
    forms on the Dynkin labels of g.  h = (weight of the highest-weight vectors) - h_eta."""
    blocks = [bl.block(factor_key(a, r, lev)) for a, r, lev, _ in sub]
    hmax = max(sum((b.h(l) for b, l in zip(blocks, eta)), F(0))
               for eta in itertools.product(*[b.labels() for b in blocks]))
    depth = n + int(hmax) + 2
    mods = refined_orbifold(key, s, order, depth)
    out = []
    for lam in sorted(mods):
        w0, levels = mods[lam]
        for eta, acc in sorted(branch(levels, sub, depth).items()):
            h_eta = sum((b.h(l) for b, l in zip(blocks, eta)), F(0))
            t0 = min(acc)
            if t0 + n - 1 > depth:
                raise ArithmeticError(f"the depth was not reached for {lam}, {eta}")
            out.append((w0 + t0 - h_eta, [acc.get(t0 + i, 0) for i in range(n)], (lam, eta)))
    return out


def orbifold_commutant(spec, n):
    """[(h, [a_0..a_{n-1}])] for the spec {"base": key, "h": [s, order], "sub": [{"series", "n", "level", "coroots"}]}:
    Com_W(H) for W the inner orbifold of the affine vertex operator algebra `base` and H the affine subalgebra with
    the given simple coroots.  The number of modules found must be (modules of W) x (modules of H)."""
    s, order = spec["h"]
    sub = factors(spec["sub"])
    mods = commutant_modules(spec["base"], s, int(order), sub, n)
    expect = len(bl.block(spec["base"]).labels())
    for a, r, lev, _ in sub:
        expect *= len(bl.block(factor_key(a, r, lev)).labels())
    if len(mods) != expect:
        raise ArithmeticError(f"{len(mods)} multiplicity spaces, expected {expect} (every pair of modules)")
    return [(h, ser) for h, ser, _ in mods]
