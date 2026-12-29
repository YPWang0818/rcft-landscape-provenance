"""Orbifolds of simple-current extensions of affine vertex operator algebras by inner automorphisms.

Cyclic groups (kind "inner_orbifold")
-------------------------------------
U = Ex_G(B_1 x ... x B_m) is a simple-current extension (voaclass.orbifolds.blocks), and h = sum_b h_b an element of
the Cartan subalgebra of the affine blocks, (h_b, alpha_j) = s_j / n on the simple roots.  g = exp(2 pi i h_0) is an
automorphism of U of finite order.  For every U-module M, Li's Delta-operator gives the g^j-twisted module
Delta(j h) M: the same space with

    L_0  ->  L_0 + j h_0 + j^2 K / 2,      K = sum_b k_b (h_b, h_b)

(Li, Local systems of twisted vertex operators, vertex operator superalgebras and twisted modules).  With
e = (h, mu) the eigenvalue of h_0 on a state, the orbifold and its modules are

    U^orb = N(U),        N(M) = sum_{j mod n} { states of Delta(j h) M with  e = -j K / 2  mod 1 },

a state of weight L_0 and charge e of M contributing at the weight L_0 + j e + j^2 K / 2.  The condition of type 0
(van Ekeren-Moeller-Scheithauer) is that the twisted module Delta(h) U has weights in (1/n) Z, i.e. n K / 2 in Z; it
makes the sum periodic in j and the weights of N(U) integral, and is checked here.  The construction also needs
g^n = 1 on every U-module (then Delta(n h) M = M and the twisted sectors form a group Z_n); otherwise some N(M) is
empty, which is detected (example: the rotation by pi of L_sl2(8), of order 2 on the algebra and 4 on the modules
of odd highest weight; it is admissible on the extension of L_sl2(8) by L(8)).  What `sectors` computes is the
graded dimension of N(M) for every U-module M, exactly, from the characters of the affine blocks refined by h
(voaclass.orbifolds.refined); the sum over j is taken over representatives |j| <= n / 2, and the internal depth is
chosen so that every state of N(M) of weight below the last coefficient returned is counted:
L_0 >= e^2 / 2K on every state (the Sugawara bound), so a state of weight T of M has weight at least
(sqrt(T) - |j| sqrt(K / 2))^2 in the j-th sector.

Non-toral subgroups of SO(3) (kind "so3_orbifold")
--------------------------------------------------
For A_1 blocks b in S on which SO(3) acts by simultaneous rotations (the current J_S = prod_{b in S} (k_b) belongs to
G) and the Klein four-group K of the rotations by pi about three orthogonal axes: each involution is conjugate to
exp(i pi J^3_0), and on the g-twisted module Delta(h) M a second involution g' acts as the Weyl reflection composed
with the spectral flow by 2 h, which maps the component (lambda_b) of M to (k_b - lambda_b)_{b in S}; its trace
vanishes unless M has a component fixed by J_S.  For the other modules

    chi(N_K(M)) = (3 chi(N_2(M)) - chi(M)) / 2,

N_2(M) the module of the toral Z_2 orbifold above.  For a module with a fixed component (then a fixed point of the
extension, with |Stab| copies) the same expression is the average over the copies; see `so3_modules` for what is
inferred about the individual copies.
"""
import math
from fractions import Fraction as F

from . import blocks as bl
from . import refined as rf


def _scaled_forms(keys, hspec):
    """{block: integer form f} and the common denominator D with (h_b, mu) = f . mu / D, the levels K_b = k_b |h_b|^2
    and the orders."""
    forms, K, D = {}, F(0), 1
    raw = {}
    for key, (s, order) in hspec.items():
        if key not in keys:
            raise ValueError(f"the element h refers to the block {key}, which is not in the product")
        b = bl.block(key)
        if not isinstance(b, bl.Affine):
            raise ValueError(f"{key}: an element of a Cartan subalgebra needs an affine block")
        hw, h2 = rf.cartan_element(b.type, b.n, [int(x) for x in s], int(order))
        raw[key] = hw
        K += b.k * h2
        for x in hw:
            D = math.lcm(D, x.denominator)
    for key, hw in raw.items():
        forms[key] = tuple(int(x * D) for x in hw)
    return forms, D, K


def refined_modules(keys, generators, hspec, N):
    """The modules of U = Ex_G(prod keys) refined by h, through grade N.  Returns (modules, D, K) with modules a list
    of (module of blocks.extension_modules, h_M, levels): levels[t] = {e: multiplicity}, the number of states of weight
    h_M + t on which h_0 = e / D.  hspec = {block key: [s, n]} with (h, alpha_j) = s_j / n on that block."""
    forms, D, K = _scaled_forms(keys, hspec)
    mods = bl.extension_modules(keys, generators)
    # one base for all blocks, so that products of block characters are products of polynomials
    E, E0 = 0, 0
    for key in keys:
        if key in forms and any(forms[key]):
            b = bl.block(key)
            E += rf.weight_bound(b.type, b.n, b.k, forms[key], N)
            E0 = max(E0, rf.denominator_bound(b.type, b.n, forms[key], N))
    B = 2 * E + E0 + 1
    cache = {}

    def encoded(key, lab):
        if (key, lab) not in cache:
            b = bl.block(key)
            if key in forms and any(forms[key]):
                cache[(key, lab)] = rf.affine_encoded(b.type, b.n, b.k, lab, forms[key], N, B)
            else:
                cache[(key, lab)] = rf.Encoded.from_series(b.series(lab, N + 1), B, N)
        return cache[(key, lab)]
    out, done = [], {}
    for m in mods:
        okey = tuple(m["orbit"])
        if okey not in done:
            total = None
            for labs in m["orbit"]:
                d = bl.weight(keys, labs) - m["h"]
                assert d.denominator == 1 and d >= 0
                if d > N:
                    continue
                prod = None
                for key, lab in zip(keys, labs):
                    x = encoded(key, lab)
                    prod = x if prod is None else prod * x
                if d:
                    prod = prod.shifted(int(d))
                total = prod if total is None else total + prod
            done[okey] = total.levels()
        out.append((m, m["h"], done[okey]))
    return out, D, K


def _order(levels, D):
    """The order of exp(2 pi i h_0) on a space with the charges e / D."""
    order = 1
    for d in levels:
        for e in d:
            order = math.lcm(order, F(e, D).denominator)
    return order


def sectors(keys, generators, hspec, n, js=None):
    """The modules N(M) of the orbifold of U = Ex_G(prod keys) by g = exp(2 pi i h_0), one per U-module M (a fixed
    point of the extension |Stab| times, with equal characters): a list of
    {"h": lowest weight, "series": n coefficients, "module": index of M, "copy", "orbit"} in the order of
    blocks.extension_modules, together with the order of g and K.  Raises ValueError when the automorphism is not of
    type 0.  `js` overrides the representatives of j mod n (for tests of the periodicity)."""
    forms, D, K = _scaled_forms(keys, hspec)
    mods = bl.extension_modules(keys, generators)
    hmax = max(m["h"] for m in mods)
    # the order of g on U: the charges of the currents of the blocks (grade 1) and of the tops of the simple currents
    # of G generate the charges of U
    group = bl.current_group(keys, [tuple(bl.label(l) for l in g) for g in generators])
    probe, _, _ = refined_modules(keys, generators, hspec, 1 + int(max(bl.weight(keys, J) for J in group)))
    order = _order(probe[0][2], D)
    if (order * K / 2).denominator != 1:
        raise ValueError(f"the automorphism is not of type 0: order {order}, k |h|^2 / 2 = {K / 2}")
    if js is None:
        js = [j - order if j > order // 2 else j for j in range(order)]
    jmax = max(abs(j) for j in js)
    shift = jmax * math.sqrt(float(K) / 2)
    N = int(math.ceil((math.sqrt(float(hmax) + n + 2) + shift) ** 2)) + 1
    for _ in range(12):
        mods_ref, D, K = refined_modules(keys, generators, hspec, N)
        p, q = (K / 2).numerator, (K / 2).denominator
        if _order(mods_ref[0][2], D) != order:
            raise ArithmeticError("the order of the automorphism was not found at low grades")
        out, short = [], False
        for idx, (m, hM, levels) in enumerate(mods_ref):
            tot = {}                                # grade above h_M -> number of states of N(M)
            for j in js:
                for t, d in enumerate(levels):
                    for e, mult in d.items():
                        # u = e / D + j K / 2 must be an integer; the state then lies at h_M + t + j u
                        num = e * q + j * p * D
                        if num % (D * q) == 0:
                            w = t + j * (num // (D * q))
                            tot[w] = tot.get(w, 0) + mult
            if not tot:
                raise ValueError("exp(2 pi i h_0)^n is not the identity on a module of the extension: the cyclic "
                                 "group does not act on the modules as the construction assumes")
            t0 = min(tot)
            w0 = hM + t0
            # every state of weight T > h_M + N of M lies at weight >= (sqrt(T) - |j| sqrt(K/2))^2 in the j-th sector
            reliable = (math.sqrt(float(hM) + N + 1) - shift) ** 2 if math.sqrt(float(hM) + N + 1) > shift else 0.0
            if float(w0) + n - 1 > reliable - 1e-6:
                short = True
                break
            out.append({"h": w0, "series": [tot.get(t0 + i, 0) for i in range(n)], "module": idx, "copy": m["copy"],
                        "orbit": m["orbit"], "stab": m["stab"]})
        if not short:
            break
        N = int(N * 1.3) + 4
    else:
        raise ArithmeticError("inner orbifold: the depth was not reached")
    if out[0]["h"] != 0 or out[0]["series"][0] != 1:
        raise ArithmeticError("the orbifold has no unique vacuum")
    return out, order, K


def inner_orbifold(spec, n):
    """[(h, [a_0..a_{n-1}])]: the modules of the orbifold of Ex_G(blocks) by the inner automorphism of the spec
    {"blocks": [...], "generators": [...], "h": {block: [s, order]}}."""
    out, _, _ = sectors(list(spec["blocks"]), spec.get("generators", []), spec["h"], n)
    return [(m["h"], m["series"]) for m in out]


# ---------------------------------------------------------------------------
# the Klein four-group in SO(3)
# ---------------------------------------------------------------------------

def klein_fixed(keys, gens, S):
    """For the Klein four-group of simultaneous rotations by pi of the A_1 blocks S (indices into keys) of U = Ex_G(keys):
    checks that the rotation by pi has type 0 ((sum_{b in S} k_b) / 8 integral) and that SO(3) acts on U (the current J_S
    belongs to G, i.e. it maps every orbit of G to itself), and returns, for every module of blocks.extension_modules,
    whether it has a component fixed by J_S.  Raises ValueError when a check fails."""
    if any(not keys[b].startswith("A1,") for b in S):
        raise ValueError("the blocks S must be of type A1")
    levels = {b: bl.block(keys[b]).k for b in S}
    if F(sum(levels.values()), 8).denominator != 1:
        raise ValueError("the rotation by pi is not of type 0 (the sum of the levels must be a multiple of 8)")
    fixed = []
    for m in bl.extension_modules(keys, gens):
        orbit = [tuple(o) for o in m["orbit"]]
        flipped = [tuple((levels[b] - o[b][0],) if b in levels else o[b] for b in range(len(keys))) for o in orbit]
        if not all(x in orbit for x in flipped):
            raise ValueError("the current J_S is not in the extension group: SO(3) does not act")
        fixed.append(any(x == o for x, o in zip(flipped, orbit)))
    return fixed


def klein_element(keys, S):
    """The element h of the toral rotation by pi of the blocks S, (h, alpha) = 1/2 on each (as "h" of "inner_orbifold")."""
    return {keys[b]: [[1], 2] for b in S}


def so3_modules(spec, n):
    """The modules of U // K for U = Ex_G(blocks) and the Klein four-group K of simultaneous rotations by pi of the A_1
    blocks S (spec = {"blocks", "generators", "S": [indices], "group": "K"}): a list of
    {"h", "series", "status", "module", "copy"}.

    status "formula": the module M of U has no component fixed by J_S and chi = (3 chi(N_2(M)) - chi(M)) / 2.
    status "average": M has a fixed component; it is a fixed point of the extension with two copies, and the formula
        is the average of the two modules of U // K.  When h - c/24 > 0 for it the two are equal to the average: their
        difference belongs to a vector-valued modular function of weight 0 supported on the copies of the fixed
        points (a sub-representation, the copies being exchanged by an automorphism of the modular data), which
        vanishes at the cusp and is therefore zero.
    status "constant": M has a fixed component and h - c/24 = 0 for the average.  Then the two copies differ by a
        constant, so they agree with the average above its leading coefficient a_0, and their leading coefficients
        are x and 2 a_0 - x.  The rotation of order 3 that normalizes K permutes the three twisted sectors, which
        alone contribute at that weight, so x and 2 a_0 - x are multiples of 3; the result is returned when this
        leaves one unordered pair (a copy whose leading coefficient is 0 starts one level higher).
    Raises when a fixed point has negative exponent, or the pair is not unique."""
    keys, gens, S = list(spec["blocks"]), spec.get("generators", []), [int(b) for b in spec["S"]]
    if spec.get("group") != "K":
        raise NotImplementedError("only the Klein four-group is implemented")
    fixed = klein_fixed(keys, gens, S)
    mods = bl.extension_modules(keys, gens)
    c = sum((bl.block(k).c for k in keys), F(0))
    hspec = klein_element(keys, S)
    ni = n + 4
    for _ in range(6):
        N2, _, _ = sectors(keys, gens, hspec, ni)
        out, short = [], False
        for i, m in enumerate(mods):
            h, ser = bl.extension_character(keys, m["orbit"], ni)
            tot = {h + q: -x for q, x in enumerate(ser)}
            for q, x in enumerate(N2[i]["series"]):
                w = N2[i]["h"] + q
                tot[w] = tot.get(w, 0) + 3 * x
            top = min(h, N2[i]["h"]) + ni - 1                    # both series are complete up to this weight
            tot = {w: x for w, x in tot.items() if w <= top and x}
            w0 = min(tot)
            if any((w - w0).denominator != 1 for w in tot):
                raise ArithmeticError("the weights of a module differ by non-integers")
            if any(x < 0 for x in tot.values()) or (not fixed[i] and any(x % 2 for x in tot.values())):
                raise ArithmeticError("the formula does not give a character: no anomaly-free orbifold here")
            if w0 + n > top:
                short = True
                break
            twice = [tot.get(w0 + q, 0) for q in range(n + 1)]                 # one spare coefficient
            out.append({"h": w0, "twice": twice, "module": i, "copy": m["copy"], "stab": m["stab"],
                        "fixed": fixed[i], "h_module": h})
        if not short:
            break
        ni += 6
    else:
        raise ArithmeticError("so3 orbifold: the depth was not reached")
    res = []
    for o in out:
        tw = o["twice"]
        base = {"module": o["module"], "copy": o["copy"]}
        if not o["fixed"]:
            res.append(dict(base, h=o["h"], series=[x // 2 for x in tw[:n]], status="formula"))
            continue
        if o["stab"] != 2:
            raise NotImplementedError("a fixed point with more than two copies")
        exponent = o["h"] - c / 24
        if exponent > 0:
            if any(x % 2 for x in tw[:n]):
                raise ArithmeticError("the average over the copies of a fixed point is not integral")
            res.append(dict(base, h=o["h"], series=[x // 2 for x in tw[:n]], status="average"))
            continue
        if exponent < 0 or not o["h"] < o["h_module"]:
            raise NotImplementedError("a fixed point with non-positive exponent: the copies are not determined")
        total = tw[0]                                         # the sum of the two leading coefficients
        pairs = sorted({tuple(sorted((x, total - x))) for x in range(0, total + 1, 3) if (total - x) % 3 == 0})
        if len(pairs) != 1 or any(x % 2 for x in tw[1:]):
            raise NotImplementedError("the leading coefficients of the copies of a fixed point are not determined")
        lead = pairs[0][1] if o["copy"] == 0 else pairs[0][0]
        rest = [x // 2 for x in tw[1:]]
        if lead:
            res.append(dict(base, h=o["h"], series=[lead] + rest[:n - 1], status="constant"))
        else:
            res.append(dict(base, h=o["h"] + 1, series=rest[:n], status="constant"))
    return res


def so3_orbifold(spec, n):
    """[(h, [a_0..a_{n-1}])] of U // K (see `so3_modules`)."""
    return [(m["h"], m["series"]) for m in so3_modules(spec, n)]


# ---------------------------------------------------------------------------
# the group S_3 generated by an inner element of order 3 and an involution inverting it
# ---------------------------------------------------------------------------

def s3_modules(spec, n):
    """The modules of U // S_3 for U = Ex_G(blocks) and S_3 = <g, w> (spec = {"blocks", "generators", "h3", "h2"}):
    g = exp(2 pi i x_3(0)) of order 3 and w an involution with w g w^-1 = g^-1, conjugate in the group of inner
    automorphisms to exp(2 pi i x_2(0)); x_3, x_2 are given per block as [s, order] (as "h" of "inner_orbifold").
    A list of {"h", "series", "module", "N2", "N3"}, one module per U-module M, in the order of
    blocks.extension_modules.

    The character.  With Z_M(a, b) the trace of b on the a-twisted module M(a), the module of U // S_3 attached to M
    has the character (1/6) sum Z_M(a, b) over the 18 commuting pairs of S_3.  Conjugation permutes the pairs and
    preserves Z_M, and the pairs with a, b in <g> (resp. <w>) give 3 chi(N_3(M)) (resp. 2 chi(N_2(M))), N_3, N_2 the
    modules of the cyclic orbifolds by g and by w (`sectors`); counting the pairs gives

        chi(N_{S_3}(M)) = chi(N_2(M)) + (chi(N_3(M)) - chi(M)) / 2,

    the sum of the S_3-invariants of M, of the C(g)-invariants of M(g) and of the C(w)-invariants of M(w).

    The group.  Implemented when every block on which x_3 is non-zero is of type G2: there -1 belongs to the Weyl
    group, it lifts to an involution n_0 of the group G_2 (whose centre is trivial), n_0 inverts every element of the
    torus, in particular g, and G_2 has a single class of involutions, so n_0 is conjugate to exp(2 pi i x_2) on
    that block.  On the other blocks g is trivial and w is exp(2 pi i x_2(0)) itself, which commutes with everything
    there.
    The anomaly in H^3(S_3, U(1)) = Z_6 is detected on the Sylow subgroups <g> and <w>, so it vanishes when both have
    type 0, which `sectors` checks, together with g^3 = 1 and w^2 = 1 on every U-module.
    Checked here: the formula gives non-negative integers, with weights in one class modulo 1, and a unique vacuum.
    Fixed points of the extension (several modules over one orbit) are not implemented."""
    keys, gens = list(spec["blocks"]), spec.get("generators", [])
    h3, h2 = spec["h3"], spec["h2"]
    for key, (s, _) in h3.items():
        b = bl.block(key)
        if any(int(x) for x in s) and not (isinstance(b, bl.Affine) and b.type == "G2"):
            raise NotImplementedError("the element of order 3 must lie in G2 blocks (see the docstring)")
    mods = bl.extension_modules(keys, gens)
    if any(m["stab"] != 1 for m in mods):
        raise NotImplementedError("fixed points of the extension are not implemented for S_3")
    ni = n + 2
    for _ in range(6):
        N3, o3, _ = sectors(keys, gens, h3, ni)
        N2, o2, _ = sectors(keys, gens, h2, ni)
        if (o3, o2) != (3, 2):
            raise ValueError(f"the elements have orders {o3} and {o2} on U, not 3 and 2")
        out, short = [], False
        for i, m in enumerate(mods):
            h, ser = bl.extension_character(keys, m["orbit"], ni)
            tot = {}
            for w0, s, f in ((N2[i]["h"], N2[i]["series"], 2), (N3[i]["h"], N3[i]["series"], 1), (h, ser, -1)):
                for q, x in enumerate(s):
                    tot[w0 + q] = tot.get(w0 + q, 0) + f * x
            top = min(N2[i]["h"], N3[i]["h"], h) + ni - 1                  # all three series are complete up to here
            tot = {w: x for w, x in tot.items() if w <= top and x}
            w0 = min(tot)
            if any((w - w0).denominator != 1 for w in tot):
                raise ArithmeticError("the weights of a module differ by non-integers")
            if any(x < 0 or x % 2 for x in tot.values()):
                raise ArithmeticError("the formula does not give a character")
            if w0 + n - 1 > top:
                short = True
                break
            out.append({"h": w0, "series": [tot.get(w0 + q, 0) // 2 for q in range(n)], "module": i,
                        "N2": N2[i]["h"], "N3": N3[i]["h"]})
        if not short:
            break
        ni += 6
    else:
        raise ArithmeticError("S_3 orbifold: the depth was not reached")
    if out[0]["h"] != 0 or out[0]["series"][0] != 1:
        raise ArithmeticError("the orbifold has no unique vacuum")
    return out


def s3_orbifold(spec, n):
    """[(h, [a_0..a_{n-1}])] of U // S_3 (see `s3_modules`)."""
    return [(m["h"], m["series"]) for m in s3_modules(spec, n)]
