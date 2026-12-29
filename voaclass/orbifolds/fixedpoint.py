"""Fixed-point subalgebras U^g of U = Ex_G(V_L x affine blocks) for an involution g = theta x w (kind
"fixed_point_subalgebra").

L = sqrt(2N) Z is a rank-one lattice, theta the lift of -1 to V_L, and w = exp(2 pi i h_0) an inner involution of the
affine blocks, (h, alpha_j) = s_j / 2 (a block may carry no part of h).  The currents of G have lattice component 0 or
N, so U restricted to the g-invariant subalgebra V_L x (affine) is a sum of products of modules.  U^g is strongly
rational (Carnahan-Miyamoto, Regularity of fixed-point vertex operator subalgebras; Miyamoto) and its module category
is the Z_2-equivariantization of the Z_2-crossed extension of Rep U (Dong-Ng-Ren, Orbifolds and minimal modular
extensions).  Its simple modules are therefore

  untwisted, M not isomorphic to g.M   one module for the pair {M, g.M}, with the character of M
  untwisted, M g-stable                M^+ and M^-, with characters (chi_M +- Tr_M g q^(L_0 - c/24)) / 2
  twisted                              for each irreducible g-twisted U-module T its two eigenspaces of exp(2 pi i L_0)
                                       (the weights of T lie in two classes mod 1, differing by 1/2)

and the characters are computed as follows.

  Tr_M g:  g maps the lattice class a to -a, so only the components of M of lattice class 0 contribute (a component of
      class N has no theta-fixed momentum: Tr = 0), with Tr_{V_L} theta = prod_m 1 / (1 + q^m) (theta = -1 on the
      Heisenberg modes, +1 on e^0, and e^beta -> e^(-beta) otherwise) times the trace of w on the affine modules,
      read from the characters refined by h.  The action of g on a g-stable module is defined up to a sign, which
      only exchanges M^+ and M^-; it is normalized to +1 on the first state.  The code requires at most one component
      of lattice class 0 per module, so that no relative sign between components is needed.

  twisted modules:  a g-twisted U-module restricts to V_L x (affine) as  T_L (x) sum_{orbit} Delta(h) L(lambda),  T_L a
      theta-twisted V_L-module, with character q^(1/16) prod_m 1 / (1 - q^(m - 1/2)), and Delta(h) Li's operator
      (L_0 -> L_0 + h_0 + k (h, h) / 2).  The orbits are those of the affine labels under the affine components of
      G, and an orbit gives a twisted module exactly when its weights lie in one class mod 1/2.  The two
      theta-twisted V_L-modules have equal characters, and which of them goes with which orbit is not visible in
      characters.  What is checked is the count: the number of orbits found must equal the number of g-stable
      untwisted modules, as the equivariantization requires.

What is not established by the computation: that g (defined on V_L x affine) lifts to an involution of U.  The
argument used for the two candidates: g is an automorphism of the even part V_L x (affine) that preserves the class
of the simple current, so it lifts to U; on the top of the odd part (a pseudo-real representation of the affine
factor tensor the span of e^lambda and e^(-lambda)) the invariance of the bilinear form forces theta^2 = -1, and
w^2 = -1 there, so g^2 = 1.

    modules(blocks, generators, involution, n)  ->  [(h, [a_0..a_{n-1}], sector)]
"""
import itertools
import math
from fractions import Fraction as F

from . import blocks as bl
from . import refined as rf


def theta_trace(n):
    """Tr_{V_L} theta q^(L_0) = prod_{m >= 1} 1 / (1 + q^m) through q^(n-1), for the lift theta of -1 on a rank-one
    lattice (only the Fock space over e^0 contributes)."""
    p = [1] + [0] * (n - 1)
    for k in range(1, n):
        # multiply by (1 - q^k) / (1 - q^(2k)) = 1 / (1 + q^k)
        for t in range(n - 1, k - 1, -1):
            p[t] -= p[t - k]
        for t in range(2 * k, n):
            p[t] += p[t - 2 * k]
    return p


def twisted_heisenberg(m):
    """prod_{n >= 1} 1 / (1 - q^(n - 1/2)) in powers of q^(1/2), m terms: the character of the theta-twisted Fock space
    of rank one, up to q^(1/16)."""
    p = [1] + [0] * (m - 1)
    for odd in range(1, m, 2):
        for t in range(odd, m):
            p[t] += p[t - odd]
    return p


def _refined(key, lam, s, N):
    """(levels, D): the character of L(lam) of the affine block `key` through grade N refined by the h with
    (h, alpha_j) = s_j / 2; charges e / D."""
    b = bl.block(key)
    hw, _ = rf.cartan_element(b.type, b.n, [int(x) for x in s], 2)
    D = math.lcm(*[x.denominator for x in hw])
    f = tuple(int(x * D) for x in hw)
    return rf.projected_character(b.type, b.n, b.k, tuple(lam), f, N), D


def inner_trace(key, lam, s, n):
    """Tr_{L(lam)} exp(2 pi i h_0) q^(L_0 - h_lam) for (h, alpha_j) = s_j / 2, n terms, normalized to +1 on the first
    state (the action of an inner automorphism on a module is defined up to a scalar)."""
    levels, D = _refined(key, lam, s, n - 1)
    e0 = next(e for d in levels for e in sorted(d))
    out = []
    for d in levels:
        tot = 0
        for e, c in d.items():
            x = F(2 * (e - e0), D)
            if x.denominator != 1:
                raise ValueError(f"exp(2 pi i h_0) is not an involution on L({lam})")
            tot += c if int(x) % 2 == 0 else -c
        out.append(tot)
    return out


def flowed(key, lam, s, top):
    """{L_0: multiplicity} of Delta(h) L(lam), (h, alpha_j) = s_j / 2, complete for L_0 <= top: a state of weight T and
    charge e of L(lam) has weight T + e + k (h, h) / 2 >= (sqrt(T) - sqrt(k (h, h) / 2))^2."""
    b = bl.block(key)
    _, h2 = rf.cartan_element(b.type, b.n, [int(x) for x in s], 2)
    K = b.k * h2
    M = int(math.ceil((math.sqrt(float(top) + 2) + math.sqrt(float(K) / 2)) ** 2)) + 1
    levels, D = _refined(key, lam, s, M)
    out = {}
    for t, d in enumerate(levels):
        for e, c in d.items():
            w = b.h(lam) + t + F(e, D) + K / 2
            if w <= top:
                out[w] = out.get(w, 0) + c
    return out


def modules(blocks, generators, involution, n):
    """[(h, [a_0..a_{n-1}], sector)] of U^g for U = Ex_G(blocks), exactly one block being a lattice "U1(2N)" (it
    carries theta) and involution = {affine block key: [s, 2]} the inner involutions; sector is "untwisted pair",
    "untwisted fixed +", "untwisted fixed -" or "twisted"."""
    blocks = list(blocks)
    iu = [i for i, k in enumerate(blocks) if k.startswith("U1(")]
    if len(iu) != 1:
        raise NotImplementedError("exactly one lattice block is needed")
    iu = iu[0]
    aff = [b for b in range(len(blocks)) if b != iu]
    N = bl.block(blocks[iu]).N
    involution = {k: v for k, v in involution.items() if k != blocks[iu]}
    if any(int(v[1]) != 2 for v in involution.values()):
        raise NotImplementedError("the inner automorphisms must be involutions")
    gens = [tuple(bl.label(l) for l in g) for g in generators]
    vac = tuple(bl.block(k).vacuum() for k in blocks)
    group = bl.current_group(blocks, gens)
    if any(J[iu] % N for J in group):
        raise NotImplementedError("a current with lattice class outside {0, N}")
    if any(J != vac and all(J[b] == vac[b] for b in aff) for J in group):
        raise NotImplementedError("a current acting on the lattice only")
    mods = bl.extension_modules(blocks, gens)
    if any(m["stab"] != 1 for m in mods):
        raise NotImplementedError("the extension U has fixed points")
    orbits = [frozenset(m["orbit"]) for m in mods]
    ni = n + 6                                      # an eigenspace of g may start above the top of its module
    th = theta_trace(ni)
    out, n_stable, done = [], 0, set()
    for i, m in enumerate(mods):
        if i in done:
            continue
        flipped = frozenset(tuple(((-o[b]) % (2 * N)) if b == iu else o[b] for b in range(len(blocks)))
                            for o in orbits[i])
        j = orbits.index(flipped)
        h, ser = bl.extension_character(blocks, m["orbit"], ni)
        if j != i:
            done.update((i, j))
            out.append((h, ser[:n], "untwisted pair"))
            continue
        n_stable += 1
        zero = [o for o in orbits[i] if o[iu] % (2 * N) == 0]
        if len(zero) > 1:
            raise NotImplementedError("several components of lattice class 0 in one module (relative signs of g)")
        tr = [0] * ni
        for o in zero:
            part, hh = th, F(0)
            for b in aff:
                k = blocks[b]
                blk = bl.block(k)
                hh += blk.h(o[b])
                f = inner_trace(k, o[b], involution[k][0], ni) if k in involution else blk.series(o[b], ni)
                part = bl.multiply(part, f, ni)
            off = hh - h
            if off.denominator != 1 or off < 0:
                raise ArithmeticError("a component below the weight of its module")
            for q in range(ni - int(off)):
                tr[q + int(off)] += part[q]
        for sign in (1, -1):
            s = [a + sign * t for a, t in zip(ser, tr)]
            if any(x % 2 or x < 0 for x in s):
                raise ArithmeticError("the trace of g does not split a g-stable module")
            s = [x // 2 for x in s]
            k0 = next((q for q, x in enumerate(s) if x), None)
            if k0 is None or k0 + n > ni:
                raise ArithmeticError("an eigenspace of g starts too far above the top of its module")
            out.append((h + k0, s[k0:k0 + n], "untwisted fixed " + ("+" if sign > 0 else "-")))
    # twisted modules: orbits of the affine labels under the currents
    seen, n_twisted = set(), 0
    tw = twisted_heisenberg(2 * n + 12)
    top = n + 5
    for combo in itertools.product(*[bl.block(blocks[b]).labels() for b in aff]):
        if combo in seen:
            continue
        orb = sorted({tuple(bl.block(blocks[b]).act(J[b], l) for b, l in zip(aff, combo)) for J in group}, key=str)
        seen.update(orb)
        tot = {}
        for labs in orb:
            part = {F(1, 16): 1}
            for b, l in zip(aff, labs):
                k = blocks[b]
                if k in involution:
                    f = flowed(k, l, involution[k][0], top)
                else:
                    blk = bl.block(k)
                    f = {blk.h(l) + t: x for t, x in enumerate(blk.series(l, top + 1)) if x}
                new = {}
                for w1, c1 in part.items():
                    for w2, c2 in f.items():
                        if w1 + w2 <= top:
                            new[w1 + w2] = new.get(w1 + w2, 0) + c1 * c2
                part = new
            for w, c in part.items():
                for t, x in enumerate(tw):
                    ww = w + F(t, 2)
                    if x and ww <= top:
                        tot[ww] = tot.get(ww, 0) + c * x
        w0 = min(tot)
        if any((2 * (w - w0)).denominator != 1 for w in tot):
            continue                                   # weights not in one class mod 1/2: no g-twisted module here
        n_twisted += 1
        for half in (0, 1):
            cls = {w: c for w, c in tot.items() if (w - w0 - F(half, 2)).denominator == 1}
            h0 = min(cls)
            if h0 + n - 1 > top:
                raise ArithmeticError("the depth of the twisted sector was not reached")
            out.append((h0, [cls.get(h0 + t, 0) for t in range(n)], "twisted"))
    if n_twisted != n_stable:
        raise NotImplementedError(f"{n_twisted} twisted modules for {n_stable} g-stable ones: the twisted sector is "
                                  "not determined by characters")
    return out


def fixed_point_subalgebra(spec, n):
    """[(h, [a_0..a_{n-1}])] for the spec {"blocks", "generators", "involution": {block: [s, 2] | "theta"}}."""
    inv = {k: v for k, v in spec["involution"].items() if v != "theta"}
    theta = [k for k, v in spec["involution"].items() if v == "theta"]
    if len(theta) != 1 or not theta[0].startswith("U1("):
        raise ValueError("the involution must be theta on the lattice block")
    return [(h, s) for h, s, _ in modules(spec["blocks"], spec.get("generators", []), inv, n)]
