"""Identifications by orbifolds, commutants in orbifolds, mirror extensions and extensions of Heisenberg cosets.

The existence of the orbifold U // G by inner automorphisms and its category of modules are a
theorem of the paper (Theorem innerorb, Section 11; doc/identifications.md); the code computes what the theorem needs, and the characters.

`build(spec, n)` returns, for a specification of one of the kinds below, every simple module of the vertex operator
algebra as (h, [a_0, ..., a_{n-1}]): the lowest conformal weight (a Fraction) and the first n coefficients of the
character q^(h - c/24) sum a_m q^m, exact integers.  `python -m voaclass.orbifolds [index ...]` compares with the
candidates.

All eight kinds are *argued* identifications: the vertex operator algebra and its module category are obtained from
theorems of the literature, from Theorem innerorb of the paper (the orbifolds by inner automorphisms) and from arguments
that are not computations; the code computes graded dimensions and
checks the conditions it can.  Below, for each kind: the construction, the statements quoted, how the characters are
obtained, and what is and is not checked.  Everything rests on the characters of affine modules refined by the
Cartan subalgebra (`refined`: the Weyl-Kac formula specialized along one or several directions, exact).

Blocks ("A1,24", "G2,3", "M(4,3)", "U1(10)") and simple-current extensions Ex_G(...), given by "blocks" and
"generators" (each generator one label per block), are described in `blocks`.  An element h of a Cartan subalgebra is
given per affine block as [s, n]: (h, alpha_j) = s_j / n on the simple roots (Bourbaki numbering, long roots of
norm 2), i.e. h = sum_j (s_j / n) omega_j^vee.

"inner_orbifold"   {"blocks", "generators", "h": {block: [s, n]}}        (module `inner`)
    U = Ex_G(blocks), g = exp(2 pi i h_0) an inner automorphism of finite order n, and
        U^orb = sum_{j mod n} (Delta(j h) U)^g ,
    the sum of the g-invariant parts of the twisted modules Delta(j h) U (Li's Delta-operator; "invariant" with the
    phase that makes the weights integral).
    Quoted: U^g is strongly rational (Carnahan-Miyamoto, arXiv:1603.05645; Miyamoto, arXiv:1306.5031); the cyclic
    orbifold exists when g has type 0 -- the weights of Delta(h) U lie in (1/n) Z -- as the extension of U^g by the
    simple currents (Delta(j h) U)^g of integral weight (van Ekeren-Moeller-Scheithauer, arXiv:1507.08142, for the
    construction of cyclic orbifolds; the theorems on simple-current extensions of `blocks`).  Argued, not computed:
    g is inner, hence acts trivially on the classes of U-modules, the Z_n-crossed extension of Rep U is
    Rep U x Vec_{Z_n}, and U^orb has the module category of U; its simple modules are
        N(M) = sum_j (Delta(j h) M) restricted to h_0 = -j K / 2 mod 1,     K = sum_b k_b (h_b, h_b),
    one for each simple U-module M (a fixed point of G giving |Stab| modules with the same character).
    Computed: the graded dimension of every N(M), exactly.  Checked: the condition of type 0 (n K / 2 integral, n the
    order of g on U found from the charges), that g^n = 1 on every U-module (every N(M) is non-zero), that N(U) has
    a one-dimensional weight-0 space, and that every state below the last coefficient returned is counted.  The
    weights of N(M) lie in h_M + Z by construction.

"so3_orbifold"     {"blocks", "generators", "S": [indices of A_1 blocks], "group": "K"}        (module `inner`)
    U // K for the Klein four-group K of rotations by pi about three orthogonal axes, acting by simultaneous
    rotations on the A_1 blocks S; K lies in no torus.
    Theorem innerorb of the paper: for a finite group G of inner automorphisms without anomaly the orbifold
    U // G = sum_g (U(g))^G is a strongly rational vertex operator algebra with the module category of U (G inner:
    the G-crossed extension of Rep U is Rep U x Vec_G).  For K the anomaly in H^3(Z_2 x Z_2, U(1)) is detected on the
    three cyclic subgroups, so it vanishes when the rotation by pi has type 0: (sum_{b in S} k_b) / 8 integral.
    Computed: chi(N_K(M)) = (3 chi(N_2(M)) - chi(M)) / 2 for the modules M without a component fixed by the simple
    current J_S, N_2(M) the module of the toral Z_2 orbifold (kind "inner_orbifold" with (h, alpha) = 1/2 on S).  For
    a module with a fixed component (two copies) the formula is the average of the two modules; they are equal to it
    when h - c/24 > 0, and at h - c/24 = 0 they differ by a constant, fixed by the symmetry of order 3 that normalizes
    K (`inner.so3_modules` states the argument).  Checked: type 0, J_S in G, integrality and non-negativity of the
    formula.  Remark: the groups D_3 and A_4, where anomaly-free, give the same characters by the analogous formulas;
    whether the orbifolds are isomorphic is not decided.  Only K is implemented.

"s3_orbifold"      {"blocks", "generators", "h3": {block: [s, 3]}, "h2": {block: [s, n]}}        (module `inner`)
    U // S_3 for S_3 = <g, w>: g = exp(2 pi i h3_0) of order 3 and w an involution inverting g, conjugate to
    exp(2 pi i h2_0); every block with a non-zero h3 is of type G2, where the lift of -1 in the Weyl group is such an
    involution (G2 has one class of involutions).  The group lies in no torus.
    By the same theorem the anomaly-free orbifold U // S_3 = sum over the classes [a] of the
    C(a)-invariant parts of U(a) is a strongly rational vertex operator algebra with the module category of U.  The
    anomaly in H^3(S_3, U(1)) = Z_6 is detected on the cyclic subgroups <g>, <w>; it vanishes when both have type 0.
    Computed: chi(N_{S_3}(M)) = chi(N_2(M)) + (chi(N_3(M)) - chi(M)) / 2, N_3 and N_2 the modules of the cyclic
    orbifolds by g and by w (the sum over the commuting pairs of S_3; `inner.s3_modules`).  Checked: type 0 and the
    orders on every module (as for "inner_orbifold"), integrality and non-negativity of the formula, weights in one
    class modulo 1.  One candidate (374): U = A1,1 x G2,3, g the element of No. 78 and w = (-1) x n_0; U // S_3
    contains A1,1 x (G2,3 // <g>)^sigma, sigma the involution induced by w.

"fixed_point_subalgebra"   {"blocks", "generators", "involution": {affine block: [s, 2], lattice block: "theta"}}
    U^g for U = Ex_G(U1(2N) x affine blocks) and the involution g = theta x exp(2 pi i h_0), theta the lift of -1 on
    the rank-one lattice (module `fixedpoint`).
    Quoted: U^g is strongly rational (Carnahan-Miyamoto) and Rep(U^g) is the Z_2-equivariantization of the
    Z_2-crossed extension of Rep U (Dong-Ng-Ren, arXiv:2108.05225): pairs {M, g.M}, the two eigenspaces of g on each
    g-stable M, and two modules for each g-twisted module.  Argued, not computed: g lifts from V_L x (affine) to an
    involution of U.  Computed: all characters; the twisted ones through Li's Delta-operator and the theta-twisted
    module of V_L.  Checked: the trace of g splits every g-stable module into two non-negative integral series, and
    the number of twisted U-modules found equals the number of g-stable ones.  Not determined by characters: which
    of the two theta-twisted V_L-modules (equal characters) goes with which orbit.

"orbifold_commutant"   {"base": affine block, "h": [s, n], "sub": [{"series", "n", "level", "coroots"}]}
    Com_W(H) for W = (base)^orb an inner orbifold as above and H the affine subalgebra of W whose simple coroots are
    the given linear forms on the Dynkin labels of the base (rational coefficients; module `commutant`).  Li's
    Delta-operator shifts weights as well as L_0, so the modules of W are known refined by the Cartan subalgebra of
    the base even where W_1 is larger than the centralizer of g.
    Argued, not computed: H at the stated level is a subalgebra of W (a statement about W_1), (H, Com_W(H)) is a dual
    pair in W, Com_W(H) is strongly rational and its simple modules are the multiplicity spaces B_{lambda, eta} of
    L(eta) in N(lambda), one for every pair.  Computed: the graded dimensions of all B_{lambda, eta} (branching by
    the Weyl-Kac denominator of H).  Checked: every pair occurs, with non-negative multiplicities.

"mirror_extension"   {"source": {...}, "extension": {"parent", "children", "currents"}}        (module `mirror`)
    V = sum_f E_f (x) C^e_f for a dual pair H (x) C in W and a conformal extension E of H.
    Quoted: the mirror extension theorem (Xu, Mirror extensions of local nets; Dong-Jiao-Xu, Mirror extensions of
    vertex operator algebras; Lin, Mirror extensions of rational vertex operator algebras): C^e = sum_{eta in E_0}
    C_eta is a vertex operator algebra and V is a strongly rational vertex operator algebra with the module category
    of W.  Computed: the decomposition of E into H-modules (from the characters, verified as an identity of q-series
    to 30 terms), the branching functions of W into H, and the characters of the modules V_w.  Not computed: that
    H (x) C is a dual pair in W.

"u1_coset_extension"   {"block": affine block, "h": [s, n], "lattice": K, "extension": [e, ...]}        (`cosets`)
    V = sum_{e in E} M^0_e, the extension by a group E of simple currents of the commutant of the lattice vertex
    operator algebra of sqrt(K) Z, K = k (h, h), in L_g(k).  The argument for the candidate identifies V
    with Com_{A17,1}(C3,3) inside the lattice vertex operator algebra of the Niemeier lattice A17 E7 through skew Howe
    duality; strong rationality and the list of modules (the local E-orbits of the M^lambda_a) are taken from that
    description and from the theory of simple-current extensions, not computed.  Checked: K, the field
    identification on the characters, free action, integral weights of the currents.

"sl3_parafermion_extension"   {"k": level, "beta": [a, b]}        (module `cosets`)
    The extension of the parafermion vertex operator algebra K(sl3, k) by the cyclic group of simple currents
    generated by beta = a alpha_1 + b alpha_2, (beta, beta) = 0 mod 2k.
    Quoted: K(sl3, k) is strongly rational with the modules M^{Lambda, lambda} (Dong-Ren, arXiv:1411.6085;
    Arakawa-Lam-Yamada, Parafermion vertex operator algebras and W-algebras), and the theorems on simple-current
    extensions.  Computed: the string functions from the weight multiplicities of L_sl3(k, Lambda), and the
    characters of the orbits.  Checked: beta is isotropic, both identifications hold on the characters and act
    freely.

In all cases the equality with a candidate is an equality of n <= 16 coefficients of every module
(`voaclass.identify.verify`); it implies equality of the character vectors only together with the statement that
both are vector-valued modular functions for the same representation (Lemma 2.1 of the paper), which for these kinds
rests on the quoted statements about the module categories.
"""
import importlib

KINDS = ("inner_orbifold", "so3_orbifold", "s3_orbifold", "fixed_point_subalgebra", "orbifold_commutant",
         "mirror_extension", "u1_coset_extension", "sl3_parafermion_extension")

_HANDLERS = {"inner_orbifold": ("inner", "inner_orbifold"),
             "so3_orbifold": ("inner", "so3_orbifold"),
             "s3_orbifold": ("inner", "s3_orbifold"),
             "fixed_point_subalgebra": ("fixedpoint", "fixed_point_subalgebra"),
             "orbifold_commutant": ("commutant", "orbifold_commutant"),
             "mirror_extension": ("mirror", "mirror_extension"),
             "u1_coset_extension": ("cosets", "u1_coset_extension"),
             "sl3_parafermion_extension": ("cosets", "sl3_parafermion_extension")}


def build(spec, n):
    """[(h, [a_0, ..., a_{n-1}]), ...]: every simple module of the vertex operator algebra of the specification `spec`
    (one of KINDS): its lowest conformal weight h (a Fraction) and the first n coefficients of its character
    q^(h - c/24) sum a_m q^m.  The constructions and the theorems they rely on are in the package docstring."""
    kind = spec["kind"]
    if kind not in _HANDLERS:
        raise KeyError(f"unknown kind of specification: {kind}")
    module, name = _HANDLERS[kind]
    handler = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    return [(h, [int(x) for x in ser]) for h, ser in handler(spec, int(n))]


def candidates():
    """The candidate numbers whose specification in data/identifications.json is of one of KINDS."""
    from .. import identify
    return sorted(e["index"] for e in identify.identifications() if e["kind"] in KINDS)
