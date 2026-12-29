"""Identifications: a vertex operator algebra with the characters of a candidate, built from a specification.

    identification(index)          the entry of data/identifications.json for a candidate (None if it has none)
    build(spec, n)                 -> [(h, [a_0, ..., a_{n-1}]), ...]: for every simple module of the vertex operator algebra
                                   described by `spec`, its lowest conformal weight h (a Fraction) and the first n
                                   coefficients of its character q^(h - c/24) sum a_m q^m (exact integers)
    verify(index, n=16, alternatives=False)   builds the specification of a candidate and compares with its characters:
                                   {"candidate", "kind", "identified", "coefficients", "modules", "depends_on", "datum",
                                   "conditional_on", "seconds"}
    conditions(index)              the hypotheses that the identification uses: "commutant hypothesis", "completeness of the Atlas"
    datum_argument(index)          why the algebra lies on the candidate's datum: "exact" (its S-matrix is computed,
                                   voaclass.standard.modular), "category of U, exact" (an orbifold U // G by inner automorphisms,
                                   which has the category of U, with the conditions of the theorem checked and the datum of U
                                   computed and equal to the candidate's record: inner_parent), "commutant, exact" (a commutant
                                   in a holomorphic lattice VOA, whose category is that of its double commutant W reversed, with W's
                                   datum computed: commutant_parent), "dual pair, exact", "mirror extension, exact", "gluing, exact"
                                   (Nos. 376, 549, 454; 410; 601: the category given by the paper's lemma for the construction, from
                                   computed data: special_parent) or "Atlas" (its rank, c and twists single out one record)
    inner_conditions(spec)         the conditions (i)-(iv) of the paper's Theorem innerorb for an orbifold U // G by inner
                                   automorphisms: what is computed for each and where the rest is argued; None if a check fails
    inner_parent(index)            for an orbifold U // G by inner automorphisms (or a product of one with covered factors):
                                   {"blocks", "generators", "bijection", "candidate", "conditions"} when the conditions hold and
                                   U's datum is computed exactly and is the candidate's record by fusion rules and twists, else None
    commutant_parent(index)        for a commutant Com_H(A) in a holomorphic lattice VOA (or a product of one with covered factors
                                   and identified candidates of an exact datum): {"factors", "bijection", "conditions"} when
                                   condition (D) holds, its strong rationality is a theorem or Hypothesis commutant, and the
                                   reversed datum of W = Com_H(Com_H(A)) is computed and is the candidate's record, else None
    special_parent(index)          the same for the five candidates of SPECIAL (Lemma dualpairs, the mirror extension, the gluing)
    separation(index)              for the routes other than "exact": which graded dimensions single out the candidate
                                   among the vectors on its datum
    levels_argument(index)         why equality on 16 coefficients is equality of functions; the labelling of the modules by the
                                   record comes from modular.match ("exact"), from the bijection of inner_parent, commutant_parent
                                   or special_parent (the other exact routes) or from unique_by_twists() ("Atlas");
                                   distinct_prefixes() is the fact the third verdict uses
    verify_two(index, n=16)        a candidate with several vertex operator algebras (364, 550): every recorded realization
                                   built and compared, its weight-one Lie algebra (with levels) computed, and the weight-one
                                   algebras shown pairwise distinct

A specification is a dict {"kind": ..., ...}.  The kinds are implemented by the sub-packages listed in FAMILIES, each of
which exposes `build(spec, n)` with the signature above; two kinds are handled here:

    {"kind": "product", "factors": [spec, ...]}     the tensor product: the modules are the products of modules, with
                                                    weights added and characters multiplied
    {"kind": "ref", "candidate": m}                 the vertex operator algebra identified with candidate m: its modules are
                                                    read from data/candidates.json (at most 16 coefficients), so the result
                                                    depends on the identification of candidate m
"""
import collections
import functools
import importlib
import time
from fractions import Fraction

from . import data

# the identifications that use a hypothesis (paper, Section 4)
COMMUTANT = {89, 133, 159, 250, 327, 332, 398, 491, 550, 551, 570, 582}

# the kinds of voaclass.commutants: commutants Com_H(A) in a holomorphic lattice VOA H
COMMUTANT_KINDS = ("e8_commutant", "e16_commutant", "d16_commutant", "ambient_commutant", "coset")

# identifications whose datum comes from the lemma that the paper proves for their construction, from computed data (special_parent):
# Lemma dualpairs(a) (Section 13: Nos. 376, 549 in the VOA of No. 78, No. 454 in Ex(E7,1 x A1,5)), the mirror extension (No. 398:
# the category of G2,5) and the gluing along Ising parts (No. 584, Section 9: the product of the two centralizers, (I4)(a))
SPECIAL = {376: "dual pair", 549: "dual pair", 454: "dual pair", 398: "mirror extension", 584: "gluing"}

FAMILIES = {
    "catalogue": "standard", "sce": "standard", "explicit": "standard",
    "vl_plus": "lattices", "lattice_orbifold": "lattices", "lattice_s3": "lattices", "e8_s3": "lattices",
    "e8_commutant": "commutants", "e16_commutant": "commutants", "d16_commutant": "commutants",
    "ambient_commutant": "commutants", "coset": "commutants",
    "inner_orbifold": "orbifolds", "so3_orbifold": "orbifolds", "s3_orbifold": "orbifolds",
    "fixed_point_subalgebra": "orbifolds",
    "orbifold_commutant": "orbifolds", "mirror_extension": "orbifolds", "u1_coset_extension": "orbifolds",
    "sl3_parafermion_extension": "orbifolds",
}


def identifications():
    return data._load("identifications.json")["identifications"]


def identification(index):
    for e in identifications():
        if e["index"] == index:
            return e
    return None


def _multiply(a, b, n):
    out = [0] * n
    for i, x in enumerate(a[:n]):
        if x:
            for j, y in enumerate(b[:n - i]):
                out[i + j] += x * y
    return out


def references(spec):
    """The candidate numbers a specification refers to (kind "ref", at any depth)."""
    out = set()
    if isinstance(spec, dict):
        if spec.get("kind") == "ref":
            out.add(spec["candidate"])
        for v in spec.values():
            out |= references(v)
    elif isinstance(spec, list):
        for v in spec:
            out |= references(v)
    return out


def _kinds(spec):
    out = set()
    if isinstance(spec, dict):
        if "kind" in spec:
            out.add(spec["kind"])
        for v in spec.values():
            out |= _kinds(v)
    elif isinstance(spec, list):
        for v in spec:
            out |= _kinds(v)
    return out


def conditions(index):
    """The hypotheses that the identification of a candidate uses, sorted; [] when it uses theorems only."""
    if identification(index) is None:
        return []
    out = [name for name, members in (("commutant hypothesis", COMMUTANT),) if index in members]
    return sorted(out + (["completeness of the Atlas"] if datum_argument(index) == "Atlas" else []))


@functools.lru_cache(maxsize=None)
def datum_argument(index):
    """"exact" when the construction is a simple-current extension (without fixed points, or with one fixed point of a group of order 2) of a product of blocks whose
    S-matrices are known (voaclass.standard.modular.applies; `modular.match` then computes the datum and the labelling);
    "category of U, exact" when it is an orbifold V = U // G by inner automorphisms (or a product of one with factors of the first
    kind) whose conditions (i)-(iv) of the paper's Theorem innerorb hold as far as `inner_conditions` checks them, and the datum of U
    is computed and is the candidate's record (`inner_parent`): Rep(V) and Rep(U) are then equivalent braided categories (Theorem
    innerorb(b));
    for the candidates of SPECIAL, "<route>, exact" when `special_parent` places the paper's construction on the record (Lemma
    dualpairs(a) for "dual pair", the category of G2,5 for "mirror extension", (I4)(a) for "gluing"), else "Atlas";
    "commutant, exact" when it is a commutant V = Com_H(A) in a holomorphic lattice VOA (or a product of one with covered factors) with
    condition (D), strongly rational by a theorem or by Hypothesis commutant, and the datum of its double commutant W computed, reversed
    and equal to the candidate's record (`commutant_parent`): Rep(V) is Rep(W) with the braiding reversed (Proposition
    commutantmodules(b));
    else "Atlas".  On the exact routes no list of modular data is used.  The label is about the datum only: that the construction has
    the candidate's characters is `verify`, which builds them (and repeats the checks of type 0 and of the orders).  None for a
    candidate without a construction."""
    from .standard import modular
    e = identification(index)
    if e is None:
        return None
    if modular.applies(e["spec"]):
        return "exact"
    if inner_parent(index) is not None:
        return "category of U, exact"
    if index in SPECIAL:
        return SPECIAL[index] + ", exact" if special_parent(index) is not None else "Atlas"
    return "commutant, exact" if commutant_parent(index) is not None else "Atlas"


def _record_datum(index):
    """{"h", "fusion"} of the Atlas record of a candidate (twists as weights modulo 1)."""
    d = data.datum(data.candidate(index)["atlas_id"])
    return {"h": [Fraction(x) for x in d["spins"]], "fusion": data.fusion_tensor(d)}


def _block_c(keys):
    from .standard import blocks as B
    return sum((Fraction(B.block(k).c) for k in keys), Fraction(0))


@functools.lru_cache(maxsize=None)
def commutant_parent(index):
    """For a commutant V = Com_H(A) of the kinds of voaclass.commutants (H a holomorphic lattice VOA), or a product of such commutants
    with factors covered by modular.presentation and with identified candidates (kind "ref") whose own datum argument is exact
    (Nos. 248 = A1,1 x No. 39, 583 = No. 75's construction x G2,1; the paper writes both as one commutant):
      * condition (D): `commutants.analyse` computes the multiplicity spaces B_lambda of H under A and checks (N1)-(N3) on all of
        them (it raises `Inconsistent` otherwise), so Com_H(V) = W = Ex_G(A), the extension named by the specification;
      * V is strongly rational: by a theorem (Theorems centralizer and cosetchain; the conformal subalgebra of the candidate is in
        commutants.generators.records()) or by Hypothesis commutant (COMMUTANT); otherwise None (e.g. No. 584's coset, whose
        strong rationality is not established: No. 584 takes the gluing of SPECIAL);
      * by Proposition commutantmodules(b) Rep(V) is Rep(W) with the braiding reversed: the datum of W is computed exactly
        (modular.datum: W a product of blocks or a simple-current extension of the first route) and reversed (twists conjugated,
        fusion rules kept); a "ref" factor contributes the record of its candidate, a covered factor its computed datum, and the
        product (Deligne) of the factors has the candidate's central charge and is matched with the candidate's record by fusion
        rules and twists (`modular.record_bijection`).
    Returns {"factors", "bijection", "conditions"}, or None (W outside modular.datum, as for Nos. 261 and 570: a fixed orbit in a
    group of order 4, two fixed orbits with stabilizers of order 3; (D) fails; rationality not established; another record).
    "bijection" labels the modules of V by the record: the module N_M of V belongs to the module M of W (H = sum_M M x N_M),
    and it gets the label of M in the reversed datum."""
    from . import commutants
    from .commutants import generators, modules as cmods
    from .standard import blocks as B, modular
    e = identification(index)
    if e is None:
        return None
    spec = e["spec"]
    factors = spec["factors"] if spec["kind"] == "product" else [spec]
    if not any(f["kind"] in COMMUTANT_KINDS
               or (f["kind"] == "ref" and datum_argument(f["candidate"]) == "commutant, exact") for f in factors):
        return None
    if index in COMMUTANT:
        rational = "Hypothesis commutant (Com_H(W) is C2-cofinite, McRae: strongly rational)"
    elif index in generators.records():
        rational = "theorem: a strongly rational conformal subalgebra (Theorem centralizer or cosetchain; commutants.generators)"
    else:
        return None
    parts, c = [], Fraction(0)
    try:
        for f in factors:
            if f["kind"] in COMMUTANT_KINDS:
                sub = commutants.subalgebra(f)
                keys = list(sub["blocks"])
                gens = [tuple(B.label(x) for x in g) for g in sub["generators"]]
                W = modular.datum(keys, gens)
                if W is None:
                    return None
                commutants.analyse(f, 1)                       # (N1)-(N3) for every label: Com_H(V) = W
                parts.append({"kind": f["kind"], "W": [keys, [list(map(list, g)) for g in gens]],
                              "datum": modular.reversed_datum(W)})
                c += Fraction(sub["c_host"]) - _block_c(keys)
            elif f["kind"] == "ref":
                m = f["candidate"]
                if datum_argument(m) in (None, "Atlas"):
                    return None
                parts.append({"kind": "ref", "candidate": m, "datum": _record_datum(m)})
                c += Fraction(data.candidate(m)["c"])
            else:
                p = modular.presentation(f)
                V = p and modular.datum(*p)
                if not V:
                    return None
                parts.append({"kind": f["kind"], "blocks": list(p[0]), "datum": V})
                c += _block_c(p[0])
    except (cmods.Inconsistent, NotImplementedError, ArithmeticError, KeyError, ValueError):
        return None
    if c != Fraction(data.candidate(index)["c"]):
        return None
    V = parts[0]["datum"]
    for p in parts[1:]:
        V = modular.deligne(V, p["datum"])
    pi = modular.record_bijection(V, data.candidate(index)["atlas_id"])
    if pi is None:
        return None
    return {"factors": [{k: v for k, v in p.items() if k != "datum"} for p in parts], "bijection": tuple(pi),
            "conditions": {"(D)": "computed: (N1)-(N3) on the multiplicity spaces (commutants.analyse), so Com_H(V) = W",
                           "strong rationality": rational,
                           "category": "Proposition commutantmodules(b): Rep(V) = Rep(W) reversed; the datum of W computed "
                                       "(modular.datum), its reverse matched with the record"}}


def _dual_pair(index):
    """Lemma dualpairs(a) for Nos. 376, 549, 454: Rep(C) = Rep(A)^rev x Rep(X) for C = Com_X(A).  Returns (A, X, conditions) with A
    and X as (blocks, generators) and X's datum computed, or None when a computed condition fails."""
    import itertools
    from .orbifolds import blocks as OB, commutant as OC, direct
    from .standard import blocks as B
    spec = identification(index)["spec"]
    if index in (376, 549):
        # X = the VOA of No. 78: the inner orbifold of `base` by `h`, whose datum is that of U (inner_parent)
        base, (s, order) = spec["base"], spec["h"]
        orb = {"kind": "inner_orbifold", "blocks": [base], "generators": [], "h": {base: [s, order]}}
        host = next((o["index"] for o in identifications() if o["spec"] == orb), None)
        hp = host is not None and inner_parent(host)
        if not hp:
            return None
        sub = OC.factors(spec["sub"])
        A = ([OC.factor_key(a, r, lev) for a, r, lev, _ in sub], [])
        # A = Com(C, X): no simple A-module but A has integral lowest weight (so A has no proper extension)
        labs = [OB.block(k).labels() for k in A[0]]
        vac = tuple(OB.block(k).vacuum() for k in A[0])
        if any(sum(OB.block(k).h(l) for k, l in zip(A[0], ls)) % 1 == 0 for ls in itertools.product(*labs) if ls != vac):
            return None
        # every simple A-module occurs in X itself: a non-zero multiplicity space in the vacuum module N(0) of X
        mods = OC.commutant_modules(base, s, int(order), sub, 1)
        v0 = OB.block(base).vacuum()
        if {eta for _, ser, (lam, eta) in mods if lam == v0 and any(ser)} != set(itertools.product(*labs)):
            return None
        return A, (hp["blocks"], hp["generators"]), {
            "X": f"the VOA of No. {host}: Rep(X) = Rep(U), U = {hp['blocks']} (Theorem innerorb, inner_parent({host}))",
            "A = Com(C, X)": "computed: no simple A-module other than A has integral lowest weight",
            "modules of A in X": "computed: every simple A-module has a non-zero multiplicity space in X (orbifolds.commutant)",
            "C strongly rational": "paper: (I6)(e) for A1,1 (a lattice VOA), Proposition g2 for G2,1"}
    if index == 454:
        A = (["A1,8"], [(B.label([8]),)])
        X = (["E7,1", "A1,5"], [(B.label([0, 0, 0, 0, 0, 0, 1]), B.label([5]))])
        a18 = B.block("A1,8")
        integral = [l[0] for l in a18.labels() if a18.h(l) % 1 == 0]
        r = direct.commutant_468()
        if integral != [0, 8] or not r["identified"] or not {2, 8} <= set(r["occurs_in_H"]):
            return None
        return A, X, {
            "X": "Ex(E7,1 x A1,5) by the simple current (omega_7, 5) of weight 2, datum computed (modular.datum)",
            "A = Com(C, X)": "computed: L(0), L(8) are the A1,8-modules of integral weight and L(8) occurs in X (orbifolds.direct), "
                             "so Com(C, X) = Ex(A1,8)",
            "modules of A in X": "computed: L(2) occurs in X; the other modules of Ex(A1,8) by closure under fusion (paper, McRae)",
            "C strongly rational": "paper: Proposition 468 (a coset chain with D4,1 and three minimal models)"}
    return None


@functools.lru_cache(maxsize=None)
def special_parent(index):
    """The datum of the paper's construction for the candidates of SPECIAL, exactly; None when a computed condition fails or the
    datum is not the candidate's record.
      "dual pair" (382, 563, 468): Lemma dualpairs(a), Rep(C) = Rep(A)^rev x Rep(X) (`_dual_pair`: A, X and the conditions); the
          Deligne product of the reversed datum of A and the datum of X, both computed (modular.datum; X of Nos. 376, 549 through
          U, the parent of the VOA of No. 78), has the candidate's central charge c(X) - c(A) and is matched with the record.
      "mirror extension" (410): Rep(V') = Rep(G2,5) (paper, Section mirror: Lemma dualpairs with Hypothesis commutant, the mirror
          extension, the gluing); the datum of G2,5 is computed and matched, and c(V') = c(G2,5).
      "gluing" (601): the category of the glued algebra is the product of the two centralizers ((I4)(a)): standard.gluing.glued_datum.
    Returns {"route", "bijection", "conditions"}; "bijection" labels the modules of the construction (pairs (A-module, X-module)
    in the order of `modular.deligne`; the modules of G2,5; pairs of centralizer objects) by the record."""
    from .standard import modular
    route = SPECIAL.get(index)
    c = Fraction(data.candidate(index)["c"])
    rec = data.candidate(index)["atlas_id"]
    try:
        if route == "dual pair":
            dp = _dual_pair(index)
            if dp is None:
                return None
            A, X, cond = dp
            DA, DX = modular.datum(*A), modular.datum(*X)
            if DA is None or DX is None or _block_c(X[0]) - _block_c(A[0]) != c:
                return None
            pi = modular.record_bijection(modular.deligne(modular.reversed_datum(DA), DX), rec)
        elif route == "mirror extension":
            big = identification(index)["spec"]["source"]["big"]
            D = modular.datum([big])
            if D is None or _block_c([big]) != c:
                return None
            pi = modular.record_bijection(D, rec)
            cond = {"category": f"paper: Rep(V') = Rep({big}) (Lemma dualpairs with Hypothesis commutant, the mirror extension, "
                                f"the gluing (I4)(a)); the datum of {big} computed (modular.datum)"}
        elif route == "gluing":
            from .standard import gluing
            g = gluing.glued_datum(index)
            if not g["ok"]:
                return None
            pi = g["pairs"][0]["bijection"]
            cond = {"category": "(I4)(a): the product of the centralizers of the glued parts; their fusion rules (Verlinde) and "
                                "twists computed (standard.gluing.glued_datum), every gluing with the candidate's characters checked"}
        else:
            return None
    except (ArithmeticError, NotImplementedError, KeyError, ValueError):
        return None
    if pi is None:
        return None
    return {"route": route, "bijection": tuple(pi), "conditions": cond}


INNER = ("inner_orbifold", "so3_orbifold", "s3_orbifold")


def parent_presentation(spec):
    """(blocks, generators) of U for V = U // G, G a group of inner automorphisms (kinds in INNER: U = Ex(blocks, generators)), or
    for a product of such orbifolds and factors covered by modular.presentation (U the product, generators padded with vacua);
    None for any other specification."""
    from .standard import blocks as B, modular
    if spec["kind"] in INNER:
        return list(spec["blocks"]), [tuple(B.label(x) for x in g) for g in spec.get("generators", [])]
    if spec["kind"] != "product" or not any(f["kind"] in INNER for f in spec["factors"]):
        return None
    parts = [parent_presentation(f) if f["kind"] in INNER else modular.presentation(f) for f in spec["factors"]]
    if any(p is None for p in parts):
        return None
    keys = [k for ks, _ in parts for k in ks]
    gens, at = [], 0
    for ks, gs in parts:
        for g in gs:
            full = [B.block(k).vacuum() for k in keys]
            full[at:at + len(ks)] = list(g)
            gens.append(tuple(full))
        at += len(ks)
    return keys, gens


def _invertible(V):
    """The simple objects of a computed datum (modular.datum) that are invertible: a with sum_c N_ab^c = 1 for every b."""
    n = len(V["h"])
    return [a for a in range(n) if all(sum(V["fusion"][a][b]) == 1 for b in range(n))]


def inner_conditions(spec):
    """The conditions of the paper's Theorem innerorb for V = U // G, G a group of inner automorphisms (kinds in INNER; for a product,
    its one factor of such a kind, G acting trivially on the other factors), as far as they are computed here.  Returns {"group",
    "(i)", "(ii)", "(iii)", "(iv)"}, each value saying how the condition is established ("computed: ..." or "paper: ..."), or None
    when a computed check fails or the specification is not of this form.

      cyclic G = <g> (inner_orbifold): orbifolds.inner.sectors finds the order n of g on U and checks type 0 (n K / 2 integral:
          (ii) for every element) and g^n = 1 on every U-module (every N(M) is non-empty); (i) in the paper's form: U has a state
          of charge -n K and weight n^2 K / 2 (orbifolds.inner.refined_modules), so Delta(n x) U = U.  (iii) is empty.  (iv): every block
          is affine or a minimal model and x lies in the affine blocks (the paper's condition (iv) for a cyclic group).
      Klein four-group (so3_orbifold): (i) by Lemma sectors, whose hypothesis is computed: the datum of U (modular.datum) has the
          vacuum as its only invertible object; (ii) the rotation by pi about one axis has type 0 and order 2 on every U-module
          (sectors, as above; the sum of the levels on S is a multiple of 8, and SO(3) acts: inner.klein_fixed); the other two
          involutions are conjugate to it (paper); (iii) the Kunneth argument of the paper; (iv) the paper's lemma (free fermions).
      S_3 (s3_orbifold): orders 3 and 2 and type 0 of g and w (sectors on U: (ii) for the Sylow generators, hence for every
          element, all elements of order 2 being conjugate); U is a product (no generators) on whose blocks outside the G2 blocks
          of g the group acts trivially, and the datum of those G2 blocks has the vacuum as its only invertible object, so Lemma
          sectors gives (i) there; on the other blocks the sectors are the simple currents L(epsilon(a)) of the sign character
          (paper); (iii) restriction to the Sylow subgroups is injective (paper); (iv) the paper's proposition on No. 374."""
    from .orbifolds import blocks as OB, inner as orb
    from .standard import modular
    if spec["kind"] == "product":
        fs = [f for f in spec["factors"] if f["kind"] in INNER]
        if len(fs) != 1:
            return None
        spec = fs[0]
    if spec["kind"] not in INNER:
        return None
    keys, gens = list(spec["blocks"]), spec.get("generators", [])
    try:
        if spec["kind"] == "inner_orbifold":
            _, n, K = orb.sectors(keys, gens, spec["h"], 2)
            if not all(isinstance(OB.block(k), (OB.Affine, OB.Minimal)) for k in keys):
                return None
            # the paper's form of (i): U has a state of charge -n K at weight n^2 K / 2 (integral by type 0), which has weight 0
            # in Delta(n x) U, so Delta(n x) U = U
            top = n * n * K / 2
            if top.denominator != 1:
                return None
            mods, D, _ = orb.refined_modules(keys, gens, spec["h"], int(top))
            levels = mods[0][2]                                     # the vacuum module U: {charge * D: multiplicity} per grade
            if len(levels) <= top or not levels[int(top)].get(int(-n * K * D)):
                return None
            return {"group": f"Z_{n}",
                    "(i)": f"computed: U has a state of charge -{n} K at weight {top} and g^{n} = 1 on every U-module, so "
                           f"Delta({n} x) U = U",
                    "(ii)": f"computed: type 0 ({n} K / 2 integral)",
                    "(iii)": "empty for a cyclic group",
                    "(iv)": "computed: U extends a product of affine and minimal-model blocks, x in the affine blocks"}
        if spec["kind"] == "so3_orbifold":
            if spec.get("group") != "K":
                return None
            S = [int(b) for b in spec["S"]]
            orb.klein_fixed(keys, gens, S)
            _, n, _ = orb.sectors(keys, gens, orb.klein_element(keys, S), 2)
            U = modular.datum(keys, gens)
            if n != 2 or U is None or len(_invertible(U)) != 1:
                return None
            return {"group": "Z_2 x Z_2",
                    "(i)": "computed: the datum of U has one invertible object, so Lemma sectors applies",
                    "(ii)": "computed: the rotation by pi has type 0 and order 2; the other two are conjugate to it (paper)",
                    "(iii)": "paper: the Kunneth argument for Z_2 x Z_2",
                    "(iv)": "paper: the lemma on U^K (free fermions)"}
        h3, h2 = spec["h3"], spec["h2"]
        _, o3, _ = orb.sectors(keys, gens, h3, 2)
        _, o2, _ = orb.sectors(keys, gens, h2, 2)
        acting = [k for k, (s, _) in h3.items() if any(int(x) for x in s)]
        if (o3, o2) != (3, 2) or gens or not acting:
            return None
        if any(not (isinstance(OB.block(k), OB.Affine) and OB.block(k).type == "G2") for k in acting):
            return None
        if any(Fraction(int(x), int(d)).denominator != 1 for k, (s, d) in h2.items() if k not in acting for x in s):
            return None
        U = modular.datum(acting, [])
        if U is None or len(_invertible(U)) != 1:
            return None
        return {"group": "S_3",
                "(i)": "computed: the G2 blocks have one invertible object (Lemma sectors there); sign character on the rest (paper)",
                "(ii)": "computed: g, w of orders 3, 2 and type 0",
                "(iii)": "paper: restriction to the Sylow subgroups is injective",
                "(iv)": "paper: the proposition on the unitarity of No. 374"}
    except (ValueError, ArithmeticError, NotImplementedError, KeyError):
        return None


@functools.lru_cache(maxsize=None)
def inner_parent(index):
    """For V = U // G as in `parent_presentation`: the conditions of Theorem innerorb (`inner_conditions`), and the datum of U
    computed exactly (voaclass.standard.modular: S of the blocks in ball arithmetic, unitarity, (ST)^3 = S^2, Verlinde) and matched
    with the candidate's Atlas record by its central charge, twists and fusion rules -- not by characters, which differ between V
    and U.  Returns {"blocks", "generators", "bijection", "candidate", "conditions"}, or None when a condition fails, U is not covered
    by the exact computation or U lies on another record.

    "bijection" is the labelling of the modules of U (in the order of modular.datum) by the simple objects of the record.  The
    modules of V are labelled through it: the equivalence Rep(V) = Rep(U) of Theorem innerorb(b) sends the module M of U to N(M)
    (for a cyclic group the module of eq. (orbmodules), built by orbifolds.inner.sectors), and N(M) gets the label of M.  This, not `unique_by_twists`, is the labelling pi of `levels_argument` for these candidates.
    "candidate": the identified candidate whose construction is U itself, on the same record, or None."""
    from .standard import blocks as B, modular
    e = identification(index)
    p = e and parent_presentation(e["spec"])
    if not p:
        return None
    cond = inner_conditions(e["spec"])
    if cond is None:
        return None
    c = data.candidate(index)
    try:
        pi = modular.on_record(p[0], p[1], c["atlas_id"], c["c"])
    except ArithmeticError:
        return None
    if pi is None:
        return None

    def canon(keys, gens):
        return list(keys), sorted(tuple(B.block(k).canonical(B.label(x)) for k, x in zip(keys, g)) for g in gens)
    mine, same = canon(*p), None
    for o in identifications():
        q = o["index"] != index and data.candidate(o["index"])["atlas_id"] == c["atlas_id"] and modular.presentation(o["spec"])
        if q and modular.applies(o["spec"]) and canon(*q) == mine:
            same = o["index"]
    return {"blocks": p[0], "generators": p[1], "bijection": tuple(pi), "candidate": same, "conditions": cond}


@functools.lru_cache(maxsize=None)
def levels_argument(index):
    """Why the character vector of the constructed algebra V equals the candidate on all coefficients (paper, Section 4,
    "What an identification establishes").  V has r simple modules whose characters agree with the candidate on 16
    coefficients under a bijection sigma that preserves the lowest weights, and V lies on the candidate's datum rho under
    a bijection pi of its modules with the labels of rho, under which the characters of V form a vector-valued modular
    function for rho.  Where pi comes from depends on `datum_argument`:
      "exact"                 the labelling computed with the datum of V (`modular.match`);
      "category of U, exact"  the labelling of U's modules by the record (`inner_parent`: `modular.record_bijection`, by
                              twists and fusion rules) composed with M -> N(M), the equivalence Rep(V) = Rep(U) of Theorem
                              innerorb(b); no list of modular data is used;
      "commutant, exact"      the labelling of the reversed datum of W by the record (`commutant_parent`) composed with
                              M -> N_M of Proposition commutantmodules(b);
      "dual pair, exact", "mirror extension, exact", "gluing, exact"   the labelling of `special_parent`, through the
                              equivalence of the lemma used (pairs (X, M) of Lemma dualpairs, Rep G2,5, pairs of (I4)(a));
      "Atlas"                 V's datum has positive quantum dimensions, rank r and the twists and central charge of rho,
                              and rho is the only datum of the paper with these (`unique_by_twists`, the step that uses
                              the completeness of the Atlas).
    Q = sigma pi^-1 fixes the vacuum and preserves the twists; the verdict below uses only that, not how pi was found.
    Returns
      "automorphism"     every such Q preserves the fusion rules, hence S (balancing equation): the characters of V are a
                         vector-valued modular function for rho in the labelling sigma, equal to the candidate by Lemma 2.1;
      "principal part"   every such Q that is not an automorphism preserves the principal part of the candidate: the
                         characters of V in the labelling pi have the candidate's principal part, so equal it (Lemma 2.1);
      "completeness"     neither: equality uses the completeness statement of Section 2 and `distinct_prefixes`."""
    import itertools
    import math
    c = data.candidate(index)
    d = data.datum(c["atlas_id"])
    r = int(d["rank"])
    N = data.fusion_tensor(d)
    cc = Fraction(c["c"])
    twist = [Fraction(x) % 1 for x in d["spins"]]
    h = [Fraction(x) for x in c["h"]]
    pp = [(h[j], c["characters"][j][0]) if h[j] - cc / 24 <= 0 else None for j in range(r)]
    classes = collections.defaultdict(list)
    for j in range(1, r):
        classes[twist[j]].append(j)
    cl = list(classes.values())
    if math.prod(math.factorial(len(x)) for x in cl) > 10 ** 6:
        return "completeness"
    verdict = "automorphism"
    for combo in itertools.product(*[itertools.permutations(x) for x in cl]):
        q = list(range(r))
        for x, y in zip(cl, combo):
            for a, b in zip(x, y):
                q[a] = b
        if all(N[i][j][k] == N[q[i]][q[j]][q[k]] for i in range(r) for j in range(r) for k in range(r)):
            continue
        if all(pp[q[j]] == pp[j] for j in range(r)):
            verdict = "principal part"
            continue
        return "completeness"
    return verdict


def unique_by_twists():
    """Is every datum of data/modular_data.json the only one with its rank, central charge and multiset of twists?"""
    keys = collections.Counter((d["rank"], Fraction(d["c"]), tuple(sorted(Fraction(s) % 1 for s in d["spins"])))
                               for d in data.all_data())
    return all(n == 1 for n in keys.values())


@functools.lru_cache(maxsize=None)
def separation(index):
    """The second route, last step: the coarsest data that make the candidate the only listed vector on its datum compatible with
    an algebra of which these data are known.  ("alone", None): it is the only one; ("vacuum", L): the vacuum character through
    level L <= 2; ("classes", L): for the unit and for every twist class of the other objects, the multiset of the dimensions of the
    spaces of weight h0, h0 + 1, ..., h0 + L, h0 in [0, 1) resp. 1 the class (independent of the labelling); None: no such level <= 4."""
    c = data.candidate(index)
    spins = [Fraction(x) % 1 for x in data.datum(c["atlas_id"])["spins"]]
    others = [o for o in data.candidates() if o["atlas_id"] == c["atlas_id"] and o["index"] != index]
    if not others:
        return "alone", None

    def dims(o, j, L):
        """Dimensions of the weight spaces base + m, m <= L, base = 0 for the unit, the twist in (0, 1], for the others."""
        base = Fraction(0) if j == 0 else spins[j] or Fraction(1)
        k = [base + m - Fraction(o["h"][j]) for m in range(L + 1)]
        return tuple(int(o["characters"][j][int(x)]) if x >= 0 else 0 for x in k)

    def classes(o, L):
        return collections.Counter((j == 0, spins[j], dims(o, j, L)) for j in range(len(spins)))
    for L in (0, 1, 2):
        if all(dims(o, 0, L) != dims(c, 0, L) for o in others):
            return "vacuum", L
    for L in range(5):
        if all(classes(o, L) != classes(c, L) for o in others):
            return "classes", L
    return None


def distinct_prefixes():
    """Are the candidates pairwise distinct as multisets of (lowest weight, sixteen coefficients)?"""
    keys = collections.Counter(tuple(sorted((Fraction(h), tuple(ch)) for h, ch in zip(c["h"], c["characters"])))
                               for c in data.candidates())
    return all(n == 1 for n in keys.values())


def build(spec, n):
    kind = spec["kind"]
    if kind == "ref":
        c = data.candidate(spec["candidate"])
        if n > len(c["characters"][0]):
            raise ValueError(f"a referenced candidate has only {len(c['characters'][0])} coefficients")
        return [(Fraction(h), list(ch[:n])) for h, ch in zip(c["h"], c["characters"])]
    if kind == "product":
        mods = [(Fraction(0), [1] + [0] * (n - 1))]
        for f in spec["factors"]:
            fm = build(f, n)
            mods = [(h1 + h2, _multiply(c1, c2, n)) for h1, c1 in mods for h2, c2 in fm]
        return mods
    if kind not in FAMILIES:
        raise KeyError(f"unknown kind of specification: {kind}")
    family = importlib.import_module(f"voaclass.{FAMILIES[kind]}")
    return [(Fraction(h), [int(x) for x in co]) for h, co in family.build(spec, n)]


def _matches(spec, want, n):
    got = collections.Counter((h, tuple(co[:n])) for h, co in build(spec, n))
    return got == want


def verify(index, n=16, alternatives=False):
    """Compare the constructed characters with those of the candidate on n coefficients (n <= 16).  With
    alternatives=True also every further construction recorded for the candidate (field "alternatives"): the result
    then has "alternatives": [{"kind", "identified"}], "identified" None for a kind that is not implemented."""
    t0 = time.time()
    e = identification(index)
    if e is None:
        raise KeyError(f"candidate {index} has no specification in data/identifications.json")
    c = data.candidate(index)
    want = collections.Counter((Fraction(h), tuple(ch[:n])) for h, ch in zip(c["h"], c["characters"]))
    got = collections.Counter((h, tuple(co[:n])) for h, co in build(e["spec"], n))
    alts = []
    if alternatives:
        for a in e.get("alternatives", []):
            if not (_kinds(a) - {"product", "ref"}) <= set(FAMILIES):
                alts.append({"kind": a["kind"], "identified": None})
                continue
            try:
                alts.append({"kind": a["kind"], "identified": _matches(a, want, n)})
            except (KeyError, NotImplementedError) as exc:     # a building block that is not implemented
                alts.append({"kind": a["kind"], "identified": None, "missing": str(exc).strip("'\"")})
            except Exception as exc:                            # the construction does not build as specified
                alts.append({"kind": a["kind"], "identified": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"candidate": index, "kind": e["kind"], "description": e["description"], "identified": got == want,
            "alternatives": alts,
            "coefficients": n, "modules": sum(got.values()), "depends_on": sorted(references(e["spec"])),
            "datum": datum_argument(index), "conditional_on": conditions(index),
            "seconds": round(time.time() - t0, 3)}


def realizations(index):
    """The list "realizations" of the entry of a candidate classified with several vertex operator algebras ([] for the
    others): [{"description", "weight_one", "spec"}], the first with the spec of the entry."""
    e = identification(index)
    return [] if e is None else e.get("realizations", [])


def verify_two(index, n=16):
    """The realizations of a candidate with several vertex operator algebras (364, 550): each is built and compared with
    the candidate on n coefficients (as `verify`), and its weight-one Lie algebra is computed from the construction
    (`voaclass.commutants.weight_one`: the centralizer of the embedded subalgebra in the weight-one algebra of the host,
    with the levels of its simple ideals = their Dynkin indices) and checked against the dimension of the weight-one
    space read off the vacuum character.  The levels are invariants of the algebra (paper, Lemma "levels"), so
    realizations whose weight-one algebras differ are pairwise non-isomorphic.  Returns {"candidate", "realizations":
    [{"description", "kind", "identified", "weight_one", "recorded", "dim_from_character", "parts", "seconds"}],
    "distinct", "verified", "seconds"}; "verified" = every realization identified, weight-one algebra as recorded and
    consistent with the character, and the weight-one algebras pairwise distinct."""
    from .commutants.weight_one import weight_one
    t0 = time.time()
    reals = realizations(index)
    if len(reals) < 2:
        raise KeyError(f"candidate {index} has no list of realizations in data/identifications.json")
    if reals[0]["spec"] != identification(index)["spec"]:
        raise ValueError("the first realization is not the spec of the entry")
    c = data.candidate(index)
    want = collections.Counter((Fraction(h), tuple(ch[:n])) for h, ch in zip(c["h"], c["characters"]))
    out = []
    for r in reals:
        t1 = time.time()
        mods = build(r["spec"], n)
        got = collections.Counter((h, tuple(co[:n])) for h, co in mods)
        w = weight_one(r["spec"])
        out.append({"description": r["description"], "kind": r["spec"]["kind"], "identified": got == want,
                    "weight_one": w["label"], "recorded": r["weight_one"],
                    "dim_from_character": next(co[1] for h, co in mods if h == 0), "dim": w["dim"],
                    "parts": w["parts"], "seconds": round(time.time() - t1, 3)})
    keys = [tuple(r["weight_one"].split(" + ")) for r in out]
    distinct = len(set(keys)) == len(keys)
    ok = distinct and all(r["identified"] and r["weight_one"] == r["recorded"] and r["dim"] == r["dim_from_character"]
                          for r in out)
    return {"candidate": index, "realizations": out, "distinct": distinct, "verified": ok,
            "seconds": round(time.time() - t0, 3)}
