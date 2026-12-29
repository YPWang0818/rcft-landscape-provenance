"""Extensions written out module by module (the kind "explicit").

    {"kind": "explicit", "blocks": [B_1, ..., B_r], "modules": [module, ...], "gluing": {...} (optional)}

A block B_i is a key of voaclass.standard.blocks ("A1,8", "M(6,5)", "U1(4)", ...) or a nested specification (in the data:
{"kind": "ref", "candidate": m}, the vertex operator algebra identified with candidate m), built with
voaclass.identify.build.  A module is a list of terms [[l_1, ..., l_r], multiplicity]: l_i is a label of B_i (for a key:
the label of the block in JSON form; for a nested specification: the position of the module in the list that
voaclass.identify.build returns, which for a "ref" is the order of the candidate's modules in data/candidates.json).
The module restricts to B_1 (x) ... (x) B_r as the sum of the products of the listed modules, and its character is

        sum_terms multiplicity * prod_i chi^{B_i}_{l_i}.

The first module is the vertex operator algebra V itself.

What the construction is.  V is an extension of U = B_1 (x) ... (x) B_r that is not (only) a simple-current extension:
with U = A (x) B (A the product of some of the blocks, B of the others), first A and B are extended by groups K_A, K_B
of simple currents of integral weight, and then

        V = sum_{x in C} Ex(A)_x (x) Ex(B)_{phi(x)},

where C is a fusion subcategory of the modules of Ex(A) and phi a braid-reversed equivalence of C with a fusion
subcategory of the modules of Ex(B).  Quoted: such a sum is a simple vertex operator algebra (Creutzig-Kanade-McRae,
"Gluing vertex algebras", 2022; the algebra object is that of Huang-Kirillov-Lepowsky 2015), strongly rational as an
extension of a strongly rational one, and when C is modular its simple modules are the sums
sum_{x in C} (x (x) d) (x) (phi(x) (x) e) over pairs (d, e) of simple objects of the centralisers of C and phi(C)
(Mueger 2003: a modular subcategory is a tensor factor).  If C is pointed, V is a simple-current extension of
Ex(A) (x) Ex(B) and the modules are those of voaclass.standard.extension.

What the field "gluing" records.  When present it is a record of a check made when the module list was derived, with
the S-matrices of the blocks (Kac-Peterson and minimal-model formulas, evaluated numerically): "kernel_A" and
"kernel_B" are K_A and K_B (labels of A and of B), "C_rank" is the number of simple objects of C, and the check was
that phi is a bijection preserving the fusion rules and the quantum dimensions, that h_x + h_{phi(x)} is an integer for
all x, and that C is closed under fusion and modular; the module list is the list of the sums above.  These conditions
are necessary for phi to be a braid-reversed equivalence.  They are sufficient when the fusion rules and the twists
determine the braided category, as for the modular categories of rank 2 and 3 (the records with C_rank 2 and 3:
Fibonacci and Ising type; Rowell-Stong-Wang 2009); for the two records with C_rank 4 and 6 sufficiency is an
additional input.  Seven specifications carry no record: five are simple-current extensions of a block times a
referenced candidate (see `check`), and two are gluings of an affine algebra with a product of two minimal models,
one through the extension L(21/22, 0) + L(21/22, 8) of type E_6 (Dong-Lin 2015) and one through the extensions
L(4/5, 0) + L(4/5, 3) and L(88/91, 0) + L(88/91, 33); for these two the module list is all that is given.

What this module does.  It uses the module list only.  `build` evaluates the characters and requires that the weights
of the terms of every module agree modulo 1.  It does not recompute S-matrices and does NOT re-verify the
equivalence phi or the field "gluing" (for the Ising and Fibonacci gluings `voaclass.standard.gluing` does).  `check` tests what can be tested exactly from the list:

  * the vacuum module has weight 0, contains the product of the vacua once, all its terms have integral weight (the
    condition h_x + h_{phi(x)} in Z), and its character starts with 1;
  * no product of block modules occurs in two different modules, modules listed twice being counted apart (the
    copies over a fixed point);
  * when all terms of the vacuum module are simple currents, whether the list is exactly the list of modules of the
    simple-current extension by these terms: the orbits of trivial monodromy, an orbit with stabiliser of order s
    listed s times (voaclass.standard.extension).  For a block that is a referenced candidate this uses the fusion
    rules of the modular datum the candidate is listed under, so the statement is conditional on the referenced
    vertex operator algebra having these fusion rules with its modules in the order of the candidate.
"""
import collections
import itertools
from fractions import Fraction as F

from .blocks import block, label
from .extension import orbit_character


def identify_modules(spec, n):
    """The modules of a nested specification, [(h, [a_0, ..., a_{n-1}]), ...] (voaclass.identify.build)."""
    from .. import identify
    return identify.build(spec, n)


def _getters(spec, n):
    """One function label -> (h, series of n coefficients) per block of an explicit specification."""
    out = []
    for b in spec["blocks"]:
        if isinstance(b, dict):
            mods = identify_modules(b, n)
            out.append(lambda x, mods=mods: mods[int(x)])
        else:
            bl = block(b)
            out.append(lambda x, bl=bl: (bl.h(bl.canonical(label(x))), bl.series(bl.canonical(label(x)), n)))
    return out


def build(spec, n):
    """[(h, [a_0, ..., a_{n-1}]), ...] for the modules of an explicit specification, in the order of spec["modules"]:
    each character is the sum over the terms of the products of the block characters (module docstring).  Raises
    ValueError when the weights of the terms of a module do not agree modulo 1."""
    getters = _getters(spec, n)
    out = []
    for terms in spec["modules"]:
        out.append(orbit_character(getters, [(tuple(label(x) for x in labs), int(m)) for labs, m in terms], n))
    return out


def _actions(spec):
    """Per block, a function (J, x) -> J x x that raises ValueError unless J is a simple current, or None when the
    fusion rules of the block are not available.  For a key: the simple currents the block knows.  For
    {"kind": "ref", "candidate": m}: the fusion rules of the modular datum the candidate is listed under
    (data/modular_data.json, simple objects in the order of the candidate's modules)."""
    from .. import data
    out = []
    for b in spec["blocks"]:
        if isinstance(b, str):
            bl = block(b)
            out.append(lambda J, x, bl=bl: bl.act(J, x))
        elif b.get("kind") == "ref":
            N = data.fusion_tensor(data.datum(data.candidate(b["candidate"])["atlas_id"]))

            def act(J, x, N=N):
                if any(sum(row) != 1 for row in N[J]):
                    raise ValueError(f"the object {J} is not a simple current")
                return N[J][x].index(1)
            out.append(act)
        else:
            out.append(None)
    return out


def check(spec, n=4):
    """The consistency conditions of the module docstring for an explicit specification, as a dict

        {"vacuum": bool, "disjoint": bool, "copies": int, "gluing_record": bool,
         "simple_current_extension": True / False / None}

    "simple_current_extension" is None when the terms of the vacuum module are not all simple currents (or the fusion
    rules of a block are not available), and otherwise tells whether the module list is exactly the list of modules of
    the simple-current extension by the terms of the vacuum module."""
    getters = _getters(spec, n)
    keys = spec["blocks"]

    def canon(labs):
        return tuple(block(k).canonical(label(x)) if isinstance(k, str) else int(x) for k, x in zip(keys, labs))

    def weight(labs):
        return sum((g(x)[0] for g, x in zip(getters, labs)), F(0))
    mods = [[(canon(labs), int(m)) for labs, m in terms] for terms in spec["modules"]]
    listed = collections.Counter(frozenset(terms) for terms in mods)
    # the vacuum module
    vac = tuple(block(k).vacuum() if isinstance(k, str) else
                next(i for i in itertools.count() if g(i)[0] == 0) for k, g in zip(keys, getters))
    h0, ser0 = orbit_character(getters, mods[0], n)
    vacuum = (h0 == 0 and ser0[0] == 1 and (vac, 1) in mods[0] and all(weight(t).denominator == 1 for t, _ in mods[0]))
    seen = collections.Counter(t for s in listed for t, _ in s)
    res = {"vacuum": vacuum, "disjoint": max(seen.values()) == 1, "copies": sum(listed.values()) - len(listed),
           "gluing_record": "gluing" in spec, "simple_current_extension": None}
    # is it the simple-current extension by the terms of the vacuum module?
    acts = _actions(spec)
    if any(a is None for a in acts) or any(m != 1 for t in mods for _, m in t):
        return res
    H = [t for t, _ in mods[0]]

    def act(J, labs):
        return tuple(a(j, x) for a, j, x in zip(acts, J, labs))
    try:
        closed = all(act(J, K) in H for J in H for K in H)
    except ValueError:
        return res
    if not closed or not vacuum:
        res["simple_current_extension"] = False
        return res
    labels = [block(k).labels() if isinstance(k, str) else range(len(identify_modules(k, n))) for k in keys]
    expected, done = collections.Counter(), set()
    for labs in itertools.product(*labels):
        if labs in done:
            continue
        images = [act(J, labs) for J in H]
        done.update(images)
        if any((weight(labs) - weight(x)).denominator != 1 for x in images):
            continue
        orbit = frozenset((x, 1) for x in images)
        expected[orbit] += len(H) // len(orbit)
    res["simple_current_extension"] = expected == listed
    return res
