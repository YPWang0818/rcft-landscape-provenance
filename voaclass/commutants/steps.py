"""Chains of subalgebras inside a holomorphic lattice vertex operator algebra, as Cartan data.

A specification of kind "coset" or "ambient_commutant" reaches the subalgebra whose commutant is taken through a
list of steps [name, [slots in], [slots out]].  A slot is a subalgebra of the weight-one Lie algebra of the host:

    {"type": "affine", "series", "n", "level", "coroots"}    a simple Lie algebra with Dynkin index `level` in the
                                                             host; coroots = the images of its simple coroots
                                                             (rows, doubled coordinates of the host lattice)
    {"type": "so", "n", "frame"}                             so(n) acting on n of the free fermions of a D-type
                                                             block; frame = floor(n/2) orthonormal vectors (rows,
                                                             doubled coordinates) spanning its Cartan subalgebra
    {"type": "coset"}                                        the commutant produced by a step (a Virasoro or coset
                                                             algebra); it cannot be used further

Every step replaces its input slots by subalgebras of them, given by the simple coroots of the children in terms of
the simple coroots (or the frame) of the parent.  Only this Cartan datum enters the computation of the commutant
(`hosts`), and the commutant is defined by the subalgebra, so a step is a statement about Lie algebras, not about
characters: the table below gives, for each step, the subalgebra and the property that pins down its Cartan datum.
`check(name)` verifies the Gram matrix of the datum and returns the decomposition of the adjoint representation of
the parent, which the tests compare with the one stated here; for the steps inside E8 the tests also verify that the
datum is the only one in E8, up to the Weyl group, with its Gram matrix and a restriction of the adjoint
representation that is a character of the subalgebra (`voaclass.gluing.e8.joint_cartan_data`).

The steps (X_k = the affine vertex operator algebra of X at level k).  The letter in brackets says how the step was
obtained and verified in the computation these specifications come from, where a step was a branching rule
(the decomposition of every module of the parent into modules of the children):
  [x] an extension by simple currents: the modules of the parent are sums over orbits of modules of the children,
      matched by conformal weight and character;
  [s] solved: the unique non-negative integral solution of ch(parent module) = sum b ch(children modules), found
      on 25 coefficients (31 where noted), with monodromy charges separating conjugate labels where given;
  [f] the free-fermion rule for so(m) + so(n - m) in so(n), written out;
  [p] peeled: branching functions computed from characters refined by the Cartan subalgebra of sl(2).
In all four cases the rule was then verified as an identity of q-series for every module of the parent, to the
depth of each build that used it; none was taken from the literature without that check.

  E8>E7A1  [x]  E7 + A1 in E8: the regular subalgebra on the nodes 1..7 of the Dynkin diagram and the highest
                root.  E8_1 > E7_1 x A1_1 is a conformal embedding (c = 7 + 1).
  E8>E6A2  [x]  E6 + A2 in E8: nodes 1..6, and the A2 on node 8 and the lowest root.  Conformal (6 + 2).
  E8>D8    [x]  so(16) in E8: the D8 sublattice of the coordinates in which E8 = D8+.  Conformal.
  E8>G2F4  [s]  the dual pair G2 + F4 in E8, a maximal subalgebra (248 = (14,1) + (1,52) + (7,26)).
                Conformal (14/5 + 26/5 = 8).
  E7>A13F4 [s]  A1 + F4 in E7 with A1 of index 3 (133 = (3,1) + (1,52) + (3,26)).  Conformal (9/5 + 26/5 = 7).
  E7>G2C3  [s]  G2 + C3 in E7 (133 = (14,1) + (1,21) + (7,14)).  Conformal (14/5 + 21/5 = 7).
  E6>G2A22 [s]  G2 + A2 in E6 with A2 of index 2 (78 = (14,1) + (1,8) + (7,8)).  Conformal (14/5 + 16/5 = 6).
  F4>G2A18 [s]  G2 + A1 in F4 with A1 of index 8 (52 = (14,1) + (1,3) + (7,5)).  Conformal (14/5 + 12/5 = 26/5).
  F4>B4M54 [s]  so(9) in F4 (the long roots and a third of the short ones; 52 = 36 + 16).  Not conformal: the
                commutant of B4_1 in F4_1 is the Virasoro algebra of c = 7/10, the second output slot.
  G2>A1A13 [s]  A1 + A1 in G2: a long root (index 1) and the short root orthogonal to it (index 3).  Conformal
                (1 + 9/5 = 14/5).
  A21>A14  [s]  the principal so(3) in sl(3) (index 4).  Conformal (c = 2).
  B3>G2M54 [s]  G2 in so(7), acting on the seven fermions by its 7-dimensional representation.  The commutant of
                G2_1 in so(7)_1 is the Virasoro algebra of c = 7/10 (second output slot).
  SO8>A112 [p]  the sl(2) in so(8) acting on the eight fermions by 5 + 3 (index 12); the second output slot is its
                commutant in so(8)_1.
  SO(n)>SO(m) [f]  so(m) + so(n - m) in so(n): the first m fermions and the remaining ones.
  A1,kxA1,l [p] the diagonal sl(2) of two commuting sl(2) of indices k and l (index k + l); the second output
                slot is the coset.
  G2G2>G22M [s, 31 coefficients]  the diagonal G2 of index 2 in G2 + G2; the coset is the Virasoro algebra of
                c = 14/15.
  {"diagonal": [X, Y]} [p, with the Weyl-Kac denominator of X in place of that of sl(2)]  the diagonal subalgebra
                of two commuting copies of the same simple Lie algebra (here C3 of indices 1 and 2).
  {"solve": {"parent": "SO(14)_1", "children": ["C3,2"]}} [s]
                sp(6) in so(14) acting on the fourteen fermions by its 14-dimensional representation of highest
                weight omega_2 (index 2).  Conformal (c = 7).

Here no branching rule is used: the multiplicity spaces are computed from the lattice of the host with the Cartan
datum of the subalgebra, and the statements "conformal" above are not needed (they are what the tests check on
E8>G2F4: the multiplicity spaces of a conformal subalgebra are constants).  That each Cartan datum belongs to a
subalgebra of the stated type is classical (Dynkin, Semisimple subalgebras of semisimple Lie algebras, 1952).
"""
import re
from fractions import Fraction as F

import numpy as np

from .. import affine
from ..gluing import e8, so32
from . import hosts

# child simple coroots in the simple coroots of the parent (Bourbaki numbering of both)
_E8_THETA = [2, 3, 4, 6, 5, 4, 3, 2]


def _unit(r, i):
    return [int(j == i) for j in range(r)]


EMBEDDINGS = {
    "E8>E7A1": (("E8", None), [(("E7", None), 1, [_unit(8, i) for i in range(7)]),
                               (("A", 1), 1, [_E8_THETA])]),
    "E8>E6A2": (("E8", None), [(("E6", None), 1, [_unit(8, i) for i in range(6)]),
                               (("A", 2), 1, [_unit(8, 7), [-x for x in _E8_THETA]])]),
    "E8>G2F4": (("E8", None), [(("G2", None), 1, [[0, -2, 0, -1, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0, 0]]),
                               (("F4", None), 1, [[0, -1, -1, -2, -2, -1, 0, 0], [0, 0, 0, 0, 0, 0, -1, 0],
                                                  [0, 1, 1, 2, 2, 2, 2, 0], [0, -1, -1, -2, -2, -3, -2, -1]])]),
    "E7>A13F4": (("E7", None), [(("A", 1), 3, [[2, 1, 4, 4, 3, 2, 1]]),
                                (("F4", None), 1, [[0, -1, -1, -1, 0, 0, 0], [0, 0, 0, 0, -1, 0, 0],
                                                   [0, 1, 1, 2, 2, 0, 0], [0, -1, -1, -3, -2, -1, 0]])]),
    "E7>G2C3": (("E7", None), [(("G2", None), 1, [[0, -2, 0, -1, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0]]),
                               (("C", 3), 1, [[0, 0, 1, 0, -1, 0, 0], [1, 0, 0, 0, 0, -1, 0],
                                              [0, 1, 1, 2, 2, 2, 1]])]),
    "E6>G2A22": (("E6", None), [(("G2", None), 1, [[0, -2, 0, -1, 0, 0], [0, 1, 0, 1, 0, 0]]),
                                (("A", 2), 2, [[0, 0, 1, 0, -1, 0], [1, 0, 0, 0, 0, -1]])]),
    "F4>G2A18": (("F4", None), [(("G2", None), 1, [[0, 3, 2, 1], [1, 0, 0, 0]]),
                                (("A", 1), 8, [[0, 0, 0, 2]])]),
    "F4>B4M54": (("F4", None), [(("B", 4), 1, [[0, 1, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]), None]),
    "G2>A1A13": (("G2", None), [(("A", 1), 1, [[0, 1]]), (("A", 1), 3, [[2, 3]])]),
    "A21>A14": (("A", 2), [(("A", 1), 4, [[2, 2]])]),
}

# so(n) > g acting on the n fermions by a real representation: (n, child, index, highest weights, cosets after it)
ORTHOGONAL = {
    "B3>G2M54": (7, ("G2", None), 1, [(1, 0)], 1),
    "SO8>A112": (8, ("A", 1), 12, [(4,), (2,)], 1),
    "SO(14)_1>C3,2": (14, ("C", 3), 2, [(0, 1, 0)], 0),
}

# diagonal subalgebras with a fixed name
DIAGONAL = {"G2G2>G22M": ("G2", None)}

COSET = {"type": "coset"}


def affine_slot(series, n, level, coroots):
    """The slot of a simple subalgebra; the level is checked against the Gram matrix of the coroots."""
    coroots = np.asarray(coroots, dtype=np.int64)
    if hosts.dynkin_index(series, n, coroots) != level:
        raise ValueError(f"{series}{n or ''}: the coroots do not have Dynkin index {level}")
    return {"type": "affine", "series": series, "n": n, "level": int(level), "coroots": coroots}


def so_slot(n, frame):
    """The slot of so(n) on a set of fermions: frame = floor(n/2) orthonormal vectors (doubled coordinates)."""
    frame = np.asarray(frame, dtype=np.int64)
    if frame.shape[0] != n // 2 or not np.array_equal(frame @ frame.T, 4 * np.eye(n // 2, dtype=np.int64)):
        raise ValueError(f"not an orthonormal frame of so({n})")
    return {"type": "so", "n": n, "frame": frame}


def block_key(slot):
    """'A1,13', 'E7,1', ... for an affine slot."""
    return "%s%s,%d" % (slot["series"], "" if slot["n"] is None else slot["n"], slot["level"])


def e8_frame():
    """The 8 x 8 rational matrix expressing the orthonormal coordinate vectors e_1..e_8 of E8 = D8+ in the simple
    roots of E8."""
    import sympy
    M = sympy.Matrix(8, 8, lambda i, j: sympy.Rational(int(e8.SIMPLE2[i, j]), 2)).inv()
    return [[F(int(M[i, j].p), int(M[i, j].q)) for j in range(8)] for i in range(8)]


def _apply_matrix(M, rows):
    """sum_j M[i][j] rows[j] for a matrix of integers or Fractions; the result must be integral."""
    out = []
    for m in M:
        v = [sum(F(m[j]) * int(rows[j][c]) for j in range(len(m))) for c in range(rows.shape[1])]
        if any(x.denominator != 1 for x in v):
            raise ArithmeticError("a coroot outside the lattice")
        out.append([int(x) for x in v])
    return np.array(out, dtype=np.int64)


def _parent(slot, series, n, name):
    if slot["type"] != "affine" or (slot["series"], slot["n"]) != (series, n):
        raise ValueError(f"step {name}: the slot is not {series}{n or ''}")


def _orthogonal(slot, n, child, index, hws, name):
    """The coroots of a simple Lie algebra acting on the n fermions of an so(n) slot by the real representation
    with the highest weights hws: the 2 floor(n/2) non-trivially paired weights are +-a_1, ..., and the j-th simple
    coroot is sum_i (a_i)_j e_i (the weight 0 must occur, or be left over when the representation is smaller than
    n, so that the choice of a_i or -a_i is immaterial up to SO(n))."""
    if slot["type"] != "so" or slot["n"] != n:
        raise ValueError(f"step {name}: the slot is not so({n})")
    ws = []
    for hw in hws:
        for w, m in so32.weights(child[0], child[1], tuple(hw)).items():
            ws.extend([w] * m)
    r = len(ws[0])
    zero = (0,) * r
    half, seen = [], {}
    for w in sorted(ws):
        seen[w] = seen.get(w, 0) + 1
    for w in sorted(seen):
        neg = tuple(-x for x in w)
        if seen.get(neg, 0) != seen[w]:
            raise ArithmeticError("the weights of a real representation are not symmetric")
        if w > neg:
            half.extend([w] * seen[w])
    zeros = seen.get(zero, 0) + (n - len(ws))
    if zeros == 0:
        raise NotImplementedError(f"step {name}: no zero weight, the two orientations are not equivalent")
    half.extend([zero] * (n // 2 - len(half)))
    A = np.array(half, dtype=np.int64).T                               # rank x floor(n/2)
    return affine_slot(child[0], child[1], index, A @ slot["frame"])


def apply(step, slots):
    """The output slots of a step for the input slots `slots` (a list, in the order of the specification)."""
    if isinstance(step, dict):
        if "diagonal" in step:
            return _diagonal(slots, "diagonal")
        if "solve" in step:
            name = "%s>%s" % (step["solve"]["parent"], "x".join(step["solve"]["children"]))
            if name not in ORTHOGONAL:
                raise KeyError(f"unknown step {name}")
            n, child, index, hws, cosets = ORTHOGONAL[name]
            return [_orthogonal(slots[0], n, child, index, hws, name)] + [COSET] * cosets
        raise KeyError(f"unknown step {step!r}")
    if step in EMBEDDINGS:
        (ps, pn), children = EMBEDDINGS[step]
        _parent(slots[0], ps, pn, step)
        out = []
        for ch in children:
            if ch is None:
                out.append(COSET)
                continue
            (s, n), index, M = ch
            out.append(affine_slot(s, n, index * slots[0]["level"], _apply_matrix(M, slots[0]["coroots"])))
        return out
    if step == "E8>D8":
        _parent(slots[0], "E8", None, step)
        if slots[0]["level"] != 1:
            raise ValueError("E8>D8: level one only")
        return [so_slot(16, _apply_matrix(e8_frame(), slots[0]["coroots"]))]
    if step in ORTHOGONAL:
        n, child, index, hws, cosets = ORTHOGONAL[step]
        return [_orthogonal(slots[0], n, child, index, hws, step)] + [COSET] * cosets
    if step in DIAGONAL:
        return _diagonal(slots, step, DIAGONAL[step])
    m = re.fullmatch(r"SO\((\d+)\)>SO\((\d+)\)", step)
    if m:
        n, a = int(m.group(1)), int(m.group(2))
        if slots[0]["type"] != "so" or slots[0]["n"] != n or not 0 < a < n:
            raise ValueError(f"step {step}: the slot is not so({n})")
        fr = slots[0]["frame"]
        return [so_slot(a, fr[:a // 2]), so_slot(n - a, fr[a // 2:a // 2 + (n - a) // 2])]
    m = re.fullmatch(r"A1,(\d+)xA1,(\d+)", step)
    if m:
        if [s.get("level") for s in slots] != [int(m.group(1)), int(m.group(2))]:
            raise ValueError(f"step {step}: the slots have levels {[s.get('level') for s in slots]}")
        return _diagonal(slots, step, ("A", 1))
    raise KeyError(f"unknown step {step!r}")


def _diagonal(slots, name, kind=None):
    """The diagonal subalgebra of two commuting copies of the same simple Lie algebra, and the coset slot."""
    a, b = slots
    if a["type"] != "affine" or b["type"] != "affine" or (a["series"], a["n"]) != (b["series"], b["n"]):
        raise ValueError(f"step {name}: two slots of the same simple Lie algebra are needed")
    if kind is not None and (a["series"], a["n"]) != kind:
        raise ValueError(f"step {name}: the slots are not {kind[0]}{kind[1] or ''}")
    if np.any(a["coroots"] @ b["coroots"].T):
        raise ValueError(f"step {name}: the two subalgebras do not commute")
    return [affine_slot(a["series"], a["n"], a["level"] + b["level"], a["coroots"] + b["coroots"]), COSET]


def run(slots, steps):
    """Apply the steps [name, [slots in], [slots out]] to the dictionary of named slots and return it."""
    slots = dict(slots)
    for name, ins, outs in steps:
        missing = [i for i in ins if i not in slots]
        if missing or len(set(ins)) != len(ins):
            raise ValueError(f"step {name}: the input slots {ins} are not distinct slots of the decomposition")
        got = apply(name, [slots.pop(i) for i in ins])
        if len(got) != len(outs):
            raise ValueError(f"step {name}: {len(got)} output slots, the specification names {len(outs)}")
        for o, s in zip(outs, got):
            if o in slots:
                raise ValueError(f"step {name}: the slot {o} exists already")
            slots[o] = s
    return slots


def host_slots(ambient):
    """(the named slots of a host, its central charge): "E8", "E8^2" (slots E8a, E8b), "D16+" (slot D16 = so(32)),
    "D10E7^2" (slots D10 = so(20), E7a, E7b; coordinates of `hosts.NIEMEIER_BLOCKS`)."""
    def e8_block(offset, dim, rank=8):
        """the first `rank` simple roots of a copy of E8 on the coordinates offset..offset + 7"""
        C = np.zeros((rank, dim), dtype=np.int64)
        C[:, offset:offset + 8] = e8.SIMPLE2[:rank]
        return C
    if ambient == "E8":
        return {"E8a": affine_slot("E8", None, 1, e8_block(0, 8))}, 8
    if ambient == "E8^2":
        return {"E8a": affine_slot("E8", None, 1, e8_block(0, 16)),
                "E8b": affine_slot("E8", None, 1, e8_block(8, 16))}, 16
    if ambient == "D16+":
        return {"D16": so_slot(32, 2 * np.eye(16, dtype=np.int64))}, 16
    if ambient == "D10E7^2":
        fr = np.zeros((10, 26), dtype=np.int64)
        fr[:, :10] = 2 * np.eye(10, dtype=np.int64)
        return {"D10": so_slot(20, fr), "E7a": affine_slot("E7", None, 1, e8_block(10, 26, 7)),
                "E7b": affine_slot("E7", None, 1, e8_block(18, 26, 7))}, 24
    raise KeyError(f"unknown host {ambient!r}")


def step_names(spec):
    """The names of the steps of a specification, in a printable form."""
    out = []
    for name, _, _ in spec.get("steps", []):
        if isinstance(name, dict):
            if "solve" in name:
                name = "%s>%s" % (name["solve"]["parent"], "x".join(name["solve"]["children"]))
            else:
                name = "diagonal " + " x ".join(name["diagonal"])
        out.append(name)
    return out


def check(name):
    """For a step of EMBEDDINGS: verify that the simple coroots of the children have the Gram matrix of their type
    and index and are mutually orthogonal, and return the decomposition of the adjoint representation of the parent
    under the children as {(highest weights of the children): multiplicity}."""
    (ps, pn), children = EMBEDDINGS[name]
    rd = affine.root_data(ps, pn)
    r = rd.rank
    Gp = np.array(hosts.coroot_gram(ps, pn), dtype=np.int64)
    rows, types = [], []
    for ch in children:
        if ch is None:
            continue
        (s, n), index, M = ch
        M = np.array(M, dtype=np.int64)
        assert np.array_equal(M @ Gp @ M.T, index * np.array(hosts.coroot_gram(s, n), dtype=np.int64)), name
        for prev in rows:
            assert not np.any(np.array(prev) @ Gp @ M.T), name
        rows.extend(M.tolist())
        types.append((s, n))
    # the weights of the adjoint representation of the parent on the coroots sum_j M_ij alpha_j^vee
    A = [[int(2 * rd.gram[i][j] / rd.gram[j][j]) for j in range(r)] for i in range(r)]       # <alpha_i, alpha_j^vee>
    mult = {}
    for beta in list(rd.pos_roots) + [tuple(-x for x in b) for b in rd.pos_roots]:
        lab = [sum(beta[i] * A[i][j] for i in range(r)) for j in range(r)]
        w = tuple(sum(m[j] * lab[j] for j in range(r)) for m in rows)
        mult[w] = mult.get(w, 0) + 1
    zero = (0,) * len(rows)
    mult[zero] = mult.get(zero, 0) + r
    return decompose_character(types, mult)


def is_character(types, mult):
    """Is the weight multiset mult = {Dynkin labels: multiplicity} the weight system of a representation of the
    semisimple Lie algebra prod types?  It must be invariant under the simple reflections, and the multiplicities of
    the highest weights that Weyl's character formula then gives (`decompose_character`) must be non-negative."""
    o = 0
    for s, n in types:
        rd = affine.root_data(s, n)
        for i in range(rd.rank):
            row = [int(2 * rd.gram[i][j] / rd.gram[j][j]) for j in range(rd.rank)]
            for w, m in mult.items():
                v = list(w)
                for j in range(rd.rank):
                    v[o + j] -= w[o + i] * row[j]
                if mult.get(tuple(v), 0) != m:
                    return False
        o += rd.rank
    return decompose_character(types, mult, strict=False) is not None


def decompose_character(types, mult, strict=True):
    """{highest weight: multiplicity} of the Weyl-invariant weight multiset mult = {Dynkin labels: multiplicity} of
    the semisimple Lie algebra prod types (types = [(series, n)], labels concatenated).  By Weyl's character formula
    the multiplicity of the highest weight lambda is sum_mu mult(mu) eps(w) over the weights mu with
    w(mu + rho) = lambda + rho; every mu + rho is reflected into the dominant chamber, with the sign.  A negative
    multiplicity raises ArithmeticError (returns None with strict = False)."""
    W = np.array(list(mult), dtype=np.int64) + 1
    sign = np.array(list(mult.values()), dtype=np.int64)
    o = 0
    for s, n in types:
        rd = affine.root_data(s, n)
        A = np.array([[int(2 * rd.gram[i][j] / rd.gram[j][j]) for j in range(rd.rank)] for i in range(rd.rank)],
                     dtype=np.int64)
        moved = True
        while moved:
            moved = False
            for i in range(rd.rank):
                neg = np.flatnonzero(W[:, o + i] < 0)
                if len(neg):
                    W[neg, o:o + rd.rank] -= W[neg, o + i:o + i + 1] * A[i][None, :]
                    sign[neg] = -sign[neg]
                    moved = True
        o += rd.rank
    out = {}
    for w, c in zip(W.tolist(), sign.tolist()):
        if all(x > 0 for x in w):
            key = tuple(x - 1 for x in w)
            out[key] = out.get(key, 0) + c
    out = {k: v for k, v in out.items() if v}
    if any(v < 0 for v in out.values()):
        if strict:
            raise ArithmeticError("not the weights of a representation")
        return None
    return out
