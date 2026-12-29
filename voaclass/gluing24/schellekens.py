"""Schellekens' list and the holomorphic vertex operator algebras of central charge 24 whose weight-one Lie algebra can
contain so(16) with Dynkin index 3.

Inputs from the literature (data and statements that are NOT derived here):

  * `SCHELLEKENS_LIST`: the weight-one Lie algebra V_1 of each of the 71 holomorphic vertex operator algebras of central
    charge 24 (A. N. Schellekens, Commun. Math. Phys. 153 (1993) 159, Table 1; the list is complete by van Ekeren, Moeller and
    Scheithauer, J. reine angew. Math. 759 (2020) 61, and a holomorphic VOA of central charge 24 with V_1 != 0 is determined by
    V_1 by the work of several authors, see the same reference and its sequels).  `algebra_data` re-derives for every entry
    the two numerical conditions of Schellekens (Sugawara central charge 24, h^vee / k = (dim - 24) / 24 for every simple
    factor), which is a check of the transcription, not of the classification.

  * `so16_copies`: how so(16) can sit in ONE simple factor.  A homomorphism so(16) -> g into a classical g is a representation
    of so(16) on the defining representation of g.  The nontrivial irreducible representations of so(16) have dimension 16
    (the vector) or >= 120, and the defining representations of the classical factors of the list have dimension <= 48, so
    the defining representation restricts to t copies of the vector plus trivial summands: Dynkin index t in so(N) (B_n,
    D_n), 2 t in sl(N) (A_n), and in sp(2n) the vector, which is of real type, occurs with even multiplicity, which needs
    2n >= 32 (no C_n of the list is that large).  Among the exceptional algebras only E8 has dimension >= 120 = dim so(16)
    and rank >= 8, and so(16) lies in E8 only as the regular subalgebra D8, with Dynkin index 1 (Dynkin's classification of
    the semisimple subalgebras).  In a factor at level k the index of the embedded affine algebra is k times the Dynkin
    index.

Computed here: the enumeration over the 71 algebras (`hosts_with_so16`), which returns the six algebras D8,1^3, E8,2 B8,1,
A15,1 D9,1, E8,1^3, D16,1 E8,1 and D24,1 together with the only possible distribution of the copies over the factors.
"""
import itertools
import re
from fractions import Fraction

# entry 0: the moonshine module (V_1 = 0); entry 1: the Leech lattice VOA.  "A1,4^12" = twelve copies of A_1 at level 4.
SCHELLEKENS_LIST = (
    "", "U1^24", "A1,4^12", "D4,12 A2,6", "C4,10", "A1,2^16", "A2,3^6", "A3,4^3 A1,2",
    "A5,6 C2,3 A1,2", "A4,5^2", "D5,8 A1,2", "A6,7", "C2,2^6", "D4,4 A2,2^4", "F4,6 A2,2",
    "A1,1^24", "A3,2^4 A1,1^4", "A5,3 D4,3 A1,1^3", "A7,4 A1,1^3", "D5,4 C3,2 A1,1^2",
    "D6,5 A1,1^2", "C5,3 G2,2 A1,1", "C4,2 A4,2^2", "B3,2^4", "A2,1^12", "D4,2^2 C2,1^4",
    "A5,2^2 C2,1 A2,1^2", "A8,3 A2,1^2", "E6,4 C2,1 A2,1", "B4,2^3", "A3,1^8",
    "D5,2^2 A3,1^2", "E6,3 G2,1^3", "A7,2 C3,1^2 A3,1", "D7,3 A3,1 G2,1", "C7,2 A3,1",
    "A8,2 F4,2", "A4,1^6", "C4,1^4", "D6,2 C4,1 B3,1^2", "A9,2 A4,1 B3,1", "B6,2^2",
    "D4,1^6", "A5,1^4 D4,1", "E6,2 C5,1 A5,1", "E7,3 A5,1", "A6,1^4", "D8,2 B4,1^2",
    "C6,1^2 B4,1", "A7,1^2 D5,1^2", "D9,2 A7,1", "A8,1^3", "C8,1 F4,1^2", "E7,2 B5,1 F4,1",
    "D6,1^4", "A9,1^2 D6,1", "C10,1 B6,1", "B12,2", "E6,1^4", "A11,1 D7,1 E6,1",
    "A12,1^2", "D8,1^3", "E8,2 B8,1", "A15,1 D9,1", "D10,1 E7,1^2", "A17,1 E7,1",
    "D12,1^2", "A24,1", "E8,1^3", "D16,1 E8,1", "D24,1")

_EXCEPTIONAL = {("E", 6): (78, 12), ("E", 7): (133, 18), ("E", 8): (248, 30), ("F", 4): (52, 9), ("G", 2): (14, 4)}


def simple_data(series, n):
    """(dimension, dual Coxeter number, dimension of the defining representation or None) of the simple Lie algebra X_n."""
    if series == "A":
        return n * (n + 2), n + 1, n + 1
    if series == "B":
        return n * (2 * n + 1), 2 * n - 1, 2 * n + 1
    if series == "C":
        return n * (2 * n + 1), n + 1, 2 * n
    if series == "D":
        return n * (2 * n - 1), 2 * n - 2, 2 * n
    return _EXCEPTIONAL[(series, n)] + (None,)


def parse(algebra):
    """The simple factors [(series, rank, level), ...] (with repetitions) and the rank of the abelian part of an entry of
    `SCHELLEKENS_LIST`, e.g. "D16,1 E8,1" -> ([("D", 16, 1), ("E", 8, 1)], 0)."""
    factors, abelian = [], 0
    for tok in algebra.split():
        m = re.fullmatch(r"U1(?:\^(\d+))?", tok)
        if m:
            abelian += int(m.group(1) or 1)
            continue
        m = re.fullmatch(r"([A-G])(\d+),(\d+)(?:\^(\d+))?", tok)
        if not m:
            raise ValueError(f"cannot read the factor {tok!r}")
        factors += [(m.group(1), int(m.group(2)), int(m.group(3)))] * int(m.group(4) or 1)
    return factors, abelian


def algebra_data(algebra):
    """(dim, Sugawara central charge, {h^vee / k over the simple factors}) of an entry of the list.  For every entry with
    simple factors Schellekens' conditions read: central charge 24 and h^vee / k = (dim - 24) / 24 for each factor."""
    factors, abelian = parse(algebra)
    dim, c, ratios = abelian, Fraction(abelian), set()
    for series, n, k in factors:
        d, hv, _ = simple_data(series, n)
        dim += d
        c += Fraction(k * d, k + hv)
        ratios.add(Fraction(hv, k))
    return dim, c, ratios


def so16_copies(factor):
    """(index of one copy, largest number of commuting copies) of so(16) in a simple factor (series, rank, level), by the
    statements quoted in the module docstring; (0, 0) when the factor contains no so(16).  t copies means that the defining
    representation restricts to t vectors of so(16) (in E8: t <= 1, the regular D8)."""
    series, n, k = factor
    if series == "A":
        return 2 * k, (n + 1) // 16
    if series in "BD":
        return k, simple_data(series, n)[2] // 16
    if series == "C":
        if n >= 16:
            raise NotImplementedError("sp(2n) with n >= 16 does not occur in the list")
        return 0, 0
    if (series, n) == ("E", 8):
        return k, 1
    return 0, 0


def distributions(algebra, index=3):
    """Every way to embed so(16) in the algebra with total index `index` under the model of `so16_copies`: a list of tuples
    (t_1, ..., t_r), t_j the number of copies in the j-th simple factor (order of `parse`), sum_j t_j * index_j = index."""
    factors, _ = parse(algebra)
    opts = [so16_copies(f) for f in factors]
    out = []
    for t in itertools.product(*[range(cap + 1) for _, cap in opts]):
        if sum(t) and sum(x * i for x, (i, _) in zip(t, opts)) == index:
            out.append(t)
    return out


def hosts_with_so16(index=3):
    """{algebra: [distributions]} over the algebras of Schellekens' list that admit so(16) with the given total index.  For
    index 3 these are D8,1^3, E8,2 B8,1, A15,1 D9,1, E8,1^3, D16,1 E8,1 and D24,1, each with exactly one distribution."""
    out = {}
    for a in SCHELLEKENS_LIST:
        d = distributions(a, index)
        if d:
            out[a] = d
    return out
