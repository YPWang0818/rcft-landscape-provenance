"""Orbifolds of lattice vertex operator algebras (voaclass.lattices): the kinds vl_plus, lattice_orbifold, lattice_s3,
e8_s3.  Every candidate of these kinds is rebuilt and compared on 16 coefficients; the building blocks are tested
against plain enumeration and against vertex operator algebras known in another way."""
import random
from collections import Counter
from fractions import Fraction as F

import numpy as np
import pytest

from voaclass import affine, identify, lattices
from voaclass.lattices import __main__ as cli
from voaclass.lattices import e8, involution, lattice, qseries, s3, theta

CANDIDATES = {
    "vl_plus": (56, 92, 128, 129, 186, 187, 251, 314, 315, 342, 343, 344, 348, 363, 449, 450, 451, 594, 595),
    "lattice_orbifold": (44, 188, 252, 253, 319, 346, 361, 362, 392, 593),
    "lattice_s3": (494, 495, 496),
    "e8_s3": (142, 143, 164),
}
A2 = [[2, -1], [-1, 2]]
D8 = [[2 * (i == j) - (abs(i - j) == 1 and max(i, j) < 7) - ((i, j) in ((5, 7), (7, 5))) for j in range(8)]
      for i in range(8)]
RANK7 = [[2, -1, -1, -1, -1, 1, 1], [-1, 2, 1, 0, 1, 0, -1], [-1, 1, 2, 1, 1, -1, -1], [-1, 0, 1, 2, 0, -1, -1],
         [-1, 1, 1, 0, 2, 0, -1], [1, 0, -1, -1, 0, 2, 0], [1, -1, -1, -1, -1, 0, 4]]


def multiset(mods, n=12):
    return Counter((F(m[0]), tuple(m[1][:n])) for m in mods)


def su2(level, n):
    rd = affine.root_data("A", 1)
    return [(affine.conformal_weight(rd, (j,), level), affine.wzw_qseries("A", 1, (j,), level, n - 1))
            for j in range(level + 1)]


# ---------------------------------------------------------------------------
# the candidates
# ---------------------------------------------------------------------------

def test_kinds_and_candidates():
    assert set(lattices.KINDS) == set(CANDIDATES)
    assert all(identify.FAMILIES[k] == "lattices" for k in lattices.KINDS)
    listed = {k: tuple(e["index"] for e in identify.identifications() if e["kind"] == k) for k in CANDIDATES}
    assert listed == CANDIDATES
    assert cli.candidates() == sorted(i for v in CANDIDATES.values() for i in v)


@pytest.mark.parametrize("index", [i for k in CANDIDATES for i in CANDIDATES[k]])
def test_candidate_is_identified(index):
    res = identify.verify(index, 16)
    assert res["identified"] is True and res["coefficients"] == 16 and res["depends_on"] == []


def test_module_counts_and_central_charge():
    for index, count, c in ((92, 7, 2), (451, 12, 8), (362, 12, 8), (495, 12, 4), (142, 8, 8)):
        spec = identify.identification(index)["spec"]
        mods = lattices.modules(spec, 4)
        assert len(mods) == count and lattices.central_charge(spec) == c
        assert mods[0][0] == 0 and mods[0][1][0] == 1                    # the vacuum module comes first
        assert lattices.build(spec, 4) == [(h, ser) for h, ser, _ in mods]


def test_deeper_than_the_data():
    # the first 16 coefficients do not depend on the depth of the computation
    for index in (344, 392, 494, 143):
        spec = identify.identification(index)["spec"]
        deep = lattices.build(spec, 40)
        assert [(h, s[:16]) for h, s in deep] == lattices.build(spec, 16)


def test_command_line(capsys):
    assert cli.main(["92", "494"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and all("identified on 16 coefficients" in line and "NOT" not in line for line in out)


# ---------------------------------------------------------------------------
# theta series
# ---------------------------------------------------------------------------

def test_theta_of_e8_is_the_eisenstein_series():
    counts = theta.Theta(e8.GRAM).counts(None, 60)
    sigma3 = lambda n: sum(d ** 3 for d in range(1, n + 1) if n % d == 0)
    assert counts.pop(F(0)) == 1
    assert counts == {F(2 * n): 240 * sigma3(n) for n in range(1, 31)}


@pytest.mark.parametrize("gram, bound", [
    ([[2, -1], [-1, 8]], 14), ([[2, -1, -1], [-1, 2, 0], [-1, 0, 4]], 12),
    ([[2, -1, 0, -1], [-1, 2, 0, 0], [0, 0, 2, -1], [-1, 0, -1, 4]], 10), (RANK7, 6),
    ([[F(2, 3), F(1, 3)], [F(1, 3), F(5, 3)]], 12), ([[6]], 30)])
def test_theta_against_enumeration(gram, bound):
    rng = random.Random(len(gram))
    r = len(gram)
    for direct_rank in (1, 2, 4):
        for _ in range(3):
            shift = [F(rng.randint(0, 5), rng.choice([1, 2, 3, 4, 6])) for _ in range(r)]
            got = theta.Theta(gram, direct_rank=direct_rank).counts(shift, bound)
            assert got == theta.reference_counts(gram, shift, bound)


def test_theta_does_not_depend_on_the_representative_or_the_bound():
    T = theta.Theta(RANK7)
    shift = [F(1, 4), 0, F(1, 2), 0, 0, F(3, 4), 0]
    a = T.counts(shift, 7)
    assert a == theta.Theta(RANK7).counts([x + 3 for x in shift], 7)
    assert a == {m: c for m, c in T.counts(shift, 20).items() if m <= 7}
    assert T.counts(shift, 3) == {m: c for m, c in a.items() if m <= 3}
    assert min(a) <= T.upper_minimum(shift)


def test_residue_counts_and_signs():
    gram, shift, bound = [[2, -1, 0], [-1, 2, -1], [0, -1, 4]], [F(1, 2), 0, F(1, 3)], 14
    for w, p in (([1, 0, 1], 2), ([1, 2, 0], 3), ([0, 0, 0], 3), ([2, 4, 6], 2)):
        parts = theta.residue_counts(gram, shift, bound, w, p)
        assert len(parts) == p
        total = {}
        for part in parts:
            for m, c in part.items():
                total[m] = total.get(m, 0) + c
        assert total == theta.reference_counts(gram, shift, bound)
    # residue j: the vectors shift + x with w . x = j mod p, by enumeration of the integer points
    w, p = [1, 2, 0], 3
    want = [dict() for _ in range(p)]
    for x in np.ndindex(13, 13, 13):
        x = [int(t) - 6 for t in x]
        v = [a + b for a, b in zip(x, shift)]
        m = sum(v[i] * gram[i][j] * v[j] for i in range(3) for j in range(3))
        if m <= bound:
            j = sum(a * b for a, b in zip(w, x)) % p
            want[j][m] = want[j].get(m, 0) + 1
    assert theta.residue_counts(gram, shift, bound, w, p) == want
    # the signed series: A2 with the sign (-1)^(x_1) is 1 - 2 q + 6 q - ... : compare with the two residues
    h, ser = theta.theta_series(A2, [0, 0], 6, signs=[1, 0])
    even, odd = theta.residue_counts(A2, [0, 0], 10, [1, 0], 2)
    assert h == 0 and ser == [even.get(F(2 * i), 0) - odd.get(F(2 * i), 0) for i in range(6)]
    assert theta.theta_series(A2, [0, 0], 4) == (0, [1, 6, 0, 6])
    assert theta.theta_series(A2, [F(1, 3), F(2, 3)], 3) == (F(1, 3), [3, 3, 6])
    with pytest.raises(ArithmeticError):
        theta.theta_series(A2, [F(1, 5), 0], 3)                      # not in the dual lattice


def test_exact_linear_algebra():
    assert theta.rational_gcd([F(2, 3), F(1, 2), 0]) == F(1, 6) and theta.rational_gcd([]) == 0
    B = theta.congruence_sublattice([1, 2, 0], 3)
    assert abs(theta.determinant(B)) == 3 and all(sum(a * b for a, b in zip([1, 2, 0], row)) % 3 == 0 for row in B)
    K = theta.integer_kernel([[2], [4], [1]])
    assert len(K) == 2 and all(2 * a + 4 * b + c == 0 for a, b, c in K)
    assert abs(theta.determinant([row[:2] for row in K])) == 1         # saturated: c is determined by (a, b)
    R, U = theta.reduce_gram(RANK7)
    assert abs(theta.determinant(U)) == 1
    assert R == [[sum(U[i][a] * RANK7[a][b] * U[j][b] for a in range(7) for b in range(7)) for j in range(7)]
                 for i in range(7)]
    with pytest.raises(ValueError):
        theta.Theta([[2, 3], [3, 2]])
    with pytest.raises(ValueError):
        theta.Theta([[2, 1], [0, 2]])


def test_products_beyond_64_bits():
    big = np.array([2 ** 40, 3, 0, 2 ** 41], dtype=np.int64)
    o, g, a = theta._convolve((F(0), F(2), big), (F(1, 3), F(1), big), 10)
    want = [0] * 10
    for i, x in enumerate(big):
        for j, y in enumerate(big):
            want[2 * i + j] += int(x) * int(y)
    assert (o, g) == (F(1, 3), F(1)) and [int(x) for x in a] == want
    res = theta._accumulate(np.zeros(12, dtype=np.int64), F(1, 3), F(1), (o, g, a))
    assert [int(x) for x in res] == want + [0, 0]
    small = theta._convolve((F(0), F(2), np.array([1, 2])), (F(1, 3), F(1), np.array([3, 0, 5])), F(10, 3))
    assert small[:2] == (F(1, 3), F(1)) and list(small[2]) == [3, 0, 11, 0]
    # norms beyond 64 bits in the direct summation
    gram, shift, bound = [[2 * 10 ** 19, 10 ** 19], [10 ** 19, 4 * 10 ** 19]], [F(1, 3), F(1, 2)], 3 * 10 ** 21
    got = theta.Theta(gram).counts(shift, bound)
    assert got == theta.reference_counts(gram, shift, bound) and sum(got.values()) == 355
    # a shift whose coset has too many possible norms for a dense array is refused, not mishandled
    with pytest.raises(NotImplementedError):
        theta.Theta([[2]]).counts([F(1, 10 ** 10)], 30)


# ---------------------------------------------------------------------------
# power series
# ---------------------------------------------------------------------------

def test_power_series():
    partitions = [1, 1, 2, 3, 5, 7, 11, 15, 22, 30]
    assert qseries.euler_power(-1, 10) == partitions
    assert qseries.multiply(qseries.euler_power(3, 10), qseries.euler_power(-3, 10), 10) == [1] + [0] * 9
    assert qseries.euler_power(-1, 10, 3) == [1, 0, 0, 1, 0, 0, 2, 0, 0, 3]
    assert qseries.plus_power(1, 8) == [1, 1, 1, 2, 2, 3, 4, 5]          # partitions into distinct parts
    assert qseries.multiply(qseries.plus_power(-2, 8), qseries.plus_power(2, 8), 8) == [1] + [0] * 7
    # prod (1 - x^(2j-1))^-1: partitions into odd parts = partitions into distinct parts
    assert qseries.half_integer_power(1, 4, 1) == [1, 1, 1, 2, 2, 3, 4, 5]
    assert qseries.half_integer_power(1, 4, -1) == [(-1) ** i * c for i, c in enumerate([1, 1, 1, 2, 2, 3, 4, 5])]
    assert qseries.spread([1, 2, 3], 2, 5) == [1, 0, 2, 0, 3]
    assert qseries.leading([0, 0, 3, 1, 4], 2) == (2, [3, 1])
    with pytest.raises(ArithmeticError):
        qseries.leading([0, 0], 2)
    with pytest.raises(ArithmeticError):
        qseries.leading([1, -1], 2)


# ---------------------------------------------------------------------------
# lattices, V_L and V_L^+
# ---------------------------------------------------------------------------

def test_lattice():
    L = lattice.Lattice(RANK7)
    assert L.det == 8 and len(L.cosets()) == 8 and len(L.two_torsion()) == 2 and L.roots() == 72
    assert L.discriminant_form() == ((1, 0), (2, 0), (4, F(3, 4)), (4, F(3, 4)), (8, F(3, 16)), (8, F(3, 16)),
                                     (8, F(11, 16)), (8, F(11, 16)))
    E = lattice.Lattice(e8.GRAM)
    assert E.det == 1 and E.roots() == 240 and E.cosets() == [tuple([F(0)] * 8)]
    assert lattice.Lattice(A2).discriminant_form() == ((1, 0), (3, F(1, 3)), (3, F(1, 3)))
    assert lattice.Lattice([[2, 0], [0, 2]]).two_torsion() == lattice.Lattice([[2, 0], [0, 2]]).cosets()
    for bad in ([[2, -1], [-1, 3]], [[2, 3], [3, 2]], [[2, 1], [0, 2]]):
        with pytest.raises(ValueError):
            lattice.Lattice(bad)


def test_lattice_voa():
    # V_{A1} is the affine vertex operator algebra of sl2 at level 1, V_{E8} has the character j^(1/3)
    assert multiset(lattice.lattice_voa_modules(lattice.Lattice([[2]]), 12)) == multiset(su2(1, 12))
    (h, ser, _), = lattice.lattice_voa_modules(lattice.Lattice(e8.GRAM), 5)
    assert h == 0 and ser == [1, 248, 4124, 34752, 213126]


def test_vl_plus_against_known_algebras():
    plus = lambda gram: multiset(lattice.vl_plus_modules(lattice.Lattice(gram), 12))
    # V_{A1}^+ = V_L for L of norm 8;  V_{A2}^+ = the affine vertex operator algebra of sl2 at level 4;
    # V_{E8}^+ = V_{D8}
    assert plus([[2]]) == multiset(lattice.lattice_voa_modules(lattice.Lattice([[8]]), 12))
    assert plus(A2) == multiset(su2(4, 12))
    assert plus(e8.GRAM) == multiset(lattice.lattice_voa_modules(lattice.Lattice(D8), 12))


def test_vl_plus_module_list():
    for gram in ([[2, -1], [-1, 8]], [[4, -1], [-1, 4]], [[2, 0], [0, 2]], RANK7):
        L = lattice.Lattice(gram)
        mods = lattice.vl_plus_modules(L, 6)
        R = len(L.two_torsion())
        assert len(mods) == lattice.vl_plus_module_count(L.det, R) == (L.det + 7 * R) // 2
        labels = [lab for _, _, lab in mods]
        assert labels[:2] == ["V+", "V-"] and sum(lab.startswith("T") for lab in labels) == 2 * R
        twisted = sorted(h for h, _, lab in mods if lab.startswith("T"))
        assert twisted == sorted([F(L.r, 16)] * R + [F(L.r, 16) + F(1, 2)] * R)
        # dim (V_L^+)_1 = the number of pairs of roots
        assert mods[0][1][1] == L.roots() // 2


# ---------------------------------------------------------------------------
# Z_2-orbifolds by lifted involutions
# ---------------------------------------------------------------------------

def test_involution_data():
    spec = identify.identification(44)["spec"]
    inv = involution.Involution(spec["gram"], spec["g0"], [F(x) for x in spec["beta"]])
    assert (inv.k, inv.m) == (7, 1) and len(inv.N) == 7 and len(inv.M) == 1
    g = inv.g
    for row, sign in [(x, 1) for x in inv.N] + [(x, -1) for x in inv.M]:
        assert [sum(g[i][j] * row[j] for j in range(8)) for i in range(8)] == [sign * x for x in row]
    zero = tuple([F(0)] * 8)
    assert inv.stable(zero) and inv.fixed_vector(zero) == [0] * 8
    for lam in inv.L.cosets():
        mu = inv.fixed_vector(lam)
        if mu is not None:
            assert inv.stable(lam) and involution._matvec(g, mu) == mu
            assert all((a - b).denominator == 1 for a, b in zip(mu, lam))
            z = inv.to_N(mu)
            assert [sum(z[i] * inv.N[i][j] for i in range(7)) for j in range(8)] == mu
    with pytest.raises(ValueError):
        involution.Involution(spec["gram"], spec["g0"], None)             # the standard lift has order 4
    assert involution.Involution(spec["gram"], spec["g0"], None, check_order=False).k == 7
    with pytest.raises(ValueError):
        involution.Involution(A2, [[0, 1], [1, 1]])                       # not an isometry
    with pytest.raises(ValueError):
        involution.Involution(A2, [[0, -1], [1, -1]])                     # an isometry of order 3
    with pytest.raises(ValueError):
        involution.Involution(A2, [[0, 1], [1, 0]], [F(1, 2), 0])         # beta is not fixed


def test_quotient_representatives():
    basis = involution.hnf_basis([[2, 0], [1, 3], [4, 6]])
    assert abs(theta.determinant(basis)) == 6
    reps = involution.quotient_representatives(basis)
    assert len(reps) == 6 and len({tuple(r) for r in reps}) == 6


def test_minus_one_is_vl_plus():
    for gram in ([[2, -1, -1], [-1, 2, 0], [-1, 0, 4]], [[2, -1, 0, -1], [-1, 2, 0, 0], [0, 0, 2, -1], [-1, 0, -1, 4]],
                 [[2, 0], [0, 2]]):
        r = len(gram)
        minus = [[-int(i == j) for j in range(r)] for i in range(r)]
        assert multiset(involution.involution_orbifold_modules(gram, minus, None, 12)) \
            == multiset(lattice.vl_plus_modules(lattice.Lattice(gram), 12))


def test_inner_involutions_give_sublattices():
    # g0 = 1: V_L^g is the lattice vertex operator algebra of {x in L : <2 beta, x> even}; this tests the twisted
    # sector (classes, multiplicity of the ground states) against untwisted modules of another lattice
    got = involution.involution_orbifold_modules([[2]], [[1]], [F(1, 4)], 12)
    assert multiset(got) == multiset(lattice.lattice_voa_modules(lattice.Lattice([[8]]), 12))
    got = involution.involution_orbifold_modules(A2, [[1, 0], [0, 1]], [F(1, 3), F(1, 6)], 12)
    assert len(got) == 12
    assert multiset(got) == multiset(lattice.lattice_voa_modules(lattice.Lattice([[8, -2], [-2, 2]]), 12))


def test_swap_of_two_copies_of_a1():
    # (V_{A1} x V_{A1})^{Z_2} for the exchange of the factors is sl2 at level 2 times the Ising model:
    # V_{A1} x V_{A1} = L(sl2, 2) x L(1/2, 0) + L(sl2, 2; 2) x L(1/2, 1/2), and the exchange is -1 on the second term
    n = 12
    got = involution.involution_orbifold_modules([[2, 0], [0, 2]], [[0, 1], [1, 0]], None, n)

    def fermions(sign):                                   # prod (1 + sign x^(2j-1)) in powers of x = q^(1/2)
        out = [1] + [0] * (2 * n + 1)
        for k in range(1, 2 * n + 2, 2):
            for i in range(2 * n + 1, k - 1, -1):
                out[i] += sign * out[i - k]
        return out

    P, M = fermions(1), fermions(-1)
    ising = [(F(0), [(P[2 * i] + M[2 * i]) // 2 for i in range(n)]),
             (F(1, 2), [(P[2 * i + 1] - M[2 * i + 1]) // 2 for i in range(n)]),
             (F(1, 16), qseries.plus_power(1, n))]
    product = [(h1 + h2, qseries.multiply(a, b, n)) for h1, a in ising for h2, b in su2(2, n)]
    assert len(got) == 9 and multiset(got, n) == multiset(product, n)


# ---------------------------------------------------------------------------
# S_3-orbifolds
# ---------------------------------------------------------------------------

def test_d4_triality():
    G, flip, sigma = s3.d4_triality()
    mul = lambda A, B: [[sum(A[i][t] * B[t][j] for t in range(4)) for j in range(4)] for i in range(4)]
    one = [[int(i == j) for j in range(4)] for i in range(4)]
    assert mul(flip, flip) == one and mul(sigma, mul(sigma, sigma)) == one
    assert mul(mul(flip, sigma), flip) == mul(sigma, sigma)
    N, GN, k, p = s3.order_three_data(G, sigma)
    assert (k, p) == (2, 1) and theta.determinant(GN) == 3           # the fixed lattice: sqrt(3) times A2^*
    with pytest.raises(ValueError):
        s3.order_three_data(G, flip)
    spec = identify.identification(496)["spec"]
    assert (spec["gram"], spec["tau"], spec["sigma"]) == (G, flip, sigma)
    mods = s3.s3_orbifold_modules(G, flip, sigma, None, None, 8)
    # the diagram automorphisms of so(8) fix G2: the weight-one space of the fixed points is G2, and
    # so(8) = G2 + 7 x (2-dimensional representation)
    by_label = {lab: (h, ser) for h, ser, lab in mods}
    assert len(mods) == 12 and by_label["1,triv"][1][:2] == [1, 14] and by_label["1,std"] == (1, by_label["1,std"][1])
    assert by_label["1,std"][1][0] == 7
    assert sorted(h % 1 for h, _, lab in mods if lab.startswith("S")) == [F(1, 9), F(4, 9), F(7, 9)]
    with pytest.raises(ValueError):
        s3.s3_orbifold_modules(G, flip, mul(flip, sigma), None, None, 4)   # not of order 3
    with pytest.raises(ValueError):
        s3.s3_orbifold_modules(G, flip, sigma, None, [0, F(1, 2), 0, 0], 4)


def test_sigma_trace_theta():
    # on A2 with w = (1, 2): the weight is 2 on the sublattice of index 3 and -1 elsewhere
    got = s3.sigma_trace_theta(A2, [1, 2], 5)
    parts = theta.residue_counts(A2, None, 8, [1, 2], 3)
    assert got == [2 * parts[0].get(F(2 * i), 0) - parts[1].get(F(2 * i), 0) - parts[2].get(F(2 * i), 0)
                   for i in range(5)]
    assert s3.sigma_trace_theta(A2, [0, 0], 3) == [2, 12, 0] and s3.sigma_trace_theta([], [], 3) == [2, 0, 0]


def test_e8_classes():
    assert e8.GRAM == [[int(sum(F(a) * F(b) for a, b in zip(u, v))) for v in e8.SIMPLE_ROOTS] for u in e8.SIMPLE_ROOTS]
    assert theta.determinant(e8.GRAM) == 1 and len(e8.roots()) == 240 and all(e8.in_e8(b) for b in e8.roots())
    reps = e8.class_representatives()
    assert sorted(reps) == ["2A", "2B", "3A", "3B", "3C", "3D"]
    dims = {"2A": 136, "2B": 120, "3A": 80, "3B": 86, "3C": 134, "3D": 92}
    for name, x in reps.items():
        assert e8.order(x) == int(name[0]) and e8.centralizer_dimension(x) == dims[name] and e8.element_class(x) == name
        s = e8.coordinates(x)
        assert [sum(s[i] * F(e8.SIMPLE_ROOTS[i][j]) for i in range(8)) for j in range(8)] == list(x)
    # the trace of g on the weight-one space e8: 2 dim(centralizer) - 248 for order 2, (3 dim - 248)/2 for order 3
    traces = {"2A": 24, "2B": -8, "3A": -4, "3B": 5, "3C": 77, "3D": 14}
    for name, x in reps.items():
        assert e8.twining_series(x, 3)[:2] == [1, traces[name]]
    assert e8.vacuum_series(4) == [1, 248, 4124, 34752]


def test_e8_twisted_modules():
    reps = e8.class_representatives()
    for name, x in reps.items():
        classes = e8.twisted_classes(x, 6)
        n = int(name[0])
        assert len(classes) == n and all(h % 1 == res for res, (h, _) in classes.items())
        # the classes together are the module V_{E8 + x}
        counts = theta.norm_counts(e8.GRAM, e8.coordinates(x), 4)
        h0 = min(counts) / 2
        assert min(h for h, _ in classes.values()) == h0
        lowest = next(ser for h, ser in classes.values() if h == h0)
        assert lowest[0] == counts[2 * h0]


def test_principal_s3():
    # the dihedral groups of the principal SO(3) of the regular subalgebras A2, A4, E6 (Bourbaki's numbering of E8)
    assert e8.principal_s3_classes([3, 4]) == ("3C", "2A")
    assert e8.principal_s3_classes([3, 4, 5, 6]) == ("3D", "2A")
    assert e8.principal_s3_classes([1, 2, 3, 4, 5, 6]) == ("3B", "2A")
    assert e8.principal_s3_classes(list(range(1, 9))) == ("3A", "2B")
    with pytest.raises(ValueError):
        e8.principal_s3_classes([1])                                     # rho of A1 is not in the lattice
    used = {(identify.identification(i)["spec"]["sigma"], identify.identification(i)["spec"]["tau"])
            for i in CANDIDATES["e8_s3"]}
    assert used == {("3C", "2A"), ("3D", "2A"), ("3B", "2A")}


def test_e8_s3_against_known_algebras():
    reps = e8.class_representatives()
    # (3B, 2B) is V_L^+ for L = E6 + A2;  (3A, 2B) is the affine vertex operator algebra of so(9) at level 2
    gram = [[0] * 8 for _ in range(8)]
    for i in range(6):
        for j in range(6):
            gram[i][j] = e8.GRAM[i][j]
    gram[6][6] = gram[7][7] = 2
    gram[6][7] = gram[7][6] = -1
    assert theta.determinant(gram) == 9
    assert multiset(e8.s3_orbifold_modules(reps["3B"], reps["2B"], 12)) \
        == multiset(lattice.vl_plus_modules(lattice.Lattice(gram), 12))
    rd = affine.root_data("B", 4)
    so9 = [(affine.conformal_weight(rd, lab, 2), affine.wzw_qseries("B", 4, lab, 2, 9))
           for lab in affine.level_weights(rd, 2)]
    assert len(so9) == 8 and multiset(e8.s3_orbifold_modules(reps["3A"], reps["2B"], 10), 10) == multiset(so9, 10)
    with pytest.raises(ValueError):
        e8.s3_orbifold_modules(reps["2A"], reps["2B"], 4)
