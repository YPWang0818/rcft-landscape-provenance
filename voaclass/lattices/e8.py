"""S_3-orbifolds of the E_8 lattice vertex operator algebra V = V_{E8} by inner automorphisms.

V is the holomorphic vertex operator algebra of central charge 8 and Aut V = E_8(C).  An element of finite order n of
the torus is g = exp(2 pi i x(0)) with n x in the E_8 lattice (which is self-dual).  For such g

    Z(1, g) = tr_V g q^(L_0 - 1/3) = sum over alpha in E8 of exp(2 pi i <x, alpha>) q^(<alpha, alpha>/2) / eta^8,

and the g-twisted module is V_{E8 + x} (Li's construction of twisted modules for inner automorphisms; it is the only
irreducible g-twisted module, V being holomorphic: Dong-Li-Mason), with character

    Z(g, 1) = sum over alpha in E8 + x of q^(<alpha, alpha>/2) / eta^8 = Z(1, g)(-1/tau).

Both depend only on the conjugacy class of g.  The classes of elements of order 2 and 3 of E_8(C) are named by the
dimension of the centralizer, 8 + #{roots b : <x, b> integral}:

    2A  E7 A1  136      2B  D8     120
    3A  A8      80      3B  E6 A2   86      3C  E7 T1  134      3D  D7 T1   92

For a subgroup S_3 = <sigma, tau> of E_8(C) (sigma of order 3, tau of order 2), every pair of commuting elements
generates a cyclic group, so the characters of all modules of V^{S_3} follow from the classes of sigma and tau:

    untwisted   the multiplicity spaces of the trivial, sign and 2-dimensional representation in V,
                    (Z + 3 Z_tau + 2 Z_sigma)/6,   (Z - 3 Z_tau + 2 Z_sigma)/6,   (Z - Z_sigma)/3
    twisted     the 3 classes of L_0 modulo 1 of V(sigma) and the 2 classes of V(tau) (the eigenspaces of the
                centralizers <sigma> and <tau>)

eight modules.  V^{S_3} is strongly rational (Carnahan-Miyamoto) and these are its irreducible modules (Dong-Ren-Xu;
its module category is a twisted double of S_3, Dong-Ng-Ren), given a subgroup S_3 with elements in the two classes.

What is computed and what is not.  Computed exactly: the theta series of E8, of its sublattices {alpha : <x, alpha>
integral} and of the cosets E8 + x (voaclass.lattices.theta), and from them the eight characters; nothing is inferred
about the twisted modules, which are explicit.  NOT computed: the group.  A specification names two conjugacy classes;
that E_8(C) contains a subgroup S_3 with sigma and tau in these classes is a separate statement.  For the three pairs
used -- (3C, 2A), (3D, 2A), (3B, 2A) -- it holds because the principal sl_2 of the regular subalgebra of type A2, A4,
E6 integrates to SO(3) in E_8(C), and the dihedral group of order 6 in SO(3) has sigma conjugate to
exp(2 pi i rho/3) and tau conjugate to exp(2 pi i rho/2), rho the half sum of the positive roots of the subsystem;
`principal_s3_classes` computes the classes of these two elements.  (The pair (3A, 2A) does not occur: an involution
inverting an element of 3A is in 2B.  The formulas would still return eight series for it.)

Vectors are 8-tuples in the orthonormal coordinates in which E8 consists of the integer and the half-integer vectors
with even coordinate sum.
"""
import functools
import itertools
import math
from fractions import Fraction as F

from . import theta as th
from .qseries import euler_power, leading, multiply

HALF = F(1, 2)

# Bourbaki's simple roots of E8 in orthonormal coordinates (rows): a basis of the lattice
SIMPLE_ROOTS = [
    [HALF, -HALF, -HALF, -HALF, -HALF, -HALF, -HALF, HALF],
    [1, 1, 0, 0, 0, 0, 0, 0],
    [-1, 1, 0, 0, 0, 0, 0, 0],
    [0, -1, 1, 0, 0, 0, 0, 0],
    [0, 0, -1, 1, 0, 0, 0, 0],
    [0, 0, 0, -1, 1, 0, 0, 0],
    [0, 0, 0, 0, -1, 1, 0, 0],
    [0, 0, 0, 0, 0, -1, 1, 0],
]
GRAM = [[int(sum(F(a) * F(b) for a, b in zip(u, v))) for v in SIMPLE_ROOTS] for u in SIMPLE_ROOTS]
_BASIS_INVERSE = th.inverse(SIMPLE_ROOTS)
CLASS_NAMES = {(1, 248): "1A", (2, 136): "2A", (2, 120): "2B",
               (3, 80): "3A", (3, 86): "3B", (3, 134): "3C", (3, 92): "3D"}


def roots():
    """The 240 roots: (+-1, +-1, 0^6) and (+-1/2)^8 with an even number of minus signs."""
    out = []
    for i, j in itertools.combinations(range(8), 2):
        for a in (1, -1):
            for b in (1, -1):
                v = [F(0)] * 8
                v[i], v[j] = F(a), F(b)
                out.append(tuple(v))
    for signs in itertools.product((1, -1), repeat=8):
        if signs.count(-1) % 2 == 0:
            out.append(tuple(F(s, 2) for s in signs))
    return out


@functools.lru_cache(maxsize=None)
def _roots_doubled():
    return [tuple(int(2 * a) for a in b) for b in roots()]


def in_e8(v):
    """Is the vector (orthonormal coordinates) in the E8 lattice?"""
    v = [F(x) for x in v]
    if all(x.denominator == 1 for x in v) or all(x.denominator == 2 for x in v):
        return sum(v) % 2 == 0
    return False


def coordinates(x):
    """The coordinates of x in the basis of simple roots (x = s . SIMPLE_ROOTS)."""
    return [sum(F(x[i]) * _BASIS_INVERSE[i][j] for i in range(8)) for j in range(8)]


def order(x):
    """The order of exp(2 pi i x(0)): the least n with n x in E8."""
    n = 1
    while not in_e8([n * F(a) for a in x]):
        n += 1
    return n


def centralizer_dimension(x):
    """The dimension of the centralizer of exp(2 pi i x(0)) in e8: 8 + the number of roots b with <x, b> integral."""
    D = math.lcm(*[F(a).denominator for a in x])
    xi = [int(F(a) * D) for a in x]
    return 8 + sum(1 for b in _roots_doubled() if sum(a * c for a, c in zip(xi, b)) % (2 * D) == 0)


def element_class(x):
    """The name of the class of exp(2 pi i x(0)) for an element of order 1, 2 or 3 (module docstring), determined by
    the order and the dimension of the centralizer."""
    key = (order(x), centralizer_dimension(x))
    return CLASS_NAMES.get(key, f"{key[0]}?{key[1]}")


@functools.lru_cache(maxsize=None)
def class_representatives():
    """{class name: x}: a torus representative exp(2 pi i x(0)) of every class of order 2 and 3."""
    reps = {}
    cands = [(1, 1, 0, 0, 0, 0, 0, 0), (2, 0, 0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 0, 0, 0, 0),
             (2, 1, 1, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1, 0, 0), (2, 2, 0, 0, 0, 0, 0, 0),
             (1, 1, 1, 1, 1, 1, 1, 1), (2, 1, 1, 1, 1, 0, 0, 0), (3, 1, 0, 0, 0, 0, 0, 0),
             (2, 2, 1, 1, 0, 0, 0, 0), (3, 1, 1, 1, 0, 0, 0, 0), (2, 2, 2, 0, 0, 0, 0, 0)]
    for n in (2, 3):
        for lam in cands:
            x = tuple(F(a, n) for a in lam)
            if not in_e8(x):
                reps.setdefault(element_class(x), x)
    return reps


def principal_s3_classes(nodes):
    """(class of sigma, class of tau) for the dihedral group of order 6 in the SO(3) of the principal sl_2 of the
    regular subalgebra whose simple roots are the simple roots of E8 with the given numbers (Bourbaki, 1..8):
    sigma = exp(2 pi i rho(0)/3), tau = exp(2 pi i rho(0)/2) up to conjugacy, rho the half sum of the positive roots of
    the subsystem.  The principal sl_2 has the neutral element h = 2 rho; it integrates to SO(3) (not SL_2) when
    exp(2 pi i rho(0)) is trivial, i.e. rho in E8, which is checked (ValueError otherwise)."""
    rho = [F(0)] * 8
    for b in roots():
        s = coordinates(b)
        if all(s[i] == 0 for i in range(8) if i + 1 not in nodes) and all(c >= 0 for c in s):
            rho = [a + c / 2 for a, c in zip(rho, b)]
    if not nodes or not in_e8(rho):
        raise ValueError("the principal sl_2 of this subsystem does not integrate to SO(3)")
    return element_class([a / 3 for a in rho]), element_class([a / 2 for a in rho])


def vacuum_series(n_terms):
    """The first n_terms coefficients of q^(1/3) ch V_{E8} = theta_{E8} / prod (1 - q^j)^8 (= q^(1/3) j^(1/3))."""
    counts = th.norm_counts(GRAM, None, 2 * (n_terms - 1))
    num = [counts.get(F(2 * i), 0) for i in range(n_terms)]
    return multiply(num, euler_power(-8, n_terms), n_terms)


def twining_series(x, n_terms):
    """The first n_terms coefficients of q^(1/3) Z(1, g) for g = exp(2 pi i x(0)) of order 2 or 3: an integer
    series, since alpha -> -alpha conjugates the phases.  The roots of norm 2m with <x, alpha> = j/n mod 1 are
    counted through the sublattice {alpha : <x, alpha> integral} and its cosets."""
    n = order(x)
    if n not in (2, 3):
        raise NotImplementedError("twining characters are implemented for the orders 2 and 3")
    w = [n * sum(F(a) * F(b) for a, b in zip(x, root)) for root in SIMPLE_ROOTS]      # n <x, alpha_i>
    if any(v.denominator != 1 for v in w):
        raise ArithmeticError("n x is not in the E8 lattice")
    parts = th.residue_counts(GRAM, None, 2 * (n_terms - 1), [int(v) for v in w], n)
    num = [0] * n_terms
    for j, counts in enumerate(parts):
        for norm, c in counts.items():
            num[int(norm / 2)] += c * (2 if j == 0 else (-2 if n == 2 else -1))       # twice the real part
    if any(v % 2 for v in num):
        raise ArithmeticError("a twining character is not integral")
    return multiply([v // 2 for v in num], euler_power(-8, n_terms), n_terms)


def twisted_classes(x, n_terms):
    """{h mod 1: (h, series)}: the g-twisted module V_{E8 + x}, g = exp(2 pi i x(0)), split into its classes of
    L_0 modulo 1; h is the lowest weight of the class and its character is q^(h - 1/3) sum_j series[j] q^j."""
    s = coordinates(x)
    depth = n_terms + 1
    while True:
        classes = {}
        for norm, c in th.norm_counts(GRAM, s, 2 * depth).items():
            classes.setdefault((norm / 2) % 1, {})[norm / 2] = c
        need = max(min(terms) for terms in classes.values()) + n_terms - 1
        if need <= depth:
            break
        depth = int(need) + 1
    fock = euler_power(-8, n_terms)
    out = {}
    for res, terms in classes.items():
        h = min(terms)
        num = [terms.get(h + i, 0) for i in range(n_terms)]
        out[res] = (h, multiply(num, fock, n_terms))
    return out


def s3_orbifold_modules(x_sigma, x_tau, n_terms):
    """[(h, series, label)]: the eight modules of V^{S_3} for a subgroup S_3 of E_8(C) whose elements of order 3 are
    conjugate to exp(2 pi i x_sigma(0)) and those of order 2 to exp(2 pi i x_tau(0)) (module docstring); characters
    q^(h - 1/3) sum_j series[j] q^j.  The existence of the subgroup is not tested here."""
    if order(x_sigma) != 3 or order(x_tau) != 2:
        raise ValueError("x_sigma must have order 3 and x_tau order 2")
    n = n_terms + 2
    Z, Zs, Zt = vacuum_series(n), twining_series(x_sigma, n), twining_series(x_tau, n)
    mods = []
    for lab, ser, div in (("1,triv", [a + 3 * t + 2 * s for a, s, t in zip(Z, Zs, Zt)], 6),
                          ("1,sign", [a - 3 * t + 2 * s for a, s, t in zip(Z, Zs, Zt)], 6),
                          ("1,std", [a - s for a, s in zip(Z, Zs)], 3)):
        if any(v % div for v in ser):
            raise ArithmeticError("the S_3 projections are not integral")
        j, ser = leading([v // div for v in ser], n_terms)
        mods.append((F(j), ser, lab))
    for name, x, size in (("sigma", x_sigma, 3), ("tau", x_tau, 2)):
        classes = twisted_classes(x, n_terms)
        if len(classes) != size:
            raise ArithmeticError(f"the {name}-twisted module does not have {size} classes of L_0 modulo 1")
        for res, (h, ser) in sorted(classes.items()):
            mods.append((h, ser, f"{name},{res}"))
    return mods
