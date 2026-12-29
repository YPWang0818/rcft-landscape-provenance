"""Named standard vertex operator algebras (the kind "catalogue").

    model(name) -> (block keys, generators)

Every name stands for a simple-current extension Ex_H(A) of a product A of blocks (voaclass.standard.extension), with H
trivial for most names.  The names that occur in the specifications, and what they mean:

    SU(N)_k, Sp(2n)_k, (G2)_k, (F4)_k, (E6)_k, (E7)_k, (E8)_k
                            the simple affine vertex operator algebra of the simply connected group at level k:
                            A_{N-1,k}, C_{n,k}, G_{2,k}, ...
    SO(n)_k, n >= 5         the affine vertex operator algebra of so(n): B_{(n-1)/2,k} for odd n, D_{n/2,k} for even
                            n >= 8, A_{3,k} for n = 6 (the name refers to the Lie algebra: the spinor modules belong
                            to it)
    M(p,p')                 the Virasoro minimal model of central charge 1 - 6 (p - p')^2 / (p p')
    U(1)_2N                 the lattice vertex operator algebra of sqrt(2N) Z (2N simple modules)
    Lattice[[a,b],[b,c]]    the lattice vertex operator algebra of the even lattice with this Gram matrix
    Potts(W3)               L(4/5, 0) + L(4/5, 3), the W_3 algebra of central charge 4/5
    SU(2)_k D               the extension of A_{1,k} by its simple current of highest weight k, of weight k/4
                            (4 | k; "type D" in the A-D-E classification)
    SU(3)_6/Z_3             the extension of A_{2,6} by its simple currents of weight 2
    [X x Y]/Z_2             the extension of X (x) Y by the simple current (J_X, J_Y) of order 2 and weight 2 (in one
                            case 3), where J = the module of highest weight k for SU(2)_k, the vector module for
                            SO(n)_1 (weight 1/2), the module of highest weight omega_2 for SU(4)_1 (weight 1/2) and
                            of highest weight omega_3 for Sp(6)_1 (weight 3/4).  In these names SO(2)_1 is U(1)_4,
                            SO(3)_1 is SU(2)_2 and SO(4)_1 is SU(2)_1 x SU(2)_1 (the even parts of n free fermions).
    calE_k                  the extension of SO(2k)_1 (x) M(5,4) by (vector, (3,1)) of weight 1/2 + 3/2

The table is closed: an unknown name raises KeyError.
"""
import re

_SIMPLE = (
    (re.compile(r"^SU\((\d+)\)_(\d+)$"), lambda N, k: f"A{int(N) - 1},{k}"),
    (re.compile(r"^Sp\((\d+)\)_(\d+)$"), lambda N, k: f"C{int(N) // 2},{k}"),
    (re.compile(r"^\((G2|F4|E6|E7|E8)\)_(\d+)$"), lambda X, k: f"{X},{k}"),
    (re.compile(r"^M\((\d+),(\d+)\)$"), lambda p, q: f"M({p},{q})"),
    (re.compile(r"^U\(1\)_(\d+)$"), lambda N: f"U1({N})"),
)
_SO = re.compile(r"^SO\((\d+)\)_(\d+)$")
_D_TYPE = re.compile(r"^SU\(2\)_(\d+) D$")
_Z2 = re.compile(r"^\[(.+) x (.+)\]/Z_2$")
_CAL_E = re.compile(r"^calE_(\d+)$")
_LATTICE = re.compile(r"^Lattice(\[.*\])$")


def _so(n, k=1):
    """(block keys, the vector module as a label per block) of the affine vertex operator algebra of so(n) at level k,
    n >= 2 at level 1 and n >= 5 at higher levels."""
    if n >= 5:
        if n % 2:
            r = (n - 1) // 2
            return [f"B{r},{k}"], [[k] + [0] * (r - 1)]      # k omega_1 (omega_1 is the vector module, also for B_2)
        if n == 6:
            return [f"A3,{k}"], [[0, k, 0]]
        r = n // 2
        return [f"D{r},{k}"], [[k] + [0] * (r - 1)]
    if k != 1:
        raise KeyError(f"SO({n})_{k}")
    if n == 2:
        return ["U1(4)"], [2]
    if n == 3:
        return ["A1,2"], [[2]]
    if n == 4:
        return ["A1,1", "A1,1"], [[1], [1]]
    raise KeyError(f"SO({n})_{k}")


def _leaf(name):
    """(block keys, the simple current used in the names [X x Y]/Z_2 or None) of a name without extension."""
    for rx, key in _SIMPLE:
        m = rx.match(name)
        if m:
            k = key(*m.groups())
            current = None
            if k.startswith("A1,"):
                current = [[int(k[3:])]]
            elif k == "A3,1":
                current = [[0, 1, 0]]
            elif k == "C3,1":
                current = [[0, 0, 1]]
            return [k], current
    m = _SO.match(name)
    if m:
        return _so(int(m.group(1)), int(m.group(2)))
    raise KeyError(name)


def model(name):
    """(block keys, generators) of a named vertex operator algebra: the simple-current extension, by the listed
    generators, of the product of the blocks (no generator: the product itself).  KeyError for an unknown name."""
    if name == "Potts(W3)":
        return ["Potts3"], []
    if name == "SU(3)_6/Z_3":
        return ["A2,6"], [[[6, 0]]]
    m = _LATTICE.match(name)
    if m:
        return ["Lattice" + m.group(1).replace(" ", "")], []
    m = _D_TYPE.match(name)
    if m:
        k = int(m.group(1))
        if k % 4:
            raise KeyError(name)
        return [f"A1,{k}"], [[[k]]]
    m = _CAL_E.match(name)
    if m:
        keys, vector = _so(2 * int(m.group(1)))
        return keys + ["M(5,4)"], [vector + [[3, 1]]]
    m = _Z2.match(name)
    if m:
        ka, ja = _leaf(m.group(1))
        kb, jb = _leaf(m.group(2))
        if ja is None or jb is None:
            raise KeyError(name)
        return ka + kb, [ja + jb]
    return _leaf(name)[0], []
