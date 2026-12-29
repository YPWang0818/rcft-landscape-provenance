"""The data of the paper: candidate character vectors and modular data.

    candidates()            -> the 596 candidates (data/candidates.json; numbered 1..596 as in the paper), `candidate(n)` one of them
    removed()               -> the 17 vectors without a number (the twelve that stage B excludes, five that stage A excludes)
    datum(atlas_id)         -> spins and fusion rules of a modular datum (data/modular_data.json); all_data() all of them
    all_data_rank12()       -> the 614 data of rank <= 12 with positive quantum dimensions (data/modular_data_rank12.json; the 542
                               of the paper have in_paper = True); datum_rank12(atlas_id) one of them
    global_dimension_hits(target, prec) -> the data of all_data_rank12() whose D^2 = sum d_i^2 (a ball) overlaps a target ball
    fusion_tensor(d)        -> N[i][j][k]
    conjugation(d)          -> the permutation i -> i*
    quantum_dimensions(d, prec), modular_S(d, prec) -> balls of python-flint at `prec` bits

S is not stored: the quantum dimensions are the Perron-Frobenius eigenvector of the fusion matrices (all positive for the data of
the paper) and S_ab = D^-1 sum_c N_{a* b}^c theta_c d_c / (theta_a theta_b), theta_a = exp(2 pi i h_a), D = sqrt(sum d_a^2).
"""
import functools
import json
import os
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.lru_cache(maxsize=None)
def _load(name):
    with open(os.path.join(ROOT, "data", name)) as f:
        return json.load(f)


def candidates():
    return _load("candidates.json")["candidates"]


def dropped():
    """The vectors that the gluing test of stage A drops (data/stage_a/dropped.json); they are not candidates."""
    return _load(os.path.join("stage_a", "dropped.json"))["vectors"]


def candidate(index):
    """The candidate with this number (1..596, the numbers of the paper).  A string "<Atlas identifier>/<a>" names a vector
    without a number: one that stage A drops (`dropped`), or one of the 17 of `removed()` (the twelve that the tests of stage
    B exclude and five that stage A excludes by the weight-one structure); it is returned in the same layout, with the string
    as its "index"."""
    if isinstance(index, str):
        found = [v for v in dropped() if v["key"] == index] + [v for v in removed() if v["key"] == index]
        if len(found) != 1:
            raise KeyError(f"no vector is named {index}")
        return {**found[0], "index": index}
    c = _by_index().get(index)
    if c is None:
        raise KeyError(f"no candidate has the number {index} (the numbers run from 1 to 596)")
    return c


def label(index):
    """How a printout names a candidate or a vector without a number: "No. 196", "vector B09-00082/3,4"."""
    return f"No. {index}" if isinstance(index, int) else f"vector {index}"


def removed():
    """The 17 vectors that pass stage A's enumeration but are not candidates, named by key "<Atlas identifier>/<a>": the
    twelve that the tests from the currents of stage B exclude ("removed": "stage B: the tests from the currents"; also
    excluded by the hand arguments of voaclass.exclusions) and five that stage A excludes by the weight-one structure.
    Layout of `candidates()`, with "key" and "removed"."""
    return _load("candidates.json").get("removed", [])


@functools.lru_cache(maxsize=None)
def _by_index():
    """number -> candidate."""
    return {c["index"]: c for c in candidates()}


def all_data():
    """Every modular datum of data/modular_data.json (a list of dicts)."""
    return _load("modular_data.json")["data"]


def datum(atlas_id):
    for d in all_data():
        if d["atlas_id"] == atlas_id:
            return d
    raise KeyError(atlas_id)


def all_data_rank12():
    """Every modular datum of rank <= 12 with positive quantum dimensions (data/modular_data_rank12.json, a list of dicts with the
    fields of all_data() plus in_paper and global_dimension_squared)."""
    return _load("modular_data_rank12.json")["data"]


def datum_rank12(atlas_id):
    for d in all_data_rank12():
        if d["atlas_id"] == atlas_id:
            return d
    raise KeyError(atlas_id)


def global_dimension_hits(target, prec=256):
    """[(datum, D^2)] for the data of rank <= 12 with positive quantum dimensions whose global dimension D^2 = sum d_i^2
    (quantum dimensions as balls, quantum_dimensions) overlaps the ball `target`."""
    from flint import arb
    out = []
    for d in all_data_rank12():
        D2 = sum((x * x for x in quantum_dimensions(d, prec)), arb(0))
        if D2.overlaps(target):
            out.append((d, D2))
    return out


def fusion_tensor(d):
    r = d["rank"]
    N = [[[0] * r for _ in range(r)] for _ in range(r)]
    for i, j, k, n in d["fusion"]:
        N[i][j][k] = N[j][i][k] = n
    return N


def conjugation(d):
    N = fusion_tensor(d)
    r = d["rank"]
    conj = [next(j for j in range(r) if N[i][j][0]) for i in range(r)]
    assert sorted(conj) == list(range(r))
    return conj


def quantum_dimensions(d, prec=256):
    """The Perron-Frobenius eigenvector (d_0 = 1) of the fusion matrices, as balls that contain it: Newton iteration on
    (M - lam) v = 0, M = sum_a N_a, in midpoint arithmetic, then one Krawczyk step, which proves that the returned box contains
    exactly one solution."""
    from flint import arb, arb_mat, ctx
    old = ctx.prec
    ctx.prec = prec + 64
    try:
        N = fusion_tensor(d)
        r = d["rank"]
        M = arb_mat(r, r, [sum(N[a][i][j] for a in range(r)) for i in range(r) for j in range(r)])

        def residual(x):                                  # x = (v_1 .. v_{r-1}, lam), v_0 = 1
            v = arb_mat(r, 1, [arb(1)] + [x[j, 0] for j in range(r - 1)])
            return M * v - v * x[r - 1, 0]

        def jacobian(x):
            J = arb_mat(r, r)
            for i in range(r):
                for j in range(1, r):
                    J[i, j - 1] = M[i, j] - (x[r - 1, 0] if i == j else 0)
                J[i, r - 1] = -(x[i - 1, 0] if i else arb(1))
            return J

        v0 = [arb(t) for t in d["dimensions"]]
        lam0 = sum((M[0, j] * v0[j] for j in range(r)), arb(0))
        x = arb_mat(r, 1, v0[1:] + [lam0])
        steps = 4
        while 30 * 2 ** steps < prec + 64:
            steps += 1
        for _ in range(steps):
            x = arb_mat(r, 1, [x[i, 0].mid() for i in range(r)])
            x = x - jacobian(x).solve(residual(x))
        m = arb_mat(r, 1, [x[i, 0].mid() for i in range(r)])
        Y = jacobian(m).inv()
        Y = arb_mat(r, r, [Y[i, j].mid() for i in range(r) for j in range(r)])
        eps = arb(2) ** (-(prec + 24))
        box = arb_mat(r, 1, [m[i, 0] + arb(0, 1) * eps for i in range(r)])            # m +- eps
        one = arb_mat(r, r, [int(i == j) for i in range(r) for j in range(r)])
        K = m - Y * residual(m) + (one - Y * jacobian(box)) * (box - m)
        if not all(box[i, 0].contains(K[i, 0]) for i in range(r)):
            raise ArithmeticError("the Krawczyk step does not contract: raise the precision")
        return [arb(1)] + [K[j, 0] for j in range(r - 1)]
    finally:
        ctx.prec = old


def modular_S(d, prec=256):
    """S (list of rows of acb) from the balancing equation."""
    from flint import acb, arb, ctx
    old = ctx.prec
    ctx.prec = prec + 64
    try:
        N = fusion_tensor(d)
        r = d["rank"]
        conj = conjugation(d)
        dim = quantum_dimensions(d, prec)
        D = sum(x * x for x in dim).sqrt()
        h = [Fraction(x) for x in d["spins"]]
        theta = [acb.exp_pi_i(acb(2 * x.numerator) / x.denominator) for x in h]
        S = [[sum((N[conj[a]][b][c] * theta[c] * dim[c] for c in range(r) if N[conj[a]][b][c]), acb(0))
              / (theta[a] * theta[b] * D) for b in range(r)] for a in range(r)]
        return S
    finally:
        ctx.prec = old
