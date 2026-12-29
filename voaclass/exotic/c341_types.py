"""
No. 341, the paragraph "A = V": exact lowest lines of the six curve types among the twelve lowest types, so that the rational y over
their residues modulo p = 2096221 is known exactly.  Light (seconds to a minute, depending on the load).

All six curve types (y not a point p_1, p_2) are realised; the lowest-vector condition is automatic for h < 1/2 and checked for
(0, 32/35).  The module computations of Section "The modules" give the lowest types (label a, y) of the simple Neveu-Schwarz A-modules only as
residues of y modulo p, and over a simple residue at most one rational y.  For a type with an exact realisation, that y is the
realised one.  Here the realisation is in a module of the lattice vertex superalgebra V_{L} + V_{L + (lambda_v, 0)}, L = D4' + D4''
(it contains A = C + C_v):  N_b = V_{L + (0, lambda_b)} + V_{L + (lambda_v, lambda_b)}, b = v, s, c (a Neveu-Schwarz A-module, unitary; lambda_v is the coset of
D4' carrying C_v, the key "s" of construction.json).
The modes of A commute with L_0^lat - L_0^T (A lies in the commutant of the non-negative modes of omega_L - T), so a lowering mode of A
lowers the lattice weight and the T-weight by the same d in (1/2)Z_{>0}, and preserves the xi-charge.  For a vector x of the block
(lattice weight wt, charge q) with T_(1) x = h x, omega_A(1) x = a x, x is a lowest vector for A as soon as no block (wt - d, q) of N_b
has the T-eigenvalue h - d (h - d < 0 is impossible: L_0^T >= 0 on a unitary module).  Everything exact over K (restriction of scalars
to Q, flint ranks).

    verify() -> record;  check(record)
"""
import time
from fractions import Fraction as F

from . import c341_alg as alg

# the types: (label, y), the coset b of D4'' and a block (level in the coset (0, lambda_b), charge) holding the lowest line
# the D4'-coset of C_v (the sector in which (C_a)_{3/2} has L_0^A = 3/2: the key "s" of construction.json, stage sectors)
V_KEY = "s"
# the types: (label, y), the coset b of D4'' (a key of construction.json), the coset of N_b holding the line ("0": (0, lambda_b);
# "v": (lambda_v, lambda_b)), its level there and the xi-charge
TYPES = [
    {"type": ["0", "2/35"], "b": "0", "coset": "0", "level": 1, "charge": [-3]},
    {"type": ["0", "3/7"], "b": "0", "coset": "0", "level": 1, "charge": [-1]},
    {"type": ["0", "32/35"], "b": "v", "coset": "0", "level": 1, "charge": [2]},
    {"type": ["1/10", "1/35"], "b": "0", "coset": "v", "level": 1, "charge": [-4]},
    {"type": ["1/10", "4/35"], "b": "0", "coset": "v", "level": 0, "charge": [-1]},
    {"type": ["1/10", "9/35"], "b": "0", "coset": "v", "level": 0, "charge": [0]},
]


def _qrows(x, S, lev, w, lam):
    from .c341 import _qblock
    n = S.size(lev, w)
    return _qblock(alg.op_block(x, 1, S, lev, w), n, lam)


def kernel_dim(S, lev, w, conds):
    """dim over K of the common kernel of (x_(1) - lam) on a block (exact: restriction of scalars to Q)."""
    import flint
    n = S.size(lev, w)
    if not n:
        return 0
    rows = []
    for x, lam in conds:
        rows.extend(_qrows(x, S, lev, w, lam))
    if not rows:
        return n
    A = flint.fmpq_mat(len(rows), 4 * n, [flint.fmpq(z.numerator, z.denominator) for r in rows for z in r])
    return (4 * n - A.rank()) // 4


def _sectors(b, lmax):
    from .sector import Sector
    con = alg.load()
    xi_ = [F(x) for x in con["xi"]]
    sh = {k: [F(x) for x in v] for k, v in con["shifts"].items()}
    zero = [F(0)] * 4
    sh["0"] = zero
    return {"0": Sector(alg.gram(), forms=[xi_], shift=zero + sh[b], lmax=lmax),
            "v": Sector(alg.gram(), forms=[xi_], shift=sh[V_KEY] + sh[b], lmax=lmax)}


def check_type(t):
    T, omA = alg.vectors()[:2]
    a, y = F(t["type"][0]), F(t["type"][1])
    h = a + y
    secs = _sectors(t["b"], t["level"] + 1)
    w = tuple(F(x) for x in t["charge"])
    S0 = secs[t["coset"]]
    wt = S0.top + t["level"]
    out = {"type": t["type"], "b": t["b"], "coset": t["coset"], "charge": t["charge"], "lattice_weight": str(wt), "T_weight": str(h),
           "states": S0.size(t["level"], w), "dim_line": kernel_dim(S0, t["level"], w, [(T, h), (omA, a)]), "lower": []}
    d = F(1, 2)
    while h - d >= 0:
        for name, S in secs.items():
            lev = wt - d - S.top
            if lev.denominator != 1 or lev < 0 or not S.size(int(lev), w):
                continue
            k = kernel_dim(S, int(lev), w, [(T, h - d)])
            out["lower"].append({"coset": name, "lattice_weight": str(wt - d), "states": S.size(int(lev), w), "T_eigenvalue": str(h - d),
                                 "dim": k})
        d += F(1, 2)
    out["lowest"] = out["dim_line"] >= 1 and all(c["dim"] == 0 for c in out["lower"])
    return out


def verify():
    t0 = time.time()
    res = [check_type(t) for t in TYPES]
    return {"source": "computed", "types": res, "seconds": round(time.time() - t0, 1)}


def check(r):
    assert {tuple(t["type"]) for t in r["types"]} == {tuple(t["type"]) for t in TYPES}
    for t in r["types"]:
        assert t["dim_line"] >= 1 and t["lowest"], t
        assert all(c["dim"] == 0 for c in t["lower"]), t
    return True


if __name__ == "__main__":
    import json
    r = verify()
    print(json.dumps(r, indent=1))
    print("ok" if check(r) else "FAIL")
