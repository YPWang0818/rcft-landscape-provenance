"""
No. 341, "Nilpotency, point by point", step (1): the fibre functionals of the relations R_a, R_b, R_c of weight 12, modulo a prime p.

Let eta be a point of the C_2-algebra of U_V with eta(omega_B) = 1, eta(W) = a', eta(Q) = b' (a' = -22725/244, b' = 516425625/7442).  On a
module M it factors through the fibre
    Fib(M) = M / sum of  g_(-k) M (g = T, W, Q, k >= 2),  T_(0) M,  (T_(-1) - 1) M,  (W_(-1) - a') M,  (Q_(-1) - b') M,  G'_(-k) M, Psi_(-k) M (k >= 1),
the last two from the part of the other parity.  Computed at p, on the levels <= L with every relation all of whose terms are in range:
  - dim Fib, even and odd part, of F_10 and F_{27/5}, and dim Fib(B_0') (relations of B_0' only, weights <= 13), with the normalised functionals
    (value 1 on the top; the top is not in the relations);
  - the values V, N, M (alpha, beta, gamma of the paper) at weight n = 11, 12, 13 for the pairs (b1, b2) = (0,0), (1,1): the pairing
        sum_{u, u'} theta^{(b1,b2)}(u) H^{-1}(u, u') fib(u')
    over the weight n of B_0', F_10 (level n - 10), F_{27/5} (level n - 6), theta^{(b1,b2)} the Frenkel-Zhu functional between the tops
    G'_{-1/2}^{b1} b, G'_{-1/2}^{b2} b of L(27/5), theta^{(0,0)} = 1 on the top.

Direction.  Fib over Q(lambda) is at most the truncated one, and the dimension of the truncated one is at most its dimension modulo p.  When
the latter is 1 with the top non-zero, a non-zero fibre functional over Q(lambda) has a p-integral multiple with value 1 on the top, and it
reduces to the one found modulo p.  If the rational fibre of F_10 or F_{27/5} is zero, eta vanishes on that module: the cases beta = 0 or
gamma = 0, excluded by the corner determinants of c341.check_E1.  Every step of the contradiction is `a p-integral number is non-zero modulo p`; one prime
suffices.  No random choice is made.  The rational numbers of the record (`exact`) are reconstructed by the Chinese remainder theorem;
they are a consistency check between the primes and are not used in the argument.

    compute(primes) -> record of the shape of nilpotency.json["E1"];  check(record);  python -m voaclass.exotic.c341_fibres [--primes ...] [--out FILE]
"""
import time
from fractions import Fraction as F

import numpy as np

from . import c341_fz as fz
from .c341_fz import EVEN, GP, H2, PSI, T, red

PRIMES = [1400299, 1400941, 1401263, 1401409, 1401443, 1401683, 1401739, 1401767, 1402081, 1402127, 1402231]
A_W, B_Q = F(-22725, 244), F(516425625, 7442)                 # the leading coefficients of o(W), o(Q) on the Fock tops
YB = F(27, 5)
WEIGHTS = (11, 12, 13)
LEVELS = {"N": (F(10), 10, 8), "M": (YB, 6, 10)}               # channel -> (top weight, weight of its top in M x M, truncation of the functionals)
LFIB = 9                                                      # truncation of the fibres
FIBRES = {"N": {"even": 1, "odd": 0}, "M": {"even": 1, "odd": 0}}


def _line(sp_rows, n, top, p):
    """(dimension of the quotient of F_p^n by the rows, the functional with value 1 at the coordinate `top` when that is a line)."""
    K = fz.nullspace(np.vstack(sp_rows), p)
    if len(K) != 1:
        return len(K), None
    if K[0, top] == 0:
        raise ArithmeticError("the top lies in the relations")
    return 1, K[0] * pow(int(K[0, top]), -1, p) % p


def module_fibre(M, L, parity):
    """The fibre of the even (0) or odd (1) part of a Fock module on the doubled levels <= 2L (+1 for the odd part)."""
    p, vals = M.p, {0: 1, 1: red(A_W, M.p), 2: red(B_Q, M.p)}
    top = 2 * L + parity
    levels = list(range(parity, top + 1, 2))
    off, n = {}, 0
    for s2 in levels:
        off[s2] = n
        n += M.dim(s2)
    rows = []

    def put(g, k, s2, val=None):
        t = s2 + H2[g] - 2 * (k + 1)
        if t > top:
            return False
        R = np.zeros((M.dim(s2), n), dtype=np.int64)
        R[:, off[t]:off[t] + M.dim(t)] = M.mode(g, k, s2)
        if val is not None:
            R[np.arange(len(R)), off[s2] + np.arange(len(R))] -= val
        rows.append(R % p)
        return True
    for s2 in levels:
        for i, (g, _) in enumerate(EVEN):
            put(g, -1, s2, vals[i])
            k = 2
            while put(g, -k, s2):
                k += 1
        put(T, 0, s2)
    for s2 in range(1 - parity, top + 1, 2):
        for g in (GP, PSI):
            k = 1
            while put(g, -k, s2):
                k += 1
    dim, ell = _line(rows, n, 0, p)
    return dim, (None if ell is None else {s2: ell[off[s2]:off[s2] + M.dim(s2)] for s2 in levels})


def vacuum_fibre(V, N):
    """The fibre of B_0' (relations of B_0' alone) on the weights <= N, in the bases of V."""
    p, F0, vals = V.p, V.F, (1, red(A_W, V.p), red(B_Q, V.p))
    off, n = {}, 0
    for w in range(N + 1):
        off[w] = n
        n += len(V.B[w])
    rows = []
    for w in range(N + 1):
        d = len(V.B[w])
        for i, (g, h) in enumerate(EVEN):
            for k in range(1, N):
                t = w + h + k - 1
                if t > N or not d:
                    break
                R = np.zeros((d, n), dtype=np.int64)
                R[:, off[t]:off[t] + len(V.B[t])] = V.coords(V.B[w] @ F0.mode(g, -k, 2 * w) % p, t)
                if k == 1:
                    R[np.arange(d), off[w] + np.arange(d)] -= vals[i]
                rows.append(R % p)
        if d and w < N:
            R = np.zeros((d, n), dtype=np.int64)
            R[:, off[w + 1]:off[w + 1] + len(V.B[w + 1])] = V.coords(V.B[w] @ F0.mode(T, 0, 2 * w) % p, w + 1)
            rows.append(R)
    dim, ell = _line(rows, n, 0, p)
    return dim, (None if ell is None else {w: ell[off[w]:off[w] + len(V.B[w])] for w in range(N + 1)})


def at_prime(p, root=0):
    """The values at one prime: {"p", "vals", "vac_fibre_dim", "fibres"} (vals with the keys of the record)."""
    vals, fib, eb = {}, {}, fz.curve(YB, p)
    for name, (x, shift, L) in LEVELS.items():
        lmax = max(WEIGHTS) - shift
        M = fz.Module(p, x, max(L, LFIB + 1), lmax, root)
        dims = {}
        dims["even"], ell = module_fibre(M, LFIB, 0)
        dims["odd"], _ = module_fibre(M, LFIB, 1)
        fib[name] = dims
        if dims != FIBRES[name]:
            raise ArithmeticError(f"the fibres of F_{x} modulo {p} have dimensions {dims}")
        C = fz.Channel(M, L)
        th = C.functional(eb, eb)
        f = {2 * l: C.level(th, 2 * l) for l in range(L + 1)}                    # noqa: E741
        if name == "M":
            kappa, lam = fz.kappa_odd(M), M.lam
        else:
            kappa = red(F(45, 4) * YB * (5 * YB + 2), p)
        for n in WEIGHTS:
            l = n - shift                                                        # noqa: E741
            vals[str((name, n, 0, 0))] = fz.pair(f[2 * l], M.H[l], ell[2 * l], p)
            vals[str((name, n, 1, 1))] = fz.pair(fz.odd_tops(M, f, l, kappa), M.H[l], ell[2 * l], p)
    V = fz.Vacuum(p, max(WEIGHTS))
    dim, ell = vacuum_fibre(V, max(WEIGHTS))
    if dim != 1:
        raise ArithmeticError(f"the fibre of B_0' modulo {p} has dimension {dim}")
    f = fz.vacuum_functional(V, lam, max(WEIGHTS) + 3)
    for n in WEIGHTS:
        vals[str(("V", n, 0, 0))] = [fz.pair(V.B[n] @ f[2 * n] % p, V.G[n], ell[n], p)]
        vals[str(("V", n, 1, 1))] = [fz.pair(V.B[n] @ fz.odd_tops(V.F, f, n, kappa) % p, V.G[n], ell[n], p)]
    return {"p": p, "vals": vals, "vac_fibre_dim": dim, "fibres": fib}


def _derived(v, p):
    """The numbers of the record's `exact` part modulo p, from the values at p."""
    from .c341 import CROSSING_VALUES
    g = {k: (x[0] if isinstance(x, list) else x) for k, x in v.items()}
    a, b, c = (g[str((k, 12, 0, 0))] for k in "VNM")
    ao, bo, co = (g[str((k, 12, 1, 1))] for k in "VNM")
    i = pow((c * bo - b * co) % p, -1, p)
    return {"a": a, "b": b, "c": c, "bo/ao": bo * pow(ao, -1, p) % p, "co/ao": co * pow(ao, -1, p) % p,
            "M": (a * bo - b * ao) * i % p, "kappa_prime": (a * co - c * ao) * i % p, "tau6": red(F(CROSSING_VALUES["tau6"]), p)}


def reconstruct(primes):
    """The rational numbers reducing to the derived values at every prime (Chinese remainder theorem and rational reconstruction), accepted when
    numerator x denominator is below 10^-12 of the modulus; None when the primes do not suffice."""
    import flint
    out = {}
    der = {p: _derived(r["vals"], p) for p, r in primes.items()}
    for key in ("a", "b", "c", "bo/ao", "co/ao", "M", "kappa_prime", "tau6"):
        x, m = 0, 1
        for p, d in der.items():
            x, m = x + m * ((d[key] - x) * pow(m, -1, p) % p), m * p
        bound = int(flint.fmpz(m // 2).isqrt())
        r0, r1, s0, s1 = m, x, 0, 1
        while r1 > bound:
            q = r0 // r1
            r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
        if s1 == 0 or abs(r1 * s1) * 10 ** 12 > m:
            return None
        out[key] = str(F(r1, s1))
    return out


def compute(primes=PRIMES, log=None):
    t0, res = time.time(), {}
    for p in primes:
        res[p] = at_prime(p)
        if log:
            log(f"[{time.time() - t0:6.1f}s] p = {p}: {res[p]['vals']}")
    ex = reconstruct(res)
    return {"source": "computed", "exact": None if ex is None else {"primes": list(primes), **ex},
            "primes": {f"p{p}": r for p, r in res.items()}, "seconds": round(time.time() - t0, 1)}


def check(r, full=True):
    """The shape and the dimensions of the record, then the contradiction modulo every prime (c341.check_E1).  full: all eleven primes."""
    from .c341 import check_E1
    keys = {str((k, n, i, i)) for k in "VNM" for n in WEIGHTS for i in (0, 1)}
    ps = [int(v["p"]) for v in r["primes"].values()]
    assert ps and len(set(ps)) == len(ps) and all(k == f"p{p}" for k, p in zip(r["primes"], ps))
    if full:
        assert sorted(ps) == sorted(PRIMES), "not all primes"
    import flint
    for v in r["primes"].values():
        p = v["p"]
        assert flint.fmpz(p).is_prime() and 10 ** 6 < p < fz.PMAX
        assert set(v["vals"]) == keys and v["vac_fibre_dim"] == 1 and v["fibres"] == FIBRES
        assert all(0 <= (x[0] if isinstance(x, list) else x) < p for x in v["vals"].values())
    from .c341 import CROSSING_VALUES
    assert r["exact"] and F(r["exact"].get("tau6", CROSSING_VALUES["tau6"])) == F(CROSSING_VALUES["tau6"]), "the rational numbers are missing (too few primes: pass a record with `exact`)"
    out = check_E1(r)
    assert out["primes_contradiction"] == len(ps), out
    return out


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="No. 341: the fibre functionals of weight 12 modulo primes")
    ap.add_argument("--primes", type=int, nargs="*", default=PRIMES)
    ap.add_argument("--out")
    a = ap.parse_args()
    rec = compute(a.primes, log=print)
    if rec["exact"]:
        print(check(rec, full=set(a.primes) == set(PRIMES)))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rec, fh, indent=1)
