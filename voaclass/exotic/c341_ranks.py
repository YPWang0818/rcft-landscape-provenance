"""
No. 341: the upper bounds of Lemma "ex341-ranks" of the paper, by a deterministic argument.

C_n lies in the kernel of S = (T_(1) - n) + X_(1) on the xi-neutral states of V_{D4'+D4''} of weight n, X = omega_{D4''} - omega_{G2}
(`inclusion`: X_(k) J = 0 for k >= 0 and the currents J of g2, exactly), and C_n with L_0^A = a in ker S and the kernel of
(omega_A)_(1) - a; the same for the modules C_a.  Let B be the reduced basis of the kernel of X_(1) modulo a prime ideal of degree one of
K = Q(sqrt5, i), unit on the rows `piv`, and M_x = (x_(1) B)[piv] for x = T, omega_A.  Then, by Lemma ex-modp(b),

    dim C_n <= null(M_T - n),      dim (C_n and L_0^A = a) <= null((M_T - n) + t (M_A - a))      for every t,

and a nullity is bounded above by n - l, l the linear complexity of a sequence (voaclass.exotic.ranks): true for every choice of t and of
the seed.  Nothing about the choices has to be assumed; a bad choice only gives a weaker bound.

    bounds(sector, level, prime, ...)        {"dim": bound, "kerLA": bound}
    python -m voaclass.exotic.c341_ranks [weights 4 5 6 | sectors] [--threads N] [--scratch DIR] [--out FILE]
Weights 4, 5 and the sectors take a few minutes; weight 6 (190208 states, 50675 after the restriction) about an hour per bound on 3 cores.
"""
import hashlib
import json
import os
import sys
import time
from fractions import Fraction as F

import flint
import numpy as np
import scipy.sparse as sps

from . import c341_alg as alg
from . import chunked, modp, ranks

PRIME_BITS = 24
# the bounds of the lemma; they are attained (lower bounds: exact vectors and Lemma ex341-B0), so a smaller value is an error too
EXPECTED = {("0", 4): (7, 3), ("0", 5): (9, 3), ("0", 6): (25, 7), ("v", 3): (4, None), ("s", 3): (4, None), ("c", 3): (4, None)}
# (states, dimension of the kernel of X_(1)): the second is that of the xi-neutral part of L_{D4'}(lambda) (x) L_{G2}(1) (Weyl-Kac)
SIZES = {("0", 4): (9924, 3477), ("0", 5): (46368, 14038), ("0", 6): (190208, 50675),
         ("v", 3): (4248, 1616), ("s", 3): (4248, 1616), ("c", 3): (4248, 1616)}


def inclusion():
    """X_(k) J = 0 (k = 0, 1, 2) for the 14 currents J that generate L_{G2}(1), and xi_(k) X = 0: exact over Q."""
    T, omA, X, xi, omG, g2, _ = alg.vectors()
    A = alg.algebra()
    return (len(g2) == 14 and all(A.prod(X, k, J).iszero() for J in g2 for k in range(3))
            and all(A.prod(xi, k, x).iszero() for x in (X, T, omA) for k in range(3)))


def kernel_basis(M, p):
    """(B, piv): the reduced basis (n x d, CSC, identity on the rows piv) of the kernel of the sparse matrix M modulo p, component by
    component of the graph of M (dense elimination)."""
    from scipy.sparse.csgraph import connected_components
    n = M.shape[0]
    M = M.tocsr()
    count, lab = connected_components(M, directed=True, connection="weak")
    order = np.argsort(lab, kind="stable")
    ends = np.searchsorted(lab[order], np.arange(count + 1))
    R, C, V, piv, largest = [], [], [], [], 0
    for c in range(count):
        idx = order[ends[c]:ends[c + 1]]
        m = len(idx)
        largest = max(largest, m)
        blk = M[idx][:, idx].toarray() % p
        if not blk.any():
            R += idx.tolist()
            C += range(len(piv), len(piv) + m)
            V += [1] * m
            piv += idx.tolist()
            continue
        E, pc = modp.rref(np.ascontiguousarray(blk.astype(np.uint64)), p)
        pc = [int(x) for x in pc]
        free = [j for j in range(m) if j not in set(pc)]
        for j in free:                                    # x_j = 1, x_(pc i) = - E[i, j]
            R.append(int(idx[j]))
            C.append(len(piv))
            V.append(1)
            for i, q in enumerate(pc):
                e = int(E[i, j]) % p
                if e:
                    R.append(int(idx[q]))
                    C.append(len(piv))
                    V.append(p - e)
            piv.append(int(idx[j]))
    B = sps.csc_matrix((np.array(V, dtype=np.int64), (R, C)), shape=(n, len(piv)))
    res = M @ B
    if len(res.data) and (res.data % p).any():
        raise ArithmeticError("not a kernel basis")
    piv = np.array(piv, dtype=np.int64)
    if (B.tocsr()[piv] != sps.identity(len(piv), dtype=np.int64, format="csr")).nnz:
        raise ArithmeticError("the basis is not reduced")
    return B, piv, {"components": int(count), "largest": largest}


def _reduce(x, ideal, p):
    keys = list(x.co)
    return keys, [alg.FIELD.reduce(x.coeff(k), ideal, p) for k in keys]


def _operator(S, x, lev, ideal, p, B=None, piv=None, log=None):
    """x_(1) on the block (lev, charge 0) modulo the ideal; with B: its product with B, restricted to the rows piv."""
    keys, coef = _reduce(x, ideal, p)
    n = S.size(lev, (0,))
    if B is None:
        parts = [(c0, M) for c0, _, M in chunked.chunks(S, keys, coef, 1, 2, (0,), lev, (0,), p)]
        acc = sps.csr_matrix((n, n), dtype=np.int64)
        for c0, M in parts:
            M = M.tocoo()
            acc = acc + sps.csr_matrix((M.data, (M.row, M.col + c0)), shape=(n, n))
        return acc
    Br, d = B.tocsr(), len(piv)
    acc, pend, size, t0 = sps.csr_matrix((d, d), dtype=np.int64), [], 0, time.time()
    if d and int(np.diff(B.tocsc().indptr).max()) >= 1 << 15:
        raise OverflowError("a column of B is too long for the accumulation")

    def flush(acc, pend):
        for Q in pend:
            acc = acc + Q
        acc.data %= p
        acc.eliminate_zeros()
        return acc
    for c0, c1, M in chunked.chunks(S, keys, coef, 1, 2, (0,), lev, (0,), p):
        Q = M[piv] @ Br[c0:c1]                            # products below 2^48; terms of a sum <= entries of a column of B < 2^15
        Q.data %= p
        pend.append(Q)
        size += Q.nnz
        if size > 60_000_000:
            acc, pend, size = flush(acc, pend), [], 0
            if log:
                log(f"columns to {c1} of {n}, nnz {acc.nnz}, {time.time() - t0:.0f} s")
    return flush(acc, pend)


def matrices(sector, lev, p, log=None):
    con = alg.load()
    ideal = alg.FIELD.ideals(p)[0]
    T, omA, X, *_ = alg.vectors()
    shift = None if sector == "0" else [F(x) for x in con["shifts"][sector]] + [F(0)] * 4
    S = alg.Sector(alg.gram(), forms=[[F(x) for x in con["xi"]]], shift=shift, lmax=lev, modulus=0)
    if S.top != (F(0) if sector == "0" else F(1, 2)):
        raise ArithmeticError("the lowest weight of the sector")
    B, piv, info = kernel_basis(_operator(S, X, lev, ideal, p), p)
    if log:
        log(f"sector {sector}, level {lev}: {B.shape[0]} states, {len(piv)} in ker X_(1)")
    info.update(states=int(B.shape[0]), restricted=len(piv), ideal=[int(x) for x in ideal])
    return S.top + lev, _operator(S, T, lev, ideal, p, B, piv, log), _operator(S, omA, lev, ideal, p, B, piv, log), info


def systems(sector, lev, prime=0, seed=1, scratch=None, log=None):
    """(p, store, info, A0, t, A1): A0 = M_T - n and, for the neutral sector, A1 = A0 + t M_A (None for the others)."""
    p = modp.primes(prime + 1, bits=PRIME_BITS, condition=alg.FIELD.split)[prime]
    if p >= 1 << PRIME_BITS or p < 11:
        raise ValueError("the prime")
    tag = f"{sector}_{lev}_{p}"
    store = scratch and os.path.join(scratch, tag)
    with open(os.path.join(alg.DATA, "construction.json"), "rb") as f:
        source = hashlib.sha256(f.read()).hexdigest()
    info = None
    if store and os.path.exists(store + "_info.json"):
        with open(store + "_info.json") as f:
            info = json.load(f)
    if info is not None and info.get("construction_sha256") == source:
        MT, MA, wt = sps.load_npz(store + "_T.npz"), sps.load_npz(store + "_A.npz"), F(info["weight"])
    else:
        wt, MT, MA, info = matrices(sector, lev, p, log)
        info.update(weight=str(wt), construction_sha256=source)
        if store:
            sps.save_npz(store + "_T.npz", MT)
            sps.save_npz(store + "_A.npz", MA)
            with open(store + "_info.json", "w") as f:
                json.dump(info, f)
    lam = wt.numerator * pow(wt.denominator, -1, p) % p
    n = MT.shape[0]
    one = sps.identity(n, dtype=np.int64, format="csr")
    A0 = (MT + (p - lam) * one).tocsr()
    A0.data %= p
    A0.eliminate_zeros()
    if sector != "0":
        return p, store, info, A0, None, None
    t = int(np.random.default_rng(seed + 1000).integers(2, p))
    A1 = (A0 + t * MA).tocsr()                            # t * MA below 2^48
    A1.data %= p
    A1.eliminate_zeros()
    return p, store, info, A0, t, A1


def bounds(sector, lev, prime=0, seed=1, threads=1, scratch=None, log=None, remote=None):
    """The bounds of one block; remote = "export" writes the input files of c-src/ranks/terms_main.c to `scratch` and returns None,
    "import" reads its output files there."""
    t0 = time.time()
    p, store, info, A0, t, A1 = systems(sector, lev, prime, seed, scratch, log)
    todo = [("dim", A0)] + ([("ker", A1)] if A1 is not None else [])
    if remote == "export":
        for k, A in todo:
            ranks.export_job(A, p, seed, f"{store}_{k}{seed}.in")
        return None
    got = {k: ranks.import_job(A, p, seed, f"{store}_{k}{seed}.out") if remote == "import" else
           ranks.bound(A, p, seed, threads, store and f"{store}_{k}{seed}.ckpt.npz", log) for k, A in todo}
    out = {"sector": sector, "p": p, **info, "dim": got["dim"]}
    if "ker" in got:
        out["kerLA"] = {"t": t, **got["ker"]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _valid(r, sector, lev):
    """One block of a record: the right block and sizes, a split prime with its ideal, and complete certificates."""
    p, n = r["p"], r["restricted"]
    want = EXPECTED[(sector, lev)]
    certs = [(r["dim"], want[0])] + ([(r["kerLA"], want[1])] if want[1] is not None else [])
    return ((r["states"], n) == SIZES[(sector, lev)] and p < 1 << PRIME_BITS and flint.fmpz(p).is_prime()
            and r["ideal"] in [[int(x) for x in q] for q in alg.FIELD.ideals(p)]
            and all(c["n"] == n and c["p"] == p and c["length"] == 2 * n + ranks.MARGIN and c["nullity_at_most"] == n - c["complexity"] == w
                    and len(c["matrix_and_seed_sha256"]) == len(c["sequence_sha256"]) == 64 for c, w in certs))


def record():
    with open(os.path.join(os.path.dirname(alg.DATA), "records", "341", "ranks.json")) as f:
        return json.load(f)


def check(rec, blocks=tuple(EXPECTED)):
    """Every bound of the lemma is in the record (one prime ideal is enough for each) and every block of it is valid."""
    name = lambda r: (r["sector"], int(F(r["weight"]) - (0 if r["sector"] == "0" else F(1, 2))))                # noqa: E731
    return bool(rec["inclusion"] and {name(r) for r in rec["blocks"]} >= set(blocks) and all(_valid(r, *name(r)) for r in rec["blocks"]))


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("blocks", nargs="*", default=["4", "5", "6", "v", "s", "c"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--prime", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scratch")
    ap.add_argument("--out")
    ap.add_argument("--remote", choices=["export", "import"])
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.0f} s] {s}", flush=True)                                      # noqa: E731
    rec = {"candidate": 341, "inclusion": inclusion(), "blocks": []}
    log(f"inclusion: {rec['inclusion']}")
    todo = [("0", int(b)) if b.isdigit() else (b, 3) for b in a.blocks]
    for sector, lev in todo:
        r = bounds(sector, lev, a.prime, a.seed, a.threads, a.scratch, log, a.remote)
        if r is None:
            continue
        rec["blocks"].append(r)
        log(f"sector {sector}, weight {r['weight']}: dim <= {r['dim']['nullity_at_most']}"
            + (f", with L_0^A = 0 <= {r['kerLA']['nullity_at_most']}" if "kerLA" in r else ""))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(rec, f, indent=1)
    if a.remote == "export":
        return 0
    ok = check(rec, todo)
    log(f"bounds of the lemma: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
