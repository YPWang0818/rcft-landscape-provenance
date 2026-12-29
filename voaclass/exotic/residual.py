"""
Exact residuals (x_(m) - lambda) u = 0 of vectors u with coordinates in a multiquadratic field K (field.Field), for blocks too large
for exact arithmetic over K entry by entry (No. 341: C_5 has 46368 states, and the mode table of T_(1) has 4.5 * 10^7 entries).

The residual is made integral and determined by the Chinese remainder theorem, so the check is exact; it involves no prime ideal
and no rational reconstruction.  Write x = X / D_x (X integral coordinates in the power basis of K), the entries of the mode table
w = num / den, D_m = lcm den, W = num D_m / den (integers), u = U / D_u and lambda = l_n / l_d.  Then

    Y = l_d M U - l_n D_m D_x U,      M_ij = sum_{table entries (i, j, a)} W X_a   (integral coordinates, products in the power basis),

is an integral vector with Y = D_m D_x D_u l_d (x_(m) - lambda) u, so Y = 0 exactly when the residual vanishes.  Every coordinate
of Y is bounded by

    B = max_{i, t} ( l_d sum_{s, v: s xor v = t} |c_sv| sum_j A[i, j] |U_v[j]| + |l_n| D_m D_x |U_t[i]| ),
    A[i, j] = sum_{(i, j, a)} |W| max_s |X_{a,s}|,

(c_sv the structure constants of the power basis), computed in double precision as a sum of non-negative terms (relative error far
below 10^-6 for these sizes) and then doubled.  Y is computed modulo primes p < 2^25 that split completely in K, through its
residues at the 2^k prime ideals above p (_residues: the integer coordinates of Y vanish modulo p exactly when all residues do),
with integer arithmetic that cannot overflow (entries < p < 2^25, fewer than 2^13 entries of a chunk in a row: sums < 2^63); primes are added until their
product exceeds 2B.  Y = 0 modulo each of them means Y = 0.

The mode table is consumed in chunks of the acting keys (M is linear in the table), twice (the bound, then the residues), so the
memory stays at the size of one chunk.

    residuals(field, make_chunks, x, lam, vecs, n_states)   -> [{"zero", "log10_bound", "log10_primes", "primes"}] per vector
        make_chunks() -> an iterable of (a_offset, rows, cols, aidx, num, den) (Sector.modes of x_(m) on the acting keys
        a_offset, ...), from the block to itself; x a KVec; lam a Fraction; vecs [{column: tuple of Fractions}]
    residual_fractions(field, entries, lam, vec, n_states)          the oracle: the same residual entry by entry over K
"""
import math
from fractions import Fraction as F

import numpy as np

P_BITS = 25
MAX_ROW = (1 << 13) - 1


def _vec_int(vec, nf):
    """{col: tuple of Fractions} -> (columns array, integer coordinates (nf lists of Python ints), common denominator)."""
    den = 1
    for c in vec.values():
        for x in c:
            den = math.lcm(den, F(x).denominator)
    cols = np.array(sorted(vec), dtype=np.int64)
    co = [[int(F(vec[j][s]) * den) for j in cols.tolist()] for s in range(nf)]
    return cols, co, den


def _residues(field, p, coords):
    """The residues at the 2^k prime ideals above a completely split p of integer coordinate arrays coords[S] (power basis):
    sum_S coords[S] prod_{i in S} r_i.  The map (Z/p)^(2^k) -> (Z/p)^(2^k) is the tensor product of the matrices [[1, r_i],
    [1, -r_i]], of determinant prod (-2 r_i)^(2^(k-1)), invertible for p odd prime to the D_i: coordinates modulo p vanish
    exactly when every residue does."""
    out = []
    for r in field.ideals(p):
        b = []
        for S in range(field.n):
            t = 1
            for i in range(field.k):
                if (S >> i) & 1:
                    t = t * r[i] % p
            b.append(t)
        acc = None
        for S in range(field.n):
            term = coords[S] % p * b[S] % p
            acc = term if acc is None else (acc + term) % p
        out.append(acc)
    return out


def residuals(field, make_chunks, x, lam, vecs, n_states, log=None):
    """Two passes over the mode table (make_chunks() -> an iterable of chunks): the bound B (floats), then Y modulo the primes
    p < 2^25 that split completely in K, at their 2^k prime ideals, until the product exceeds 2B for every vector."""
    import scipy.sparse as sp
    nf, N = field.n, int(n_states)
    lam = F(lam)
    ln, ld = lam.numerator, lam.denominator
    cst = [[field._c[s][v] for v in range(nf)] for s in range(nf)]
    akeys = list(x.co)
    X = [[int(c) for c in x.co[k]] for k in akeys]
    Xmax = np.array([float(max(abs(c) for c in row)) for row in X]) if X else np.zeros(0)
    Xcol = [np.array([row[S] for row in X], dtype=object) for S in range(nf)]
    Dx = int(x.den)
    nv = len(vecs)
    Uint = []
    Uabs = np.zeros((N, nv * nf))
    for k, vec in enumerate(vecs):
        cols, co, _ = _vec_int(vec, nf)
        Uint.append((cols, co))
        for S in range(nf):
            Uabs[cols, k * nf + S] = [abs(float(t)) for t in co[S]]

    def chunk_arrays(ch):
        off, rows, cols, aidx, num, den = ch
        den = np.asarray(den).astype(np.int64)
        Dc = 1
        for d in np.unique(den).tolist():
            Dc = math.lcm(Dc, int(d))
        W = np.asarray(num).astype(np.int64) * (Dc // den)
        if len(W) and np.abs(W).max() >= 2 ** 40:
            raise OverflowError("mode coefficients too large")
        rows = np.asarray(rows).astype(np.int64)
        return Dc, W, rows, np.asarray(cols).astype(np.int64), np.asarray(aidx).astype(np.int64) + off

    # pass 1: sum_j A[i, j] |U[j]| (units 1 / Dm)
    Dm = 1
    AU = np.zeros((N, nv * nf))
    for ch in make_chunks():
        if len(ch[1]) == 0:
            continue
        Dc, W, rows, cols, A = chunk_arrays(ch)
        Dn = math.lcm(Dm, Dc)
        AU *= Dn // Dm
        Dm = Dn
        Abar = sp.csr_matrix((np.abs(W).astype(float) * (Dm // Dc) * Xmax[A], (rows, cols)), shape=(N, N))
        AU += Abar @ Uabs
    need = []
    for k in range(nv):
        bnd = np.zeros(N)
        for t in range(nf):
            tot = np.zeros(N)
            for s in range(nf):
                tot += abs(cst[s][s ^ t]) * AU[:, k * nf + (s ^ t)]
            bnd = np.maximum(bnd, ld * tot + abs(ln) * Dm * Dx * Uabs[:, k * nf + t])
        B = float(bnd.max()) if N else 0.0
        need.append((B, math.log10(4 * B) if B > 0 else 0.0))   # 2B, and a factor 2 for the rounding of the float sums
    primes, have, k_ = [], 0.0, (1 << P_BITS) - 1
    while have <= max(n_ for _, n_ in need) or not primes:
        k_ -= 2 if k_ % 2 else 1
        from .modp import is_prime
        if is_prime(k_) and field.split(k_):
            primes.append(k_)
            have += math.log10(k_)
    if log:
        log(f"      bound 10^{max(n_ for _, n_ in need):.1f}: {len(primes)} primes")
    # pass 2: Y at the prime ideals (units 1 / Dm, the same Dm)
    Ures = {}
    for p in primes:
        for k, (cols, co) in enumerate(Uint):
            arrs = [np.array(co[S], dtype=object) for S in range(nf)]
            for e, res in enumerate(_residues(field, p, arrs)):
                a = np.zeros(N, dtype=np.int64)
                a[cols] = res.astype(np.int64)
                Ures[(p, e, k)] = a
    Xres = {p: [r.astype(np.int64) for r in _residues(field, p, Xcol)] for p in primes}
    ne = len(field.ideals(primes[0]))
    acc = {(p, e): np.zeros((N, nv), dtype=np.int64) for p in primes for e in range(ne)}
    for ch in make_chunks():
        if len(ch[1]) == 0:
            continue
        Dc, W, rows, cols, A = chunk_arrays(ch)
        for p in primes:
            Wp = W % p * ((Dm // Dc) % p) % p
            for e in range(ne):
                vals = Wp * Xres[p][e][A] % p
                M = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))     # duplicates summed (each < p)
                M.data %= p
                if len(M.indptr) > 1 and np.diff(M.indptr).max() > MAX_ROW:
                    raise OverflowError("too many entries in a row of a chunk")
                U = np.stack([Ures[(p, e, k)] for k in range(nv)], axis=1)
                acc[(p, e)] = (acc[(p, e)] + (M @ U) % p) % p
    out = []
    for k in range(nv):
        B, nd = need[k]
        zero, have, used = True, 0.0, 0
        for p in primes:
            c0 = (ln * Dm * Dx) % p
            for e in range(ne):
                y = (ld % p * acc[(p, e)][:, k] - c0 * Ures[(p, e, k)]) % p
                if y.any():
                    zero = False
            used += 1
            have += math.log10(p)
            if have > nd:
                break
        out.append({"zero": bool(zero), "log10_bound": round(math.log10(B), 3) if B > 0 else None, "log10_primes": round(have, 3),
                    "primes": used})
    return out


def residual_fractions(field, entries, lam, vec, n_states):
    """The oracle: (x_(m) - lambda) u entry by entry in exact arithmetic over K (entries {(row, col): K element}, e.g. from
    c341_alg.op_block); True when it vanishes."""
    nf = field.n
    y = [(F(0),) * nf for _ in range(n_states)]
    for (i, j), v in entries.items():
        if j in vec:
            t = field.mul(v, tuple(F(a) for a in vec[j]))
            y[i] = tuple(y[i][k] + t[k] for k in range(nf))
    lam = F(lam)
    return all(all(y[i][k] == lam * F(vec.get(i, (0,) * nf)[k]) for k in range(nf)) for i in range(n_states))
