"""
Linear algebra modulo a prime p < 2^62 on uint64 numpy arrays (c-src/modp: FLINT nmod_mat).

    rref(A, p) -> (basis, pivots)          reduced row echelon basis of the row space of A
    Span(p, n)                             the row space of everything appended (reduced echelon basis); contains(M), rank()
    apply(triples, X, W, nt, p)            images T_l W_i of the source rows W under the operators T_l = sum_a X[l, a] T_a,
                                           T_a given by the triples (rows, cols, a_index, values modulo p)
    apply_t(triples, X, WT, nt, p)         the same for sources given as columns (ns x k), result L x nt x k (contiguous inner
                                           loop over the sources, Shoup multiplication: the kernel for many sources)
    primes(count, bits=62, condition)      the largest primes below 2^bits satisfying a condition (e.g. splitting in a field)

Ranks modulo p are lower bounds for ranks over the field of the reduced vectors (the rank of a reduction can only drop), and
kernel dimensions modulo p are upper bounds; every use states which bound it needs.
"""
import ctypes

import numpy as np

from ._clib import load, ptr

_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = load("modp")
        i64, u64 = ctypes.c_int64, ctypes.c_uint64
        pu, pi, p32 = ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32)
        lib.modp_rref.restype = i64
        lib.modp_rref.argtypes = [pu, i64, i64, u64, pi]
        lib.modp_reduce.restype = None
        lib.modp_reduce.argtypes = [pu, i64, i64, pu, i64, pi, u64]
        lib.modp_apply.restype = None
        lib.modp_apply.argtypes = [p32, p32, pi, pu, i64, pu, i64, i64, pu, i64, i64, i64, u64, pu]
        lib.modp_apply_t.restype = None
        lib.modp_apply_t.argtypes = [p32, p32, pi, pu, i64, pu, i64, i64, pu, i64, i64, u64, pu]
        _lib = lib
    return _lib


def _u64(a, p):
    a = np.asarray(a)
    if a.dtype != np.uint64:
        a = np.mod(a.astype(object) if a.dtype == object else a, p).astype(np.uint64)
    return np.ascontiguousarray(a)


def rref(A, p):
    """(reduced row echelon basis of the row space of A modulo p, pivot columns)."""
    lib = _load()
    A = np.array(_u64(A, p), dtype=np.uint64, copy=True)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        n = A.shape[1] if A.ndim == 2 else 0
        return np.zeros((0, n), np.uint64), np.zeros(0, np.int64)
    piv = np.zeros(min(A.shape), dtype=np.int64)
    r = lib.modp_rref(ptr(A, ctypes.c_uint64), A.shape[0], A.shape[1], p, ptr(piv, ctypes.c_int64))
    return A[:r].copy(), piv[:r].copy()


def echelon(B, p, rows=512):
    """(B, its pivots in the order of its rows) when B is a reduced echelon basis in any row order (no copy), else
    rref(B, p).  A basis and its pivots must be paired this way for reduce: the rows of a Span basis are in the order they
    were found, while rref lists them by pivot, so B with rref(B)[1] pairs rows with the wrong pivots once the order differs
    (such a reduction never clears a vector outside the span, but leaves vectors of the span uncleared)."""
    B = np.asarray(B)
    r = B.shape[0]
    if r == 0:
        return B, np.zeros(0, np.int64)
    piv = np.empty(r, dtype=np.int64)
    ok = True
    for a in range(0, r, rows):
        nz = B[a:a + rows] != 0
        if not nz.any(axis=1).all():
            ok = False
            break
        piv[a:a + rows] = np.argmax(nz, axis=1)
    if ok and len(np.unique(piv)) == r:
        for a in range(0, r, rows):
            sub = B[a:a + rows][:, piv]
            k = sub.shape[0]
            if not (sub[np.arange(k), a + np.arange(k)] == 1).all() or np.count_nonzero(sub) != k:
                ok = False
                break
        if ok:
            return B, piv
    return rref(B, p)


def rank(A, p):
    return rref(A, p)[0].shape[0]


def reduce(M, B, piv, p):
    """M - M[:, piv] B modulo p (a new array); B a reduced echelon basis with pivots piv."""
    lib = _load()
    M = np.array(_u64(M, p), dtype=np.uint64, copy=True)
    if M.shape[0] and B.shape[0]:
        B = np.ascontiguousarray(B, dtype=np.uint64)
        piv = np.ascontiguousarray(piv, dtype=np.int64)
        lib.modp_reduce(ptr(M, ctypes.c_uint64), M.shape[0], M.shape[1], ptr(B, ctypes.c_uint64), B.shape[0],
                        ptr(piv, ctypes.c_int64), p)
    return M


class Span:
    """The row space modulo p of the rows appended, as a reduced echelon basis (`basis`, `pivots`; reading either flushes the
    rows still pending, so they always describe every row appended).

    cap: the largest rank expected (a proved bound), or None.  The basis lives in a preallocated buffer (of cap rows when
    given, else grown by half), the old rows are reduced in place by blocks: the peak memory is about one copy of the basis
    (weight 14 of No. 163: 14477 x 113559 entries, 13 GB), not three."""

    def __init__(self, p, n, base=None, chunk=20_000_000, cap=None):
        self.p, self.n, self.chunk, self.cap = int(p), int(n), chunk, cap
        self._buf = np.zeros((0, self.n), np.uint64)
        self._r = 0
        self._pv = np.zeros(0, np.int64)
        self.pending, self.size = [], 0
        if base is not None and len(base):
            self.basis, self.pivots = rref(base, self.p)

    @property
    def basis(self):
        if self.pending:
            self.flush()
        return self._buf[:self._r]

    @basis.setter
    def basis(self, B):
        self._buf = np.ascontiguousarray(B, dtype=np.uint64)
        self._r = self._buf.shape[0]

    @property
    def pivots(self):
        if self.pending:
            self.flush()
        return self._pv

    @pivots.setter
    def pivots(self, piv):
        self._pv = np.asarray(piv, dtype=np.int64)

    def _step(self):
        return max(1, self.chunk // max(self.n, 1), min(1024, 8_000_000_000 // (8 * max(self.n, 1))))

    def _grow(self, need):
        if need <= self._buf.shape[0]:
            return
        cap = self.cap if self.cap and self.cap >= need else max(need, int(1.5 * self._buf.shape[0]) + 16)
        buf = np.empty((cap, self.n), np.uint64)
        buf[:self._r] = self._buf[:self._r]
        self._buf = buf

    def append(self, M):
        M = np.asarray(M)
        if M.size == 0:
            return
        self.pending.append(_u64(M, self.p))
        self.size += M.size
        if self.size > self.chunk:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        rows = np.vstack(self.pending) if len(self.pending) > 1 else self.pending[0]
        self.pending, self.size = [], 0
        step = self._step()
        for s in range(0, rows.shape[0], step):
            M = reduce(rows[s:s + step], self._buf[:self._r], self._pv, self.p)
            M = M[np.any(M != 0, axis=1)]
            if M.shape[0] == 0:
                continue
            N, npiv = rref(M, self.p)
            if N.shape[0] == 0:
                continue
            r = self._r
            for b in range(0, r, step):                 # the old rows, reduced in place by the new ones
                e = min(r, b + step)
                self._buf[b:e] = reduce(self._buf[b:e], N, npiv, self.p)
            self._grow(r + N.shape[0])
            self._buf[r:r + N.shape[0]] = N
            self._r = r + N.shape[0]
            self._pv = np.concatenate([self._pv, npiv])

    def rank(self):
        self.flush()
        return self.basis.shape[0]

    def contains(self, M):
        """Are all rows of M in the span?"""
        self.flush()
        M = np.asarray(M)
        if M.size == 0:
            return True
        step = max(1, self.chunk // max(self.n, 1))
        for s in range(0, M.shape[0], step):
            if np.any(reduce(M[s:s + step], self.basis, self.pivots, self.p)):
                return False
        return True

    def kernel(self):
        """The n x d matrix whose columns span {c : b . c = 0 for every basis row b} (the right kernel modulo p)."""
        self.flush()
        piv = self.pivots
        free = np.setdiff1d(np.arange(self.n), piv)
        C = np.zeros((self.n, len(free)), dtype=np.uint64)
        C[free, np.arange(len(free))] = 1
        if len(piv) and len(free):
            C[piv, :] = (self.p - self.basis[:, free] % self.p) % self.p
        return C


def apply(triples, X, W, nt, p):
    """The (L k) x nt array of the images: row l k + i = T_l W[i] with T_l = sum_a X[l, a] T_a."""
    lib = _load()
    rows, cols, aidx, vals = triples
    X = np.atleast_2d(_u64(X, p))
    W = np.atleast_2d(_u64(W, p))
    L, k = X.shape[0], W.shape[0]
    out = np.zeros((L * k, nt), dtype=np.uint64)
    if len(rows) == 0 or k == 0 or nt == 0:
        return out
    r32 = np.ascontiguousarray(rows, dtype=np.int32)
    c32 = np.ascontiguousarray(cols, dtype=np.int32)
    ai = np.ascontiguousarray(aidx, dtype=np.int64)
    v = _u64(vals, p)
    lib.modp_apply(ptr(r32, ctypes.c_int32), ptr(c32, ctypes.c_int32), ptr(ai, ctypes.c_int64), ptr(v, ctypes.c_uint64),
                   len(r32), ptr(X, ctypes.c_uint64), L, X.shape[1], ptr(W, ctypes.c_uint64), k, W.shape[1], nt, p,
                   ptr(out, ctypes.c_uint64))
    return out


def apply_t(triples, X, WT, nt, p):
    """The same images as apply, in the transposed layout (faster for many sources): WT is ns x k (the sources as columns),
    the result an L x nt x k array with [l, :, i] = T_l W[i]."""
    lib = _load()
    rows, cols, aidx, vals = triples
    X = np.atleast_2d(_u64(X, p))
    WT = np.ascontiguousarray(_u64(WT, p))
    L, k = X.shape[0], WT.shape[1]
    out = np.zeros((L, nt, k), dtype=np.uint64)
    if len(rows) == 0 or k == 0 or nt == 0:
        return out
    r32 = np.ascontiguousarray(rows, dtype=np.int32)
    c32 = np.ascontiguousarray(cols, dtype=np.int32)
    ai = np.ascontiguousarray(aidx, dtype=np.int64)
    v = _u64(vals, p)
    lib.modp_apply_t(ptr(r32, ctypes.c_int32), ptr(c32, ctypes.c_int32), ptr(ai, ctypes.c_int64), ptr(v, ctypes.c_uint64),
                     len(r32), ptr(X, ctypes.c_uint64), L, X.shape[1], ptr(WT, ctypes.c_uint64), k, nt, p,
                     ptr(out, ctypes.c_uint64))
    return out


def mode_values(num, den, p):
    """num / den modulo p for the exact structure constants of the kernel (den prime to p)."""
    num = np.asarray(num, dtype=object)
    den = np.asarray(den, dtype=object)
    return np.array([(int(a) * pow(int(b), -1, p)) % p for a, b in zip(num, den)], dtype=np.uint64)


def is_prime(n):
    import flint
    return flint.fmpz(n).is_prime()


def primes(count, bits=62, condition=None):
    """The `count` largest primes below 2^bits (that satisfy `condition`, e.g. split completely in a number field)."""
    out, k = [], (1 << bits) - 1
    while len(out) < count:
        k -= 2 if k % 2 else 1
        if is_prime(k) and (condition is None or condition(k)):
            out.append(k)
    return out
