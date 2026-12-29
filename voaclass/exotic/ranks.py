"""Lower bounds for the rank of sparse matrices modulo a prime that hold for every choice of the random data (c-src/ranks/ranks.c).

    bound(A, p, seed, threads=1, checkpoint=None, log=None) -> {"n", "length", "complexity", "nullity_at_most", ...}
        A an n x n sparse matrix with entries in [0, p): rank A >= complexity
"""
import ctypes
import hashlib
import os

import numpy as np

from ._clib import load, ptr

MARGIN = 64
_ready = False


def _lib():
    global _ready
    lib = load("ranks")
    if not _ready:
        i64, u64, p32, pi32, p64 = ctypes.c_int64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
        lib.ranks_terms.argtypes = [i64, p64, pi32, p32, p32, p32, p32, u64, i64, p32, ctypes.c_int]
        lib.ranks_terms.restype = ctypes.c_int
        lib.ranks_complexity.argtypes, lib.ranks_complexity.restype = [p32, i64, u64], i64
        lib.ranks_check.argtypes, lib.ranks_check.restype = [p32, i64, u64, i64], ctypes.c_int
        _ready = True
    return lib


def terms(A, p, D, u, x, m, threads=1):
    """The m terms u^T (A D)^(i+1) x, and (A D)^m x."""
    n = A.shape[0]
    x, s = np.array(x, dtype=np.uint32), np.zeros(m, dtype=np.uint32)
    indptr, indices, vals = A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data.astype(np.uint32)
    err = _lib().ranks_terms(n, ptr(indptr, ctypes.c_int64), ptr(indices, ctypes.c_int32), ptr(vals, ctypes.c_uint32), ptr(D, ctypes.c_uint32),
                             ptr(u, ctypes.c_uint32), ptr(x, ctypes.c_uint32), p, m, ptr(s, ctypes.c_uint32), threads)
    if err:
        raise RuntimeError(f"ranks_terms: error {err}")
    return s, x


def complexity(s, p):
    s = np.ascontiguousarray(s, dtype=np.uint32)
    return int(_lib().ranks_complexity(ptr(s, ctypes.c_uint32), len(s), p))


def _setup(A, p, seed):
    A = A.tocsr()
    A.sort_indices()
    n = A.shape[0]
    if A.shape != (n, n) or not 3 <= p < 2 ** 31 or (A.nnz and (A.data.min() < 0 or A.data.max() >= p)):
        raise ValueError("a square matrix with entries in [0, p), p < 2^31, is needed")
    rng = np.random.default_rng(seed)
    D, u, x = (rng.integers(lo, p, n).astype(np.uint32) for lo in (1, 0, 0))
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in (A.indptr.astype(np.int64), A.indices.astype(np.int32),
                                                                                A.data.astype(np.int64), np.array([p, seed])))).hexdigest()
    return A, n, D, u, x, digest


def _finish(A, n, p, seed, s, digest):
    ell, sc = complexity(s, p), np.ascontiguousarray(s, dtype=np.uint32)
    if not _lib().ranks_check(ptr(sc, ctypes.c_uint32), len(s), p, ell):
        raise ArithmeticError("the two computations of the linear complexity disagree, or the prefix is too short")
    if ell > n:                                           # impossible for u^T (A D)^(i+1) v: the sequence is corrupted
        raise ArithmeticError(f"complexity {ell} above the size {n}: this is not the sequence of the matrix")
    return {"n": n, "nnz": int(A.nnz), "p": p, "seed": seed, "length": len(s), "complexity": ell, "nullity_at_most": n - ell,
            "matrix_and_seed_sha256": digest, "sequence_sha256": hashlib.sha256(sc.tobytes()).hexdigest()}


def export_job(A, p, seed, path):
    """The input file of c-src/ranks/terms_main.c, which computes the terms on another machine."""
    A, n, D, u, x, _ = _setup(A, p, seed)
    with open(path, "wb") as f:
        np.array([n, A.nnz, p, 2 * n + MARGIN], dtype=np.int64).tofile(f)
        for a, t in ((A.indptr, np.int64), (A.indices, np.int32), (A.data, np.uint32), (D, np.uint32), (u, np.uint32), (x, np.uint32)):
            a.astype(t).tofile(f)


def import_job(A, p, seed, path, recheck=200):
    """The certificate from the output of terms_main; the first `recheck` terms are recomputed here.  A later error in the
    sequence gives a complexity near n + MARGIN / 2, which _finish rejects."""
    A, n, D, u, x, digest = _setup(A, p, seed)
    with open(path, "rb") as f:
        done = int(np.fromfile(f, dtype=np.int64, count=1)[0])
        np.fromfile(f, dtype=np.uint32, count=n)
        s = np.fromfile(f, dtype=np.uint32, count=done)
    recheck = min(recheck, len(s))
    if len(s) != 2 * n + MARGIN or s.max() >= p or terms(A, p, D, u, x, recheck)[0].tolist() != s[:recheck].tolist():
        raise ArithmeticError("the sequence is not that of this matrix, or it is incomplete")
    return _finish(A, n, p, seed, s, digest)


def bound(A, p, seed, threads=1, checkpoint=None, log=None, block=2000):
    """The certificate for A (docstring of the module): 2 n + MARGIN terms, so 2 l <= length always holds."""
    A, n, D, u, x, digest = _setup(A, p, seed)
    s = np.zeros(0, dtype=np.uint32)
    if checkpoint and os.path.exists(checkpoint):
        with np.load(checkpoint) as z:
            if str(z["digest"]) == digest:
                s, x = z["s"], z["x"]
    total = 2 * n + MARGIN
    while len(s) < total:
        t, x = terms(A, p, D, u, x, min(block, total - len(s)), threads)
        s = np.concatenate([s, t])
        if checkpoint:
            tmp = checkpoint + ".tmp.npz"
            np.savez(tmp, s=s, x=x, digest=digest)
            os.replace(tmp, checkpoint)
        if log:
            log(f"{len(s)} of {total} terms")
    return _finish(A, n, p, seed, s, digest)
