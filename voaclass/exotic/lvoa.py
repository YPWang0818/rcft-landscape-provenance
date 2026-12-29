"""
The products a_(m) b of basis states of a lattice vertex algebra V_L, in C (c-src/lvoa/lvoa.c).

A basis state alpha_{i_1}(-n_1) ... alpha_{i_k}(-n_k) e^beta is a key (beta, oscillators): beta a tuple of integers in the
basis of L, oscillators a tuple of (mode, index) sorted decreasingly.  Conventions (vertex operators, cocycle) are stated at
the top of lvoa.c.

    K = Kernel(G, maxosc=12, modulus=0)   G the Gram matrix (integral); modulus = 0: exact structure constants num / den;
                                          a prime p < 2^62: num = the residue modulo p, den = 1
    T = K.target(keys)                    the basis of the space the products land in
    rows, cols, num, den = T.block(a_key, m, K.encode(source_keys))
                                          a_(m) b_j = sum over the entries with cols == j of (num / den) * keys[rows]
"""
import ctypes

import numpy as np

from ._clib import load, ptr

ERR_MISSING, ERR_OVERFLOW, ERR_SIZE = -(1 << 41), -(1 << 42), -(1 << 43)
_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = load("lvoa")
        i64, p8, p32, p64 = ctypes.c_int64, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
        lib.lvoa_new.restype = ctypes.c_void_p
        lib.lvoa_new.argtypes = [ctypes.c_int, p64, ctypes.c_int]
        lib.lvoa_free.restype = None
        lib.lvoa_free.argtypes = [ctypes.c_void_p]
        lib.lvoa_set_modulus.restype = ctypes.c_int
        lib.lvoa_set_modulus.argtypes = [ctypes.c_void_p, i64]
        lib.lvoa_set_out.restype = ctypes.c_int
        lib.lvoa_set_out.argtypes = [ctypes.c_void_p, p8, i64]
        lib.lvoa_block.restype = i64
        lib.lvoa_block.argtypes = [ctypes.c_void_p, p8, ctypes.c_int, p8, i64, i64, p32, p32, p64, p64]
        lib.lvoa_block_many.restype = i64
        lib.lvoa_block_many.argtypes = [ctypes.c_void_p, p8, i64, ctypes.c_int, p8, i64, i64, p32, p32, p64, p64, p64]
        _lib = lib
    return _lib


class Target:
    def __init__(self, kernel, keys=None, encoded=None):
        lib = _load()
        self.kernel = kernel
        G = np.ascontiguousarray(np.array(kernel.G, dtype=np.int64).ravel())
        self.h = lib.lvoa_new(kernel.r, ptr(G, ctypes.c_int64), kernel.maxosc)
        if not self.h:
            raise MemoryError("lvoa_new failed (rank > 16 or maxosc > 16)")
        if kernel.modulus and lib.lvoa_set_modulus(self.h, int(kernel.modulus)):
            lib.lvoa_free(self.h)
            self.h = None
            raise ValueError("the modulus must be a prime between 25 and 2^62")
        enc = kernel.encode(keys) if encoded is None else np.ascontiguousarray(encoded, dtype=np.int8)
        if enc.ndim != 2 or enc.shape[1] != kernel.L:
            raise ValueError("the encoded states do not have the width of this kernel")
        if lib.lvoa_set_out(self.h, ptr(enc, ctypes.c_int8), enc.shape[0]):
            raise MemoryError("lvoa_set_out failed")
        self.n = enc.shape[0]
        self._cap = 1 << 16
        self._buf = None

    def __del__(self):
        if _lib is not None and getattr(self, "h", None):
            _lib.lvoa_free(self.h)
            self.h = None

    def block(self, a_key, m, B):
        """a_(m) b_j for the encoded source states B: (rows, cols, num, den) as numpy arrays."""
        lib = _load()
        a = self.kernel.encode([a_key])
        B = np.ascontiguousarray(B, dtype=np.int8)
        while True:
            if self._buf is None or len(self._buf[0]) < self._cap:
                self._buf = (np.empty(self._cap, np.int32), np.empty(self._cap, np.int32),
                             np.empty(self._cap, np.int64), np.empty(self._cap, np.int64))
            rows, cols, num, den = self._buf
            n = lib.lvoa_block(self.h, ptr(a, ctypes.c_int8), int(m), ptr(B, ctypes.c_int8), B.shape[0], len(rows),
                               ptr(rows, ctypes.c_int32), ptr(cols, ctypes.c_int32), ptr(num, ctypes.c_int64),
                               ptr(den, ctypes.c_int64))
            if n in (ERR_MISSING, ERR_OVERFLOW, ERR_SIZE):
                raise ArithmeticError({ERR_MISSING: "a product leaves the target basis", ERR_OVERFLOW: "integer overflow",
                                       ERR_SIZE: "a state does not fit (maxosc)"}[n])
            if n < 0:
                self._cap = max(2 * self._cap, -n + 1024)
                continue
            return rows[:n].copy(), cols[:n].copy(), num[:n].copy(), den[:n].copy()

    def block_many(self, a_keys, m, B):
        """block for every key of a_keys at once (the loop over the keys in C): (rows, cols, a_index, num, den), the entries in the
        order of a_keys -- the concatenation of the block(a_keys[i], m, B) with a_index = i (block is the reference)."""
        lib = _load()
        A = np.ascontiguousarray(self.kernel.encode(a_keys), dtype=np.int8)
        B = np.ascontiguousarray(B, dtype=np.int8)
        cap = getattr(self, "_capm", 1 << 16)
        while True:
            rows, cols = np.empty(cap, np.int32), np.empty(cap, np.int32)
            aidx, num, den = np.empty(cap, np.int64), np.empty(cap, np.int64), np.empty(cap, np.int64)
            n = lib.lvoa_block_many(self.h, ptr(A, ctypes.c_int8), A.shape[0], int(m), ptr(B, ctypes.c_int8), B.shape[0], cap,
                                    ptr(rows, ctypes.c_int32), ptr(cols, ctypes.c_int32), ptr(aidx, ctypes.c_int64),
                                    ptr(num, ctypes.c_int64), ptr(den, ctypes.c_int64))
            if n in (ERR_MISSING, ERR_OVERFLOW, ERR_SIZE):
                raise ArithmeticError({ERR_MISSING: "a product leaves the target basis", ERR_OVERFLOW: "integer overflow",
                                       ERR_SIZE: "a state does not fit (maxosc)"}[n])
            if n < 0:
                cap = -n + 1024
                self._capm = min(cap, 1 << 26)
                continue
            return rows[:n].copy(), cols[:n].copy(), aidx[:n].copy(), num[:n].copy(), den[:n].copy()


class Kernel:
    def __init__(self, G, maxosc=12, modulus=0):
        self.G = [[int(x) for x in row] for row in G]
        self.r = len(self.G)
        self.maxosc = maxosc
        self.modulus = int(modulus)
        self.L = self.r + 1 + 2 * maxosc

    def encode(self, keys):
        out = np.zeros((len(keys), self.L), dtype=np.int8)
        r = self.r
        for t, (beta, osc) in enumerate(keys):
            if len(osc) > self.maxosc:
                raise ValueError("more oscillators than maxosc")
            out[t, :r] = beta
            out[t, r] = len(osc)
            for s, (m, i) in enumerate(osc):
                out[t, r + 1 + 2 * s] = m
                out[t, r + 2 + 2 * s] = i
        return out

    def target(self, keys=None, encoded=None):
        return Target(self, keys, encoded)
