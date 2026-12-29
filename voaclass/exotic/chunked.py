"""
Mode operators of a lattice vertex algebra modulo p in column chunks: the memory of a product never exceeds one chunk.

The operator X_(m) = sum_i c_i (a_i)_(m) from a block of 10^5 to 10^6 states has 10^8 to 10^9 structure constants.  A table of
all of them (rows, columns, index of a_i, numerator, denominator: 40 bytes per entry, twice while it is assembled) does not fit;
here the structure constants are computed for a slice of the source states at a time (lvoa Target.block on the slice), turned
into a sparse matrix modulo p, used, and dropped.

    chunks(S, keys, coef, m, g, wx, lev, w, p)          yields (c0, c1, M): M = the columns c0 <= j < c1 of the operator (CSR)
    images(S, keys, coef, m, g, wx, lev, w, p, B, Sk)   the images X_(m) b of the rows b of B, or their sketches Sk X_(m) b:
                                                        per chunk Sk M (dense, at most `dense` entries) times the columns of B
    ChunkedOp.build(...)                                the operator kept as its chunks (12 bytes per entry), used through T @ V
    sketch_matrix(Sk)                                   the sketch (d, rows, cols, values) of coset._sketch as a sparse matrix
    mulmod(A, B, p)                                     A B modulo p < 2^21 through float64 products (exact: one factor is split
                                                        into two halves of 10 and 11 bits, every partial sum stays below 2^53)

S is a sector.Sector (or a subclass: size, add, encoded, _target, algebra_key).  Source columns in which B vanishes are skipped
(need=): the bases of the spaces P_n(w) are supported on a part of their block.
"""
import numpy as np
import scipy.sparse as sps

P_MAX = 1 << 21
CHUNK_ENTRIES = 30_000_000              # structure constants per chunk (their triples: 24 bytes each while a chunk is built)
DENSE_ENTRIES = 50_000_000              # entries of the dense matrix Sk M of a chunk (0.4 GB)


def mulmod(A, B, p):
    """A B modulo p for integer matrices with entries in [0, p), p < 2^21, A with at most 2^20 columns."""
    if p >= P_MAX:
        raise ValueError("mulmod needs p < 2^21")
    if A.shape[1] != B.shape[0]:
        raise ValueError("shapes do not match")
    if A.shape[1] > (1 << 20):
        raise ValueError("too many terms for an exact float64 product")
    if A.size == 0 or B.size == 0:
        return np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    Af = np.asarray(A, dtype=np.float64)
    Bf = np.asarray(B, dtype=np.float64)
    if A.shape[1] <= 2048:                           # at most 2^11 products below 2^42
        return np.mod(Af @ Bf, p).astype(np.int64)
    hi = np.floor(Af / 2048.0)                       # < 2^10
    lo = Af - hi * 2048.0                            # < 2^11
    C = np.mod(hi @ Bf, p) * 2048.0 + lo @ Bf        # < 2^32 + 2^52
    return np.mod(C, p).astype(np.int64)


def _values(num, den, p):
    vals = np.mod(num, p).astype(np.int64)
    for d in np.unique(den):
        if d != 1:
            if int(d) % p == 0:
                raise ArithmeticError("p divides a denominator of the structure constants")
            sel = den == d
            vals[sel] = vals[sel] * pow(int(d) % p, -1, p) % p
    return vals


def chunks(S, keys, coef, m, g, wx, lev, w, p, max_entries=CHUNK_ENTRIES, first=16, max_cols=1 << 16, need=None):
    """(c0, c1, M) over the source states of the block (lev, w): M (n_target x (c1 - c0), CSR, entries in [0, p)) holds the
    columns c0 <= j < c1 of sum_i coef[i] (keys[i])_(m), a vector of weight g and torus weight wx.  The width of a chunk follows
    the entries per column of the chunk before it (a mode of a long vector can have 10^6 entries per column: a small first
    chunk).  need(c0, c1) False skips a chunk."""
    tl, tw = lev + g - m - 1, S.add(w, wx)
    if tl < 0 or tl > S.lmax or not len(keys):
        return
    nt, ns = S.size(tl, tw), S.size(lev, w)
    if nt == 0 or ns == 0:
        return
    enc, tgt = S.encoded(lev, w), S._target(tl, tw)
    coef = np.asarray(coef, dtype=np.int64) % p
    akeys = [(S.algebra_key(a), int(c)) for a, c in zip(keys, coef) if c]
    c0, step = 0, max(1, first)
    while c0 < ns:
        c1 = min(ns, c0 + step)
        if need is not None and not need(c0, c1):
            c0 = c1
            continue
        sub = np.ascontiguousarray(enc[c0:c1])
        R, C, V = [], [], []
        ent = 0
        for a, cf in akeys:
            rows, cols, num, den = tgt.block(a, m, sub)
            if len(rows) == 0:
                continue
            R.append(rows)
            C.append(cols)
            V.append(_values(num, den, p) * cf % p)
            ent += len(rows)
        if R:
            M = sps.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(nt, c1 - c0))
            del R, C, V
            M.sum_duplicates()
            M.data %= p
            M.eliminate_zeros()
            yield c0, c1, M
            del M
        per_col = ent / max(1, c1 - c0)
        step = int(max(4, min(max_cols, max_entries / max(per_col, 1.0))))
        c0 = c1


def sketch_matrix(Sk, p):
    """The sketch (d, rows, cols, values) of coset._sketch as a d x n sparse matrix modulo p (entries of a column that fall on the
    same row are added, as coset._apply_sketch does)."""
    d, rows, cols, vals = Sk
    n = int(cols.max()) + 1 if len(cols) else 0
    M = sps.csr_matrix((np.asarray(vals).astype(np.int64), (rows, cols)), shape=(d, n))
    M.sum_duplicates()
    M.data %= p
    return M


def images(S, keys, coef, m, g, wx, lev, w, p, B, Sk=None, max_entries=CHUNK_ENTRIES, dense=DENSE_ENTRIES):
    """The images of the rows of B (vectors of the block (lev, w), entries in [0, p)) under X_(m), X = sum_i coef[i] keys[i]:
    an array B.shape[0] x n_target modulo p; with a sketch Sk (a sparse d x n_target matrix) the sketched images, B.shape[0] x d.
    Peak memory: one chunk of the operator, Sk M of the chunk (dense) and the result."""
    tl, tw = lev + g - m - 1, S.add(w, wx)
    nt = S.size(tl, tw) if 0 <= tl <= S.lmax else 0
    d = Sk.shape[0] if Sk is not None else nt
    k = B.shape[0]
    acc = np.zeros((d, k), dtype=np.int64)
    if nt == 0 or k == 0:
        return acc.T
    support = np.flatnonzero(np.any(B != 0, axis=0))
    if len(support) == 0:
        return acc.T
    need = lambda c0, c1: np.searchsorted(support, c0) < np.searchsorted(support, c1)          # noqa: E731
    cap = max(4, int(dense // max(d, 1))) if Sk is not None else 1 << 16
    for c0, c1, M in chunks(S, keys, coef, m, g, wx, lev, w, p, max_entries=max_entries, max_cols=min(1 << 16, cap), need=need):
        Bc = np.ascontiguousarray(B[:, c0:c1].T).astype(np.int64, copy=False)                    # (c1 - c0) x k
        if Sk is not None:
            SM = Sk @ M                                                                          # entries below 4 * 2^42 * few
            SM.data %= p
            prod = mulmod(SM.toarray(), Bc, p)
            del SM
        else:
            prod = np.asarray(M @ Bc) % p
        acc += prod
        acc %= p
    return np.ascontiguousarray(acc.T)


class ChunkedOp:
    """An operator as its column chunks (CSR, int32 indices and int64 values: 12 bytes per entry), used through T @ V."""

    def __init__(self, shape, parts, p):
        self.shape, self.parts, self.p = shape, parts, p
        self.nnz = sum(M.nnz for _, _, M in parts)

    @classmethod
    def build(cls, S, keys, coef, m, g, wx, lev, w, p, max_entries=CHUNK_ENTRIES, log=None):
        tl, tw = lev + g - m - 1, S.add(w, wx)
        shape = (S.size(tl, tw) if 0 <= tl <= S.lmax else 0, S.size(lev, w))
        parts = []
        for c0, c1, M in chunks(S, keys, coef, m, g, wx, lev, w, p, max_entries=max_entries, first=4096, max_cols=1 << 20):
            parts.append((c0, c1, M))
            if log and len(parts) % 20 == 0:
                log(f"      columns {c1} of {shape[1]}: {sum(x.nnz for _, _, x in parts)} entries in {len(parts)} chunks")
        return cls(shape, parts, p)

    def astype(self, dtype):
        return self

    def __matmul__(self, V):
        """T V modulo p for V of shape (n,) or (n, k) with entries in [0, p), p < 2^21 (row sums of products stay below 2^63)."""
        V = np.asarray(V)
        one = V.ndim == 1
        if one:
            V = V[:, None]
        out = np.zeros((self.shape[0], V.shape[1]), dtype=np.int64)
        for c0, c1, M in self.parts:
            out += M @ V[c0:c1].astype(np.int64, copy=False)
            out %= self.p
        return out[:, 0] if one else out

    def toarray(self):
        out = np.zeros(self.shape, dtype=np.int64)
        for c0, c1, M in self.parts:
            out[:, c0:c1] = M.toarray()
        return out
