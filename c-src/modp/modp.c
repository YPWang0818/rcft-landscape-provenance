/*
 * Linear algebra modulo a prime p < 2^62 on row-major uint64 arrays (voaclass/exotic/modp.py loads ../build/libmodp.so).
 * The dense kernels are FLINT's nmod_mat (Strassen-type multiplication, LU-based reduced row echelon form); the arrays of the
 * caller are copied in and out, which costs nothing next to the elimination.
 *
 *   modp_rref(A, m, n, p, piv)                 A (m x n) -> its reduced row echelon form in place (the first `rank` rows),
 *                                              pivot columns in piv; returns the rank
 *   modp_reduce(M, m, n, B, r, piv, p)         M <- M - M[:, piv] B  (B an r x n reduced echelon basis with pivots piv)
 *   modp_apply(rows, cols, aidx, vals, nnz,    images of the k source vectors W (k x ns) under the L operators
 *              X, L, na, W, k, ns, nt, p, out)    T_l = sum_a X[l, a] T_a, T_a given by the triples (row, col, value) with
 *                                              index a: out[l * k + i, :] = T_l W[i, :]  (an (L k) x nt array, zeroed here)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <flint/flint.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>

static void load(nmod_mat_t M, const uint64_t *A, int64_t m, int64_t n) {
    for (int64_t i = 0; i < m; i++) memcpy(nmod_mat_entry_ptr(M, i, 0), A + i * n, sizeof(uint64_t) * (size_t)n);
}

static void store(uint64_t *A, const nmod_mat_t M, int64_t m, int64_t n) {
    for (int64_t i = 0; i < m; i++) memcpy(A + i * n, nmod_mat_entry_ptr(M, i, 0), sizeof(uint64_t) * (size_t)n);
}

int64_t modp_rref(uint64_t *A, int64_t m, int64_t n, uint64_t p, int64_t *piv) {
    if (m == 0 || n == 0) return 0;
    nmod_mat_t M;
    nmod_mat_init(M, m, n, p);
    load(M, A, m, n);
    int64_t rank = nmod_mat_rref(M);
    store(A, M, m, n);
    nmod_mat_clear(M);
    int64_t c = 0;
    for (int64_t i = 0; i < rank; i++) {
        while (c < n && A[i * n + c] == 0) c++;
        piv[i] = c;
    }
    return rank;
}

void modp_reduce(uint64_t *M, int64_t m, int64_t n, const uint64_t *B, int64_t r, const int64_t *piv, uint64_t p) {
    /* by blocks of columns of B, so that no copy of the whole basis is made (a basis can be tens of GB) */
    if (m == 0 || r == 0) return;
    const int64_t W = 2048;
    nmod_mat_t C, Bm, P;
    nmod_t mod;
    nmod_init(&mod, p);
    nmod_mat_init(C, m, r, p);
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < r; j++) nmod_mat_entry(C, i, j) = M[i * n + piv[j]];
    for (int64_t j0 = 0; j0 < n; j0 += W) {
        int64_t w = n - j0 < W ? n - j0 : W;
        nmod_mat_init(Bm, r, w, p);
        nmod_mat_init(P, m, w, p);
        for (int64_t i = 0; i < r; i++) memcpy(nmod_mat_entry_ptr(Bm, i, 0), B + i * n + j0, sizeof(uint64_t) * (size_t)w);
        nmod_mat_mul(P, C, Bm);
        for (int64_t i = 0; i < m; i++) {
            const mp_limb_t *pr = nmod_mat_entry_ptr(P, i, 0);
            uint64_t *row = M + i * n + j0;
            for (int64_t j = 0; j < w; j++) row[j] = nmod_sub(row[j], pr[j], mod);
        }
        nmod_mat_clear(Bm); nmod_mat_clear(P);
    }
    nmod_mat_clear(C);
}

void modp_apply(const int32_t *rows, const int32_t *cols, const int64_t *aidx, const uint64_t *vals, int64_t nnz,
                const uint64_t *X, int64_t L, int64_t na, const uint64_t *W, int64_t k, int64_t ns, int64_t nt,
                uint64_t p, uint64_t *out) {
    nmod_t mod;
    nmod_init(&mod, p);
    memset(out, 0, sizeof(uint64_t) * (size_t)(L * k * nt));
    (void)ns;
    for (int64_t l = 0; l < L; l++) {
        const uint64_t *x = X + l * na;
        uint64_t *o = out + l * k * nt;
        for (int64_t e = 0; e < nnz; e++) {
            uint64_t c = x[aidx[e]];
            if (!c) continue;
            uint64_t v = nmod_mul(c, vals[e], mod);
            if (!v) continue;
            int64_t r = rows[e], s = cols[e];
            for (int64_t i = 0; i < k; i++) {
                uint64_t w = W[i * ns + s];
                if (w) o[i * nt + r] = nmod_add(o[i * nt + r], nmod_mul(v, w, mod), mod);
            }
        }
    }
}

/*
 * modp_apply_t: the same images in the transposed layout, for many source vectors at once: WT is ns x k (WT[s * k + i] = W[i, s])
 * and outT is L x nt x k (outT[(l * nt + r) * k + i] = (T_l W[i])[r]).  The inner loop runs over the k sources contiguously, with
 * Shoup's multiplication by the fixed entry (p < 2^62) and lazy reduction in [0, 2p).  Consecutive triples with the same
 * (row, col) are combined before the loop over the sources, so triples sorted by (row, col) cost one pass per distinct entry.
 */
#include <flint/ulong_extras.h>
void modp_apply_t(const int32_t *rows, const int32_t *cols, const int64_t *aidx, const uint64_t *vals, int64_t nnz,
                  const uint64_t *X, int64_t L, int64_t na, const uint64_t *WT, int64_t k, int64_t nt,
                  uint64_t p, uint64_t *outT) {
    nmod_t mod;
    nmod_init(&mod, p);
    const uint64_t p2 = 2 * p;
    memset(outT, 0, sizeof(uint64_t) * (size_t)(L * nt * k));
    (void)na;
    for (int64_t l = 0; l < L; l++) {
        const uint64_t *x = X + l * na;
        uint64_t *o = outT + l * nt * k;
        for (int64_t e = 0; e < nnz; e++) {
            uint64_t c = x[aidx[e]];
            uint64_t v = c ? nmod_mul(c, vals[e], mod) : 0;
            /* entries with the same (row, col) next to each other are merged first (sort the triples by (row, col)) */
            while (e + 1 < nnz && rows[e + 1] == rows[e] && cols[e + 1] == cols[e]) {
                e++;
                c = x[aidx[e]];
                if (c) v = nmod_add(v, nmod_mul(c, vals[e], mod), mod);
            }
            if (!v) continue;
            uint64_t vpre = n_mulmod_precomp_shoup(v, p);
            const uint64_t *w = WT + (int64_t)cols[e] * k;
            uint64_t *orow = o + (int64_t)rows[e] * k;
            for (int64_t i = 0; i < k; i++) {
                uint64_t hi, lo, t;
                umul_ppmm(hi, lo, vpre, w[i]);
                (void)lo;
                t = v * w[i] - hi * p;                 /* in [0, 2p) */
                t += orow[i];
                orow[i] = t >= p2 ? t - p2 : t;        /* in [0, 2p) */
            }
        }
        for (int64_t j = 0; j < nt * k; j++) if (o[j] >= p) o[j] -= p;
    }
}
