/*
 * A lower bound for the rank of a sparse square matrix modulo a prime p < 2^31 that holds for every choice of the random data
 * (voaclass/exotic/ranks.py loads ../build/libranks.so with ctypes; built on first use).
 *
 * B is n x n, D diagonal, u, v vectors, s_i = u^T (B D)^(i+1) v.  The Hankel matrix H = (s_{i+j}), 0 <= i, j < l, is
 * K_u^T (B D) K_v with K_u, K_v the Krylov matrices, so rank B >= rank H.  If l is the linear complexity of a prefix of length
 * >= 2 l of the sequence, H is invertible (Berlekamp-Massey), so rank B >= l.
 *
 *   ranks_terms(n, ptr, col, val, D, u, x, p, m, s, threads)   x <- (B D)^m x, s[i] = u^T (B D)^(i+1) x for i < m; 0 on success
 *   ranks_complexity(s, m, p)                                  the linear complexity of s_0 .. s_{m-1} (FLINT)
 *   ranks_check(s, m, p, l)                                    1 if a recurrence of order l holds on the whole prefix and 2 l <= m
 *                                                              and FLINT finds no shorter one
 * Arithmetic: sums of at most K = floor((2^64 - 1) / (p - 1)^2) - 1 products between reductions.
 */
#include "terms.h"
#include <flint/flint.h>
#include <flint/nmod.h>
#include <flint/nmod_poly.h>

static void recurrence(nmod_poly_t P, const uint32_t *s, int64_t m, uint64_t p) {
    nmod_berlekamp_massey_t B;
    nmod_berlekamp_massey_init(B, p);
    for (int64_t i = 0; i < m; i++) nmod_berlekamp_massey_add_point(B, s[i]);
    nmod_berlekamp_massey_reduce(B);
    nmod_poly_init(P, p);
    nmod_poly_set(P, nmod_berlekamp_massey_V_poly(B));
    nmod_berlekamp_massey_clear(B);
}

int64_t ranks_complexity(const uint32_t *s, int64_t m, uint64_t p) {
    /* the linear complexity by Massey's algorithm */
    uint64_t *c = calloc((size_t)m + 2, 8), *b = calloc((size_t)m + 2, 8), *t = calloc((size_t)m + 2, 8);
    if (!c || !b || !t) { free(c); free(b); free(t); return -1; }
    int64_t l = 0, sh = 1, lb = 0;
    uint64_t bb = 1;
    nmod_t mod;
    nmod_init(&mod, p);
    c[0] = b[0] = 1;
    const uint64_t cap = UINT64_MAX / ((p - 1) * (p - 1)) - 1;
    const int64_t K = cap > (1 << 20) ? 1 << 20 : (int64_t)cap;
    for (int64_t i = 0; i < m; i++) {
        uint64_t d = 0;
        for (int64_t j = 0; j <= l;) {
            int64_t e = j + K < l + 1 ? j + K : l + 1;
            for (; j < e; j++) d += c[j] * s[i - j];
            d %= p;
        }
        if (!d) { sh++; continue; }
        const uint64_t q = p - nmod_mul(d, nmod_inv(bb, mod), mod);
        if (2 * l <= i) {
            memcpy(t, c, 8 * (size_t)(l + 1));
            const int64_t lt = l;
            for (int64_t j = 0; j <= lb; j++) c[j + sh] = (c[j + sh] + q * b[j]) % p;
            l = i + 1 - l;
            memset(b, 0, 8 * (size_t)(lb + 1));
            memcpy(b, t, 8 * (size_t)(lt + 1));
            lb = lt; bb = d; sh = 1;
        } else {
            for (int64_t j = 0; j <= lb; j++) c[j + sh] = (c[j + sh] + q * b[j]) % p;
            sh++;
        }
    }
    free(c); free(b); free(t);
    return l;
}

int ranks_check(const uint32_t *s, int64_t m, uint64_t p, int64_t l) {
    if (2 * l > m) return 0;
    nmod_poly_t P;
    recurrence(P, s, m, p);
    int ok = nmod_poly_degree(P) == l;
    nmod_poly_clear(P);
    return ok;
}
