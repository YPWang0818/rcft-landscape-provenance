/* The mode matrices modulo a prime P of the fields T, W, Q, G', Psi = W_(1)G' of the c = 17/10 model of No. 341 (b0model.c) on the Fock
 * space of momentum lambda, as a shared library for voaclass/exotic/c341_fz.py (ctypes).  All the arithmetic is that of ffva.c; this file
 * only opens a context and copies matrices out.
 *
 *   fm_open(P, lambda, s2max)        a context (P < 2^31 prime, not dividing the denominators of b0model.c: checked there by ff_inv)
 *   fm_dim(h, s2)                    the number of states of doubled level s2
 *   fm_states(h, s2, fer, bos)       the fermion masks (bit k: psi_{-(2k+1)/2}) and the boson counts (FF_NB per state: a_{-1}, a_{-2}, ...)
 *   fm_nnz(h, F, n, s2)              the number of entries of F_(n) on level s2 (F = 0..4: T, W, Q, G', Psi)
 *   fm_get(h, F, n, s2, r, c, v)     its entries (row = target state, column = source state, value)
 */
#include "b0model.h"
#include <stdlib.h>
#include <string.h>

typedef struct { ff_ctx *c; b0model M; ff_field *F[5]; } fm;

void *fm_open(u64 P, u64 lambda, int s2max) {
    fm *h = calloc(1, sizeof *h);
    h->c = ff_new(P, 0, lambda, s2max);
    h->c->kappa = ff_frac(h->c, -1, 15);
    b0_build(h->c, &h->M);
    h->F[0] = h->M.T; h->F[1] = h->M.W; h->F[2] = h->M.Q; h->F[3] = h->M.Gp;
    h->F[4] = ff_iter(h->c, h->M.W, 1, h->M.Gp);
    return h;
}
void fm_close(void *v) { fm *h = v; ff_free(h->c); free(h); }                       /* (the few field nodes are not freed) */
int fm_dim(void *v, int s2) { fm *h = v; return s2 < 0 || s2 > h->c->s2max ? -1 : h->c->sp[s2].n; }
void fm_states(void *v, int s2, u64 *fer, uint8_t *bos) {
    fm *h = v; const ff_space *S = &h->c->sp[s2];
    for (int i = 0; i < S->n; i++) { fer[i] = S->st[i].f; memcpy(bos + (size_t)i * FF_NB, S->st[i].b + 1, FF_NB); }
}
long fm_nnz(void *v, int F, int n, int s2) { fm *h = v; const ff_mat *A = ff_mode(h->c, h->F[F], n, s2); return A ? A->rp[A->nr] : 0; }
void fm_get(void *v, int F, int n, int s2, int64_t *r, int64_t *c, int64_t *x) {
    fm *h = v; const ff_mat *A = ff_mode(h->c, h->F[F], n, s2);
    if (!A) return;
    for (int i = 0; i < A->nr; i++) for (int q = A->rp[i]; q < A->rp[i + 1]; q++) { r[q] = i; c[q] = A->ci[q]; x[q] = (int64_t)A->v[q]; }
}
