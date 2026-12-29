/* ffva: a free-field vertex algebra engine modulo a prime (one boson with [a_m, a_n] = kappa m delta_{m+n} and momentum
 * a_0 = lambda, one Neveu-Schwarz fermion), with composite fields (normal-ordered products, iterates, derivatives, linear
 * combinations) whose modes are memoised sparse matrices on the Fock spaces.  Used for the c = 17/10 model of B_0' of No. 341
 * (voaclass/exotic/c341_model.py is the exact Python reference).
 *
 * Weights are doubled (s2 = 2 * weight).  A state is a_{-n1} ... psi_{-r1} psi_{-r2} ... |lambda> with r1 < r2 < ...; the fermions
 * are a bit mask (bit k <-> psi_{-(2k+1)/2}), the bosons a count per mode index n >= 1.
 * A field F of doubled weight h2: its mode F_(n) maps the Fock space of doubled weight s2 to s2 + h2 - 2 (n + 1).
 */
#ifndef FFVA_H
#define FFVA_H
#include <stdint.h>
#include <stddef.h>

typedef uint64_t u64;

#define FF_NB 64                      /* largest boson mode index */

typedef struct { uint64_t f; uint8_t b[FF_NB + 1]; } ff_state;

typedef struct {
    int n;                            /* number of states */
    ff_state *st;
    int *hk; int hsize;               /* open-addressing hash: state -> index */
} ff_space;

typedef struct {                      /* CSR matrix mod p: rows = target, cols = source */
    int nr, nc;
    int *rp, *ci;
    u64 *v;
} ff_mat;

enum { F_BOS, F_FER, F_DER, F_NOP, F_ITER, F_LIN };

typedef struct ff_field {
    int type, h2, odd, id;
    int k, m;                         /* F_DER: order k; F_ITER: m */
    struct ff_field *A, *B;
    int nlin; u64 *coef; struct ff_field **lin;
} ff_field;

typedef struct {
    u64 p, kappa, lambda;             /* modulus, commutator constant, momentum (all mod p) */
    int s2max;
    ff_space *sp;                     /* sp[s2], s2 = 0..s2max */
    int nfields;
    /* memo of mode matrices */
    struct memo_ent { int id, n, s2; ff_mat *M; int used; } *memo; size_t memo_size, memo_count;
} ff_ctx;

/* arithmetic */
u64 ff_add(const ff_ctx *c, u64 a, u64 b);
u64 ff_sub(const ff_ctx *c, u64 a, u64 b);
u64 ff_mul(const ff_ctx *c, u64 a, u64 b);
u64 ff_inv(const ff_ctx *c, u64 a);
u64 ff_frac(const ff_ctx *c, long num, long den);

ff_ctx *ff_new(u64 p, u64 kappa, u64 lambda, int s2max);
void ff_free(ff_ctx *c);
int ff_index(const ff_space *S, const ff_state *s);
void ff_build_space(ff_space *S, int s2);

ff_field *ff_bos(ff_ctx *c);
ff_field *ff_fer(ff_ctx *c);
ff_field *ff_der(ff_ctx *c, ff_field *A, int k);
ff_field *ff_nop(ff_ctx *c, ff_field *A, ff_field *B);
ff_field *ff_iter(ff_ctx *c, ff_field *A, int m, ff_field *B);
ff_field *ff_lin(ff_ctx *c, int n, const u64 *coef, ff_field **F);

/* the mode F_(n) on the Fock space of doubled weight s2 (NULL: zero); memoised, owned by the context */
const ff_mat *ff_mode(ff_ctx *c, ff_field *F, int n, int s2);
/* y = M x (dense vectors of lengths M->nr, M->nc) */
void ff_matvec(const ff_ctx *c, const ff_mat *M, const u64 *x, u64 *y);
/* apply the mode F_(n) to a dense vector of doubled weight s2; returns a new dense vector (or NULL for zero), *t2 = target */
u64 *ff_apply(ff_ctx *c, ff_field *F, int n, int s2, const u64 *x, int *t2);

#endif
