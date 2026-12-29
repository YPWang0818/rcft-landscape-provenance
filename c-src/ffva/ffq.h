/* ffq: the exact counterpart of ffva (see ffva.h), over the field Q(lambda), 15 lambda^2 = lambda - 2x (lambda the momentum of the
 * Fock module, x = L_0 on its top).  A scalar is a + b lambda with a, b in Q (FLINT fmpq).  lambda = 0 (the vacuum module) is x = 0 with
 * zero_mode = 0.  The structure (Fock spaces, fields, memoised sparse mode matrices) is that of ffva.c. */
#ifndef FFQ_H
#define FFQ_H
#include <flint/fmpq.h>
#include "ffva.h"                     /* ff_state, ff_space, FF_NB */

typedef struct { fmpq_t a, b; } qe_struct;
typedef qe_struct qe[1];

typedef struct {                      /* CSR over Q(lambda) */
    int nr, nc; int *rp, *ci; qe_struct *v;
} fq_mat;

typedef struct fq_field {
    int type, h2, odd, id, k, m;
    struct fq_field *A, *B;
    int nlin; qe_struct *coef; struct fq_field **lin;
} fq_field;

typedef struct {
    fmpq_t x;                         /* lambda^2 = (lambda - 2x)/15 */
    fmpq_t kappa;                     /* [a_m, a_n] = kappa m delta */
    int zero_mode;                    /* 1: a_0 = lambda; 0: a_0 = 0 (vacuum module) */
    int s2max; ff_space *sp; int nfields;
    struct fq_memo { int id, n, s2, used; fq_mat *M; } *memo; size_t memo_size, memo_count;
} fq_ctx;

void qe_init(qe z); void qe_clear(qe z); void qe_zero(qe z); int qe_is_zero(const qe z);
void qe_set(qe z, const qe y); void qe_set_si(qe z, long n); void qe_set_frac(qe z, long n, long d);
void qe_set_lambda(qe z);
void qe_add(qe z, const qe x, const qe y); void qe_sub(qe z, const qe x, const qe y); void qe_neg(qe z, const qe x);
void qe_mul(const fq_ctx *c, qe z, const qe x, const qe y);
void qe_addmul(const fq_ctx *c, qe z, const qe x, const qe y);
int qe_inv(const fq_ctx *c, qe z, const qe x);           /* returns 0 if x == 0 */
int qe_equal(const qe x, const qe y);
char *qe_get_str(const qe x);                             /* "a|b" (a + b lambda); free() it */

fq_ctx *fq_new(const fmpq_t x, int zero_mode, int s2max);
void fq_free(fq_ctx *c);

fq_field *fq_bos(fq_ctx *c);
fq_field *fq_fer(fq_ctx *c);
fq_field *fq_der(fq_ctx *c, fq_field *A, int k);
fq_field *fq_nop(fq_ctx *c, fq_field *A, fq_field *B);
fq_field *fq_iter(fq_ctx *c, fq_field *A, int m, fq_field *B);
fq_field *fq_lin(fq_ctx *c, int n, const qe_struct *coef, fq_field **F);
const fq_mat *fq_mode(fq_ctx *c, fq_field *F, int n, int s2);

/* vectors: arrays of qe_struct of the dimension of a Fock space */
qe_struct *fq_vec_new(int n); void fq_vec_free(qe_struct *v, int n);
void fq_matvec(const fq_ctx *c, const fq_mat *M, const qe_struct *x, qe_struct *y);   /* y = M x, y initialised, overwritten */
qe_struct *fq_apply(fq_ctx *c, fq_field *F, int n, int s2, const qe_struct *x, int *t2);  /* NULL = zero */

typedef struct { fq_field *J, *Ps, *T, *Gp, *TT, *W, *Q; } fq_b0;
void fq_b0_build(fq_ctx *c, fq_b0 *M);

#endif
