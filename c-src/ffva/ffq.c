/* ffq: see ffq.h (the exact twin of ffva.c) */
#include "ffq.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *m) { fprintf(stderr, "ffq: %s\n", m); exit(2); }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory"); return p; }
static void *xcalloc(size_t n, size_t s) { void *p = calloc(n ? n : 1, s ? s : 1); if (!p) die("out of memory"); return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n ? n : 1); if (!p) die("out of memory"); return p; }

/* ---------------- scalars a + b lambda,  lambda^2 = (lambda - 2x)/15 ---------------- */
static fmpq_t QX, QL2A, QL2B;        /* lambda^2 = QL2A + QL2B lambda (set by fq_new; one field per process) */
void qe_init(qe z) { fmpq_init(z->a); fmpq_init(z->b); }
void qe_clear(qe z) { fmpq_clear(z->a); fmpq_clear(z->b); }
void qe_zero(qe z) { fmpq_zero(z->a); fmpq_zero(z->b); }
int qe_is_zero(const qe z) { return fmpq_is_zero(z->a) && fmpq_is_zero(z->b); }
void qe_set(qe z, const qe y) { fmpq_set(z->a, y->a); fmpq_set(z->b, y->b); }
void qe_set_si(qe z, long n) { fmpq_set_si(z->a, n, 1); fmpq_zero(z->b); }
void qe_set_frac(qe z, long n, long d) { fmpq_set_si(z->a, n, (ulong)d); fmpq_zero(z->b); }
void qe_set_lambda(qe z) { fmpq_zero(z->a); fmpq_one(z->b); }
void qe_add(qe z, const qe x, const qe y) { fmpq_add(z->a, x->a, y->a); fmpq_add(z->b, x->b, y->b); }
void qe_sub(qe z, const qe x, const qe y) { fmpq_sub(z->a, x->a, y->a); fmpq_sub(z->b, x->b, y->b); }
void qe_neg(qe z, const qe x) { fmpq_neg(z->a, x->a); fmpq_neg(z->b, x->b); }
int qe_equal(const qe x, const qe y) { return fmpq_equal(x->a, y->a) && fmpq_equal(x->b, y->b); }
void qe_mul(const fq_ctx *c, qe z, const qe x, const qe y) {
    (void)c;
    fmpq_t aa, ab, ba, bb; fmpq_init(aa); fmpq_init(ab); fmpq_init(ba); fmpq_init(bb);
    fmpq_mul(aa, x->a, y->a); fmpq_mul(ab, x->a, y->b); fmpq_mul(ba, x->b, y->a); fmpq_mul(bb, x->b, y->b);
    /* (aa + (ab + ba) l + bb l^2),  l^2 = QL2A + QL2B l */
    fmpq_addmul(aa, bb, QL2A);
    fmpq_add(ab, ab, ba); fmpq_addmul(ab, bb, QL2B);
    fmpq_swap(z->a, aa); fmpq_swap(z->b, ab);
    fmpq_clear(aa); fmpq_clear(ab); fmpq_clear(ba); fmpq_clear(bb);
}
void qe_addmul(const fq_ctx *c, qe z, const qe x, const qe y) {
    if (fmpq_is_zero(x->b) && fmpq_is_zero(y->b)) { fmpq_addmul(z->a, x->a, y->a); return; }
    if (fmpq_is_zero(x->b)) { fmpq_addmul(z->a, x->a, y->a); fmpq_addmul(z->b, x->a, y->b); return; }
    if (fmpq_is_zero(y->b)) { fmpq_addmul(z->a, x->a, y->a); fmpq_addmul(z->b, x->b, y->a); return; }
    qe t; qe_init(t); qe_mul(c, t, x, y); qe_add(z, z, t); qe_clear(t);
}
int qe_inv(const fq_ctx *c, qe z, const qe x) {
    (void)c;
    if (qe_is_zero(x)) return 0;
    /* 1/(a + b l): multiply by the conjugate a + b l* with l* = 1/15 - l (the other root): N = (a + b l)(a + b l*) rational */
    fmpq_t lc_a, n, t, ca, cb; fmpq_init(lc_a); fmpq_init(n); fmpq_init(t); fmpq_init(ca); fmpq_init(cb);
    /* conjugate: a + b (1/15) - b l */
    fmpq_set_si(lc_a, 1, 15); fmpq_mul(ca, x->b, lc_a); fmpq_add(ca, ca, x->a); fmpq_neg(cb, x->b);
    /* N = (a + b l)(ca + cb l) = a ca + (a cb + b ca) l + b cb l^2; the l-part vanishes */
    qe conj; qe_init(conj); fmpq_set(conj->a, ca); fmpq_set(conj->b, cb);
    qe N; qe_init(N); qe_mul(c, N, x, conj);
    if (!fmpq_is_zero(N->b)) die("qe_inv: norm not rational (field setup?)");
    fmpq_inv(t, N->a);
    fmpq_mul(z->a, conj->a, t); fmpq_mul(z->b, conj->b, t);
    qe_clear(conj); qe_clear(N); fmpq_clear(lc_a); fmpq_clear(n); fmpq_clear(t); fmpq_clear(ca); fmpq_clear(cb);
    return 1;
}
char *qe_get_str(const qe x) {
    char *a = fmpq_get_str(NULL, 10, x->a), *b = fmpq_get_str(NULL, 10, x->b);
    char *s = xmalloc(strlen(a) + strlen(b) + 2); sprintf(s, "%s|%s", a, b); flint_free(a); flint_free(b); return s;
}

/* ---------------- context ---------------- */
fq_ctx *fq_new(const fmpq_t x, int zero_mode, int s2max) {
    if (s2max / 2 > FF_NB) die("s2max too large");
    fq_ctx *c = xcalloc(1, sizeof *c);
    fmpq_init(c->x); fmpq_set(c->x, x); fmpq_init(c->kappa); fmpq_set_si(c->kappa, -1, 15);
    c->zero_mode = zero_mode; c->s2max = s2max;
    fmpq_init(QX); fmpq_init(QL2A); fmpq_init(QL2B);
    fmpq_set(QX, x);
    fmpq_set_si(QL2B, 1, 15);                                  /* lambda^2 = lambda/15 - 2x/15 */
    { fmpq_t f15; fmpq_init(f15); fmpq_set_si(f15, 15, 1); fmpq_mul_si(QL2A, x, -2); fmpq_div(QL2A, QL2A, f15); fmpq_clear(f15); }
    c->sp = xcalloc(s2max + 1, sizeof(ff_space));
    for (int s2 = 0; s2 <= s2max; s2++) ff_build_space(&c->sp[s2], s2);
    c->memo_size = 1 << 14; c->memo = xcalloc(c->memo_size, sizeof *c->memo);
    return c;
}

static void mat_free(fq_mat *M) {
    if (!M) return;
    for (int i = 0; i < M->rp[M->nr]; i++) qe_clear(&M->v[i]);
    free(M->rp); free(M->ci); free(M->v); free(M);
}
void fq_free(fq_ctx *c) {
    for (int s2 = 0; s2 <= c->s2max; s2++) { free(c->sp[s2].st); free(c->sp[s2].hk); }
    free(c->sp);
    for (size_t i = 0; i < c->memo_size; i++) if (c->memo[i].used) mat_free(c->memo[i].M);
    free(c->memo); fmpq_clear(c->x); fmpq_clear(c->kappa); free(c);
}

qe_struct *fq_vec_new(int n) { qe_struct *v = xmalloc(sizeof(qe_struct) * (n ? n : 1)); for (int i = 0; i < n; i++) qe_init(&v[i]); return v; }
void fq_vec_free(qe_struct *v, int n) { if (!v) return; for (int i = 0; i < n; i++) qe_clear(&v[i]); free(v); }

/* ---------------- sparse builder ---------------- */
typedef struct {
    int nr, nc; int *rp; int *ci; qe_struct *v; size_t nnz, cap;
    qe_struct *acc; int *mark; int *touched; int nt; int cur;
} builder;
static void b_init(builder *b, int nr, int nc) {
    memset(b, 0, sizeof *b); b->nr = nr; b->nc = nc; b->rp = xcalloc(nr + 1, sizeof(int));
    b->acc = fq_vec_new(nc); b->mark = xmalloc(sizeof(int) * (nc ? nc : 1)); for (int i = 0; i < nc; i++) b->mark[i] = -1;
    b->touched = xmalloc(sizeof(int) * (nc ? nc : 1));
}
static qe_struct *b_slot(builder *b, int col) {
    if (b->mark[col] != b->cur) { b->mark[col] = b->cur; qe_zero(&b->acc[col]); b->touched[b->nt++] = col; }
    return &b->acc[col];
}
static int cmpint(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static void b_endrow(builder *b) {
    qsort(b->touched, b->nt, sizeof(int), cmpint);
    for (int t = 0; t < b->nt; t++) {
        int col = b->touched[t]; if (qe_is_zero(&b->acc[col])) continue;
        if (b->nnz == b->cap) {
            size_t nc = b->cap ? 2 * b->cap : 256;
            b->ci = xrealloc(b->ci, nc * sizeof(int)); b->v = xrealloc(b->v, nc * sizeof(qe_struct));
            for (size_t i = b->cap; i < nc; i++) qe_init(&b->v[i]);
            b->cap = nc;
        }
        b->ci[b->nnz] = col; qe_set(&b->v[b->nnz], &b->acc[col]); b->nnz++;
    }
    b->nt = 0; b->cur++; b->rp[b->cur] = (int)b->nnz;
}
static fq_mat *b_finish(builder *b) {
    fq_vec_free(b->acc, b->nc); free(b->mark); free(b->touched);
    for (size_t i = b->nnz; i < b->cap; i++) qe_clear(&b->v[i]);
    if (b->nnz == 0) { free(b->rp); free(b->ci); free(b->v); return NULL; }
    fq_mat *M = xmalloc(sizeof *M); M->nr = b->nr; M->nc = b->nc; M->rp = b->rp; M->ci = b->ci; M->v = b->v; return M;
}

static fq_mat *mat_mul(const fq_ctx *c, const fq_mat *A, const fq_mat *B) {
    if (!A || !B) return NULL;
    if (A->nc != B->nr) die("mat_mul: shape");
    builder b; b_init(&b, A->nr, B->nc);
    for (int i = 0; i < A->nr; i++) {
        for (int q = A->rp[i]; q < A->rp[i + 1]; q++) {
            int k = A->ci[q];
            for (int r = B->rp[k]; r < B->rp[k + 1]; r++) qe_addmul(c, b_slot(&b, B->ci[r]), &A->v[q], &B->v[r]);
        }
        b_endrow(&b);
    }
    return b_finish(&b);
}
static fq_mat *mat_lin(const fq_ctx *c, int k, const qe_struct *s, const fq_mat **M, int nr, int nc) {
    builder b; b_init(&b, nr, nc);
    for (int i = 0; i < nr; i++) {
        for (int t = 0; t < k; t++) {
            const fq_mat *X = M[t]; if (!X || qe_is_zero(&s[t])) continue;
            if (X->nr != nr || X->nc != nc) die("mat_lin: shape");
            for (int q = X->rp[i]; q < X->rp[i + 1]; q++) qe_addmul(c, b_slot(&b, X->ci[q]), &s[t], &X->v[q]);
        }
        b_endrow(&b);
    }
    return b_finish(&b);
}
void fq_matvec(const fq_ctx *c, const fq_mat *M, const qe_struct *x, qe_struct *y) {
    for (int i = 0; i < M->nr; i++) {
        qe_zero(&y[i]);
        for (int q = M->rp[i]; q < M->rp[i + 1]; q++) qe_addmul(c, &y[i], &M->v[q], &x[M->ci[q]]);
    }
}

/* ---------------- free modes ---------------- */
typedef struct { int r, c; qe_struct v; } trip;
static int cmptrip(const void *a, const void *b) { const trip *x = a, *y = b; if (x->r != y->r) return (x->r > y->r) - (x->r < y->r); return (x->c > y->c) - (x->c < y->c); }
static fq_mat *from_trips(const fq_ctx *c, trip *t, size_t n, int nr, int nc) {
    if (n == 0) return NULL;
    qsort(t, n, sizeof(trip), cmptrip);
    builder b; b_init(&b, nr, nc); size_t i = 0;
    for (int r = 0; r < nr; r++) { while (i < n && t[i].r == r) { qe_add(b_slot(&b, t[i].c), b_slot(&b, t[i].c), &t[i].v); i++; } b_endrow(&b); }
    (void)c;
    return b_finish(&b);
}
static void trips_free(trip *t, size_t n) { for (size_t i = 0; i < n; i++) qe_clear(&t[i].v); free(t); }

static fq_mat *boson_mode(fq_ctx *c, int n, int s2) {
    int t2 = s2 - 2 * n;
    if (t2 < 0) return NULL;
    if (t2 > c->s2max) die("boson mode leaves the truncation");
    const ff_space *S = &c->sp[s2], *Tt = &c->sp[t2];
    trip *t = xmalloc(sizeof(trip) * (S->n ? S->n : 1)); size_t nt = 0;
    for (int i = 0; i < S->n; i++) {
        ff_state s = S->st[i];
        qe_init(&t[nt].v);
        if (n == 0) { if (!c->zero_mode) { qe_clear(&t[nt].v); continue; } qe_set_lambda(&t[nt].v); }
        else if (n < 0) { if (-n > FF_NB) die("boson index too high"); s.b[-n]++; qe_set_si(&t[nt].v, 1); }
        else {
            if (n > FF_NB || s.b[n] == 0) { qe_clear(&t[nt].v); continue; }
            fmpq_mul_si(t[nt].v.a, c->kappa, (long)n * s.b[n]); s.b[n]--;
        }
        int j = ff_index(Tt, &s); if (j < 0) die("boson: target missing");
        t[nt].r = j; t[nt].c = i; nt++;
    }
    fq_mat *M = from_trips(c, t, nt, Tt->n, S->n); trips_free(t, nt); return M;
}
static fq_mat *fermion_mode(fq_ctx *c, int n, int s2) {
    int r2 = 2 * n + 1, t2 = s2 - r2;
    if (t2 < 0) return NULL;
    if (t2 > c->s2max) die("fermion mode leaves the truncation");
    const ff_space *S = &c->sp[s2], *Tt = &c->sp[t2];
    trip *t = xmalloc(sizeof(trip) * (S->n ? S->n : 1)); size_t nt = 0;
    int k = ((r2 < 0 ? -r2 : r2) - 1) / 2; if (k >= 64) die("fermion index too high");
    uint64_t bit = 1ULL << k;
    for (int i = 0; i < S->n; i++) {
        ff_state s = S->st[i];
        int below = __builtin_popcountll(s.f & (bit - 1));
        if (r2 < 0) { if (s.f & bit) continue; s.f |= bit; } else { if (!(s.f & bit)) continue; s.f &= ~bit; }
        int j = ff_index(Tt, &s); if (j < 0) die("fermion: target missing");
        qe_init(&t[nt].v); qe_set_si(&t[nt].v, (below & 1) ? -1 : 1); t[nt].r = j; t[nt].c = i; nt++;
    }
    fq_mat *M = from_trips(c, t, nt, Tt->n, S->n); trips_free(t, nt); return M;
}

/* ---------------- fields ---------------- */
static fq_field *newf(fq_ctx *c, int type, int h2, int odd) { fq_field *F = xcalloc(1, sizeof *F); F->type = type; F->h2 = h2; F->odd = odd; F->id = c->nfields++; return F; }
fq_field *fq_bos(fq_ctx *c) { return newf(c, F_BOS, 2, 0); }
fq_field *fq_fer(fq_ctx *c) { return newf(c, F_FER, 1, 1); }
fq_field *fq_der(fq_ctx *c, fq_field *A, int k) { fq_field *F = newf(c, F_DER, A->h2 + 2 * k, A->odd); F->A = A; F->k = k; return F; }
fq_field *fq_nop(fq_ctx *c, fq_field *A, fq_field *B) { fq_field *F = newf(c, F_NOP, A->h2 + B->h2, A->odd ^ B->odd); F->A = A; F->B = B; return F; }
fq_field *fq_iter(fq_ctx *c, fq_field *A, int m, fq_field *B) { fq_field *F = newf(c, F_ITER, A->h2 + B->h2 - 2 * (m + 1), A->odd ^ B->odd); F->A = A; F->B = B; F->m = m; return F; }
fq_field *fq_lin(fq_ctx *c, int n, const qe_struct *coef, fq_field **Fs) {
    fq_field *F = newf(c, F_LIN, Fs[0]->h2, Fs[0]->odd); F->nlin = n;
    F->coef = fq_vec_new(n); for (int i = 0; i < n; i++) qe_set(&F->coef[i], &coef[i]);
    F->lin = xmalloc(sizeof(fq_field *) * n); memcpy(F->lin, Fs, sizeof(fq_field *) * n);
    for (int i = 0; i < n; i++) if (Fs[i]->h2 != F->h2 || Fs[i]->odd != F->odd) die("fq_lin: mixed weights");
    return F;
}

static size_t memo_slot(fq_ctx *c, int id, int n, int s2) {
    uint64_t h = ((uint64_t)(unsigned)id * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(unsigned)(n + 100000) * 0xC2B2AE3D27D4EB4FULL) ^ ((uint64_t)(unsigned)s2 * 0x165667B19E3779F9ULL);
    size_t i = h & (c->memo_size - 1);
    while (c->memo[i].used && !(c->memo[i].id == id && c->memo[i].n == n && c->memo[i].s2 == s2)) i = (i + 1) & (c->memo_size - 1);
    return i;
}
static void memo_grow(fq_ctx *c) {
    struct fq_memo *old = c->memo; size_t osz = c->memo_size;
    c->memo_size *= 2; c->memo = xcalloc(c->memo_size, sizeof *c->memo); c->memo_count = 0;
    for (size_t i = 0; i < osz; i++) if (old[i].used) { size_t j = memo_slot(c, old[i].id, old[i].n, old[i].s2); c->memo[j] = old[i]; c->memo_count++; }
    free(old);
}
static long long binom(int m, int j) { long long r = 1; for (int i = 0; i < j; i++) r = r * (m - i) / (i + 1); return r; }

static fq_mat *compute_mode(fq_ctx *c, fq_field *F, int n, int s2) {
    int t2 = s2 + F->h2 - 2 * (n + 1);
    if (t2 < 0 || s2 < 0) return NULL;
    if (t2 > c->s2max) die("mode leaves the truncation (raise s2max)");
    int nr = c->sp[t2].n, nc = c->sp[s2].n;
    if (nr == 0 || nc == 0) return NULL;
    switch (F->type) {
    case F_BOS: return boson_mode(c, n, s2);
    case F_FER: return fermion_mode(c, n, s2);
    case F_DER: {
        long long cf = 1; for (int i = 0; i < F->k; i++) cf *= -(long long)(n - i);
        if (cf == 0) return NULL;
        const fq_mat *X = fq_mode(c, F->A, n - F->k, s2); if (!X) return NULL;
        qe s; qe_init(s); qe_set_si(s, (long)cf); fq_mat *R = mat_lin(c, 1, s, &X, nr, nc); qe_clear(s); return R;
    }
    case F_NOP: {
        fq_field *A = F->A, *B = F->B; long sign = (A->odd && B->odd) ? -1 : 1;
        int kmax = (s2 + B->h2) / 2 - 1, jmin = n - kmax - 1, jmax = (s2 + A->h2) / 2 - 1;
        int cap = 16, k = 0; const fq_mat **Ms = xmalloc(sizeof(fq_mat *) * cap); fq_mat **own = xmalloc(sizeof(fq_mat *) * cap); long *sg = xmalloc(sizeof(long) * cap);
        for (int j = (jmin < 0 ? jmin : 0); j <= jmax; j++) {                    /* j <= -1: from jmin; j >= 0: from 0 */
            if (j <= -1 && j < jmin) continue;
            fq_mat *P = NULL;
            if (j <= -1) {
                const fq_mat *Bm = fq_mode(c, B, n - j - 1, s2); if (!Bm) continue;
                const fq_mat *Am = fq_mode(c, A, j, s2 + B->h2 - 2 * (n - j)); if (!Am) continue;
                P = mat_mul(c, Am, Bm);
            } else {
                const fq_mat *Am = fq_mode(c, A, j, s2); if (!Am) continue;
                const fq_mat *Bm = fq_mode(c, B, n - j - 1, s2 + A->h2 - 2 * (j + 1)); if (!Bm) continue;
                P = mat_mul(c, Bm, Am);
            }
            if (!P) continue;
            if (k == cap) { cap *= 2; Ms = xrealloc(Ms, sizeof(fq_mat *) * cap); own = xrealloc(own, sizeof(fq_mat *) * cap); sg = xrealloc(sg, sizeof(long) * cap); }
            Ms[k] = P; own[k] = P; sg[k] = (j <= -1) ? 1 : sign; k++;
        }
        qe_struct *ss = fq_vec_new(k); for (int i = 0; i < k; i++) qe_set_si(&ss[i], sg[i]);
        fq_mat *R = k ? mat_lin(c, k, ss, Ms, nr, nc) : NULL;
        for (int i = 0; i < k; i++) mat_free(own[i]);
        fq_vec_free(ss, k); free(Ms); free(own); free(sg); return R;
    }
    case F_ITER: {
        fq_field *A = F->A, *B = F->B; int m = F->m;
        long s2sign = ((m & 1) ? -1 : 1) * ((A->odd && B->odd) ? -1 : 1);
        int cap = 2 * (m + 1), k = 0; const fq_mat **Ms = xmalloc(sizeof(fq_mat *) * cap); fq_mat **own = xmalloc(sizeof(fq_mat *) * cap); long *sg = xmalloc(sizeof(long) * cap);
        for (int j = 0; j <= m; j++) {
            long long cf = ((j & 1) ? -1 : 1) * binom(m, j);
            const fq_mat *Bm = fq_mode(c, B, n + j, s2);
            if (Bm) { const fq_mat *Am = fq_mode(c, A, m - j, s2 + B->h2 - 2 * (n + j + 1)); fq_mat *P = Am ? mat_mul(c, Am, Bm) : NULL; if (P) { Ms[k] = P; own[k] = P; sg[k] = (long)cf; k++; } }
            const fq_mat *Am2 = fq_mode(c, A, j, s2);
            if (Am2) { const fq_mat *Bm2 = fq_mode(c, B, m + n - j, s2 + A->h2 - 2 * (j + 1)); fq_mat *P = Bm2 ? mat_mul(c, Bm2, Am2) : NULL; if (P) { Ms[k] = P; own[k] = P; sg[k] = (long)(-cf * s2sign); k++; } }
        }
        qe_struct *ss = fq_vec_new(k); for (int i = 0; i < k; i++) qe_set_si(&ss[i], sg[i]);
        fq_mat *R = k ? mat_lin(c, k, ss, Ms, nr, nc) : NULL;
        for (int i = 0; i < k; i++) mat_free(own[i]);
        fq_vec_free(ss, k); free(Ms); free(own); free(sg); return R;
    }
    case F_LIN: {
        const fq_mat **Ms = xmalloc(sizeof(fq_mat *) * F->nlin);
        for (int i = 0; i < F->nlin; i++) Ms[i] = fq_mode(c, F->lin[i], n, s2);
        fq_mat *R = mat_lin(c, F->nlin, F->coef, Ms, nr, nc); free(Ms); return R;
    }
    }
    die("unknown field type"); return NULL;
}

const fq_mat *fq_mode(fq_ctx *c, fq_field *F, int n, int s2) {
    int t2 = s2 + F->h2 - 2 * (n + 1);
    if (s2 < 0 || t2 < 0) return NULL;
    size_t i = memo_slot(c, F->id, n, s2);
    if (c->memo[i].used) return c->memo[i].M;
    fq_mat *M = compute_mode(c, F, n, s2);
    if (2 * (c->memo_count + 1) > c->memo_size) memo_grow(c);
    i = memo_slot(c, F->id, n, s2);
    c->memo[i].used = 1; c->memo[i].id = F->id; c->memo[i].n = n; c->memo[i].s2 = s2; c->memo[i].M = M; c->memo_count++;
    return M;
}

qe_struct *fq_apply(fq_ctx *c, fq_field *F, int n, int s2, const qe_struct *x, int *t2) {
    *t2 = s2 + F->h2 - 2 * (n + 1);
    const fq_mat *M = fq_mode(c, F, n, s2);
    if (!M) return NULL;
    qe_struct *y = fq_vec_new(M->nr); fq_matvec(c, M, x, y); return y;
}

/* ---------------- the model ---------------- */
static fq_field *scaledq(fq_ctx *c, fq_field *F, long n, long d) { qe s; qe_init(s); qe_set_frac(s, n, d); fq_field *R = fq_lin(c, 1, s, &F); qe_clear(s); return R; }
static fq_field *lin3(fq_ctx *c, int k, const long *num, const long *den, fq_field **F) {
    qe_struct *s = fq_vec_new(k); for (int i = 0; i < k; i++) qe_set_frac(&s[i], num[i], den[i]);
    fq_field *R = fq_lin(c, k, s, F); fq_vec_free(s, k); return R;
}
void fq_b0_build(fq_ctx *c, fq_b0 *M) {
    M->J = fq_bos(c); M->Ps = fq_fer(c);
    fq_field *tf[3] = { fq_nop(c, M->J, M->J), fq_der(c, M->J, 1), fq_nop(c, fq_der(c, M->Ps, 1), M->Ps) };
    long tn[3] = { -15, -1, 1 }, td[3] = { 2, 2, 2 };
    M->T = lin3(c, 3, tn, td, tf);
    fq_field *gf[4] = { scaledq(c, fq_der(c, M->Ps, 2), 1, 2), fq_nop(c, M->J, fq_der(c, M->Ps, 1)),
                        fq_nop(c, fq_der(c, M->J, 1), M->Ps), fq_nop(c, M->J, fq_nop(c, M->J, M->Ps)) };
    long gn[4] = { 1, 30, -45, 225 }, gd[4] = { 1, 1, 4, 4 };
    M->Gp = lin3(c, 4, gn, gd, gf);
    M->TT = fq_nop(c, M->T, M->T);
    fq_field *wf[3] = { fq_iter(c, M->Gp, 0, M->Gp), fq_der(c, M->T, 2), M->TT };
    long wn[3] = { 1, -2835, -18225 }, wd[3] = { 1, 488, 122 };
    M->W = lin3(c, 3, wn, wd, wf);
    fq_field *qf[3] = { fq_iter(c, M->W, 1, M->W), fq_der(c, fq_iter(c, M->W, 3, M->W), 2), fq_der(c, fq_iter(c, M->W, 5, M->W), 4) };
    long qn[3] = { 1, -5, 5 }, qd[3] = { 1, 36, 336 };
    M->Q = lin3(c, 3, qn, qd, qf);
}
