/* ffva: see ffva.h */
#include "ffva.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *m) { fprintf(stderr, "ffva: %s\n", m); exit(2); }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory"); return p; }
static void *xcalloc(size_t n, size_t s) { void *p = calloc(n ? n : 1, s ? s : 1); if (!p) die("out of memory"); return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n ? n : 1); if (!p) die("out of memory"); return p; }

/* ---------------- arithmetic (p < 2^31) ---------------- */
u64 ff_add(const ff_ctx *c, u64 a, u64 b) { u64 s = a + b; return s >= c->p ? s - c->p : s; }
u64 ff_sub(const ff_ctx *c, u64 a, u64 b) { return a >= b ? a - b : a + c->p - b; }
u64 ff_mul(const ff_ctx *c, u64 a, u64 b) { return (a * b) % c->p; }
static u64 powm(u64 a, u64 e, u64 p) { u64 r = 1; a %= p; while (e) { if (e & 1) r = r * a % p; a = a * a % p; e >>= 1; } return r; }
u64 ff_inv(const ff_ctx *c, u64 a) { if (a % c->p == 0) die("inverse of 0"); return powm(a, c->p - 2, c->p); }
u64 ff_frac(const ff_ctx *c, long num, long den) {
    long long n = num % (long long)c->p; if (n < 0) n += c->p;
    long long d = den % (long long)c->p; if (d < 0) d += c->p;
    return ff_mul(c, (u64)n, ff_inv(c, (u64)d));
}
static u64 fromll(const ff_ctx *c, long long x) { long long r = x % (long long)c->p; if (r < 0) r += c->p; return (u64)r; }

/* ---------------- Fock spaces ---------------- */
static u64 shash(const ff_state *s) {
    u64 h = 1469598103934665603ULL ^ s->f;
    for (int i = 1; i <= FF_NB; i++) { h ^= s->b[i]; h *= 1099511628211ULL; }
    return h;
}
static int seq(const ff_state *a, const ff_state *b) { return a->f == b->f && memcmp(a->b, b->b, sizeof a->b) == 0; }

int ff_index(const ff_space *S, const ff_state *s) {
    if (S->n == 0) return -1;
    u64 h = shash(s) & (u64)(S->hsize - 1);
    while (S->hk[h] >= 0) { if (seq(&S->st[S->hk[h]], s)) return S->hk[h]; h = (h + 1) & (u64)(S->hsize - 1); }
    return -1;
}

typedef struct { ff_state *st; int n, cap; } stvec;
static void push(stvec *v, const ff_state *s) { if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 64; v->st = xrealloc(v->st, v->cap * sizeof(ff_state)); } v->st[v->n++] = *s; }

static void gen_bos(stvec *out, ff_state *cur, int rem, int mx) {         /* partitions of rem into parts <= mx */
    if (rem == 0) { push(out, cur); return; }
    for (int k = (mx < rem ? mx : rem); k >= 1; k--) { cur->b[k]++; gen_bos(out, cur, rem - k, k); cur->b[k]--; }
}
static void gen_fer(stvec *out, ff_state *cur, int rem2, int minr2, int bosw) {   /* distinct odd r2 >= minr2 summing to rem2 */
    if (rem2 == 0) { gen_bos(out, cur, bosw, bosw); return; }
    for (int r2 = minr2; r2 <= rem2; r2 += 2) {
        int k = (r2 - 1) / 2; if (k >= 64) die("fermion mode too high");
        cur->f |= (1ULL << k); gen_fer(out, cur, rem2 - r2, r2 + 2, bosw); cur->f &= ~(1ULL << k);
    }
}
void ff_build_space(ff_space *S, int s2) {
    stvec v = {0};
    ff_state cur; memset(&cur, 0, sizeof cur);
    for (int f2 = 0; f2 <= s2; f2++) {
        if ((s2 - f2) % 2) continue;
        if ((s2 - f2) / 2 > FF_NB) continue;
        gen_fer(&v, &cur, f2, 1, (s2 - f2) / 2);
    }
    S->n = v.n; S->st = v.st;
    S->hsize = 1; while (S->hsize < 2 * (v.n + 1)) S->hsize <<= 1;
    S->hk = xmalloc(sizeof(int) * S->hsize); for (int i = 0; i < S->hsize; i++) S->hk[i] = -1;
    for (int i = 0; i < v.n; i++) {
        u64 h = shash(&v.st[i]) & (u64)(S->hsize - 1);
        while (S->hk[h] >= 0) h = (h + 1) & (u64)(S->hsize - 1);
        S->hk[h] = i;
    }
}

ff_ctx *ff_new(u64 p, u64 kappa, u64 lambda, int s2max) {
    if (p >= (1ULL << 31)) die("modulus too large");
    if (s2max / 2 > FF_NB) die("s2max too large for FF_NB");
    ff_ctx *c = xcalloc(1, sizeof *c);
    c->p = p; c->kappa = kappa % p; c->lambda = lambda % p; c->s2max = s2max;
    c->sp = xcalloc(s2max + 1, sizeof(ff_space));
    for (int s2 = 0; s2 <= s2max; s2++) ff_build_space(&c->sp[s2], s2);
    c->memo_size = 1 << 16; c->memo = xcalloc(c->memo_size, sizeof *c->memo);
    return c;
}

static void mat_free(ff_mat *M) { if (!M) return; free(M->rp); free(M->ci); free(M->v); free(M); }

void ff_free(ff_ctx *c) {
    for (int s2 = 0; s2 <= c->s2max; s2++) { free(c->sp[s2].st); free(c->sp[s2].hk); }
    free(c->sp);
    for (size_t i = 0; i < c->memo_size; i++) if (c->memo[i].used) mat_free(c->memo[i].M);
    free(c->memo); free(c);
}

/* ---------------- sparse matrices ---------------- */
typedef struct {            /* row-by-row builder with a dense accumulator */
    int nr, nc; int *rp; int *ci; u64 *v; size_t nnz, cap;
    u64 *acc; int *mark; int *touched; int nt; int cur;
} builder;
static void b_init(builder *b, int nr, int nc) {
    memset(b, 0, sizeof *b); b->nr = nr; b->nc = nc; b->rp = xcalloc(nr + 1, sizeof(int));
    b->acc = xcalloc(nc, sizeof(u64)); b->mark = xmalloc(sizeof(int) * (nc ? nc : 1)); for (int i = 0; i < nc; i++) b->mark[i] = -1;
    b->touched = xmalloc(sizeof(int) * (nc ? nc : 1)); b->cur = 0;
}
static void b_addto(builder *b, const ff_ctx *c, int col, u64 x) {
    if (x == 0) return;
    if (b->mark[col] != b->cur) { b->mark[col] = b->cur; b->acc[col] = 0; b->touched[b->nt++] = col; }
    b->acc[col] = ff_add(c, b->acc[col], x);
}
static int cmpint(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static void b_endrow(builder *b) {
    qsort(b->touched, b->nt, sizeof(int), cmpint);
    for (int t = 0; t < b->nt; t++) {
        int col = b->touched[t]; if (b->acc[col] == 0) continue;
        if (b->nnz == b->cap) { b->cap = b->cap ? 2 * b->cap : 1024; b->ci = xrealloc(b->ci, b->cap * sizeof(int)); b->v = xrealloc(b->v, b->cap * sizeof(u64)); }
        b->ci[b->nnz] = col; b->v[b->nnz] = b->acc[col]; b->nnz++;
    }
    b->nt = 0; b->cur++; b->rp[b->cur] = (int)b->nnz;
}
static ff_mat *b_finish(builder *b) {
    free(b->acc); free(b->mark); free(b->touched);
    if (b->nnz == 0) { free(b->rp); free(b->ci); free(b->v); return NULL; }
    ff_mat *M = xmalloc(sizeof *M); M->nr = b->nr; M->nc = b->nc; M->rp = b->rp; M->ci = b->ci; M->v = b->v; return M;
}

/* we build matrices by columns of the source naturally (apply to each source state); store transposed builder:
   for free modes we produce triplets (row, col, val) and assemble */
typedef struct { int r, c; u64 v; } trip;
static int cmptrip(const void *a, const void *b) {
    const trip *x = a, *y = b; if (x->r != y->r) return (x->r > y->r) - (x->r < y->r); return (x->c > y->c) - (x->c < y->c);
}
static ff_mat *from_trips(const ff_ctx *c, trip *t, size_t n, int nr, int nc) {
    if (n == 0) return NULL;
    qsort(t, n, sizeof(trip), cmptrip);
    builder b; b_init(&b, nr, nc);
    size_t i = 0;
    for (int r = 0; r < nr; r++) {
        while (i < n && t[i].r == r) { b_addto(&b, c, t[i].c, t[i].v); i++; }
        b_endrow(&b);
    }
    return b_finish(&b);
}

/* C = A B (A: t x m, B: m x s), either may be NULL (zero) */
static ff_mat *mat_mul(const ff_ctx *c, const ff_mat *A, const ff_mat *B) {
    if (!A || !B) return NULL;
    if (A->nc != B->nr) die("mat_mul: shape");
    builder b; b_init(&b, A->nr, B->nc);
    for (int i = 0; i < A->nr; i++) {
        for (int q = A->rp[i]; q < A->rp[i + 1]; q++) {
            int k = A->ci[q]; u64 a = A->v[q];
            for (int r = B->rp[k]; r < B->rp[k + 1]; r++) b_addto(&b, c, B->ci[r], ff_mul(c, a, B->v[r]));
        }
        b_endrow(&b);
    }
    return b_finish(&b);
}
/* sum of scaled matrices of one shape */
static ff_mat *mat_lin(const ff_ctx *c, int k, const u64 *s, const ff_mat **M, int nr, int nc) {
    builder b; b_init(&b, nr, nc);
    for (int i = 0; i < nr; i++) {
        for (int t = 0; t < k; t++) {
            const ff_mat *X = M[t]; if (!X || s[t] == 0) continue;
            if (X->nr != nr || X->nc != nc) die("mat_lin: shape");
            for (int q = X->rp[i]; q < X->rp[i + 1]; q++) b_addto(&b, c, X->ci[q], ff_mul(c, s[t], X->v[q]));
        }
        b_endrow(&b);
    }
    return b_finish(&b);
}

void ff_matvec(const ff_ctx *c, const ff_mat *M, const u64 *x, u64 *y) {
    for (int i = 0; i < M->nr; i++) {
        u64 s = 0;
        for (int q = M->rp[i]; q < M->rp[i + 1]; q++) s = (s + M->v[q] * x[M->ci[q]]) % c->p;
        y[i] = s;
    }
}

/* ---------------- free modes ---------------- */
static ff_mat *boson_mode(ff_ctx *c, int n, int s2) {
    int t2 = s2 - 2 * n;
    if (t2 < 0) return NULL;
    if (t2 > c->s2max) die("boson mode leaves the truncation");
    const ff_space *S = &c->sp[s2], *Tt = &c->sp[t2];
    if (n == 0) {
        if (c->lambda == 0) return NULL;
        trip *t = xmalloc(sizeof(trip) * (S->n ? S->n : 1));
        for (int i = 0; i < S->n; i++) { t[i].r = i; t[i].c = i; t[i].v = c->lambda; }
        ff_mat *M = from_trips(c, t, S->n, Tt->n, S->n); free(t); return M;
    }
    trip *t = xmalloc(sizeof(trip) * (S->n ? S->n : 1)); size_t nt = 0;
    for (int i = 0; i < S->n; i++) {
        ff_state s = S->st[i]; u64 v;
        if (n < 0) {
            if (-n > FF_NB) die("boson index too high");
            s.b[-n]++; v = 1;
        } else {
            if (n > FF_NB || s.b[n] == 0) continue;
            v = ff_mul(c, c->kappa, fromll(c, (long long)n * s.b[n])); s.b[n]--;
        }
        int j = ff_index(Tt, &s); if (j < 0) die("boson: target state missing");
        t[nt].r = j; t[nt].c = i; t[nt].v = v; nt++;
    }
    ff_mat *M = from_trips(c, t, nt, Tt->n, S->n); free(t); return M;
}
static ff_mat *fermion_mode(ff_ctx *c, int n, int s2) {                 /* psi_(n) = psi_{n + 1/2}: r2 = 2n + 1 */
    int r2 = 2 * n + 1, t2 = s2 - r2;
    if (t2 < 0) return NULL;
    if (t2 > c->s2max) die("fermion mode leaves the truncation");
    const ff_space *S = &c->sp[s2], *Tt = &c->sp[t2];
    trip *t = xmalloc(sizeof(trip) * (S->n ? S->n : 1)); size_t nt = 0;
    int k = ((r2 < 0 ? -r2 : r2) - 1) / 2; if (k >= 64) die("fermion index too high");
    u64 bit = 1ULL << k;
    for (int i = 0; i < S->n; i++) {
        ff_state s = S->st[i];
        int below = __builtin_popcountll(s.f & (bit - 1));
        if (r2 < 0) { if (s.f & bit) continue; s.f |= bit; }
        else { if (!(s.f & bit)) continue; s.f &= ~bit; }
        int j = ff_index(Tt, &s); if (j < 0) die("fermion: target state missing");
        t[nt].r = j; t[nt].c = i; t[nt].v = (below & 1) ? c->p - 1 : 1; nt++;
    }
    ff_mat *M = from_trips(c, t, nt, Tt->n, S->n); free(t); return M;
}

/* ---------------- fields ---------------- */
static ff_field *newf(ff_ctx *c, int type, int h2, int odd) { ff_field *F = xcalloc(1, sizeof *F); F->type = type; F->h2 = h2; F->odd = odd; F->id = c->nfields++; return F; }
ff_field *ff_bos(ff_ctx *c) { return newf(c, F_BOS, 2, 0); }
ff_field *ff_fer(ff_ctx *c) { return newf(c, F_FER, 1, 1); }
ff_field *ff_der(ff_ctx *c, ff_field *A, int k) { ff_field *F = newf(c, F_DER, A->h2 + 2 * k, A->odd); F->A = A; F->k = k; return F; }
ff_field *ff_nop(ff_ctx *c, ff_field *A, ff_field *B) { ff_field *F = newf(c, F_NOP, A->h2 + B->h2, A->odd ^ B->odd); F->A = A; F->B = B; return F; }
ff_field *ff_iter(ff_ctx *c, ff_field *A, int m, ff_field *B) { ff_field *F = newf(c, F_ITER, A->h2 + B->h2 - 2 * (m + 1), A->odd ^ B->odd); F->A = A; F->B = B; F->m = m; return F; }
ff_field *ff_lin(ff_ctx *c, int n, const u64 *coef, ff_field **Fs) {
    ff_field *F = newf(c, F_LIN, Fs[0]->h2, Fs[0]->odd); F->nlin = n;
    F->coef = xmalloc(sizeof(u64) * n); memcpy(F->coef, coef, sizeof(u64) * n);
    F->lin = xmalloc(sizeof(ff_field *) * n); memcpy(F->lin, Fs, sizeof(ff_field *) * n);
    for (int i = 0; i < n; i++) if (Fs[i]->h2 != F->h2 || Fs[i]->odd != F->odd) die("ff_lin: mixed weights");
    return F;
}

static size_t memo_slot(ff_ctx *c, int id, int n, int s2) {
    u64 h = ((u64)(unsigned)id * 0x9E3779B97F4A7C15ULL) ^ ((u64)(unsigned)(n + 100000) * 0xC2B2AE3D27D4EB4FULL) ^ ((u64)(unsigned)s2 * 0x165667B19E3779F9ULL);
    size_t i = h & (c->memo_size - 1);
    while (c->memo[i].used && !(c->memo[i].id == id && c->memo[i].n == n && c->memo[i].s2 == s2)) i = (i + 1) & (c->memo_size - 1);
    return i;
}
static void memo_grow(ff_ctx *c) {
    struct memo_ent *old = c->memo; size_t osz = c->memo_size;
    c->memo_size *= 2; c->memo = xcalloc(c->memo_size, sizeof *c->memo); c->memo_count = 0;
    for (size_t i = 0; i < osz; i++) if (old[i].used) { size_t j = memo_slot(c, old[i].id, old[i].n, old[i].s2); c->memo[j] = old[i]; c->memo_count++; }
    free(old);
}

static long long binom(int m, int j) { long long r = 1; for (int i = 0; i < j; i++) r = r * (m - i) / (i + 1); return r; }

static ff_mat *compute_mode(ff_ctx *c, ff_field *F, int n, int s2) {
    int t2 = s2 + F->h2 - 2 * (n + 1);
    if (t2 < 0 || s2 < 0) return NULL;
    if (t2 > c->s2max) die("mode leaves the truncation (raise s2max)");
    int nr = c->sp[t2].n, nc = c->sp[s2].n;
    if (nr == 0 || nc == 0) return NULL;
    switch (F->type) {
    case F_BOS: return boson_mode(c, n, s2);
    case F_FER: return fermion_mode(c, n, s2);
    case F_DER: {               /* (d^k A)_(n) = (-1)^k n (n-1) ... (n-k+1) A_(n-k) */
        long long cf = 1; for (int i = 0; i < F->k; i++) cf *= -(long long)(n - i);
        if (cf == 0) return NULL;
        const ff_mat *X = ff_mode(c, F->A, n - F->k, s2); if (!X) return NULL;
        u64 s = fromll(c, cf); return mat_lin(c, 1, &s, &X, nr, nc);
    }
    case F_NOP: {               /* sum_{j<=-1} A_(j) B_(n-j-1) + sign sum_{j>=0} B_(n-j-1) A_(j) */
        ff_field *A = F->A, *B = F->B; u64 sign = (A->odd && B->odd) ? c->p - 1 : 1;
        int kmax = (s2 + B->h2) / 2 - 1, jmin = n - kmax - 1, jmax = (s2 + A->h2) / 2 - 1;
        int cap = 16, k = 0; const ff_mat **Ms = xmalloc(sizeof(ff_mat *) * cap); u64 *ss = xmalloc(sizeof(u64) * cap); ff_mat **own = xmalloc(sizeof(ff_mat *) * cap);
        for (int j = (jmin < 0 ? jmin : 0); j <= jmax; j++) {                    /* j <= -1: from jmin; j >= 0: from 0 */
            if (j <= -1 && j < jmin) continue;
            ff_mat *P = NULL;
            if (j <= -1) {
                const ff_mat *Bm = ff_mode(c, B, n - j - 1, s2); if (!Bm) continue;
                int u2 = s2 + B->h2 - 2 * (n - j);
                const ff_mat *Am = ff_mode(c, A, j, u2); if (!Am) continue;
                P = mat_mul(c, Am, Bm);
            } else {
                const ff_mat *Am = ff_mode(c, A, j, s2); if (!Am) continue;
                int u2 = s2 + A->h2 - 2 * (j + 1);
                const ff_mat *Bm = ff_mode(c, B, n - j - 1, u2); if (!Bm) continue;
                P = mat_mul(c, Bm, Am);
            }
            if (!P) continue;
            if (k == cap) { cap *= 2; Ms = xrealloc(Ms, sizeof(ff_mat *) * cap); ss = xrealloc(ss, sizeof(u64) * cap); own = xrealloc(own, sizeof(ff_mat *) * cap); }
            Ms[k] = P; own[k] = P; ss[k] = (j <= -1) ? 1 : sign; k++;
        }
        ff_mat *R = k ? mat_lin(c, k, ss, Ms, nr, nc) : NULL;
        for (int i = 0; i < k; i++) mat_free(own[i]);
        free(Ms); free(ss); free(own); return R;
    }
    case F_ITER: {              /* (A_(m)B)_(n) = sum_j (-1)^j C(m,j) [A_(m-j) B_(n+j) - (-1)^{m + |A||B|} B_(m+n-j) A_(j)] */
        ff_field *A = F->A, *B = F->B; int m = F->m;
        int s2sign = ((m & 1) ? -1 : 1) * ((A->odd && B->odd) ? -1 : 1);
        int cap = 2 * (m + 1), k = 0; const ff_mat **Ms = xmalloc(sizeof(ff_mat *) * cap); u64 *ss = xmalloc(sizeof(u64) * cap); ff_mat **own = xmalloc(sizeof(ff_mat *) * cap);
        for (int j = 0; j <= m; j++) {
            long long cf = ((j & 1) ? -1 : 1) * binom(m, j);
            const ff_mat *Bm = ff_mode(c, B, n + j, s2);
            if (Bm) {
                int u2 = s2 + B->h2 - 2 * (n + j + 1);
                const ff_mat *Am = ff_mode(c, A, m - j, u2);
                ff_mat *P = Am ? mat_mul(c, Am, Bm) : NULL;
                if (P) { Ms[k] = P; own[k] = P; ss[k] = fromll(c, cf); k++; }
            }
            const ff_mat *Am2 = ff_mode(c, A, j, s2);
            if (Am2) {
                int u2 = s2 + A->h2 - 2 * (j + 1);
                const ff_mat *Bm2 = ff_mode(c, B, m + n - j, u2);
                ff_mat *P = Bm2 ? mat_mul(c, Bm2, Am2) : NULL;
                if (P) { Ms[k] = P; own[k] = P; ss[k] = fromll(c, -cf * s2sign); k++; }
            }
        }
        ff_mat *R = k ? mat_lin(c, k, ss, Ms, nr, nc) : NULL;
        for (int i = 0; i < k; i++) mat_free(own[i]);
        free(Ms); free(ss); free(own); return R;
    }
    case F_LIN: {
        const ff_mat **Ms = xmalloc(sizeof(ff_mat *) * F->nlin);
        for (int i = 0; i < F->nlin; i++) Ms[i] = ff_mode(c, F->lin[i], n, s2);
        ff_mat *R = mat_lin(c, F->nlin, F->coef, Ms, nr, nc); free(Ms); return R;
    }
    }
    die("unknown field type"); return NULL;
}

const ff_mat *ff_mode(ff_ctx *c, ff_field *F, int n, int s2) {
    int t2 = s2 + F->h2 - 2 * (n + 1);
    if (s2 < 0 || t2 < 0) return NULL;
    size_t i = memo_slot(c, F->id, n, s2);
    if (c->memo[i].used) return c->memo[i].M;
    ff_mat *M = compute_mode(c, F, n, s2);
    if (2 * (c->memo_count + 1) > c->memo_size) { memo_grow(c); }
    i = memo_slot(c, F->id, n, s2);
    c->memo[i].used = 1; c->memo[i].id = F->id; c->memo[i].n = n; c->memo[i].s2 = s2; c->memo[i].M = M; c->memo_count++;
    return M;
}

u64 *ff_apply(ff_ctx *c, ff_field *F, int n, int s2, const u64 *x, int *t2) {
    *t2 = s2 + F->h2 - 2 * (n + 1);
    const ff_mat *M = ff_mode(c, F, n, s2);
    if (!M) return NULL;
    u64 *y = xcalloc(M->nr, sizeof(u64)); ff_matvec(c, M, x, y); return y;
}
