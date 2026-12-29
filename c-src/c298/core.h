/* core.h -- V_{A6} by blocks (level n, G2 torus weight (w0, w1) in Dynkin labels), the generators of the algebra U of No. 298,
 * modulo one prime p < 2^62 (the residue field of a prime ideal of degree one of F = Q(sqrt -11)).
 *
 * Lattice products through c-src/lvoa/lvoa.c (included: the key format, vertex operators and cocycle of voaclass.exotic.lvoa);
 * linear algebra modulo p on FLINT (nmod_mat), every entry a 64-bit residue; products modulo p by Shoup multiplication.
 *
 * Input (written by voaclass.exotic.c298_cert.write_input):
 *     p <prime>
 *     r 6
 *     G <36 integers>                 the Gram matrix of A6
 *     forms 2 1 <6 integers> <6 integers>    the two torus forms (Dynkin labels of the G2 weights)
 *     gens <count>                    then per generator: "gen <weight> <terms>", one line per term: key (beta, k, modes and
 *                                     indices as in lvoa) and the coefficient reduced modulo the prime ideal, in [0, p)
 */
#ifndef C301_CORE_H
#define C301_CORE_H
#define _GNU_SOURCE
#include "../lvoa/lvoa.c"
#include <stdio.h>
#include <time.h>
#include <flint/flint.h>
#include <flint/nmod_mat.h>
#include <flint/ulong_extras.h>
#include <flint/nmod.h>

#define RK 6
#define MAXO 8
#define KL (RK + 1 + 2 * MAXO)
#define TOPMAX 8
#define WOFF 64
#define WSPAN 128

typedef int64_t i64; typedef uint64_t u64; typedef unsigned __int128 u128;

static u64 P;
static nmod_t MOD;
static i64 GM[RK * RK];
static i64 FORM[2][RK];
static int TOP;
static double T0;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define LOG(...) do { fprintf(stderr, "[%8.1f] ", now() - T0); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)
#define DIE(...) do { fprintf(stderr, "FATAL: "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

static inline u64 mulm(u64 a, u64 b) { return nmod_mul(a, b, MOD); }
static inline u64 addm(u64 a, u64 b) { return nmod_add(a, b, MOD); }
static u64 invm(u64 a) { return n_invmod(a, P); }
static void *xmalloc(size_t n) { void *q = malloc(n ? n : 1); if (!q) DIE("out of memory (%zu bytes)", n); return q; }
static void *xcalloc(size_t n, size_t s) { void *q = calloc(n ? n : 1, s ? s : 1); if (!q) DIE("out of memory (%zu x %zu)", n, s); return q; }

/* a deterministic generator (splitmix64) for the random compressions: residues uniform enough in [0, p) */
static u64 RNG = 12345;
static u64 rnd64(void) { u64 z = (RNG += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static u64 rndp(void) { return rnd64() % P; }

/* ---------------- spans: reduced row echelon form, rows of residues, via FLINT on batches ---------------- */
typedef struct { int ncols, rank, cap; u64 *rows; int *piv; } Span;

static void span_init(Span *s, int ncols) { s->ncols = ncols; s->rank = 0; s->cap = 0; s->rows = NULL; s->piv = NULL; }
static void span_free(Span *s) { free(s->rows); free(s->piv); s->rows = NULL; s->piv = NULL; s->rank = s->cap = 0; }

/* add nb rows (residues < p); returns the increase of the rank.  Old basis + batch -> rref by FLINT. */
static int span_add(Span *s, const u64 *B, int nb) {
    if (nb <= 0 || s->ncols == 0) return 0;
    int n = s->ncols, tot = s->rank + nb;
    nmod_mat_t M; nmod_mat_init(M, tot, n, (mp_limb_t)P);
    for (int i = 0; i < s->rank; i++) memcpy(M->rows[i], s->rows + (size_t)i * n, sizeof(u64) * n);
    for (int i = 0; i < nb; i++) memcpy(M->rows[s->rank + i], B + (size_t)i * n, sizeof(u64) * n);
    slong rk = nmod_mat_rref(M);
    int old = s->rank;
    if (rk > s->cap) { s->cap = (int)rk; s->rows = realloc(s->rows, (size_t)rk * n * sizeof(u64)); s->piv = realloc(s->piv, (size_t)rk * sizeof(int));
        if (!s->rows || !s->piv) DIE("span realloc"); }
    for (slong i = 0; i < rk; i++) {
        int pv = -1;
        memcpy(s->rows + (size_t)i * n, M->rows[i], sizeof(u64) * n);
        for (int j = 0; j < n; j++) if (M->rows[i][j]) { pv = j; break; }
        s->piv[i] = pv;
    }
    s->rank = (int)rk;
    nmod_mat_clear(M);
    return s->rank - old;
}

/* ---------------- lattice vectors and monomials ---------------- */
typedef struct { int nl, w0, w1; int8_t b[RK]; } LVec;
static LVec *LV; static int NLV;

static int lv_cmp(const void *x, const void *y) {
    const LVec *a = x, *b = y;
    if (a->nl != b->nl) return a->nl - b->nl;
    return memcmp(a->b, b->b, RK);
}
static void enum_lattice(void) {
    int B = 7, cap = 1 << 16; LV = xmalloc(sizeof(LVec) * cap); NLV = 0;
    int c[RK];
    long tot = 1; for (int i = 0; i < RK; i++) tot *= (2 * B + 1);
    for (long idx = 0; idx < tot; idx++) {
        long t = idx; for (int i = 0; i < RK; i++) { c[i] = (int)(t % (2 * B + 1)) - B; t /= (2 * B + 1); }
        i64 nrm = 0; for (int i = 0; i < RK; i++) for (int j = 0; j < RK; j++) nrm += (i64)c[i] * GM[i * RK + j] * c[j];
        if (nrm > 2 * TOP) continue;
        if (NLV == cap) { cap *= 2; LV = realloc(LV, sizeof(LVec) * cap); if (!LV) DIE("lattice vectors"); }
        LVec *v = &LV[NLV++]; v->nl = (int)(nrm / 2);
        i64 w0 = 0, w1 = 0; for (int j = 0; j < RK; j++) { w0 += FORM[0][j] * c[j]; w1 += FORM[1][j] * c[j]; }
        v->w0 = (int)w0; v->w1 = (int)w1; for (int i = 0; i < RK; i++) v->b[i] = (int8_t)c[i];
        if (abs(v->w0) >= WOFF || abs(v->w1) >= WOFF) DIE("weight range");
    }
    qsort(LV, NLV, sizeof(LVec), lv_cmp);
}

/* oscillator monomials of total mode k, sorted by decreasing (mode, index): encoded as [k_osc, m1, i1, ...] (1 + 2 MAXO bytes) */
typedef struct { int n; int8_t *e; } Monos;
static Monos MON[TOPMAX + 1];
static void mono_rec(int rem, int startm, int starti, int8_t *cur, int len, Monos *M, int *cap) {
    if (rem == 0) {
        if (M->n == *cap) { *cap *= 2; M->e = realloc(M->e, (size_t)(*cap) * (1 + 2 * MAXO)); if (!M->e) DIE("monomials"); }
        int8_t *d = M->e + (size_t)M->n * (1 + 2 * MAXO); memset(d, 0, 1 + 2 * MAXO); d[0] = (int8_t)len;
        memcpy(d + 1, cur, 2 * len); M->n++; return;
    }
    if (len >= MAXO) return;
    for (int m = (startm < rem ? startm : rem); m >= 1; m--)
        for (int i = (m == startm ? starti : RK - 1); i >= 0; i--) {
            cur[2 * len] = (int8_t)m; cur[2 * len + 1] = (int8_t)i;
            mono_rec(rem - m, m, i, cur, len + 1, M, cap);
        }
}
static void enum_monos(void) {
    for (int k = 0; k <= TOP; k++) { int cap = 64; MON[k].n = 0; MON[k].e = xmalloc((size_t)cap * (1 + 2 * MAXO)); int8_t cur[2 * MAXO];
        mono_rec(k, k, RK - 1, cur, 0, &MON[k], &cap); }
}

/* ---------------- blocks ---------------- */
typedef struct {
    int n, w0, w1, size;
    int8_t *enc;            /* size x KL */
    LVOA *h;                /* lattice kernel with this block as target */
} Block;
static Block *BL; static int NB;
static int *BIDX;           /* (n, w0 + WOFF, w1 + WOFF) -> block index or -1 */
#define BI(n, w0, w1) BIDX[((n) * WSPAN + (w0) + WOFF) * WSPAN + (w1) + WOFF]
static int block_of(int n, int w0, int w1) {
    if (n < 0 || n > TOP || w0 <= -WOFF || w0 >= WOFF || w1 <= -WOFF || w1 >= WOFF) return -1;
    return BI(n, w0, w1);
}
static void build_blocks(void) {
    BIDX = xmalloc(sizeof(int) * (TOP + 1) * WSPAN * WSPAN);
    for (size_t i = 0; i < (size_t)(TOP + 1) * WSPAN * WSPAN; i++) BIDX[i] = -1;
    int cap = 256; BL = xcalloc((size_t)cap, sizeof(Block)); NB = 0;
    for (int n = 0; n <= TOP; n++)
        for (int v = 0; v < NLV; v++) {
            if (LV[v].nl > n) continue;
            int bi = BI(n, LV[v].w0, LV[v].w1);
            if (bi < 0) { if (NB == cap) { cap *= 2; BL = realloc(BL, sizeof(Block) * cap); if (!BL) DIE("blocks"); }
                bi = NB++; memset(&BL[bi], 0, sizeof(Block)); BL[bi].n = n; BL[bi].w0 = LV[v].w0; BL[bi].w1 = LV[v].w1; BI(n, LV[v].w0, LV[v].w1) = bi; }
            BL[bi].size += MON[n - LV[v].nl].n;
        }
    for (int bi = 0; bi < NB; bi++) { BL[bi].enc = xcalloc((size_t)BL[bi].size, KL); BL[bi].size = 0; }
    for (int n = 0; n <= TOP; n++)
        for (int v = 0; v < NLV; v++) {          /* LV sorted by (norm, beta); then the monomials */
            if (LV[v].nl > n) continue;
            Block *B = &BL[BI(n, LV[v].w0, LV[v].w1)];
            Monos *M = &MON[n - LV[v].nl];
            for (int k = 0; k < M->n; k++) {
                int8_t *d = B->enc + (size_t)B->size * KL;
                memcpy(d, LV[v].b, RK); memcpy(d + RK, M->e + (size_t)k * (1 + 2 * MAXO), 1 + 2 * MAXO);
                B->size++;
            }
        }
}
static LVOA *handle(Block *B) {
    if (!B->h) {
        B->h = lvoa_new(RK, GM, MAXO);
        if (!B->h || lvoa_set_modulus(B->h, (int64_t)P) || lvoa_set_out(B->h, B->enc, B->size)) DIE("lvoa handle (p must be a prime < 2^62)");
    }
    return B->h;
}
static int key_index(Block *B, const int8_t *key) { return (int)lookup(handle(B), key); }

/* ---------------- one key acting: the entries of a_(m) : block S -> block D (residues, den = 1) ---------------- */
typedef struct { int32_t *rows, *cols; i64 *num, *den; i64 cap; } Buf;
static Buf BUF;
static void buf_alloc(i64 cap) {
    free(BUF.rows); free(BUF.cols); free(BUF.num); free(BUF.den);
    BUF.cap = cap; BUF.rows = xmalloc(4 * cap); BUF.cols = xmalloc(4 * cap); BUF.num = xmalloc(8 * cap); BUF.den = xmalloc(8 * cap);
}
static i64 key_mode(Block *D, const int8_t *akey, int m, Block *S) {
    LVOA *h = handle(D);
    if (BUF.cap == 0) buf_alloc(1 << 16);
    for (;;) {
        i64 c = lvoa_block(h, akey, m, S->enc, S->size, BUF.cap, BUF.rows, BUF.cols, BUF.num, BUF.den);
        if (c >= 0) return c;
        if (c < -((i64)1 << 40)) DIE("lvoa error %lld (m=%d, S=(%d,%d,%d) -> D=(%d,%d,%d))", (long long)c, m, S->n, S->w0, S->w1, D->n, D->w0, D->w1);
        buf_alloc(-c + 1024);
    }
}

/* out (ns x D->size residues) += fac * a_(m) v for the rows v of Vs (ns x S->size); a a dense vector over the block A.
   Returns 0 if the target block is empty.  Shoup multiplication by the fixed structure constant of each entry. */
static int apply_mode(Block *A, const u64 *a, int m, Block *S, const u64 *Vs, int ns, Block *D, u64 *out, u64 fac) {
    if (!D || D->size == 0 || ns == 0) return 0;
    for (int t = 0; t < A->size; t++) {
        if (!a[t]) continue;
        i64 ne = key_mode(D, A->enc + (size_t)t * KL, m, S);
        u64 c = mulm(a[t], fac);
        for (i64 e = 0; e < ne; e++) {
            i64 nv = BUF.num[e] % (i64)P; if (nv < 0) nv += (i64)P;
            if (BUF.den[e] != 1) { i64 dv = BUF.den[e] % (i64)P; if (dv < 0) dv += (i64)P; nv = (i64)mulm((u64)nv, invm((u64)dv)); }
            u64 cv = mulm(c, (u64)nv); if (!cv) continue;
            u64 cvs = n_mulmod_precomp_shoup(cv, P);
            int r = BUF.rows[e], s = BUF.cols[e];
            for (int v = 0; v < ns; v++) {
                u64 x = Vs[(size_t)v * S->size + s];
                if (x) { u64 *o = &out[(size_t)v * D->size + r]; *o = addm(*o, n_mulmod_shoup(cv, x, cvs, P)); }
            }
        }
    }
    return 1;
}

/* ---------------- input ---------------- */
typedef struct { int g, bi; u64 *v; } Gen;     /* a generator: weight g, block bi, dense vector over the block */
static Gen *GENS; static int NGEN;

static void read_input(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) DIE("cannot open %s", path);
    char tok[64]; int r, nf; i64 D; unsigned long long pp;
    if (fscanf(f, "%63s %llu", tok, &pp) != 2) DIE("p");
    P = (u64)pp;
    if (P <= MAXW || P >= ((u64)1 << 62) || !n_is_prime(P)) DIE("p must be a prime between %d and 2^62", MAXW);
    nmod_init(&MOD, P);
    if (fscanf(f, "%63s %d", tok, &r) != 2 || r != RK) DIE("rank");
    if (fscanf(f, "%63s", tok) != 1) DIE("G");
    for (int i = 0; i < RK * RK; i++) if (fscanf(f, "%lld", (long long *)&GM[i]) != 1) DIE("G entries");
    if (fscanf(f, "%63s %d %lld", tok, &nf, (long long *)&D) != 3 || nf != 2 || D != 1) DIE("forms (need 2, D = 1)");
    for (int k = 0; k < 2; k++) for (int j = 0; j < RK; j++) if (fscanf(f, "%lld", (long long *)&FORM[k][j]) != 1) DIE("forms");
    LOG("p = %llu", (unsigned long long)P);
    enum_lattice(); enum_monos(); build_blocks();
    long tot = 0; int big = 0; for (int b = 0; b < NB; b++) { tot += BL[b].size; if (BL[b].size > big) big = BL[b].size; }
    LOG("lattice vectors %d, blocks %d, states %ld, largest block %d", NLV, NB, tot, big);
    if (fscanf(f, "%63s %d", tok, &NGEN) != 2) DIE("gens");
    GENS = xcalloc((size_t)NGEN, sizeof(Gen));
    for (int gi = 0; gi < NGEN; gi++) {
        int g, nt; if (fscanf(f, "%63s %d %d", tok, &g, &nt) != 3) DIE("gen header");
        GENS[gi].g = g; GENS[gi].bi = -1;
        for (int t = 0; t < nt; t++) {
            int8_t key[KL]; memset(key, 0, KL); int x;
            for (int i = 0; i < RK; i++) { if (fscanf(f, "%d", &x) != 1) DIE("key"); key[i] = (int8_t)x; }
            int k; if (fscanf(f, "%d", &k) != 1 || k > MAXO) DIE("osc count"); key[RK] = (int8_t)k;
            for (int s = 0; s < 2 * k; s++) { if (fscanf(f, "%d", &x) != 1) DIE("osc"); key[RK + 1 + s] = (int8_t)x; }
            unsigned long long c; if (fscanf(f, "%llu", &c) != 1 || c >= P) DIE("coefficient (a residue in [0, p))");
            i64 w0 = 0, w1 = 0; for (int j = 0; j < RK; j++) { w0 += FORM[0][j] * key[j]; w1 += FORM[1][j] * key[j]; }
            int bi = block_of(g, (int)w0, (int)w1); if (bi < 0) DIE("generator outside the blocks");
            if (GENS[gi].bi < 0) { GENS[gi].bi = bi; GENS[gi].v = xcalloc((size_t)BL[bi].size, sizeof(u64)); }
            else if (GENS[gi].bi != bi) DIE("generator %d is not homogeneous for the torus", gi);
            int idx = key_index(&BL[bi], key); if (idx < 0) DIE("generator key not in its block");
            GENS[gi].v[idx] = (u64)c;
        }
    }
    fclose(f);
}
#endif
