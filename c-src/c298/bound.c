/* bound: the magnitude bound of the multimodular strong-generation certificate of No. 298.  The bound is computed rigorously: the row
 * sums are exact integers, every other quantity is an upper bound kept as an arf (FLINT/Arb arbitrary-precision float) with every
 * operation rounded upwards (all quantities are non-negative), and log10 B is the upper end of an arb ball ("bound_log10", rounded up
 * to 3 decimals).  The original double-precision evaluation with relative margins is still printed in the table "log10" for comparison.
 *
 *   c298_bound GENS_EXACT W0 W1          (written by voaclass.exotic.c298_cert.write_exact; W0 W1 = the torus weight of the block
 *                                         of weight 7, (1, 1))
 *
 * Letters: the 14 currents, omega and an integral basis of the seven-plet Y over Z[r], r^2 = -11 (the weight vectors y_i obtained
 * from the exact seed by the lowering current zero modes f1, f2, each divided by the content of its coordinates).
 * For a raising word A on 1 and a raising word B on n (n in an integral spanning set of N_1 = the non-adjoint g2-isotypic part of
 * V_1), and zeta empty or a letter y_(2) (weight <= 5): Delta^(#letters) (B n, zeta A 1) lies in Z[r] and is bounded by
 *    upA[w] * mu(zeta) * upB[w] * S_w,   S_w = (block size) * (a bound for the row sums of the Gram matrix of the monomial basis),
 * upA, upB the maxima over chains of  mu(t_(m)) = sum_keys |t_key| * (row sum of Delta * key_(m)), Delta the lcm of the denominators
 * (|t_key| the larger absolute value in the two complex embeddings).  Weights <= 5: every block.  Weight 7: the target block
 * (7; w0, w1) for A and (7; -w0, -w1) for B, weight 6 the blocks that lead there with one raising letter.  Also checks exactly:
 * L_1 y = 0, x_(1) y = 0, the orbit; prints log10 of the bound (one JSON object on stdout).  The program of the original
 * computation, on c-src/lvoa. */
#include "core.h"
#include <math.h>
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <flint/fmpz_vec.h>
#include <flint/fmpq_mat.h>
#include <flint/arf.h>
#include <flint/arb.h>

#define RPREC 256
static void fmpz_set_i128(fmpz_t z, i128 v) {                 /* exact */
    int neg = v < 0; unsigned __int128 u = neg ? -(unsigned __int128)v : (unsigned __int128)v;
    fmpz_set_ui(z, (ulong)(u >> 64)); fmpz_mul_2exp(z, z, 64); fmpz_add_ui(z, z, (ulong)(u & 0xFFFFFFFFFFFFFFFFULL)); if (neg) fmpz_neg(z, z);
}
/* an upper bound for |a + b r| = sqrt(a^2 + 11 b^2), r^2 = -11 (the larger absolute value in the two complex embeddings: they agree) */
static void cabs_up(arf_t out, i128 a, i128 b) {
    fmpz_t x, y; fmpz_init(x); fmpz_init(y); fmpz_set_i128(x, a); fmpz_set_i128(y, b);
    fmpz_mul(x, x, x); fmpz_mul(y, y, y); fmpz_mul_ui(y, y, 11); fmpz_add(x, x, y);
    arf_t t; arf_init(t); arf_set_fmpz(t, x); arf_sqrt(out, t, RPREC, ARF_RND_UP); arf_clear(t); fmpz_clear(x); fmpz_clear(y);
}

#define DELTA0 ((i64)720720 * 17 * 19 * 23)


typedef struct { int g, bi, nk; int *idx; i128 *a, *b; } Elt;     /* sum (a + b r) state[idx] over the block bi */
static Elt E[64]; static int NE;

static i64 gcdll(i64 a, i64 b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { i64 t = a % b; a = b; b = t; } return a; }
static i128 gcdq(i128 a, i128 b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { i128 t = a % b; a = b; b = t; } return a; }
static double cabs_r(i128 a, i128 b) { long double x = (long double)a, y = (long double)b; return (double)(sqrtl(x * x + 11.0L * y * y) * (1 + 1e-15L)); }

static LVOA **HX;
static LVOA *hx(int bi) { if (!HX[bi]) { Block *B = &BL[bi]; HX[bi] = lvoa_new(RK, GM, MAXO); if (!HX[bi] || lvoa_set_out(HX[bi], B->enc, B->size)) DIE("lvoa"); } return HX[bi]; }
static Buf XB;
static i64 xmode(int di, const int8_t *akey, int m, int si) {
    if (XB.cap == 0) { XB.cap = 1 << 20; XB.rows = xmalloc(4 * XB.cap); XB.cols = xmalloc(4 * XB.cap); XB.num = xmalloc(8 * XB.cap); XB.den = xmalloc(8 * XB.cap); }
    for (;;) {
        i64 c = lvoa_block(hx(di), akey, m, BL[si].enc, BL[si].size, XB.cap, XB.rows, XB.cols, XB.num, XB.den);
        if (c >= 0) return c;
        if (c < -((i64)1 << 40)) DIE("lvoa error %lld (m=%d)", (long long)c, m);
        free(XB.rows); free(XB.cols); free(XB.num); free(XB.den);
        XB.cap = -c + 1024; XB.rows = xmalloc(4 * XB.cap); XB.cols = xmalloc(4 * XB.cap); XB.num = xmalloc(8 * XB.cap); XB.den = xmalloc(8 * XB.cap);
    }
}
static i64 DELTA = 1;

/* exact image of an element under key-wise mode m into block di: dense (a, b) arrays times a common denominator den (returned) */
static void elt_mode(const Elt *x, int m, int dg, int di, i128 *oa, i128 *ob, i64 *den) {
    /* apply (g-th current / omega element dg) mode m to x: here dg indexes E */
    const Elt *A = &E[dg];
    int sz = BL[di].size; for (int j = 0; j < sz; j++) oa[j] = ob[j] = 0;
    i64 D = 1;
    for (int t = 0; t < A->nk; t++) {
        i64 ne = xmode(di, BL[A->bi].enc + (size_t)A->idx[t] * KL, m, x->bi);
        for (i64 e = 0; e < ne; e++) { i64 d = XB.den[e]; D = D / gcdll(D, d) * d; }
    }
    for (int t = 0; t < A->nk; t++) {
        i64 ne = xmode(di, BL[A->bi].enc + (size_t)A->idx[t] * KL, m, x->bi);
        for (i64 e = 0; e < ne; e++) {
            int col = XB.cols[e], row = XB.rows[e];
            /* is col in x? */
            for (int s = 0; s < x->nk; s++) if (x->idx[s] == col) {
                i128 f = (i128)XB.num[e] * (D / XB.den[e]);
                /* (A_a + A_b r)(x_a + x_b r) = (Aa xa - 11 Ab xb) + (Aa xb + Ab xa) r */
                i128 Aa = A->a[t], Ab = A->b[t], xa = x->a[s], xb = x->b[s];
                oa[row] += f * (Aa * xa - 11 * Ab * xb); ob[row] += f * (Aa * xb + Ab * xa);
            }
        }
    }
    *den = D;
}
static void set_elt_from_dense(Elt *x, int g, int bi, i128 *a, i128 *b) {
    int sz = BL[bi].size, nk = 0; i128 c = 0;
    for (int j = 0; j < sz; j++) { if (a[j] || b[j]) nk++; c = gcdq(c, gcdq(a[j], b[j])); }
    x->g = g; x->bi = bi; x->nk = nk; x->idx = xmalloc(sizeof(int) * nk); x->a = xmalloc(sizeof(i128) * nk); x->b = xmalloc(sizeof(i128) * nk);
    int k = 0; for (int j = 0; j < sz; j++) if (a[j] || b[j]) { x->idx[k] = j; x->a[k] = a[j] / c; x->b[k] = b[j] / c; k++; }
}
static double sigma(const Elt *x) { double s = 0; for (int k = 0; k < x->nk; k++) s += cabs_r(x->a[k], x->b[k]); return s; }
static double maxabs(const Elt *x) { double s = 0; for (int k = 0; k < x->nk; k++) { double v = cabs_r(x->a[k], x->b[k]); if (v > s) s = v; } return s; }

/* row sums: for key (block kb, index ki), mode m, source weight s, the max over admissible targets of the row sum of DELTA0*|entry| */
static int allowed_target(int n, int w0, int w1);
static int TW0, TW1;
static i128 KEYROW_EXACT;                                        /* the exact maximal row sum of the last keyrow call */
static double keyrow(int kb, int ki, int m, int s) {
    int gw = BL[kb].n; int n2 = gw + s - m - 1;
    double best = 0; KEYROW_EXACT = 0;
    for (int si = 0; si < NB; si++) {
        if (BL[si].n != s) continue;
        int di = block_of(n2, BL[si].w0 + BL[kb].w0, BL[si].w1 + BL[kb].w1); if (di < 0) continue;
        if (!allowed_target(n2, BL[di].w0, BL[di].w1)) continue;
        i64 ne = xmode(di, BL[kb].enc + (size_t)ki * KL, m, si);
        if (ne == 0) continue;
        i128 *rs = xcalloc((size_t)BL[di].size, sizeof(i128));
        for (i64 e = 0; e < ne; e++) {
            i64 d = XB.den[e]; if (DELTA0 % d) DIE("denominator %lld does not divide DELTA0", (long long)d);
            DELTA = DELTA / gcdll(DELTA, d) * d;
            i128 v = (i128)XB.num[e] * (DELTA0 / d); if (v < 0) v = -v; rs[XB.rows[e]] += v;
        }
        for (int r = 0; r < BL[di].size; r++) { double v = (double)rs[r]; if (v > best) best = v; if (rs[r] > KEYROW_EXACT) KEYROW_EXACT = rs[r]; }
        free(rs);
    }
    return best * (1 + 1e-12);
}

static int is_root_or_zero(int a, int b) {
    static const int R[13][2] = {{0,0},{2,-1},{-2,1},{-3,2},{3,-2},{-1,1},{1,-1},{1,0},{-1,0},{3,-1},{-3,1},{0,1},{0,-1}};
    for (int i = 0; i < 13; i++) if (R[i][0] == a && R[i][1] == b) return 1;
    return 0;
}
static int allowed_target(int n, int w0, int w1) {
    if (n <= 5) return 1;
    if (n == 6) return is_root_or_zero(w0 - TW0, w1 - TW1) || is_root_or_zero(w0 + TW0, w1 + TW1);
    if (n == 7) return (w0 == TW0 && w1 == TW1) || (w0 == -TW0 && w1 == -TW1);
    return 0;
}

static double gram_row_bound(int w, int r) {
    /* max over partitions (n_1 >= ... >= n_l) of w of l! 2^l prod n_s r^l */
    double best = 1;
    int parts[16]; int np;
    /* simple recursion */
    void rec(int rem, int mx, int l, double prod) {
        if (l) { double f = 1; for (int i = 2; i <= l; i++) f *= i; double v = f * pow(2, l) * prod * pow(r, l); if (v > best) best = v; }
        for (int q = (rem < mx ? rem : mx); q >= 1; q--) rec(rem - q, q, l + 1, prod * q);
    }
    (void)parts; (void)np;
    rec(w, w, 0, 1);
    return best;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: i2bound GENS_EXACT W0 W1\n"); return 1; }
    T0 = now(); TOP = 7; P = 0; TW0 = atoi(argv[2]); TW1 = atoi(argv[3]);
    FILE *f = fopen(argv[1], "r"); if (!f) DIE("open");
    char tok[64]; int r, nf; i64 Dd;
    if (fscanf(f, "%63s %d", tok, &r) != 2 || r != RK) DIE("r");
    if (fscanf(f, "%63s", tok) != 1) DIE("G"); for (int i = 0; i < RK * RK; i++) if (fscanf(f, "%lld", (long long *)&GM[i]) != 1) DIE("G");
    if (fscanf(f, "%63s %d %lld", tok, &nf, (long long *)&Dd) != 3) DIE("forms");
    for (int k = 0; k < 2; k++) for (int j = 0; j < RK; j++) if (fscanf(f, "%lld", (long long *)&FORM[k][j]) != 1) DIE("forms");
    enum_lattice(); enum_monos(); build_blocks();
    HX = xcalloc((size_t)NB, sizeof(LVOA *));
    long tot = 0; for (int b = 0; b < NB; b++) tot += BL[b].size;
    LOG("blocks %d, states %ld", NB, tot);
    int ng; if (fscanf(f, "%63s %d", tok, &ng) != 2) DIE("gens");
    Elt seed0, seed1; int haveY = 0;
    for (int gi = 0; gi < ng; gi++) {
        int g, nt; char kind[8]; if (fscanf(f, "%63s %d %d %7s", tok, &g, &nt, kind) != 4) DIE("gen");
        i64 ya = 0, yb = 0, yd = 1; if (kind[0] == 'Y') if (fscanf(f, "%lld %lld %lld", (long long *)&ya, (long long *)&yb, (long long *)&yd) != 3) DIE("Y");
        int bi = -1; int *idx = xmalloc(sizeof(int) * nt); i64 *n0 = xmalloc(8 * nt), *d0 = xmalloc(8 * nt), *n1 = xmalloc(8 * nt), *d1 = xmalloc(8 * nt);
        for (int t = 0; t < nt; t++) {
            int8_t key[KL]; memset(key, 0, KL); int x;
            for (int i = 0; i < RK; i++) { if (fscanf(f, "%d", &x) != 1) DIE("key"); key[i] = (int8_t)x; }
            int k; if (fscanf(f, "%d", &k) != 1) DIE("k"); key[RK] = (int8_t)k;
            for (int s = 0; s < 2 * k; s++) { if (fscanf(f, "%d", &x) != 1) DIE("osc"); key[RK + 1 + s] = (int8_t)x; }
            long long a, b, c, d;
            if (fscanf(f, "%lld/%lld", &a, &b) != 2) DIE("coef"); n0[t] = a; d0[t] = b; n1[t] = 0; d1[t] = 1;
            if (kind[0] == 'Y') { if (fscanf(f, "%lld/%lld", &c, &d) != 2) DIE("coef2"); n1[t] = c; d1[t] = d; }
            i64 w0 = 0, w1 = 0; for (int j = 0; j < RK; j++) { w0 += FORM[0][j] * key[j]; w1 += FORM[1][j] * key[j]; }
            int b2 = block_of(g, (int)(w0 / Dd), (int)(w1 / Dd)); if (b2 < 0) DIE("block");
            if (bi < 0) bi = b2; else if (bi != b2) DIE("inhomogeneous");
            idx[t] = (int)lookup(hx(bi), key); if (idx[t] < 0) DIE("key not found");
        }
        i64 L = 1; for (int t = 0; t < nt; t++) { L = L / gcdll(L, d0[t]) * d0[t]; L = L / gcdll(L, d1[t]) * d1[t]; }
        int sz = BL[bi].size; i128 *A = xcalloc(sz, sizeof(i128)), *B = xcalloc(sz, sizeof(i128));
        if (kind[0] == 'Q') { for (int t = 0; t < nt; t++) A[idx[t]] = (i128)n0[t] * (L / d0[t]); set_elt_from_dense(&E[NE++], g, bi, A, B); }
        else {
            /* yd * (ab c0 + c1) = (ya c0 + yd c1) + yb c0 r */
            for (int t = 0; t < nt; t++) { i128 c0 = (i128)n0[t] * (L / d0[t]), c1 = (i128)n1[t] * (L / d1[t]); A[idx[t]] = ya * c0 + yd * c1; B[idx[t]] = yb * c0; }
            set_elt_from_dense(&E[NE++], 3, bi, A, B);
            /* the two rational components separately, for L_1 */
            for (int j = 0; j < sz; j++) { A[j] = B[j] = 0; }
            i128 *Z = xcalloc(sz, sizeof(i128));
            for (int t = 0; t < nt; t++) A[idx[t]] = (i128)n0[t] * (L / d0[t]); set_elt_from_dense(&seed0, 3, bi, A, Z);
            for (int j = 0; j < sz; j++) A[j] = 0; for (int t = 0; t < nt; t++) A[idx[t]] = (i128)n1[t] * (L / d1[t]); set_elt_from_dense(&seed1, 3, bi, A, Z);
            free(Z); haveY = 1;
        }
        free(A); free(B); free(idx); free(n0); free(d0); free(n1); free(d1);
    }
    fclose(f);
    if (!haveY) DIE("no Y");
    int ecur[14], ncur = 0, eom = -1, eseed = -1;
    for (int i = 0; i < NE; i++) { if (E[i].g == 1) ecur[ncur++] = i; else if (E[i].g == 2) eom = i; else eseed = i; }
    LOG("elements: %d currents, omega, seed in block (%d;%d,%d)", ncur, BL[E[eseed].bi].n, BL[E[eseed].bi].w0, BL[E[eseed].bi].w1);
    int f1 = -1, f2 = -1; for (int i = 0; i < ncur; i++) { Block *B = &BL[E[ecur[i]].bi]; if (B->w0 == -2 && B->w1 == 1) f1 = ecur[i]; if (B->w0 == 3 && B->w1 == -2) f2 = ecur[i]; }
    if (f1 < 0 || f2 < 0) DIE("f1 f2");
    /* L_1 y = 0 exactly: omega_(2) on both rational components of the seed */
    {
        Elt *s[2] = {&seed0, &seed1}; long nz = 0;
        int di = block_of(2, BL[seed0.bi].w0, BL[seed0.bi].w1);
        i128 *oa = xmalloc(sizeof(i128) * BL[di].size), *ob = xmalloc(sizeof(i128) * BL[di].size); i64 den;
        for (int k = 0; k < 2; k++) { elt_mode(s[k], 2, eom, di, oa, ob, &den); for (int j = 0; j < BL[di].size; j++) if (oa[j] || ob[j]) nz++; }
        LOG("L_1 of the two rational components of the seed: %ld non-zero coordinates (0 required)", nz);
        printf("{\"L1_seed_nonzero\": %ld", nz); free(oa); free(ob);
        /* also: positive current modes on the seed vanish (affine primary) */
        long nzc = 0;
        for (int i = 0; i < ncur; i++) for (int k = 0; k < 2; k++) {
            int d1 = block_of(2, BL[seed0.bi].w0 + BL[E[ecur[i]].bi].w0, BL[seed0.bi].w1 + BL[E[ecur[i]].bi].w1); if (d1 < 0) continue;
            i128 *a = xmalloc(sizeof(i128) * BL[d1].size), *b = xmalloc(sizeof(i128) * BL[d1].size);
            elt_mode(s[k], 1, ecur[i], d1, a, b, &den); for (int j = 0; j < BL[d1].size; j++) if (a[j] || b[j]) nzc++; free(a); free(b);
        }
        printf(", \"x1_seed_nonzero\": %ld", nzc);
    }
    /* the orbit: (1,0) -f1-> (-1,1) -f2-> (2,-1) -f1-> (0,0) -f1-> (-2,1) -f2-> (1,-1) -f1-> (-1,0) */
    int chain[6] = {f1, f2, f1, f1, f2, f1};
    if (BL[E[eseed].bi].w0 != 1 || BL[E[eseed].bi].w1 != 0) DIE("seed is not the highest weight vector");
    int ey[7]; ey[0] = eseed;
    for (int c = 0; c < 6; c++) {
        Elt *x = &E[ey[c]]; Block *A = &BL[E[chain[c]].bi];
        int di = block_of(3, BL[x->bi].w0 + A->w0, BL[x->bi].w1 + A->w1);
        i128 *oa = xmalloc(sizeof(i128) * BL[di].size), *ob = xmalloc(sizeof(i128) * BL[di].size); i64 den;
        elt_mode(x, 0, chain[c], di, oa, ob, &den);
        set_elt_from_dense(&E[NE], 3, di, oa, ob); if (E[NE].nk == 0) DIE("orbit vanished");
        ey[c + 1] = NE++; free(oa); free(ob);
    }
    printf(", \"Y_basis\": [");
    for (int i = 0; i < 7; i++) printf("%s{\"block\": [%d, %d], \"keys\": %d, \"sigma_log10\": %.3f}", i ? ", " : "", BL[E[ey[i]].bi].w0, BL[E[ey[i]].bi].w1, E[ey[i]].nk, log10(sigma(&E[ey[i]])));
    printf("]");
    /* N_1 spanning set: columns of C - c_adj on V_1 */
    double ninf = 0; fmpz_t ninf_z; fmpz_init(ninf_z);
    {
        int nv = 0, off[64]; int bl1[64], nb1 = 0;
        for (int b = 0; b < NB; b++) if (BL[b].n == 1) { off[nb1] = nv; bl1[nb1++] = b; nv += BL[b].size; }
        fmpq_mat_t M[14]; for (int i = 0; i < 14; i++) { fmpq_mat_init(M[i], nv, nv); }
        for (int i = 0; i < 14; i++) {
            const Elt *A = &E[ecur[i]];
            for (int s = 0; s < nb1; s++) {
                int si = bl1[s]; int di = block_of(1, BL[si].w0 + BL[A->bi].w0, BL[si].w1 + BL[A->bi].w1); if (di < 0) continue;
                int dofs = -1; for (int q = 0; q < nb1; q++) if (bl1[q] == di) dofs = off[q];
                for (int t = 0; t < A->nk; t++) {
                    i64 ne = xmode(di, BL[A->bi].enc + (size_t)A->idx[t] * KL, 0, si);
                    for (i64 e = 0; e < ne; e++) {
                        fmpq_t v; fmpq_init(v); fmpq_set_si(v, XB.num[e], XB.den[e]); fmpz_t c; fmpz_init(c); fmpz_set_si(c, (slong)A->a[t]); fmpq_mul_fmpz(v, v, c);
                        fmpq_add(fmpq_mat_entry(M[i], dofs + XB.rows[e], off[s] + XB.cols[e]), fmpq_mat_entry(M[i], dofs + XB.rows[e], off[s] + XB.cols[e]), v);
                        fmpq_clear(v); fmpz_clear(c);
                    }
                }
            }
        }
        fmpq_mat_t Bf, Bi, T1, C; fmpq_mat_init(Bf, 14, 14); fmpq_mat_init(Bi, 14, 14); fmpq_mat_init(T1, nv, nv); fmpq_mat_init(C, nv, nv);
        for (int i = 0; i < 14; i++) for (int j = 0; j < 14; j++) { fmpq_mat_mul(T1, M[i], M[j]); fmpq_mat_trace(fmpq_mat_entry(Bf, i, j), T1); }
        if (!fmpq_mat_inv(Bi, Bf)) DIE("trace form singular");
        for (int i = 0; i < 14; i++) for (int j = 0; j < 14; j++) { fmpq_mat_mul(T1, M[i], M[j]); fmpq_mat_scalar_mul_fmpq(T1, T1, fmpq_mat_entry(Bi, i, j)); fmpq_mat_add(C, C, T1); }
        /* c_adj from a current vector */
        const Elt *x0 = &E[ecur[0]]; int xo = -1; for (int q = 0; q < nb1; q++) if (bl1[q] == x0->bi) xo = off[q];
        fmpq_mat_t xv, Cx; fmpq_mat_init(xv, nv, 1); fmpq_mat_init(Cx, nv, 1);
        for (int t = 0; t < x0->nk; t++) fmpq_set_si(fmpq_mat_entry(xv, xo + x0->idx[t], 0), (slong)x0->a[t], 1);
        fmpq_mat_mul(Cx, C, xv);
        fmpq_t cadj; fmpq_init(cadj); fmpq_div(cadj, fmpq_mat_entry(Cx, xo + x0->idx[0], 0), fmpq_mat_entry(xv, xo + x0->idx[0], 0));
        for (int i = 0; i < nv; i++) fmpq_sub(fmpq_mat_entry(C, i, i), fmpq_mat_entry(C, i, i), cadj);
        fmpq_mat_t Ct; fmpq_mat_init_set(Ct, C); slong rk = fmpq_mat_rref(Ct, Ct); fmpq_mat_clear(Ct);
        LOG("N_1 = image of (C - c_adj) on V_1: rank %ld (34 expected)", (long)rk);
        printf(", \"N1_rank\": %ld", (long)rk);
        /* columns scaled to primitive integer vectors */
        for (int j = 0; j < nv; j++) {
            fmpz_t L, g; fmpz_init_set_ui(L, 1); fmpz_init(g);
            for (int i = 0; i < nv; i++) fmpz_lcm(L, L, fmpq_denref(fmpq_mat_entry(C, i, j)));
            fmpz_zero(g);
            fmpz *col = _fmpz_vec_init(nv);
            for (int i = 0; i < nv; i++) { fmpz_divexact(col + i, L, fmpq_denref(fmpq_mat_entry(C, i, j))); fmpz_mul(col + i, col + i, fmpq_numref(fmpq_mat_entry(C, i, j))); fmpz_gcd(g, g, col + i); }
            if (!fmpz_is_zero(g)) for (int i = 0; i < nv; i++) { fmpz_divexact(col + i, col + i, g); double v = fabs(fmpz_get_d(col + i)); if (v > ninf) ninf = v;
                if (fmpz_cmpabs(col + i, ninf_z) > 0) fmpz_abs(ninf_z, col + i); }
            _fmpz_vec_clear(col, nv); fmpz_clear(L); fmpz_clear(g);
        }
        LOG("|n|_inf = %.0f", ninf);
    }
    /* mu for each class of letters, each mode, each source weight */
    int maxw = 7;
    double mu[4][24][8]; for (int c = 0; c < 4; c++) for (int m = 0; m < 24; m++) for (int s = 0; s < 8; s++) mu[c][m][s] = -1;  /* index m + 12 */
    arf_t MU[4][24][8]; int MUSET[4][24][8];
    for (int c = 0; c < 4; c++) for (int m = 0; m < 24; m++) for (int s = 0; s < 8; s++) { arf_init(MU[c][m][s]); MUSET[c][m][s] = 0; }
    arf_t at, ak, ap, atot; arf_init(at); arf_init(ak); arf_init(ap); arf_init(atot); fmpz_t zk; fmpz_init(zk);
    int cls[64]; int ne_all = 0; int elist[64];
    for (int i = 0; i < ncur; i++) { elist[ne_all] = ecur[i]; cls[ne_all++] = 1; }
    elist[ne_all] = eom; cls[ne_all++] = 2;
    for (int i = 0; i < 7; i++) { elist[ne_all] = ey[i]; cls[ne_all++] = 3; }
    for (int q = 0; q < ne_all; q++) {
        const Elt *t = &E[elist[q]]; int gw = cls[q];
        for (int s = 0; s <= 6; s++) for (int n2 = s; n2 <= maxw; n2++) {
            int m = gw + s - n2 - 1;
            int raising = n2 > s, zeta = (gw == 3 && m == 2 && s <= 5);
            if (!raising && !zeta) continue;
            if (n2 == 6 && s > 5) continue;
            double tot = 0; arf_zero(atot);
            for (int k = 0; k < t->nk; k++) {
                tot += cabs_r(t->a[k], t->b[k]) * keyrow(t->bi, t->idx[k], m, s);
                cabs_up(at, t->a[k], t->b[k]); fmpz_set_i128(zk, KEYROW_EXACT); arf_set_fmpz(ak, zk);
                arf_mul(ap, at, ak, RPREC, ARF_RND_UP); arf_add(atot, atot, ap, RPREC, ARF_RND_UP);
            }
            if (tot > mu[gw][m + 12][s]) mu[gw][m + 12][s] = tot;
            if (!MUSET[gw][m + 12][s] || arf_cmp(atot, MU[gw][m + 12][s]) > 0) { arf_set(MU[gw][m + 12][s], atot); MUSET[gw][m + 12][s] = 1; }
        }
        LOG("letter %d (class %d) done", q, gw);
    }
    /* scale by DELTA / DELTA0 */
    double scale = (double)DELTA / (double)DELTA0;
    printf(", \"Delta\": %lld", (long long)DELTA);
    double upA[8], upB[8]; for (int w = 0; w < 8; w++) upA[w] = upB[w] = 0;
    upA[0] = 1; upB[1] = ninf;
    for (int w = 1; w <= maxw; w++) for (int c = 1; c <= 3; c++) for (int s = 0; s < w; s++) {
        int m = c + s - w - 1; if (m + 12 < 0 || m + 12 >= 24) continue; double v = mu[c][m + 12][s]; if (v < 0) continue;
        v *= scale; if (upA[s] > 0 && v * upA[s] > upA[w]) upA[w] = v * upA[s];
        if (s >= 1 && w >= 2 && upB[s] > 0 && v * upB[s] > upB[w]) upB[w] = v * upB[s];
    }
    double logB = -1; printf(", \"log10\": {");
    for (int w = 1; w <= maxw; w++) {
        if (w == 6) continue;   /* weight 6 is only an intermediate weight */
        int big = 0; for (int b = 0; b < NB; b++) if (BL[b].n == w && allowed_target(w, BL[b].w0, BL[b].w1) && BL[b].size > big) big = BL[b].size;
        double S = log10((double)big) + log10(gram_row_bound(w, RK));
        double lb = log10(upA[w]) + log10(upB[w]) + S;
        double lz = -1; if (w <= 5) { int m = 2; double z = mu[3][m + 12][w] * scale; if (z > 0) lz = lb + log10(z); }
        printf("%s\"%d\": {\"upA\": %.2f, \"upB\": %.2f, \"gram\": %.2f, \"pair\": %.2f, \"zeta\": %.2f}", w > 1 ? ", " : "", w, log10(upA[w]), log10(upB[w]), S, lb, lz);
        if (lb > logB) logB = lb; if (lz > logB) logB = lz;
    }
    printf("}, \"float_bound_log10\": %.3f", logB + 0.01);
    /* the rigorous evaluation: the same recursion on upper bounds, every operation rounded upwards */
    arf_t SC, RU[8], RV[8], Bmax, tmp, tmp2; arf_init(SC); arf_init(Bmax); arf_init(tmp); arf_init(tmp2);
    { arf_t d0; arf_init(d0); arf_set_si(d0, DELTA0); arf_set_si(tmp, DELTA); arf_div(SC, tmp, d0, RPREC, ARF_RND_UP); arf_clear(d0); }
    for (int w = 0; w < 8; w++) { arf_init(RU[w]); arf_init(RV[w]); }
    arf_one(RU[0]); arf_set_fmpz(RV[1], ninf_z);
    for (int w = 1; w <= maxw; w++) for (int c = 1; c <= 3; c++) for (int s = 0; s < w; s++) {
        int m = c + s - w - 1; if (m + 12 < 0 || m + 12 >= 24) continue; if (!MUSET[c][m + 12][s]) continue;
        arf_mul(tmp, MU[c][m + 12][s], SC, RPREC, ARF_RND_UP);
        if (!arf_is_zero(RU[s])) { arf_mul(tmp2, tmp, RU[s], RPREC, ARF_RND_UP); if (arf_cmp(tmp2, RU[w]) > 0) arf_set(RU[w], tmp2); }
        if (s >= 1 && w >= 2 && !arf_is_zero(RV[s])) { arf_mul(tmp2, tmp, RV[s], RPREC, ARF_RND_UP); if (arf_cmp(tmp2, RV[w]) > 0) arf_set(RV[w], tmp2); }
    }
    arf_zero(Bmax);
    printf(", \"log10_rigorous\": {");
    for (int w = 1; w <= maxw; w++) {
        if (w == 6) continue;
        int big = 0; for (int b = 0; b < NB; b++) if (BL[b].n == w && allowed_target(w, BL[b].w0, BL[b].w1) && BL[b].size > big) big = BL[b].size;
        /* the Gram row bound exactly: max over partitions of w of l! 2^l prod n_s RK^l */
        fmpz_t G, v, fct; fmpz_init_set_ui(G, 1); fmpz_init(v); fmpz_init(fct);
        void recz(int rem, int mx, int l, ulong prod) {
            if (l) { fmpz_fac_ui(fct, l); fmpz_mul_2exp(v, fct, l); fmpz_mul_ui(v, v, prod); fmpz_t rp; fmpz_init(rp); fmpz_ui_pow_ui(rp, RK, l);
                     fmpz_mul(v, v, rp); fmpz_clear(rp); if (fmpz_cmp(v, G) > 0) fmpz_set(G, v); }
            for (int q = (rem < mx ? rem : mx); q >= 1; q--) recz(rem - q, q, l + 1, prod * q);
        }
        recz(w, w, 0, 1);
        arf_t S, pr, pz; arf_init(S); arf_init(pr); arf_init(pz);
        arf_set_fmpz(S, G); arf_mul_ui(S, S, (ulong)big, RPREC, ARF_RND_UP);
        arf_mul(pr, RU[w], RV[w], RPREC, ARF_RND_UP); arf_mul(pr, pr, S, RPREC, ARF_RND_UP);
        arf_zero(pz);
        if (w <= 5 && MUSET[3][2 + 12][w]) { arf_mul(pz, MU[3][2 + 12][w], SC, RPREC, ARF_RND_UP); arf_mul(pz, pz, pr, RPREC, ARF_RND_UP); }
        if (arf_cmp(pr, Bmax) > 0) arf_set(Bmax, pr);
        if (arf_cmp(pz, Bmax) > 0) arf_set(Bmax, pz);
        double lp = -1, lz = -1;
        arb_t lg; arb_init(lg); arf_t ub; arf_init(ub);
        if (!arf_is_zero(pr)) { arb_set_arf(lg, pr); arb_log_base_ui(lg, lg, 10, RPREC); arb_get_ubound_arf(ub, lg, RPREC); lp = arf_get_d(ub, ARF_RND_UP); }
        if (!arf_is_zero(pz)) { arb_set_arf(lg, pz); arb_log_base_ui(lg, lg, 10, RPREC); arb_get_ubound_arf(ub, lg, RPREC); lz = arf_get_d(ub, ARF_RND_UP); }
        printf("%s\"%d\": {\"pair\": %.4f, \"zeta\": %.4f}", w > 1 ? ", " : "", w, ceil(lp * 1e4 + 1e-6) / 1e4, lz < 0 ? -1.0 : ceil(lz * 1e4 + 1e-6) / 1e4);
        arb_clear(lg); arf_clear(ub); arf_clear(S); arf_clear(pr); arf_clear(pz); fmpz_clear(G); fmpz_clear(v); fmpz_clear(fct);
    }
    double lB; { arb_t lg; arb_init(lg); arf_t ub; arf_init(ub); arb_set_arf(lg, Bmax); arb_log_base_ui(lg, lg, 10, RPREC);
                 arb_get_ubound_arf(ub, lg, RPREC); lB = arf_get_d(ub, ARF_RND_UP); arb_clear(lg); arf_clear(ub); }
    double lB3 = ceil(lB * 1000 + 1e-6) / 1000;
    printf("}, \"bound_log10_exact_ub\": %.6f, \"bound_log10\": %.3f, \"arithmetic\": \"exact integers and upward-rounded arf (%d bits)\", "
           "\"time_s\": %.0f}\n", ceil(lB * 1e6 + 1e-3) / 1e6, lB3, RPREC, now() - T0);
    LOG("log10 B <= %.6f (rigorous); float evaluation with margins %.3f", lB, logB + 0.01);
    return 0;
}
