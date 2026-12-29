/* Existence of tau, step 3: the norm-bound certificate.  tau (tau_exact.txt: "index a b c d", a + b sqrt5 + i (c + d sqrt5)) is the
 * reconstruction of the mod-p kernel vectors of tau_modp.c at the primes PRIMES (all four embeddings each).  For F = T (eigenvalue 6) and
 * F = omega_A (eigenvalue 3/5) the residual r = F_(1) tau - lambda tau has D r in Z[sqrt5, i] for D = lcm of the denominators of the
 * lattice structure constants, of F and of tau (and of lambda); r vanishes modulo the four primes above each p (tau mod p is the kernel
 * vector there), so p^4 | N(D r_k) for every coordinate k and every p used; and |N(D r_k)| <= prod_sigma D B_sigma with
 * B_sigma = max_k (sum_c |sigma(F_(1))_{kc}| |sigma(tau_c)| + |lambda| |sigma(tau_k)|), bounded from above in double precision (sums of non-negative terms) with a margin.
 * If log10 D + (1/4) sum_sigma log10 B_sigma + margin < sum log10 p, then r = 0: F_(1) tau = lambda tau exactly.
 * This program prints log10 D and the four log10 B_sigma for both operators; the comparison with the primes is printed too.
 * usage: tau_cert DATA_DIR TAU_FILE PRIMES_FILE NUSED */
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
void *lvoa_new(int r, const int64_t *G, int maxosc);
int lvoa_set_out(void *h, const int8_t *states, int64_t n);
int64_t lvoa_block(void *h, const int8_t *a, int m, const int8_t *B, int64_t nb, int64_t cap, int32_t *rows, int32_t *cols, int64_t *num, int64_t *den);
static void die(const char *m) { fprintf(stderr, "tau_cert: %s\n", m); exit(2); }
static double T0; static void logm(const char *m) { fprintf(stderr, "[%7.1fs] %s\n", (double)clock() / CLOCKS_PER_SEC - T0, m); }
#define LB (8 + 1 + 24)
static int8_t *load_keys(const char *dir, int w, long *n) {
    char f[512]; sprintf(f, "%s/keys_w%d.bin", dir, w); FILE *fp = fopen(f, "rb"); if (!fp) die("keys");
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET); int8_t *k = malloc(sz); if (fread(k, 1, sz, fp) != (size_t)sz) die("read"); fclose(fp);
    *n = sz / LB; return k;
}
/* an element of K as four rationals; an upper bound for |sigma(x)| at all four embeddings, without cancellation: the modulus of (|a| + |b| sqrt5) + i (|c| + |d| sqrt5).
 * All later operations are sums and products of non-negative numbers, fewer than 10^7 of them for one entry, so the relative rounding error is below 10^-8;
 * the margin of a factor 10 covers it. */
typedef struct { fmpq_t c[4]; } kq;
static void absvals(const kq *x, double out[2]) {
    double a = fmpq_get_d(x->c[0]), b = fmpq_get_d(x->c[1]), c = fmpq_get_d(x->c[2]), d = fmpq_get_d(x->c[3]);
    double s = sqrt(5.0), re = fabs(a) + fabs(b) * s, im = fabs(c) + fabs(d) * s; out[0] = out[1] = sqrt(re * re + im * im);
}
static void lcm_den(fmpz_t L, const fmpq_t q) { fmpz_lcm(L, L, fmpq_denref(q)); }
typedef struct { int n; int *idx; kq *c; } fvec;
static fvec load_field(const char *path, fmpz_t Dl) {
    FILE *fp = fopen(path, "r"); if (!fp) die("field file");
    fvec v = { 0, NULL, NULL }; int cap = 0; char a[4][8192]; int i;
    while (fscanf(fp, "%d %8191s %8191s %8191s %8191s", &i, a[0], a[1], a[2], a[3]) == 5) {
        if (v.n == cap) { cap = cap ? 2 * cap : 4096; v.idx = realloc(v.idx, sizeof(int) * cap); v.c = realloc(v.c, sizeof(kq) * cap); }
        for (int k = 0; k < 4; k++) { fmpq_init(v.c[v.n].c[k]); if (fmpq_set_str(v.c[v.n].c[k], a[k], 10)) die("rational"); fmpq_canonicalise(v.c[v.n].c[k]); lcm_den(Dl, v.c[v.n].c[k]); }
        v.idx[v.n++] = i;
    }
    fclose(fp); return v;
}
int main(int argc, char **argv) {
    T0 = (double)clock() / CLOCKS_PER_SEC;
    if (argc != 5) die("usage: tau_cert DATA_DIR TAU_FILE PRIMES_FILE NUSED");
    const char *dir = argv[1]; int nused = atoi(argv[4]);
    long N2, N6; int8_t *K2 = load_keys(dir, 2, &N2), *K6 = load_keys(dir, 6, &N6);
    int64_t G[64]; { char f[512]; sprintf(f, "%s/G8.txt", dir); FILE *fp = fopen(f, "r"); for (int i = 0; i < 64; i++) if (fscanf(fp, "%ld", &G[i]) != 1) die("G8"); fclose(fp); }
    void *h = lvoa_new(8, G, 12); if (!h || lvoa_set_out(h, K6, N6)) die("lvoa");
    fmpz_t Dtau, DT, DA; fmpz_init_set_ui(Dtau, 1); fmpz_init_set_ui(DT, 1); fmpz_init_set_ui(DA, 1);
    fvec tau = load_field(argv[2], Dtau);
    char f[512]; sprintf(f, "%s/T.txt", dir); fvec T = load_field(f, DT); sprintf(f, "%s/A.txt", dir); fvec A = load_field(f, DA);
    /* |sigma(tau_c)| dense, two classes of embeddings */
    double *at[2]; at[0] = calloc(N6, sizeof(double)); at[1] = calloc(N6, sizeof(double)); double tmax[2] = { 0, 0 };
    for (int q = 0; q < tau.n; q++) { double v[2]; absvals(&tau.c[q], v); for (int e = 0; e < 2; e++) { at[e][tau.idx[q]] = v[e]; if (v[e] > tmax[e]) tmax[e] = v[e]; } }
    { char m[160]; sprintf(m, "tau: %d coordinates; log10 D_tau = %.1f; max |sigma(tau)| = 10^%.1f, 10^%.1f", tau.n, log10(fmpz_get_d(Dtau)) > 0 ? fmpz_sizeinbase(Dtau, 10) - 1.0 : 0.0, log10(tmax[0]), log10(tmax[1])); logm(m); }
    struct { fvec *F; const char *nm; double lam; fmpz_t Dop; } ops[2];
    ops[0].F = &T; ops[0].nm = "T"; ops[0].lam = 6.0; ops[1].F = &A; ops[1].nm = "omega_A"; ops[1].lam = 0.6;
    for (int o = 0; o < 2; o++) {
        fvec *F = ops[o].F; fmpz_init_set_ui(ops[o].Dop, 1);
        double *row[2]; row[0] = calloc(N6, sizeof(double)); row[1] = calloc(N6, sizeof(double));
        double fabsv[2][8192]; if (F->n > 8192) die("too many terms");
        for (int s = 0; s < F->n; s++) { double v[2]; absvals(&F->c[s], v); fabsv[0][s] = v[0]; fabsv[1][s] = v[1]; }
        int64_t capb = 1 << 22; int32_t *rows = malloc(4 * capb), *cl = malloc(4 * capb); int64_t *num = malloc(8 * capb), *den = malloc(8 * capb);
        long chunk = 4096;
        for (long c0 = 0; c0 < N6; c0 += chunk) {
            long nb = (c0 + chunk <= N6) ? chunk : N6 - c0;
            for (int s = 0; s < F->n; s++) {
                int64_t cnt;
                for (;;) { cnt = lvoa_block(h, K2 + (size_t)F->idx[s] * LB, 1, K6 + (size_t)c0 * LB, nb, capb, rows, cl, num, den);
                    if (cnt < -((int64_t)1 << 40)) die("lvoa error (exact mode overflow?)"); if (cnt >= 0) break;
                    capb = -cnt + 1024; rows = realloc(rows, 4 * capb); cl = realloc(cl, 4 * capb); num = realloc(num, 8 * capb); den = realloc(den, 8 * capb); }
                for (int64_t e = 0; e < cnt; e++) {
                    long col = c0 + cl[e]; double sc = fabs((double)num[e] / (double)den[e]);
                    fmpz_t d; fmpz_init_set_si(d, den[e]); fmpz_lcm(ops[o].Dop, ops[o].Dop, d); fmpz_clear(d);
                    for (int ee = 0; ee < 2; ee++) row[ee][rows[e]] += sc * fabsv[ee][s] * at[ee][col];
                }
            }
        }
        double B[2];
        for (int ee = 0; ee < 2; ee++) { B[ee] = 0; for (long k = 0; k < N6; k++) { double v = row[ee][k] + ops[o].lam * at[ee][k]; if (v > B[ee]) B[ee] = v; } }
        /* D = lcm(den of structure constants) * D_F * D_tau * (5 for lambda = 3/5) */
        fmpz_t Dall; fmpz_init(Dall); fmpz_mul(Dall, ops[o].Dop, o == 0 ? DT : DA); fmpz_mul(Dall, Dall, Dtau); if (o == 1) fmpz_mul_ui(Dall, Dall, 5);
        double l10D = fmpz_sizeinbase(Dall, 10);                     /* an upper bound for log10 D */
        double l10B = 0.5 * (log10(B[0]) + log10(B[1])) + 1.0;       /* (1/4) sum over the four embeddings (two pairs of equal absolute values), plus a margin of a factor 10 */
        double need = l10D + l10B;
        double have = 0; FILE *fp = fopen(argv[3], "r"); unsigned long long p; int k = 0; while (k < nused && fscanf(fp, "%llu", &p) == 1) { have += log10((double)p); k++; } fclose(fp);
        printf("%s: log10 D <= %.1f, log10 B = %.2f / %.2f, need log10 prod p > %.1f; have %.1f (%d primes) -> %s\n", ops[o].nm, l10D, log10(B[0]), log10(B[1]), need, have, k,
               have > need ? "CERTIFIED: F_(1) tau = lambda tau exactly" : "NOT certified (more primes needed)");
        fflush(stdout);
        free(row[0]); free(row[1]); free(rows); free(cl); free(num); free(den);
    }
    return 0;
}
