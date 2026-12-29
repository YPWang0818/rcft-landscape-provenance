/* No. 341, the vector tau of weight 6: the residuals (T_(1) - 6) tau and (omega_A(1) - 3/5) tau modulo one prime ideal of K = Q(sqrt5, i)
 * of degree one over a prime p < 2^62 (sqrt5 -> s5, i -> si modulo p).  tau, T, omega_A are read as "index a b c d" (a + b sqrt5 +
 * i (c + d sqrt5)) in the order of DATA_DIR/keys_w6.bin, keys_w2.bin; the structure constants are the exact ones of ../lvoa, reduced.
 * (lvoa in modular mode). A residual that vanishes modulo the ideal is a one-sided check (the smoke run of the stage tau; the exact statement is the norm bound
 * of tau_cert with the primes of the reconstruction).   usage: tau_resid DATA_DIR TAU_FILE P S5 SI   -> "T nonzero N" / "omega_A nonzero N" */
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void *lvoa_new(int r, const int64_t *G, int maxosc);
int lvoa_set_out(void *h, const int8_t *states, int64_t n);
int64_t lvoa_block(void *h, const int8_t *a, int m, const int8_t *B, int64_t nb, int64_t cap, int32_t *rows, int32_t *cols, int64_t *num, int64_t *den);
int lvoa_set_modulus(void *h, int64_t p);
static void die(const char *m) { fprintf(stderr, "tau_resid: %s\n", m); exit(2); }
#define LB (8 + 1 + 24)
typedef unsigned long long u64;
typedef unsigned __int128 u128;
static u64 P, S5, SI;
static u64 mulm(u64 a, u64 b) { return (u64)((u128)a * b % P); }
static u64 powm(u64 a, u64 e) { u64 r = 1; while (e) { if (e & 1) r = mulm(r, a); a = mulm(a, a); e >>= 1; } return r; }
#define INVC (1 << 20)
static u64 *INV;                                    /* cached inverses of small denominators (0: not yet computed) */
static u64 invd(int64_t d) {
    if (d > 0 && d < INVC) { if (!INV[d]) INV[d] = powm((u64)d % P, P - 2); return INV[d]; }
    return powm((u64)(d % (int64_t)P), P - 2);
}
static u64 redq(const fmpq_t q) {
    fmpz_t n, d; fmpz_init(n); fmpz_init(d); fmpz_mod_ui(n, fmpq_numref(q), P); fmpz_mod_ui(d, fmpq_denref(q), P);
    u64 a = fmpz_get_ui(n), b = fmpz_get_ui(d); fmpz_clear(n); fmpz_clear(d);
    if (!b) die("denominator divisible by p");
    return mulm(a, powm(b, P - 2));
}
static int8_t *load_keys(const char *dir, int w, long *n) {
    char f[512]; sprintf(f, "%s/keys_w%d.bin", dir, w); FILE *fp = fopen(f, "rb"); if (!fp) die("keys");
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET); int8_t *k = malloc(sz); if (fread(k, 1, sz, fp) != (size_t)sz) die("read"); fclose(fp);
    *n = sz / LB; return k;
}
typedef struct { int n; int *idx; u64 *c; } mvec;
static mvec load_red(const char *path) {
    FILE *fp = fopen(path, "r"); if (!fp) die("field file");
    mvec v = { 0, NULL, NULL }; int cap = 0; char a[4][8192]; int i; fmpq_t q; fmpq_init(q);
    while (fscanf(fp, "%d %8191s %8191s %8191s %8191s", &i, a[0], a[1], a[2], a[3]) == 5) {
        if (v.n == cap) { cap = cap ? 2 * cap : 4096; v.idx = realloc(v.idx, sizeof(int) * cap); v.c = realloc(v.c, sizeof(u64) * cap); }
        u64 x[4];
        for (int k = 0; k < 4; k++) { if (fmpq_set_str(q, a[k], 10)) die("rational"); fmpq_canonicalise(q); x[k] = redq(q); }
        /* a + b s5 + si (c + d s5) */
        u64 re = (x[0] + mulm(x[1], S5)) % P, im = (x[2] + mulm(x[3], S5)) % P;
        v.c[v.n] = (re + mulm(SI, im)) % P; v.idx[v.n++] = i;
    }
    fmpq_clear(q); fclose(fp); return v;
}
int main(int argc, char **argv) {
    if (argc != 6) die("usage: tau_resid DATA_DIR TAU_FILE P S5 SI");
    const char *dir = argv[1]; P = strtoull(argv[3], 0, 10); S5 = strtoull(argv[4], 0, 10) % P; SI = strtoull(argv[5], 0, 10) % P;
    if (mulm(S5, S5) != 5 % P || mulm(SI, SI) != P - 1) die("not square roots of 5 and -1 modulo p");
    INV = calloc(INVC, sizeof(u64));
    long N2, N6; int8_t *K2 = load_keys(dir, 2, &N2), *K6 = load_keys(dir, 6, &N6);
    int64_t G[64]; { char f[512]; sprintf(f, "%s/G8.txt", dir); FILE *fp = fopen(f, "r"); for (int i = 0; i < 64; i++) if (fscanf(fp, "%ld", &G[i]) != 1) die("G8"); fclose(fp); }
    void *h = lvoa_new(8, G, 12); if (!h || lvoa_set_out(h, K6, N6)) die("lvoa");
    if (lvoa_set_modulus(h, (int64_t)P)) die("lvoa_set_modulus");      /* structure constants modulo p (num = residue, den = 1) */
    mvec tau = load_red(argv[2]);
    u64 *x = calloc(N6, sizeof(u64)); for (int q = 0; q < tau.n; q++) x[tau.idx[q]] = tau.c[q];
    char f[512]; sprintf(f, "%s/T.txt", dir); mvec T = load_red(f); sprintf(f, "%s/A.txt", dir); mvec A = load_red(f);
    struct { mvec *F; const char *nm; u64 lam; } ops[2] = { { &T, "T", 6 % P }, { &A, "omega_A", mulm(3, powm(5, P - 2)) } };
    printf("coordinates %d states %ld\n", tau.n, N6);
    for (int o = 0; o < 2; o++) {
        u64 *y = calloc(N6, sizeof(u64));
        int64_t capb = 1 << 22; int32_t *rows = malloc(4 * capb), *cl = malloc(4 * capb); int64_t *num = malloc(8 * capb), *den = malloc(8 * capb);
        long chunk = 4096;
        for (long c0 = 0; c0 < N6; c0 += chunk) {
            long nb = (c0 + chunk <= N6) ? chunk : N6 - c0;
            int any = 0; for (long c = c0; c < c0 + nb; c++) if (x[c]) { any = 1; break; }
            if (!any) continue;
            for (int s = 0; s < ops[o].F->n; s++) {
                int64_t cnt;
                for (;;) { cnt = lvoa_block(h, K2 + (size_t)ops[o].F->idx[s] * LB, 1, K6 + (size_t)c0 * LB, nb, capb, rows, cl, num, den);
                    if (cnt < -((int64_t)1 << 40)) die("lvoa error"); if (cnt >= 0) break;
                    capb = -cnt + 1024; rows = realloc(rows, 4 * capb); cl = realloc(cl, 4 * capb); num = realloc(num, 8 * capb); den = realloc(den, 8 * capb); }
                u64 fs = ops[o].F->c[s];
                for (int64_t e = 0; e < cnt; e++) {
                    long col = c0 + cl[e]; if (!x[col]) continue;
                    u64 n = (u64)((num[e] % (int64_t)P + (int64_t)P) % (int64_t)P);
                    u64 v = mulm(mulm(n, invd(den[e])), mulm(fs, x[col]));
                    y[rows[e]] = (y[rows[e]] + v) % P;
                }
            }
        }
        long nz = 0; for (long k = 0; k < N6; k++) { u64 r = (y[k] + P - mulm(ops[o].lam, x[k])) % P; nz += r != 0; }
        printf("%s nonzero %ld\n", ops[o].nm, nz); fflush(stdout);
        free(y); free(rows); free(cl); free(num); free(den);
    }
    return 0;
}
