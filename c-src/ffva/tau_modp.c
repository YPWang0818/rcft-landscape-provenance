/* Existence of tau (No. 341), step 1: modulo a prime p = 1 mod 20 and one embedding of Q(sqrt5, i) into F_p, the
 * vector tau of weight 6 of C with L_0^A = 3/5, as the kernel of Z = (T_(1) - 6) + r (omega_A,(1) - 3/5) on the xi-neutral states of
 * V_{D4+D4} of weight 6 (190208 states, l1_data/keys_w6.bin), with T, omega_A exact over Q(sqrt5, i) (l1_data/T.txt, A.txt) reduced
 * through the embedding.  Z is built in CSC form with the lattice kernel (c-src/lvoa, modulus mode); the minimal polynomial of Z on a
 * random vector by Berlekamp--Massey; tau = q(Z) v with m(x) = x q(x); checks T_(1) tau = 6 tau, omega_A,(1) tau = 3/5 tau modulo p.
 * Output (stdout): "p s5 si" then "index value" for the non-zero coordinates of tau normalised at the coordinate NORM (argv).
 * usage: tau_modp DATA_DIR p s5sign isign r NORM_INDEX(-1: first non-zero) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
void *lvoa_new(int r, const int64_t *G, int maxosc);
int lvoa_set_modulus(void *h, int64_t p);
int lvoa_set_out(void *h, const int8_t *states, int64_t n);
int64_t lvoa_block(void *h, const int8_t *a, int m, const int8_t *B, int64_t nb, int64_t cap, int32_t *rows, int32_t *cols, int64_t *num, int64_t *den);
static void die(const char *m) { fprintf(stderr, "tau_modp: %s\n", m); exit(2); }
static double T0; static void logm(const char *m) { fprintf(stderr, "[%7.1fs] %s\n", (double)clock() / CLOCKS_PER_SEC - T0, m); }
typedef unsigned long long u64; typedef unsigned __int128 u128;
static u64 P;
static u64 mulm(u64 a, u64 b) { return (u64)((u128)a * b % P); }
static u64 powm(u64 a, u64 e) { u64 r = 1; while (e) { if (e & 1) r = mulm(r, a); a = mulm(a, a); e >>= 1; } return r; }
static u64 invm(u64 a) { return powm(a, P - 2); }
static u64 sqrtm(u64 a) {                                   /* Tonelli-Shanks */
    if (a == 0) return 0; u64 q = P - 1; int s = 0; while (!(q & 1)) { q >>= 1; s++; }
    u64 z = 2; while (powm(z, (P - 1) / 2) != P - 1) z++;
    u64 m = s, c = powm(z, q), t = powm(a, q), r = powm(a, (q + 1) / 2);
    while (t != 1) { u64 i = 0, tt = t; while (tt != 1) { tt = mulm(tt, tt); i++; } u64 b = c; for (u64 j = 0; j + i + 1 < m; j++) b = mulm(b, b); m = i; c = mulm(b, b); t = mulm(t, c); r = mulm(r, b); }
    return r;
}
static u64 frac_modp(const char *s) {                       /* "n/d" or "n" */
    long long n = 0, d = 1; const char *sl = strchr(s, '/');
    /* big numerators: parse digit by digit modulo p */
    u64 num = 0, den = 1; int neg = 0; const char *q = s; if (*q == '-') { neg = 1; q++; }
    for (; *q && *q != '/'; q++) num = (mulm(num, 10) + (u64)(*q - '0')) % P;
    if (sl) { den = 0; for (q = sl + 1; *q; q++) den = (mulm(den, 10) + (u64)(*q - '0')) % P; }
    (void)n; (void)d;
    if (den == 0) die("denominator divisible by p");
    u64 v = mulm(num, invm(den)); return neg ? (P - v) % P : v;
}
#define LB (8 + 1 + 24)
static int8_t *load_keys(const char *dir, int w, long *n) {
    char f[512]; sprintf(f, "%s/keys_w%d.bin", dir, w); FILE *fp = fopen(f, "rb"); if (!fp) die("keys");
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET); int8_t *k = malloc(sz); if (fread(k, 1, sz, fp) != (size_t)sz) die("read"); fclose(fp);
    *n = sz / LB; return k;
}
typedef struct { int n; int *idx; u64 *c; } svec;
static svec load_field(const char *dir, const char *name, u64 s5, u64 si) {
    char f[512]; sprintf(f, "%s/%s.txt", dir, name); FILE *fp = fopen(f, "r"); if (!fp) die("field file");
    svec v = { 0, malloc(sizeof(int) * 4096), malloc(sizeof(u64) * 4096) }; char a[4][4096]; int i;
    while (fscanf(fp, "%d %4095s %4095s %4095s %4095s", &i, a[0], a[1], a[2], a[3]) == 5) {
        u64 x = (frac_modp(a[0]) + mulm(frac_modp(a[1]), s5) + mulm(si, (frac_modp(a[2]) + mulm(frac_modp(a[3]), s5)) % P)) % P;
        if (x) { v.idx[v.n] = i; v.c[v.n] = x; v.n++; }
    }
    fclose(fp); return v;
}
/* CSR sparse matrix N x N mod p (duplicates allowed), built in two passes: count, then fill */
typedef struct { long n; long *rp; int32_t *ci; uint32_t *val; u64 shift; } csr;
static void build_pass(void *h, const int8_t *K2, const svec *f, const int8_t *K6, long N, csr *M, long *fillpos, int count_only) {
    long chunk = 4096;
    int64_t capb = 1 << 22; int32_t *rows = malloc(4 * capb), *cl = malloc(4 * capb); int64_t *num = malloc(8 * capb), *den = malloc(8 * capb);
    for (long c0 = 0; c0 < N; c0 += chunk) {
        long nb = (c0 + chunk <= N) ? chunk : N - c0;
        for (int s = 0; s < f->n; s++) {
            int64_t cnt_;
            for (;;) { cnt_ = lvoa_block(h, K2 + (size_t)f->idx[s] * LB, 1, K6 + (size_t)c0 * LB, nb, capb, rows, cl, num, den);
                if (cnt_ < -((int64_t)1 << 40)) die("lvoa error"); if (cnt_ >= 0) break;
                capb = -cnt_ + 1024; rows = realloc(rows, 4 * capb); cl = realloc(cl, 4 * capb); num = realloc(num, 8 * capb); den = realloc(den, 8 * capb); }
            for (int64_t e = 0; e < cnt_; e++) {
                u64 v = mulm(f->c[s], (u64)((num[e] % (int64_t)P + (int64_t)P) % (int64_t)P)); if (!v) continue;
                long row = rows[e];
                if (count_only) M->rp[row + 1]++;
                else { long q = fillpos[row]++; M->ci[q] = (int32_t)(c0 + cl[e]); M->val[q] = (uint32_t)v; }
            }
        }
    }
    free(rows); free(cl); free(num); free(den);
}
static csr build(void *h, const int8_t *K2, const svec *f, const int8_t *K6, long N, u64 shift) {
    csr M; M.n = N; M.shift = shift; M.rp = calloc(N + 1, sizeof(long));
    build_pass(h, K2, f, K6, N, &M, NULL, 1);
    for (long r = 0; r < N; r++) M.rp[r + 1] += M.rp[r];
    M.ci = malloc(sizeof(int32_t) * (M.rp[N] ? M.rp[N] : 1)); M.val = malloc(sizeof(uint32_t) * (M.rp[N] ? M.rp[N] : 1));
    long *pos = malloc(sizeof(long) * N); memcpy(pos, M.rp, sizeof(long) * N);
    build_pass(h, K2, f, K6, N, &M, pos, 0); free(pos);
    return M;
}
static void matvec(const csr *M, const u64 *x, u64 *y) {          /* y = M x - shift x */
    long N = M->n; u64 sh = M->shift;
    #pragma omp parallel for schedule(dynamic, 256)
    for (long r = 0; r < N; r++) { u128 acc = 0; for (long q = M->rp[r]; q < M->rp[r + 1]; q++) acc += (u128)M->val[q] * x[M->ci[q]];
        u64 v = (u64)(acc % P); y[r] = (v + P - mulm(sh, x[r])) % P; }
}
int main(int argc, char **argv) {
    T0 = (double)clock() / CLOCKS_PER_SEC;
    if (argc != 7) die("usage: tau_modp DATA_DIR p s5sign isign r NORM_INDEX");
    const char *dir = argv[1]; P = strtoull(argv[2], 0, 10); int s5s = atoi(argv[3]), sis = atoi(argv[4]); u64 r = strtoull(argv[5], 0, 10) % P; long NORM = atol(argv[6]);
    if (P % 20 != 1) die("p must be 1 mod 20");
    u64 s5 = sqrtm(5 % P), si = sqrtm(P - 1); if (mulm(s5, s5) != 5 % P || mulm(si, si) != P - 1) die("sqrt");
    if (s5s) s5 = P - s5; if (sis) si = P - si;
    long N2, N6; int8_t *K2 = load_keys(dir, 2, &N2), *K6 = load_keys(dir, 6, &N6);
    int64_t G[64]; { char f[512]; sprintf(f, "%s/G8.txt", dir); FILE *fp = fopen(f, "r"); for (int i = 0; i < 64; i++) if (fscanf(fp, "%ld", &G[i]) != 1) die("G8"); fclose(fp); }
    void *h = lvoa_new(8, G, 12); if (!h || lvoa_set_modulus(h, (int64_t)P)) die("lvoa");
    if (lvoa_set_out(h, K6, N6)) die("lvoa_set_out");
    svec T = load_field(dir, "T", s5, si), A = load_field(dir, "A", s5, si);
    { char m[128]; sprintf(m, "p %llu, embedding (%d,%d): %ld states of weight 6; T %d terms, omega_A %d terms", P, s5s, sis, N6, T.n, A.n); logm(m); }
    csr Z = build(h, K2, &T, K6, N6, 6 % P);                        /* Z = T_(1) - 6 */
    { char m[128]; sprintf(m, "T_(1) - 6 in CSR: %ld entries", Z.rp[N6]); logm(m); }
    csr AM = build(h, K2, &A, K6, N6, 0);
    { char m[128]; sprintf(m, "omega_A,(1) in CSR: %ld entries", AM.rp[N6]); logm(m); }
    (void)r;
    /* Berlekamp-Massey on s_k = u . Z^k v */
    srand(12345); u64 *v = malloc(sizeof(u64) * N6), *u = malloc(sizeof(u64) * N6), *w = malloc(sizeof(u64) * N6), *t = malloc(sizeof(u64) * N6);
    for (long i = 0; i < N6; i++) { v[i] = ((u64)rand() << 20 ^ (u64)rand()) % P; u[i] = ((u64)rand() << 20 ^ (u64)rand()) % P; }
    int MAXD = 600; u64 *seq = malloc(sizeof(u64) * 2 * MAXD); memcpy(w, v, sizeof(u64) * N6);
    u64 *C = calloc(2 * MAXD + 2, sizeof(u64)), *B = calloc(2 * MAXD + 2, sizeof(u64)), *Tm = calloc(2 * MAXD + 2, sizeof(u64)); C[0] = B[0] = 1; int Ld = 0, mm = 1; u64 bb = 1; int stable = 0, k;
    for (k = 0; k < 2 * MAXD; k++) {
        u64 s = 0; for (long i = 0; i < N6; i++) if (w[i]) s = (s + mulm(u[i], w[i])) % P; seq[k] = s;
        u64 d = s; for (int i = 1; i <= Ld; i++) d = (d + mulm(C[i], seq[k - i])) % P;
        if (d == 0) { mm++; stable++; }
        else if (2 * Ld <= k) { memcpy(Tm, C, sizeof(u64) * (2 * MAXD + 2)); u64 coef = mulm(d, invm(bb)); for (int i = 0; i + mm <= 2 * MAXD + 1; i++) C[i + mm] = (C[i + mm] + P - mulm(coef, B[i])) % P; Ld = k + 1 - Ld; memcpy(B, Tm, sizeof(u64) * (2 * MAXD + 2)); bb = d; mm = 1; stable = 0; }
        else { u64 coef = mulm(d, invm(bb)); for (int i = 0; i + mm <= 2 * MAXD + 1; i++) C[i + mm] = (C[i + mm] + P - mulm(coef, B[i])) % P; mm++; stable = 0; }
        if (stable >= 30 && k >= 2 * Ld + 30) break;
        matvec(&Z, w, t); memcpy(w, t, sizeof(u64) * N6);
        if (k % 50 == 0) { char m[96]; sprintf(m, "BM step %d, degree %d", k, Ld); logm(m); }
    }
    { char m[96]; sprintf(m, "minimal polynomial of T_(1) - 6 on v: degree %d (%d terms)", Ld, k + 1); logm(m); }
    u64 *mp = calloc(Ld + 1, sizeof(u64)); for (int i = 0; i <= Ld; i++) mp[Ld - i] = C[i];
    if (mp[0] != 0) die("6 is not an eigenvalue of T_(1) on the cyclic space of v");
    if (mp[1] == 0) die("6 is a multiple root");
    memset(w, 0, sizeof(u64) * N6);
    for (int j = Ld - 1; j >= 0; j--) { matvec(&Z, w, t); for (long i = 0; i < N6; i++) w[i] = (t[i] + mulm(mp[j + 1], v[i])) % P; }
    matvec(&Z, w, t); for (long i = 0; i < N6; i++) if (t[i]) die("(T_(1) - 6) x != 0");
    logm("x in C_6 (kernel of T_(1) - 6)");
    /* project to L_0^A = 3/5: the other possible eigenvalues of L_0^A on C_6: h + n <= 6 for h in {0, 3/2, 1/10, 3/5} */
    int na = 0; u64 avals[64];
    for (int n = 0; n <= 6; n++) avals[na++] = (u64)n % P;
    for (int n = 0; n <= 4; n++) avals[na++] = mulm((u64)(3 + 2 * n), invm(2));
    for (int n = 0; n <= 5; n++) avals[na++] = mulm((u64)(1 + 10 * n), invm(10));
    for (int n = 1; n <= 5; n++) avals[na++] = mulm((u64)(3 + 5 * n), invm(5));
    for (int q = 0; q < na; q++) {
        matvec(&AM, w, t); for (long i = 0; i < N6; i++) w[i] = (t[i] + P - mulm(avals[q], w[i])) % P;
    }
    u64 a35 = mulm(3, invm(5));
    matvec(&AM, w, t); for (long i = 0; i < N6; i++) if ((t[i] + P - mulm(a35, w[i])) % P) die("omega_A,(1) tau != 3/5 tau (an eigenvalue was missing from the list)");
    matvec(&Z, w, t); for (long i = 0; i < N6; i++) if (t[i]) die("(T_(1) - 6) tau != 0");
    logm("tau: T_(1) tau = 6 tau and omega_A,(1) tau = 3/5 tau modulo p");
    long nz = 0, first = -1; for (long i = 0; i < N6; i++) if (w[i]) { nz++; if (first < 0) first = i; }
    if (!nz) die("tau = 0");
    long ni = NORM < 0 ? first : NORM; if (!w[ni]) die("the normalising coordinate vanishes");
    u64 sc = invm(w[ni]); for (long i = 0; i < N6; i++) w[i] = mulm(w[i], sc);
    { char m[128]; sprintf(m, "tau: %ld non-zero coordinates, normalised at %ld", nz, ni); logm(m); }
    printf("%llu %d %d %ld\n", P, s5s, sis, ni);
    for (long i = 0; i < N6; i++) if (w[i]) printf("%ld %llu\n", i, w[i]);
    return 0;
}
