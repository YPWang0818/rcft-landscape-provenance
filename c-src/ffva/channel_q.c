/* Exact channel coefficients X(l) = theta1_l H_l^{-1} theta2_l (l <= LUSE) of the c = 17/10 model of No. 341 over Q(lambda)
 * (doc/exotic.md, section No. 341: the Frenkel-Zhu functionals and the channel coefficients).
 *
 * usage: channel_q X LUSE L P  eL1_T eL1_W eL1_Q  eR1_T eR1_W eR1_Q  [eL2_T eL2_W eL2_Q eR2_T eR2_W eR2_Q]
 *   X: top weight of the module (fraction n/d); the eigenvalues e* are fractions (rational: the externals' top eigenvalues).
 *   P: a prime with (1 - 120 X / p) = 1, used only to choose an independent set of rows (independence mod p => over Q(lambda)).
 *   Without the second set, theta2 = theta1.
 * Output (stdout): one line per level "l a|b" (X(l) = a + b lambda; b must be 0), and diagnostics on stderr.
 *
 * Exactness: the relation rows are built exactly; the selected rows (independent mod P) are eliminated exactly; every row of the
 * full system is then checked exactly on the kernel basis, so the computed kernel is the kernel over Q(lambda).  The module is the
 * whole Fock space (one prime suffices for that: a rank modulo p is a lower bound), so the Fock monomial basis is used; H_l is solved from dim_l words
 * independent mod P (so independent over Q(lambda)), and the solution is checked exactly against every word. */
#include "ffq.h"
#include <flint/fmpz_mat.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpq_mat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *m) { fprintf(stderr, "channel_q: %s\n", m); exit(2); }
static double T0;
static void logm(const char *m) { fprintf(stderr, "[%7.1fs] %s\n", (double)(clock()) / CLOCKS_PER_SEC - T0, m); }

/* ---- reduction of a + b lambda modulo P with lambda -> lamP ---- */
static unsigned long long P, LAMP;
static unsigned long long fmpq_modp(const fmpq_t q) {
    fmpz_t n, d; fmpz_init(n); fmpz_init(d);
    fmpz_mod_ui(n, fmpq_numref(q), P); fmpz_mod_ui(d, fmpq_denref(q), P);
    unsigned long long a = fmpz_get_ui(n), b = fmpz_get_ui(d);
    fmpz_clear(n); fmpz_clear(d);
    if (b == 0) die("denominator divisible by P");
    unsigned long long inv = 1, e = P - 2, base = b;
    while (e) { if (e & 1) inv = inv * base % P; base = base * base % P; e >>= 1; }
    return a * inv % P;
}
static unsigned long long qe_modp(const qe x) { return (fmpq_modp(x->a) + fmpq_modp(x->b) * LAMP) % P; }

/* ---- dense rows ---- */
typedef struct { qe_struct *v; } row;
static qe_struct *row_new(int n) { return fq_vec_new(n); }

/* mod-P incremental echelon to pick independent rows */
typedef struct { int n, r; unsigned long long **rows; int *piv; } mech;
static int mech_add(mech *E, unsigned long long *v) {          /* consumes v if independent */
    for (int i = 0; i < E->r; i++) { int j = E->piv[i]; if (v[j]) { unsigned long long f = v[j]; for (int k = 0; k < E->n; k++) if (E->rows[i][k]) v[k] = (v[k] + (P - f) * E->rows[i][k]) % P; } }
    int j = -1; for (int k = 0; k < E->n; k++) if (v[k]) { j = k; break; }
    if (j < 0) return 0;
    unsigned long long inv = 1, e = P - 2, base = v[j]; while (e) { if (e & 1) inv = inv * base % P; base = base * base % P; e >>= 1; }
    for (int k = 0; k < E->n; k++) v[k] = v[k] * inv % P;
    for (int i = 0; i < E->r; i++) { unsigned long long f = E->rows[i][j]; if (f) for (int k = 0; k < E->n; k++) if (v[k]) E->rows[i][k] = (E->rows[i][k] + (P - f) * v[k]) % P; }
    E->rows[E->r] = v; E->piv[E->r] = j; E->r++;
    return 1;
}

/* exact rref of an m x n dense matrix A (rows), returns rank; pivots in piv */
static int rref_q(const fq_ctx *c, qe_struct **A, int m, int n, int *piv) {
    int r = 0; qe t, inv; qe_init(t); qe_init(inv);
    for (int j = 0; j < n && r < m; j++) {
        int i0 = -1; for (int i = r; i < m; i++) if (!qe_is_zero(&A[i][j])) { i0 = i; break; }
        if (i0 < 0) continue;
        qe_struct *sw = A[i0]; A[i0] = A[r]; A[r] = sw;
        qe_inv(c, inv, &A[r][j]);
        for (int k = j; k < n; k++) { qe_mul(c, t, &A[r][k], inv); qe_set(&A[r][k], t); }
        for (int i = 0; i < m; i++) {
            if (i == r || qe_is_zero(&A[i][j])) continue;
            qe f; qe_init(f); qe_set(f, &A[i][j]);
            for (int k = j; k < n; k++) { if (qe_is_zero(&A[r][k])) continue; qe_mul(c, t, f, &A[r][k]); qe_sub(&A[i][k], &A[i][k], t); }
            qe_clear(f);
        }
        piv[r++] = j;
    }
    qe_clear(t); qe_clear(inv);
    return r;
}


/* kernel over Q(lambda) of the ns x N system A (rows of qe), by the 2N x 2N rational system of restriction of scalars:
   with m = a + b l, theta = u + v l and l^2 = A0 + B0 l:  sum a u + A0 b v = 0,  sum b u + (a + B0 b) v = 0.
   Integer rows (denominators cleared), fmpz_mat_rref_mul (multimodular).  Returns the number of Q-basis vectors of the kernel
   (each gives a kernel vector u + v l over Q(lambda)) in *K (rows of length N). */
static int kernel_fmpz(const fq_ctx *c, qe_struct **A, int ns, int N, qe_struct ***Kout) {
    fmpq_t A0, B0, t; fmpq_init(A0); fmpq_init(B0); fmpq_init(t);
    fmpq_mul_si(A0, c->x, -2); { fmpq_t f; fmpq_init(f); fmpq_set_si(f, 15, 1); fmpq_div(A0, A0, f); fmpq_clear(f); }
    fmpq_set_si(B0, 1, 15);
    fmpz_mat_t Z; fmpz_mat_init(Z, 2 * ns, 2 * N);
    fmpq *row = _fmpq_vec_init(2 * N);
    fmpz_t den; fmpz_init(den);
    for (int i = 0; i < ns; i++) {
        for (int e = 0; e < 2; e++) {
            for (int k = 0; k < 2 * N; k++) fmpq_zero(row + k);
            for (int k = 0; k < N; k++) {
                const qe_struct *m = &A[i][k];
                if (qe_is_zero(m)) continue;
                if (e == 0) { fmpq_set(row + k, m->a); fmpq_mul(row + N + k, A0, m->b); }
                else { fmpq_set(row + k, m->b); fmpq_mul(t, B0, m->b); fmpq_add(row + N + k, m->a, t); }
            }
            fmpz_one(den);
            for (int k = 0; k < 2 * N; k++) if (!fmpq_is_zero(row + k)) fmpz_lcm(den, den, fmpq_denref(row + k));
            for (int k = 0; k < 2 * N; k++) {
                if (fmpq_is_zero(row + k)) { fmpz_zero(fmpz_mat_entry(Z, 2 * i + e, k)); continue; }
                fmpz_divexact(fmpz_mat_entry(Z, 2 * i + e, k), den, fmpq_denref(row + k));
                fmpz_mul(fmpz_mat_entry(Z, 2 * i + e, k), fmpz_mat_entry(Z, 2 * i + e, k), fmpq_numref(row + k));
            }
        }
    }
    _fmpq_vec_clear(row, 2 * N);
    fmpz_mat_t B; fmpz_mat_init(B, 2 * ns, 2 * N);
    slong r = fmpz_mat_rref_mul(B, den, Z);
    int *piv = malloc(sizeof(int) * (r ? r : 1)); char *isp = calloc(2 * N, 1);
    for (slong i = 0; i < r; i++) { int j = 0; while (fmpz_is_zero(fmpz_mat_entry(B, i, j))) j++; piv[i] = j; isp[j] = 1; }
    int nk = 2 * N - (int)r;
    qe_struct **K = malloc(sizeof(qe_struct *) * (nk ? nk : 1)); int kk = 0;
    fmpq_t q; fmpq_init(q);
    for (int f = 0; f < 2 * N; f++) {
        if (isp[f]) continue;
        qe_struct *v = fq_vec_new(N);
        if (f < N) fmpq_one(v[f].a); else fmpq_one(v[f - N].b);
        for (slong i = 0; i < r; i++) {
            if (fmpz_is_zero(fmpz_mat_entry(B, i, f))) continue;
            fmpq_set_fmpz_frac(q, fmpz_mat_entry(B, i, f), fmpz_mat_entry(B, i, piv[i]));
            fmpq_neg(q, q);
            int j = piv[i]; if (j < N) fmpq_set(v[j].a, q); else fmpq_set(v[j - N].b, q);
        }
        K[kk++] = v;
    }
    fmpq_clear(q); free(piv); free(isp); fmpz_mat_clear(B); fmpz_mat_clear(Z); fmpz_clear(den);
    fmpq_clear(A0); fmpq_clear(B0); fmpq_clear(t);
    *Kout = K; return nk;
}


/* pairs of rational matrices (a, b) <-> a + b lambda, lambda^2 = A0 + B0 lambda (A0 = -2x/15, B0 = 1/15) */
static fmpq_t PA0, PB0;
static void pinit(const fq_ctx *c) {
    fmpq_init(PA0); fmpq_init(PB0); fmpq_mul_si(PA0, c->x, -2);
    fmpq_t f; fmpq_init(f); fmpq_set_si(f, 15, 1); fmpq_div(PA0, PA0, f); fmpq_clear(f); fmpq_set_si(PB0, 1, 15);
}
/* (Ca + Cb l) = (Aa + Ab l)(Ba + Bb l) = AaBa + A0 AbBb + (AaBb + AbBa + B0 AbBb) l */
static void pmul(const fq_ctx *c, fmpq_mat_t Ca, fmpq_mat_t Cb, const fmpq_mat_t Aa, const fmpq_mat_t Ab, const fmpq_mat_t Ba, const fmpq_mat_t Bb) {
    (void)c;
    slong r = fmpq_mat_nrows(Aa), k = fmpq_mat_ncols(Ba);
    fmpq_mat_t t1, t2, t3, t4; fmpq_mat_init(t1, r, k); fmpq_mat_init(t2, r, k); fmpq_mat_init(t3, r, k); fmpq_mat_init(t4, r, k);
    fmpq_mat_mul(t1, Aa, Ba); fmpq_mat_mul(t2, Ab, Bb); fmpq_mat_mul(t3, Aa, Bb); fmpq_mat_mul(t4, Ab, Ba);
    fmpq_mat_scalar_mul_fmpq(Ca, t2, PA0); fmpq_mat_add(Ca, Ca, t1);
    fmpq_mat_scalar_mul_fmpq(Cb, t2, PB0); fmpq_mat_add(Cb, Cb, t3); fmpq_mat_add(Cb, Cb, t4);
    fmpq_mat_clear(t1); fmpq_mat_clear(t2); fmpq_mat_clear(t3); fmpq_mat_clear(t4);
}
/* solve (Ma + Mb l)(Ya + Yb l) = (Ra + Rb l), M square: [[Ma, A0 Mb], [Mb, Ma + B0 Mb]] [Ya; Yb] = [Ra; Rb] */
static int psolve(const fq_ctx *c, fmpq_mat_t Ya, fmpq_mat_t Yb, const fmpq_mat_t Ma, const fmpq_mat_t Mb, const fmpq_mat_t Ra, const fmpq_mat_t Rb) {
    (void)c;
    slong d = fmpq_mat_nrows(Ma), k = fmpq_mat_ncols(Ra);
    fmpq_mat_t BigM, BigR, BigY; fmpq_mat_init(BigM, 2 * d, 2 * d); fmpq_mat_init(BigR, 2 * d, k); fmpq_mat_init(BigY, 2 * d, k);
    fmpq_t t; fmpq_init(t);
    for (slong i = 0; i < d; i++) for (slong j = 0; j < d; j++) {
        fmpq_set(fmpq_mat_entry(BigM, i, j), fmpq_mat_entry(Ma, i, j));
        fmpq_mul(fmpq_mat_entry(BigM, i, d + j), PA0, fmpq_mat_entry(Mb, i, j));
        fmpq_set(fmpq_mat_entry(BigM, d + i, j), fmpq_mat_entry(Mb, i, j));
        fmpq_mul(t, PB0, fmpq_mat_entry(Mb, i, j)); fmpq_add(fmpq_mat_entry(BigM, d + i, d + j), fmpq_mat_entry(Ma, i, j), t);
    }
    for (slong i = 0; i < d; i++) for (slong j = 0; j < k; j++) { fmpq_set(fmpq_mat_entry(BigR, i, j), fmpq_mat_entry(Ra, i, j)); fmpq_set(fmpq_mat_entry(BigR, d + i, j), fmpq_mat_entry(Rb, i, j)); }
    int ok = fmpq_mat_solve(BigY, BigM, BigR);
    if (ok) for (slong i = 0; i < d; i++) for (slong j = 0; j < k; j++) { fmpq_set(fmpq_mat_entry(Ya, i, j), fmpq_mat_entry(BigY, i, j)); fmpq_set(fmpq_mat_entry(Yb, i, j), fmpq_mat_entry(BigY, d + i, j)); }
    fmpq_clear(t); fmpq_mat_clear(BigM); fmpq_mat_clear(BigR); fmpq_mat_clear(BigY);
    return ok;
}

static void parse_frac(const char *s, fmpq_t q) { if (fmpq_set_str(q, s, 10)) die("bad fraction"); fmpq_canonicalise(q); }
static long long binom(int m, int j) { long long r = 1; for (int i = 0; i < j; i++) r = r * (m - i) / (i + 1); return r; }

int main(int argc, char **argv) {
    T0 = (double)clock() / CLOCKS_PER_SEC;
    if (argc != 11 && argc != 17) die("usage: channel_q X LUSE L P eL1(3) eR1(3) [eL2(3) eR2(3)]");
    fmpq_t X; fmpq_init(X); parse_frac(argv[1], X);
    int LUSE = atoi(argv[2]), L = atoi(argv[3]); P = strtoull(argv[4], 0, 10);
    int two = (argc == 17);
    qe_struct *E = fq_vec_new(12);
    for (int i = 0; i < (two ? 12 : 6); i++) { fmpq_t q; fmpq_init(q); parse_frac(argv[5 + i], q); fmpq_set(E[i].a, q); fmpq_zero(E[i].b); fmpq_clear(q); }
    /* lambda mod P: 15 l^2 - l + 2X = 0 -> l = (1 + s)/30, s^2 = 1 - 120 X */
    {
        unsigned long long d = (1 + P - fmpq_modp(X) * 120 % P) % P, s = 0;
        for (unsigned long long t = 1; t < P; t++) if (t * t % P == d) { s = t; break; }      /* small P: brute force is fine */
        if (!s && d) die("1 - 120X is not a square mod P");
        unsigned long long inv30 = 1, e = P - 2, base = 30; while (e) { if (e & 1) inv30 = inv30 * base % P; base = base * base % P; e >>= 1; }
        LAMP = (1 + s) % P * inv30 % P;
    }
    int s2max = 2 * L + 12;
    fq_ctx *c = fq_new(X, 1, s2max);
    fq_b0 M; fq_b0_build(c, &M); pinit(c);
    fq_field *gens[3] = { M.T, M.W, M.Q }; int hs[3] = { 2, 4, 6 };
    int dim[64], off[65]; off[0] = 0;
    for (int l = 0; l <= L; l++) { dim[l] = c->sp[2 * l].n; off[l + 1] = off[l] + dim[l]; }
    int N = off[L + 1];
    { char m[128]; sprintf(m, "x = %s, L = %d, LUSE = %d, unknowns N = %d", argv[1], L, LUSE, N); logm(m); }

    /* ---- the relations, for each functional ---- */
    int nfun = two ? 2 : 1;
    qe_struct **theta = malloc(sizeof(qe_struct *) * nfun);
    for (int f = 0; f < nfun; f++) {
        const qe_struct *eL = &E[6 * f], *eR = &E[6 * f + 3];
        int cap = 1024, nrows = 0; qe_struct **R = malloc(sizeof(qe_struct *) * cap);
        for (int gi = 0; gi < 3; gi++) {
            int h = hs[gi];
            for (int l = 0; l <= L; l++) {
                /* O_s */
                for (int s = 0; ; s++) {
                    int drop = 0; for (int i = 0; i <= h; i++) { int j = i - 2 - s, t = l + h - 1 - j; if (t > L) drop = 1; }
                    if (drop) break;
                    qe_struct **rws = malloc(sizeof(qe_struct *) * dim[l]); char *any = calloc(dim[l], 1);
                    for (int u = 0; u < dim[l]; u++) rws[u] = row_new(N);
                    for (int i = 0; i <= h; i++) {
                        int j = i - 2 - s, t = l + h - 1 - j; if (t < 0) continue;
                        const fq_mat *Mm = fq_mode(c, gens[gi], j, 2 * l); if (!Mm) continue;
                        qe cfq; qe_init(cfq); qe_set_si(cfq, (long)binom(h, i));
                        for (int rr = 0; rr < Mm->nr; rr++) for (int q = Mm->rp[rr]; q < Mm->rp[rr + 1]; q++) { int u = Mm->ci[q]; qe_addmul(c, &rws[u][off[t] + rr], cfq, &Mm->v[q]); any[u] = 1; }
                        qe_clear(cfq);
                    }
                    for (int u = 0; u < dim[l]; u++) {
                        if (!any[u]) { fq_vec_free(rws[u], N); continue; }
                        if (nrows == cap) { cap *= 2; R = realloc(R, sizeof(qe_struct *) * cap); }
                        R[nrows++] = rws[u];
                    }
                    free(rws); free(any);
                }
                /* (L) and (R) */
                for (int lr = 0; lr < 2; lr++) {
                    int hh = lr == 0 ? h : h - 1; const qe_struct *e = lr == 0 ? &eL[gi] : &eR[gi];
                    int drop = 0; for (int i = 0; i <= hh; i++) { int j = i - 1, t = l + h - 1 - j; if (t > L) drop = 1; }
                    if (drop) continue;
                    qe_struct **rws = malloc(sizeof(qe_struct *) * dim[l]);
                    for (int u = 0; u < dim[l]; u++) rws[u] = row_new(N);
                    for (int i = 0; i <= hh; i++) {
                        int j = i - 1, t = l + h - 1 - j; if (t < 0) continue;
                        const fq_mat *Mm = fq_mode(c, gens[gi], j, 2 * l); if (!Mm) continue;
                        qe cfq; qe_init(cfq); qe_set_si(cfq, (long)binom(hh, i));
                        for (int rr = 0; rr < Mm->nr; rr++) for (int q = Mm->rp[rr]; q < Mm->rp[rr + 1]; q++) qe_addmul(c, &rws[Mm->ci[q]][off[t] + rr], cfq, &Mm->v[q]);
                        qe_clear(cfq);
                    }
                    for (int u = 0; u < dim[l]; u++) {
                        qe_sub(&rws[u][off[l] + u], &rws[u][off[l] + u], e);
                        if (nrows == cap) { cap *= 2; R = realloc(R, sizeof(qe_struct *) * cap); }
                        R[nrows++] = rws[u];
                    }
                    free(rws);
                }
            }
        }
        { char m[128]; sprintf(m, "functional %d: %d relation rows", f, nrows); logm(m); }
        /* choose rows independent mod P */
        mech ME = { N, 0, malloc(sizeof(unsigned long long *) * (N + 1)), malloc(sizeof(int) * (N + 1)) };
        int *sel = malloc(sizeof(int) * (N + 1)), ns = 0;
        for (int i = 0; i < nrows && ME.r < N; i++) {
            unsigned long long *v = malloc(sizeof(unsigned long long) * N);
            for (int k = 0; k < N; k++) v[k] = qe_is_zero(&R[i][k]) ? 0 : qe_modp(&R[i][k]);
            if (mech_add(&ME, v)) sel[ns++] = i; else free(v);
        }
        { char m[128]; sprintf(m, "rank mod P %d (kernel %d)", ns, N - ns); logm(m); }
        /* exact kernel of the selected rows: restriction of scalars to Q, multimodular integer rref */
        qe_struct **A = malloc(sizeof(qe_struct *) * ns);
        for (int i = 0; i < ns; i++) A[i] = R[sel[i]];
        qe_struct **K; int nk = kernel_fmpz(c, A, ns, N, &K);
        { char m[128]; sprintf(m, "exact elimination done: kernel over Q of dimension %d (over Q(lambda): %d)", nk, nk / 2); logm(m); }
        if (nk != 2 * (N - ns)) die("the exact kernel dimension is not the one modulo P");
        /* every row of the full system vanishes on the kernel basis (exact) */
        qe t; qe_init(t);
        for (int i = 0; i < nrows; i++) for (int b = 0; b < nk; b++) {
            qe_zero(t); for (int k = 0; k < N; k++) if (!qe_is_zero(&R[i][k]) && !qe_is_zero(&K[b][k])) qe_addmul(c, t, &R[i][k], &K[b][k]);
            if (!qe_is_zero(t)) die("a relation does not vanish on the kernel: the mod-P selection is not a basis over Q(lambda)");
        }
        logm("all relations vanish on the kernel (exact): kernel computed over Q(lambda)");
        /* restriction to levels <= LUSE: one line */
        int NU = off[LUSE + 1];
        qe_struct **Kr = malloc(sizeof(qe_struct *) * (nk ? nk : 1)); for (int b = 0; b < nk; b++) { Kr[b] = row_new(NU); for (int k = 0; k < NU; k++) qe_set(&Kr[b][k], &K[b][k]); }
        int *piv2 = malloc(sizeof(int) * NU); int r2 = rref_q(c, Kr, nk, NU, piv2);
        if (r2 != 1) { fprintf(stderr, "restricted kernel dimension %d\n", r2); die("the functional is not unique on the levels <= LUSE"); }
        if (piv2[0] != 0) die("theta(top) = 0 on the line");
        theta[f] = Kr[0];                                   /* normalised: theta(top) = 1 (rref) */
        logm("theta: a line, theta(top) = 1");
    }
    if (!two) theta = realloc(theta, sizeof(qe_struct *) * 2), theta[1] = theta[0];

    /* ---- CHANNEL_CLASSES=KAPPA_Z: the class coefficients of classes_rank (Step 6): theta^{(b1,b2)}(beta_s) for the parities b1 (out top),
       b2 (in top) and the class vectors beta_0 (top), beta_1/2 (psi_{-1/2} top), beta_3/2 (ker L_1 at half-level 3), beta_2 (ker L_1, L_2 at
       level 2); with G' = G'_(j): out odd: sum_j C(2,j) theta(G'_(j) u); in odd: theta(G'_(0) u) + theta(G'_(1) u); both: kappa_Z theta(u) +
       sum_j C(2,j) [theta(G'_(0) G'_(j) u) + theta(G'_(1) G'_(j) u)].  Exact over Q(lambda).  Output lines "CLASS b1 b2 s a|b". ---- */
    if (getenv("CHANNEL_CLASSES")) {
        qe kz; qe_init(kz); { fmpq_t q; fmpq_init(q); parse_frac(getenv("CHANNEL_CLASSES"), q); fmpq_set(kz->a, q); fmpq_clear(q); }
        /* class vectors (Fock coordinates; doubled weights 0, 1, 3, 4) */
        qe_struct *bv[5] = { 0 }; int bs2[4] = { 0, 1, 3, 4 };
        bv[0] = fq_vec_new(1); qe_set_si(&bv[0][0], 1);
        bv[1] = fq_vec_new(1); qe_set_si(&bv[1][0], 1);
        for (int sidx = 2; sidx < 4; sidx++) {
            int s2 = bs2[sidx], n = c->sp[s2].n;
            /* kernel of L_1 (and L_2 for s2 = 4) on the Fock space of doubled weight s2: columns = basis states */
            int nr = 0; qe_struct **rows = malloc(sizeof(qe_struct *) * 64);
            for (int m = 2; m <= (s2 == 4 ? 3 : 2); m++) {
                const fq_mat *Mm = fq_mode(c, M.T, m, s2); if (!Mm) continue;
                for (int r = 0; r < Mm->nr; r++) { qe_struct *row = fq_vec_new(n); for (int q = Mm->rp[r]; q < Mm->rp[r + 1]; q++) qe_set(&row[Mm->ci[q]], &Mm->v[q]); rows[nr++] = row; }
            }
            int *pv = malloc(sizeof(int) * n); int rk = rref_q(c, rows, nr, n, pv);
            if (rk != n - 1) { fprintf(stderr, "class vector at doubled weight %d: kernel %d\n", s2, n - rk); die("class vector not unique"); }
            char isp[64] = { 0 }; for (int i = 0; i < rk; i++) isp[pv[i]] = 1; int fr = 0; while (isp[fr]) fr++;
            bv[sidx] = fq_vec_new(n); qe_set_si(&bv[sidx][fr], 1);
            for (int i = 0; i < rk; i++) qe_neg(&bv[sidx][pv[i]], &rows[i][fr]);
        }
        for (int sidx = 0; sidx < 4; sidx++) for (int b1 = 0; b1 < 2; b1++) for (int b2 = 0; b2 < 2; b2++) {
            int s2 = bs2[sidx]; qe val; qe_init(val);
            if ((b1 + b2 + s2) % 2 == 0) {
                /* th00(x, t2): theta on the even level t2/2 (Fock coordinates) */
                #define TH00(xx, t2, out) do { qe_zero(out); if ((xx) && (t2) % 2 == 0 && (t2) / 2 <= LUSE) for (int k_ = 0; k_ < dim[(t2) / 2]; k_++) qe_addmul(c, out, &theta[0][off[(t2) / 2] + k_], &(xx)[k_]); else if ((xx) && (t2) / 2 > LUSE) die("LUSE too small"); } while (0)
                qe tv; qe_init(tv); int t2, t3;
                if (b1 == 0 && b2 == 0) { TH00(bv[sidx], s2, val); }
                else if (b1 == 1 && b2 == 0) { for (int j = 0; j < 3; j++) { qe_struct *x = (s2 + 3 - 2 * j >= 0) ? fq_apply(c, M.Gp, j, s2, bv[sidx], &t2) : NULL; if (!x) continue; TH00(x, t2, tv); qe cj; qe_init(cj); qe_set_si(cj, j == 1 ? 2 : 1); qe_addmul(c, val, cj, tv); qe_clear(cj); } }
                else if (b1 == 0 && b2 == 1) { for (int j = 0; j < 2; j++) { qe_struct *x = (s2 + 3 - 2 * j >= 0) ? fq_apply(c, M.Gp, j, s2, bv[sidx], &t2) : NULL; if (!x) continue; TH00(x, t2, tv); qe_add(val, val, tv); } }
                else {
                    TH00(bv[sidx], s2, tv); qe_mul(c, val, kz, tv);
                    for (int j = 0; j < 3; j++) {
                        qe_struct *x = (s2 + 3 - 2 * j >= 0) ? fq_apply(c, M.Gp, j, s2, bv[sidx], &t2) : NULL; if (!x) continue;
                        for (int i = 0; i < 2; i++) { qe_struct *y = (t2 + 3 - 2 * i >= 0) ? fq_apply(c, M.Gp, i, t2, x, &t3) : NULL; if (!y) continue; TH00(y, t3, tv); qe cj; qe_init(cj); qe_set_si(cj, j == 1 ? 2 : 1); qe_addmul(c, val, cj, tv); qe_clear(cj); }
                    }
                }
                qe_clear(tv);
            }
            char *sv = qe_get_str(val); printf("CLASS %d %d %d %s\n", b1, b2, bs2[sidx], sv); free(sv); fflush(stdout);
        }
        return 0;
    }

    /* ---- the form H_l, l <= LUSE, and X(l): exact, as pairs (a, b) of rational matrices (a + b lambda) ---- */
    fmpq_mat_t Ha[64], Hb[64];
    fmpq_mat_init(Ha[0], 1, 1); fmpq_mat_init(Hb[0], 1, 1); fmpq_one(fmpq_mat_entry(Ha[0], 0, 0));
    printf("0 1|0\n"); fflush(stdout);
    for (int l = 1; l <= LUSE; l++) {
        int d = dim[l];
        mech ME = { d, 0, malloc(sizeof(unsigned long long *) * (d + 1)), malloc(sizeof(int) * (d + 1)) };
        /* blocks per (g, r): X = words (rows: u of level l - r; Fock coordinates of level l), K = (-1)^h H_lo Ma */
        int nb = 0; fmpq_mat_t *XA = malloc(sizeof(fmpq_mat_t) * 64), *XB = malloc(sizeof(fmpq_mat_t) * 64), *KA = malloc(sizeof(fmpq_mat_t) * 64), *KB = malloc(sizeof(fmpq_mat_t) * 64);
        int *selb = malloc(sizeof(int) * d), *selr = malloc(sizeof(int) * d); int nsel = 0, nwords = 0;
        for (int gi = 0; gi < 3; gi++) {
            int h = hs[gi];
            for (int rr = 1; rr <= l; rr++) {
                int n = h - 1 - rr, lo = l - rr;
                const fq_mat *Mw = fq_mode(c, gens[gi], n, 2 * lo);
                if (!Mw) continue;
                const fq_mat *Mad = fq_mode(c, gens[gi], 2 * h - 2 - n, 2 * l);
                int dl = dim[lo];
                fmpq_mat_init(XA[nb], dl, d); fmpq_mat_init(XB[nb], dl, d);
                for (int i2 = 0; i2 < Mw->nr; i2++) for (int q = Mw->rp[i2]; q < Mw->rp[i2 + 1]; q++) {
                    fmpq_set(fmpq_mat_entry(XA[nb], Mw->ci[q], i2), Mw->v[q].a); fmpq_set(fmpq_mat_entry(XB[nb], Mw->ci[q], i2), Mw->v[q].b); }
                fmpq_mat_t Aa, Ab; fmpq_mat_init(Aa, dl, d); fmpq_mat_init(Ab, dl, d);
                if (Mad) for (int b = 0; b < Mad->nr; b++) for (int q = Mad->rp[b]; q < Mad->rp[b + 1]; q++) {
                    fmpq_set(fmpq_mat_entry(Aa, b, Mad->ci[q]), Mad->v[q].a); fmpq_set(fmpq_mat_entry(Ab, b, Mad->ci[q]), Mad->v[q].b); }
                fmpq_mat_init(KA[nb], dl, d); fmpq_mat_init(KB[nb], dl, d);
                pmul(c, KA[nb], KB[nb], Ha[lo], Hb[lo], Aa, Ab);
                if (h & 1) { fmpq_mat_neg(KA[nb], KA[nb]); fmpq_mat_neg(KB[nb], KB[nb]); }
                fmpq_mat_clear(Aa); fmpq_mat_clear(Ab);
                for (int u = 0; u < dl && ME.r < d; u++) {
                    unsigned long long *v = malloc(sizeof(unsigned long long) * d); int any = 0;
                    for (int k = 0; k < d; k++) {
                        qe_struct z; fmpq_init(z.a); fmpq_init(z.b); fmpq_set(z.a, fmpq_mat_entry(XA[nb], u, k)); fmpq_set(z.b, fmpq_mat_entry(XB[nb], u, k));
                        v[k] = qe_is_zero(&z) ? 0 : qe_modp(&z); any |= v[k] != 0; fmpq_clear(z.a); fmpq_clear(z.b);
                    }
                    if (any && mech_add(&ME, v)) { selb[nsel] = nb; selr[nsel] = u; nsel++; } else free(v);
                }
                nwords += dl; nb++;
            }
        }
        if (ME.r != d) { fprintf(stderr, "level %d: words of rank %d < %d\n", l, ME.r, d); die("the module is not the Fock space at this level"); }
        fmpq_mat_t Xa, Xb, Ka, Kb; fmpq_mat_init(Xa, d, d); fmpq_mat_init(Xb, d, d); fmpq_mat_init(Ka, d, d); fmpq_mat_init(Kb, d, d);
        for (int i = 0; i < d; i++) for (int k = 0; k < d; k++) {
            fmpq_set(fmpq_mat_entry(Xa, i, k), fmpq_mat_entry(XA[selb[i]], selr[i], k)); fmpq_set(fmpq_mat_entry(Xb, i, k), fmpq_mat_entry(XB[selb[i]], selr[i], k));
            fmpq_set(fmpq_mat_entry(Ka, i, k), fmpq_mat_entry(KA[selb[i]], selr[i], k)); fmpq_set(fmpq_mat_entry(Kb, i, k), fmpq_mat_entry(KB[selb[i]], selr[i], k)); }
        fmpq_mat_init(Ha[l], d, d); fmpq_mat_init(Hb[l], d, d);
        if (!psolve(c, Ha[l], Hb[l], Xa, Xb, Ka, Kb)) die("word matrix singular over Q(lambda)");
        /* every word: X H = K (exact), and H symmetric */
        for (int b = 0; b < nb; b++) {
            fmpq_mat_t Pa, Pb; fmpq_mat_init(Pa, fmpq_mat_nrows(XA[b]), d); fmpq_mat_init(Pb, fmpq_mat_nrows(XA[b]), d);
            pmul(c, Pa, Pb, XA[b], XB[b], Ha[l], Hb[l]);
            if (!fmpq_mat_equal(Pa, KA[b]) || !fmpq_mat_equal(Pb, KB[b])) die("a word violates X H = K (exact)");
            fmpq_mat_clear(Pa); fmpq_mat_clear(Pb); fmpq_mat_clear(XA[b]); fmpq_mat_clear(XB[b]); fmpq_mat_clear(KA[b]); fmpq_mat_clear(KB[b]);
        }
        { fmpq_mat_t Ta; fmpq_mat_init(Ta, d, d); fmpq_mat_transpose(Ta, Ha[l]); if (!fmpq_mat_equal(Ta, Ha[l])) die("H not symmetric"); fmpq_mat_transpose(Ta, Hb[l]); if (!fmpq_mat_equal(Ta, Hb[l])) die("H not symmetric"); fmpq_mat_clear(Ta); }
        /* X(l) = theta1 H^{-1} theta2 */
        fmpq_mat_t ta, tb, ya, yb; fmpq_mat_init(ta, d, 1); fmpq_mat_init(tb, d, 1); fmpq_mat_init(ya, d, 1); fmpq_mat_init(yb, d, 1);
        for (int i = 0; i < d; i++) { fmpq_set(fmpq_mat_entry(ta, i, 0), theta[1][off[l] + i].a); fmpq_set(fmpq_mat_entry(tb, i, 0), theta[1][off[l] + i].b); }
        if (!psolve(c, ya, yb, Ha[l], Hb[l], ta, tb)) die("H_l singular");
        qe Xl, yi; qe_init(Xl); qe_init(yi);
        for (int i = 0; i < d; i++) { fmpq_set(yi->a, fmpq_mat_entry(ya, i, 0)); fmpq_set(yi->b, fmpq_mat_entry(yb, i, 0)); qe_addmul(c, Xl, &theta[0][off[l] + i], yi); }
        char *str = qe_get_str(Xl); printf("%d %s\n", l, str); free(str); fflush(stdout);
        if (l == 2 && getenv("CHANNEL_BETA2")) {
            /* beta_2: the omega-primary of level 2, H-orthogonal to L_{-2} v = T_(-1) v and L_{-1}^2 v = T_(0) T_(0) v (dim 3 at level 2: the
               cross product of the two rows H u1, H u2); theta(beta_2) with theta(top) = 1, the norm H(beta_2, beta_2), and their invariant
               theta(beta_2)^2 / H(beta_2, beta_2) */
            if (d != 3) die("level 2 is not three-dimensional");
            qe_struct *top = fq_vec_new(1); qe_set_si(&top[0], 1); int t1, t2, t3;
            qe_struct *u1 = fq_apply(c, M.T, -1, 0, top, &t1);
            qe_struct *v1 = fq_apply(c, M.T, 0, 0, top, &t2); qe_struct *u2 = v1 ? fq_apply(c, M.T, 0, t2, v1, &t3) : NULL;
            if (!u1 || !u2 || t1 != 4 || t3 != 4) die("L_{-2} v, L_{-1}^2 v");
            qe hu[2][3], tq, hij; for (int a = 0; a < 2; a++) for (int k = 0; k < 3; k++) qe_init(hu[a][k]); qe_init(tq); qe_init(hij);
            for (int a = 0; a < 2; a++) for (int k = 0; k < 3; k++) for (int i = 0; i < 3; i++) {
                fmpq_set(hij->a, fmpq_mat_entry(Ha[2], k, i)); fmpq_set(hij->b, fmpq_mat_entry(Hb[2], k, i));
                qe_addmul(c, hu[a][k], hij, a ? &u2[i] : &u1[i]);
            }
            qe bt[3]; for (int k = 0; k < 3; k++) qe_init(bt[k]);
            for (int k = 0; k < 3; k++) { int i = (k + 1) % 3, j = (k + 2) % 3; qe_mul(c, bt[k], hu[0][i], hu[1][j]); qe_mul(c, tq, hu[0][j], hu[1][i]); qe_sub(bt[k], bt[k], tq); }
            qe th, nr, inv; qe_init(th); qe_init(nr); qe_init(inv);
            for (int k = 0; k < 3; k++) qe_addmul(c, th, &theta[0][off[2] + k], bt[k]);
            for (int k = 0; k < 3; k++) for (int i = 0; i < 3; i++) { fmpq_set(hij->a, fmpq_mat_entry(Ha[2], k, i)); fmpq_set(hij->b, fmpq_mat_entry(Hb[2], k, i)); qe_mul(c, tq, hij, bt[i]); qe_addmul(c, nr, bt[k], tq); }
            qe_mul(c, inv, th, th); if (!qe_inv(c, tq, nr)) die("beta_2 is null"); qe_mul(c, inv, inv, tq);
            char *s1 = qe_get_str(th), *s2 = qe_get_str(nr), *s3 = qe_get_str(inv);
            printf("BETA2 theta %s norm %s invariant %s\n", s1, s2, s3); free(s1); free(s2); free(s3); fflush(stdout);
        }
        { char m[96]; sprintf(m, "level %d done (dim %d, %d words)", l, d, nwords); logm(m); }
        fmpq_mat_clear(Xa); fmpq_mat_clear(Xb); fmpq_mat_clear(Ka); fmpq_mat_clear(Kb); fmpq_mat_clear(ta); fmpq_mat_clear(tb); fmpq_mat_clear(ya); fmpq_mat_clear(yb);
        free(XA); free(XB); free(KA); free(KB); free(selb); free(selr);
    }
    return 0;
}
