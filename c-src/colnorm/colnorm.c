/*
 * Column-sum norms of the mode tables of several letters at once (voaclass/exotic/certificate.py, Engine.mode_norms, loads
 * ../build/libcolnorm.so; the numpy loop there is the reference implementation, engine="numpy").
 *
 * Input: the entries of lvoa_block_many for the keys of a group of letters on one source block -- entry i is the coefficient
 * num[i] / den[i] of the target state rows[i] in key[aidx[i]]_(m) source[cols[i]] -- and, for each letter l of the group, upper
 * bounds of the absolute values of its coefficients on the keys in each complex embedding (coef[(l * nkeys + a) * E + e] >= 0,
 * from ball arithmetic) and its support (sup[l * nkeys + a] != 0).  An entry sum_a c_a q_a of the table of the letter is bounded
 * by sum_a |iota(c_a)| |q_a|, so the column sum of these bounds is a sum of non-negative terms over the entries of the column:
 *     best[l] = max over the embeddings e and the source columns j of sum over the entries (i, col j) of coef(l, aidx[i], e) |q_i|,
 *     lcmden[l] = the least common multiple of the denominators of its entries (0 when it overflows 2^62).
 * In floating point every term has relative error <= 4u and the sum of N terms is exceeded by the computed value times
 * (1 - u)^-(N+4); the caller's margin covers N < 2^40.
 *
 *   int colnorm(n, rows, cols, aidx, num, den, nkeys, L, E, coef, sup, ncols, nrows, best, lcmden)   0, or -1 (no memory)
 *
 * colnorm_jobs runs a list of jobs on one target block without returning to Python: job j applies mode job_m[j] of the keys of
 * group job_grp[j] (encoded states grp_A[g], grp_na[g] of them) to the encoded source block job_B[j] (job_nb[j] states) with the
 * kernel of lvoa.c (compiled into this library: the target handle comes from lvoa_new / lvoa_set_out of this library), then
 * colnorm on the entries; the results of the grp_L[g] letters of the group go to best / lcmden at job_off[j].
 *
 *   int64_t colnorm_jobs(h, nrows, njobs, job_grp, job_m, job_B, job_nb, job_off, grp_A, grp_na, grp_coef, grp_sup, grp_L, E,
 *                        best, lcmden)   0, or an LVOA_ERR_* code, or -1 (no memory)
 */
#include "../lvoa/lvoa.c"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>


int colnorm(int64_t n, const int32_t *rows, const int32_t *cols, const int64_t *aidx, const int64_t *num, const int64_t *den,
            int64_t nkeys, int64_t L, int64_t E, const double *coef, const uint8_t *sup, int64_t ncols, int64_t nrows,
            double *best, int64_t *lcmden) {
    (void)rows; (void)nrows;
    size_t sz = (size_t)(ncols > 0 ? ncols : 1) * (size_t)E;
    double *cs = malloc(sz * sizeof(double));
    if (!cs) return -1;
    for (int64_t l = 0; l < L; l++) {
        const uint8_t *s = sup + l * nkeys;
        const double *c = coef + l * nkeys * E;
        int64_t lc = 1;
        memset(cs, 0, sz * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            int64_t a = aidx[i];
            if (!s[a]) continue;
            double q = fabs((double)num[i]) / (double)den[i];
            if (lc) {
                int64_t g = gcd64(lc, den[i]);
                __int128 v = (__int128)(lc / g) * den[i];
                lc = v > ((__int128)1 << 62) ? 0 : (int64_t)v;
            }
            double *cj = cs + (int64_t)cols[i] * E;
            const double *ca = c + a * E;
            for (int64_t e = 0; e < E; e++) cj[e] += ca[e] * q;
        }
        double bl = 0.0;
        for (size_t t = 0; t < sz; t++) if (cs[t] > bl) bl = cs[t];
        best[l] = bl;
        lcmden[l] = lc;
    }
    free(cs);
    return 0;
}

int64_t colnorm_jobs(LVOA *h, int64_t nrows, int64_t njobs, const int64_t *job_grp, const int64_t *job_m, const int8_t *const *job_B,
                     const int64_t *job_nb, const int64_t *job_off, const int8_t *const *grp_A, const int64_t *grp_na,
                     const double *const *grp_coef, const uint8_t *const *grp_sup, const int64_t *grp_L, int64_t E,
                     double *best, int64_t *lcmden) {
    int64_t cap = 1 << 16;
    int32_t *rows = malloc((size_t)cap * sizeof(int32_t)), *cols = malloc((size_t)cap * sizeof(int32_t));
    int64_t *aidx = malloc((size_t)cap * sizeof(int64_t)), *num = malloc((size_t)cap * sizeof(int64_t));
    int64_t *den = malloc((size_t)cap * sizeof(int64_t));
    int64_t rc = 0;
    if (!rows || !cols || !aidx || !num || !den) { rc = -1; goto done; }
    for (int64_t j = 0; j < njobs; j++) {
        int64_t g = job_grp[j];
        int64_t n;
        for (;;) {
            n = lvoa_block_many(h, grp_A[g], grp_na[g], (int)job_m[j], job_B[j], job_nb[j], cap, rows, cols, aidx, num, den);
            if (n == LVOA_ERR_MISSING || n == LVOA_ERR_OVERFLOW || n == LVOA_ERR_SIZE) { rc = n; goto done; }
            if (n >= 0) break;
            cap = -n + 1024;
            free(rows); free(cols); free(aidx); free(num); free(den);
            rows = malloc((size_t)cap * sizeof(int32_t)); cols = malloc((size_t)cap * sizeof(int32_t));
            aidx = malloc((size_t)cap * sizeof(int64_t)); num = malloc((size_t)cap * sizeof(int64_t));
            den = malloc((size_t)cap * sizeof(int64_t));
            if (!rows || !cols || !aidx || !num || !den) { rc = -1; goto done; }
        }
        double *b = best + job_off[j];
        int64_t *l = lcmden + job_off[j];
        if (n == 0) {
            for (int64_t t = 0; t < grp_L[g]; t++) { b[t] = -1.0; l[t] = 1; }     /* no entry: marked -1 */
            continue;
        }
        if (colnorm(n, rows, cols, aidx, num, den, grp_na[g], grp_L[g], E, grp_coef[g], grp_sup[g], job_nb[j], nrows, b, l)) {
            rc = -1; goto done;
        }
        /* letters without an entry of their keys: -1 */
        for (int64_t t = 0; t < grp_L[g]; t++) {
            const uint8_t *s = grp_sup[g] + t * grp_na[g];
            int any = 0;
            for (int64_t i = 0; i < n && !any; i++) if (s[aidx[i]]) any = 1;
            if (!any) b[t] = -1.0;
        }
    }
done:
    free(rows); free(cols); free(aidx); free(num); free(den);
    return rc;
}
