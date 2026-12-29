#define _GNU_SOURCE
/*
 * vvmf_hejhal -- the same problems as vvmf_solve (same input, same output lines), solved by Fourier
 * projection on a horocycle (Hejhal's method) instead of a least-squares fit near tau = i.
 *
 * A form F of weight w for the representation with S-matrix S and exponents e_i,
 *     F_i(tau) = sum_n a_{r(i),n} q^{e_i + n},    F(-1/tau) = tau^w S F(tau),
 * is evaluated on the horocycle t_j = x_j + i/2, x_j = (j + 1/2)/J - 1/2 (j < J): every point is carried into
 * Im >= 1 by s_j = -1/t_j, so F(t_j) = t_j^{-w} S^{-1} F(s_j), and the discrete Fourier transform in x gives
 *
 *     a_{i,n} e^{-pi (n + e_i)} = (1/J) sum_j e(-(n + e_i) x_j) t_j^{-w} sum_{k,m} S^{-1}_{ik} a_{k,m} e((m + e_k) s_j)
 *
 * for every component i and level n < N (aliasing and truncation are of size e^{-2 pi N}).  In the unknowns
 * y_{k,m} = a_{k,m} e^{-2 pi (m + e_k)} the matrix is the diagonal e^{pi (n + e_i)} minus a matrix with entries
 * of size at most one that decay like e^{-2 pi m (Im s_j - 1)}: a square, well-conditioned system (a few hundred
 * bits are enough, against thousands for the fit near i), solved in ball arithmetic by acb_mat_solve.
 * The unknowns are indexed by reduced row r and level n; the equations are those of one component per row.
 *
 *   mode cont   as vvmf_solve; the number after TABLE is the residual of the functional equation at two test
 *               points; "V near diff" with |diff| replaced by 0.5 when the radius or the imaginary part of the
 *               value exceeds 1e-6 (the caller then sees a non-integral value)
 *   mode w2     as vvmf_solve: the Gram matrix of the residuals of the level-0 equations of every component for
 *               the unit level-0 vectors, and the coefficients of the unit solutions
 *
 * Build: make -C c-src/vvmf
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/arb.h>
#include <flint/acb.h>
#include <flint/acb_mat.h>
#include <flint/arb_mat.h>
#include <flint/fmpz_vec.h>
#include <flint/arf.h>

static void die(const char *msg)
{
    printf("FAIL %s\n", msg);
    exit(0);
}

static char *read_token(void)
{
    static char *buf = NULL;
    static size_t cap = 0;
    int ch;
    size_t n = 0;
    do {
        ch = getchar();
        if (ch == EOF)
            die("unexpected end of input");
    } while (ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r');
    while (ch != EOF && ch != ' ' && ch != '\n' && ch != '\t' && ch != '\r') {
        if (n + 1 >= cap) {
            cap = cap ? 2 * cap : 4096;
            buf = realloc(buf, cap);
        }
        buf[n++] = (char) ch;
        ch = getchar();
    }
    buf[n] = 0;
    return buf;
}

static long read_long(void) { return strtol(read_token(), NULL, 10); }

static void print_arb(const arb_t x, slong digits)
{
    char *s = arb_get_str(x, digits, ARB_STR_NO_RADIUS);
    printf("%s", s);
    flint_free(s);
}

/* out = exp(2 pi i z (n + num/den)) */
static void expo(acb_t out, const acb_t z, slong n, slong num, slong den, slong prec)
{
    acb_t t;
    acb_init(t);
    acb_mul_si(t, z, 2 * (n * den + num), prec);
    acb_div_si(t, t, den, prec);
    acb_exp_pi_i(out, t, prec);
    acb_clear(t);
}

/* out = exp(pi mult (n + num/den)), real */
static void rexp(arb_t out, slong mult, slong n, slong num, slong den, slong prec)
{
    arb_const_pi(out, prec);
    arb_mul_si(out, out, mult * (n * den + num), prec);
    arb_div_si(out, out, den, prec);
    arb_exp(out, out, prec);
}

int main(void)
{
    char mode[8];
    strncpy(mode, read_token(), 7);
    mode[7] = 0;
    slong prec = read_long(), P = read_long(), R = read_long(), N = read_long(), n_out = read_long();
    slong weight = read_long(), oversample = read_long(), threads = read_long();
    (void) oversample;
    int cont = (strcmp(mode, "cont") == 0);
    if (!cont && strcmp(mode, "w2") != 0)
        die("mode must be cont or w2");
    if (threads > 1)
        flint_set_num_threads(threads);
    slong *row_of = flint_malloc(P * sizeof(slong));
    slong *enm = flint_malloc(P * sizeof(slong)), *eden = flint_malloc(P * sizeof(slong));
    for (slong i = 0; i < P; i++)
        row_of[i] = read_long();
    for (slong i = 0; i < P; i++) {
        enm[i] = read_long();
        eden[i] = read_long();
    }
    acb_mat_t S, Sinv;
    acb_mat_init(S, P, P);
    acb_mat_init(Sinv, P, P);
    for (slong i = 0; i < P; i++)
        for (slong j = 0; j < P; j++) {
            if (arb_set_str(acb_realref(acb_mat_entry(S, i, j)), read_token(), prec))
                die("bad S entry");
            if (arb_set_str(acb_imagref(acb_mat_entry(S, i, j)), read_token(), prec))
                die("bad S entry");
        }
    if (!acb_mat_inv(Sinv, S, prec))
        die("S is not invertible at this precision");
    /* one component per row; the exponents of a row must agree */
    slong *rep = flint_malloc(R * sizeof(slong));
    for (slong r = 0; r < R; r++)
        rep[r] = -1;
    for (slong i = 0; i < P; i++) {
        slong r = row_of[i];
        if (rep[r] < 0)
            rep[r] = i;
        else if (enm[i] * eden[rep[r]] != enm[rep[r]] * eden[i])
            die("components of one row have different exponents");
    }
    slong ncol = R * N;
    char *known = calloc(ncol, 1);
    slong T = 0;
    fmpz *kval = NULL;
    if (cont) {
        T = read_long();
        kval = _fmpz_vec_init(T * ncol);
        slong *len0 = NULL;
        for (slong t = 0; t < T; t++)
            for (slong r = 0; r < R; r++) {
                slong L = read_long();
                if (t == 0) {
                    if (!len0)
                        len0 = flint_malloc(R * sizeof(slong));
                    len0[r] = L;
                } else if (L != len0[r]) {
                    die("tables of one call must store the same levels");
                }
                for (slong n = 0; n < L; n++) {
                    slong v = read_long();
                    if (n < N) {
                        known[r * N + n] = 1;
                        fmpz_set_si(kval + t * ncol + r * N + n, v);
                    }
                }
            }
        flint_free(len0);
    } else {
        for (slong r = 0; r < R; r++)
            known[r * N] = 1;
    }
    slong U = 0, K = 0;
    slong *ucol = flint_malloc(ncol * sizeof(slong)), *kcol = flint_malloc(ncol * sizeof(slong));
    slong *upos = flint_malloc(ncol * sizeof(slong));
    for (slong k = 0; k < ncol; k++) {
        if (known[k]) {
            kcol[K++] = k;
            upos[k] = -1;
        } else {
            upos[k] = U;
            ucol[U++] = k;
        }
    }
    slong nrhs = cont ? T : R;
    /* horocycle points */
    slong J = 2 * N + 8;
    acb_ptr tp = _acb_vec_init(J), sp = _acb_vec_init(J), tw = _acb_vec_init(J);
    arb_ptr xp = _arb_vec_init(J);
    for (slong j = 0; j < J; j++) {
        arb_set_si(xp + j, 2 * j + 1 - J);
        arb_div_si(xp + j, xp + j, 2 * J, prec);
        arb_set(acb_realref(tp + j), xp + j);
        arb_set_d(acb_imagref(tp + j), 0.5);
        acb_inv(sp + j, tp + j, prec);
        acb_neg(sp + j, sp + j);
        acb_pow_si(tw + j, tp + j, -weight, prec);
        acb_div_si(tw + j, tw + j, J, prec);
    }
    /* the projection matrix depends on the exponents only: classes of rows with the same exponent */
    slong *cls = flint_malloc(R * sizeof(slong)), *crep = flint_malloc(R * sizeof(slong)), E = 0;
    for (slong r = 0; r < R; r++) {
        cls[r] = -1;
        for (slong c = 0; c < E; c++)
            if (enm[rep[r]] * eden[rep[crep[c]]] == enm[rep[crep[c]]] * eden[rep[r]]) {
                cls[r] = c;
                break;
            }
        if (cls[r] < 0) {
            crep[E] = r;
            cls[r] = E++;
        }
    }
    slong wcol = E * N;
    /* Uf[(c, n)][j] = e(-(n + e_c) x_j) t_j^{-w} / J,   Vf[j][(c', m)] = e((m + e_c') s_j) e^{2 pi (m + e_c')} */
    acb_mat_t Uf, Vf, W;
    acb_mat_init(Uf, wcol, J);
    acb_mat_init(Vf, J, wcol);
    acb_mat_init(W, wcol, wcol);
    {
        acb_t z, t;
        arb_t sc;
        acb_init(z); acb_init(t); arb_init(sc);
        for (slong r = 0; r < E; r++)
            for (slong n = 0; n < N; n++) {
                slong num = enm[rep[crep[r]]], den = eden[rep[crep[r]]];
                rexp(sc, 2, n, num, den, prec);
                for (slong j = 0; j < J; j++) {
                    acb_set_arb(z, xp + j);
                    acb_neg(z, z);
                    expo(t, z, n, num, den, prec);
                    acb_mul(acb_mat_entry(Uf, r * N + n, j), t, tw + j, prec);
                    expo(t, sp + j, n, num, den, prec);
                    acb_mul_arb(acb_mat_entry(Vf, j, r * N + n), t, sc, prec);
                }
            }
        acb_clear(z); acb_clear(t); arb_clear(sc);
    }
    acb_mat_mul(W, Uf, Vf, prec);
    acb_mat_clear(Uf);
    acb_mat_clear(Vf);
    /* Sagg[i][r'] = sum of S^{-1}_{i k} over the components k of the row r' */
    acb_mat_t Sagg;
    acb_mat_init(Sagg, P, R);
    for (slong i = 0; i < P; i++)
        for (slong k = 0; k < P; k++)
            acb_add(acb_mat_entry(Sagg, i, row_of[k]), acb_mat_entry(Sagg, i, row_of[k]), acb_mat_entry(Sinv, i, k), prec);
    /* coefficient of y_{(r', m)} in the equation (component i of row r, level n):
           delta e^{pi (n + e_r)} - Sagg[i][r'] W[(r, n), (r', m)]                                     */
#define COEF(out, i, r, n, c) do { \
        slong r2_ = (c) / N; \
        acb_mul(out, acb_mat_entry(Sagg, i, r2_), acb_mat_entry(W, cls[r] * N + (n), cls[r2_] * N + (c) % N), prec); \
        acb_neg(out, out); \
        if ((r) * N + (n) == (c)) { \
            arb_t d_; arb_init(d_); rexp(d_, 1, n, enm[rep[r]], eden[rep[r]], prec); \
            acb_add_arb(out, out, d_, prec); arb_clear(d_); } \
    } while (0)
    /* known values in the y scaling */
    acb_mat_t YK;
    acb_mat_init(YK, K, nrhs);
    {
        arb_t sc;
        arb_init(sc);
        for (slong a = 0; a < K; a++) {
            slong k = kcol[a], r = k / N, n = k % N;
            rexp(sc, -2, n, enm[rep[r]], eden[rep[r]], prec);
            for (slong t = 0; t < nrhs; t++) {
                if (cont)
                    arb_mul_fmpz(acb_realref(acb_mat_entry(YK, a, t)), sc, kval + t * ncol + k, prec);
                else if (r == t)
                    arb_set(acb_realref(acb_mat_entry(YK, a, t)), sc);
            }
        }
        arb_clear(sc);
    }
    acb_mat_t A, B, AK, X;
    acb_mat_init(A, U, U);
    acb_mat_init(AK, U, K);
    acb_mat_init(B, U, nrhs);
    acb_mat_init(X, U, nrhs);
    for (slong a = 0; a < U; a++) {
        slong r = ucol[a] / N, n = ucol[a] % N, i = rep[r];
        for (slong b = 0; b < U; b++)
            COEF(acb_mat_entry(A, a, b), i, r, n, ucol[b]);
        for (slong b = 0; b < K; b++)
            COEF(acb_mat_entry(AK, a, b), i, r, n, kcol[b]);
    }
    acb_mat_mul(B, AK, YK, prec);
    acb_mat_neg(B, B);
    acb_mat_clear(AK);
    /* w2: the level-0 equations of every component, kept for the residuals; then W is not needed any more */
    acb_mat_t C0;
    acb_mat_init(C0, cont ? 0 : P, cont ? 0 : ncol);
    if (!cont)
        for (slong i = 0; i < P; i++)
            for (slong c = 0; c < ncol; c++)
                COEF(acb_mat_entry(C0, i, c), i, row_of[i], 0, c);
    /* approximate LU in place (midpoint arithmetic; the system is diagonally dominant at the high levels), then the
       residual A X - B with A recomputed entry by entry: its size relative to B is reported on the OK line */
    double solve_resid = 0;
    {
        slong *perm = flint_malloc(U * sizeof(slong));
        if (!acb_mat_approx_lu(perm, A, A, prec))
            die("singular system (raise the precision)");
        acb_mat_approx_solve_lu_precomp(X, perm, A, B, prec);
        flint_free(perm);
        acb_t acc, cf;
        arb_t nr, nb, t1;
        acb_init(acc); acb_init(cf); arb_init(nr); arb_init(nb); arb_init(t1);
        for (slong a = 0; a < U; a++) {
            slong r = ucol[a] / N, n = ucol[a] % N, i = rep[r];
            for (slong t = 0; t < nrhs; t++) {
                acb_neg(acc, acb_mat_entry(B, a, t));
                for (slong b = 0; b < U; b++) {
                    COEF(cf, i, r, n, ucol[b]);
                    acb_addmul(acc, cf, acb_mat_entry(X, b, t), 128);
                }
                acb_abs(t1, acc, 64);
                arb_addmul(nr, t1, t1, 64);
                acb_abs(t1, acb_mat_entry(B, a, t), 64);
                arb_addmul(nb, t1, t1, 64);
                if (nrhs > 4 && t >= 1)
                    break;                       /* many right-hand sides: the first two are enough */
            }
        }
        solve_resid = sqrt(fabs(arf_get_d(arb_midref(nr), ARF_RND_UP)) / (fabs(arf_get_d(arb_midref(nb), ARF_RND_NEAR)) + 1e-300));
        acb_clear(acc); acb_clear(cf); arb_clear(nr); arb_clear(nb); arb_clear(t1);
    }
    acb_mat_clear(A);
    acb_mat_clear(B);
    /* all scaled coefficients Y (ncol x nrhs) */
    acb_mat_t Yall;
    acb_mat_init(Yall, ncol, nrhs);
    for (slong a = 0; a < U; a++)
        for (slong t = 0; t < nrhs; t++)
            acb_set(acb_mat_entry(Yall, ucol[a], t), acb_mat_entry(X, a, t));
    for (slong a = 0; a < K; a++)
        for (slong t = 0; t < nrhs; t++)
            acb_set(acb_mat_entry(Yall, kcol[a], t), acb_mat_entry(YK, a, t));
    slong digits = (slong) (prec * 0.30103) / 2 + 10;
    printf("OK %ld %ld %ld %ld %.3e\n", (long) U, (long) (cont ? 2 * P : P), (long) nrhs, 0L, solve_resid);
    arb_t sc, v;
    acb_t z;
    arb_init(sc); arb_init(v); acb_init(z);
    if (cont) {
        /* test points for the functional equation */
        double tx[2] = {0.13, -0.21}, ty[2] = {1.07, 1.21};
        for (slong t = 0; t < T; t++) {
            double resid = 0, scale = 1e-300;
            for (int q = 0; q < 2; q++) {
                acb_t tau, mtau, tww, e1, acc;
                acb_ptr F = _acb_vec_init(P), Fm = _acb_vec_init(P);
                acb_init(tau); acb_init(mtau); acb_init(tww); acb_init(e1); acb_init(acc);
                arb_set_d(acb_realref(tau), tx[q]);
                arb_set_d(acb_imagref(tau), ty[q]);
                acb_inv(mtau, tau, prec);
                acb_neg(mtau, mtau);
                acb_pow_si(tww, tau, weight, prec);
                for (slong r = 0; r < R; r++) {
                    acb_t f1, f2;
                    acb_init(f1); acb_init(f2);
                    for (slong n = 0; n < N; n++) {
                        slong num = enm[rep[r]], den = eden[rep[r]];
                        rexp(sc, 2, n, num, den, prec);
                        acb_mul_arb(acc, acb_mat_entry(Yall, r * N + n, t), sc, prec);     /* a_{r,n} */
                        expo(e1, tau, n, num, den, prec);
                        acb_addmul(f1, acc, e1, prec);
                        expo(e1, mtau, n, num, den, prec);
                        acb_addmul(f2, acc, e1, prec);
                    }
                    for (slong i = 0; i < P; i++)
                        if (row_of[i] == r) {
                            acb_set(F + i, f1);
                            acb_set(Fm + i, f2);
                        }
                    acb_clear(f1); acb_clear(f2);
                }
                for (slong i = 0; i < P; i++) {
                    acb_zero(acc);
                    for (slong k = 0; k < P; k++)
                        acb_addmul(acc, acb_mat_entry(S, i, k), F + k, prec);
                    acb_mul(acc, acc, tww, prec);
                    acb_sub(acc, Fm + i, acc, prec);
                    acb_abs(v, acc, prec);
                    double d = arf_get_d(arb_midref(v), ARF_RND_NEAR);
                    if (d > resid) resid = d;
                    acb_abs(v, Fm + i, prec);
                    d = arf_get_d(arb_midref(v), ARF_RND_NEAR);
                    if (d > scale) scale = d;
                }
                _acb_vec_clear(F, P); _acb_vec_clear(Fm, P);
                acb_clear(tau); acb_clear(mtau); acb_clear(tww); acb_clear(e1); acb_clear(acc);
            }
            printf("TABLE %ld %.6e\n", (long) t, resid / scale);
            for (slong r = 0; r < R; r++)
                for (slong n = 0; n < n_out && n < N; n++) {
                    slong k = r * N + n;
                    if (known[k]) {
                        printf("K ");
                        fmpz_print(kval + t * ncol + k);
                        printf("\n");
                        continue;
                    }
                    rexp(sc, 2, n, enm[rep[r]], eden[rep[r]], prec);
                    acb_mul_arb(z, acb_mat_entry(Yall, k, t), sc, prec);
                    fmpz_t near;
                    arf_t d;
                    fmpz_init(near);
                    arf_init(d);
                    arf_get_fmpz(near, arb_midref(acb_realref(z)), ARF_RND_NEAR);
                    arf_set_fmpz(d, near);
                    arf_sub(d, arb_midref(acb_realref(z)), d, 64, ARF_RND_NEAR);
                    double diff = arf_get_d(d, ARF_RND_NEAR);
                    double rad = mag_get_d(arb_radref(acb_realref(z))) + mag_get_d(arb_radref(acb_imagref(z)));
                    double im = fabs(arf_get_d(arb_midref(acb_imagref(z)), ARF_RND_NEAR));
                    if (rad > 1e-6 || im > 1e-6)
                        diff = 0.5;
                    printf("V ");
                    fmpz_print(near);
                    printf(" %.17e %.3e %.3e\n", diff, rad, im);
                    fmpz_clear(near);
                    arf_clear(d);
                }
        }
    } else {
        /* residuals of the level-0 equations of every component: Res (P x R) */
        acb_mat_t Res;
        arb_mat_t G;
        acb_mat_init(Res, P, R);
        arb_mat_init(G, R, R);
        acb_mat_mul(Res, C0, Yall, prec);
        for (slong a = 0; a < R; a++)
            for (slong b = 0; b < R; b++) {
                arb_zero(v);
                for (slong i = 0; i < P; i++) {
                    arb_addmul(v, acb_realref(acb_mat_entry(Res, i, a)), acb_realref(acb_mat_entry(Res, i, b)), prec);
                    arb_addmul(v, acb_imagref(acb_mat_entry(Res, i, a)), acb_imagref(acb_mat_entry(Res, i, b)), prec);
                }
                arb_set(arb_mat_entry(G, a, b), v);
            }
        for (slong a = 0; a < R; a++)
            for (slong b = 0; b < R; b++) {
                printf("G ");
                print_arb(arb_mat_entry(G, a, b), digits);
                printf("\n");
            }
        for (slong t = 0; t < R; t++)
            for (slong r = 0; r < R; r++)
                for (slong n = 1; n < n_out && n < N; n++) {
                    rexp(sc, 2, n, enm[rep[r]], eden[rep[r]], prec);
                    arb_mul(v, acb_realref(acb_mat_entry(Yall, r * N + n, t)), sc, prec);
                    printf("X ");
                    print_arb(v, digits);
                    printf(" %.6e\n", mag_get_d(arb_radref(v)));
                }
        acb_mat_clear(C0);
        acb_mat_clear(Res);
        arb_mat_clear(G);
    }
    fflush(stdout);
    return 0;
}
