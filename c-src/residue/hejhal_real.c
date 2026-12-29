/*
 * hejhal_real -- spaces of vector-valued modular forms for a representation of SL(2, Z) with a REAL matrix S, by
 * Fourier projection on a horocycle (Hejhal's method), in real ball arithmetic (FLINT / Arb).
 *
 * A form F of even weight w for the representation with S-matrix S and exponents e_i,
 *     F_i(tau) = sum_{n >= 0} a_{i,n} q^{e_i + n},    F(-1/tau) = tau^w S F(tau),
 * is evaluated on the horocycle t_j = x_j + i/2, x_j = (j + 1/2)/J - 1/2 (j < J, J even): every point is carried into
 * Im >= 1 by s_j = -1/t_j, so F(t_j) = t_j^{-w} S^{-1} F(s_j), and the discrete Fourier transform in x gives
 *
 *     a_{i,n} e^{-pi (n + e_i)} = sum_{k,m} S^{-1}_{ik} W_{(i,n),(k,m)} a_{k,m} e^{-2 pi (m + e_k)},
 *     W_{(i,n),(k,m)} = (1/J) sum_j e(-(n + e_i) x_j) t_j^{-w} e((m + e_k) s_j) e^{2 pi (m + e_k)}
 *
 * for every component i and level n < N (aliasing and truncation are of size e^{-2 pi N}).  The points x_j and
 * -x_j give complex conjugate terms, so W is real:  W = (2/J) sum_{j < J/2} Re(...).  In the unknowns
 * y_{k,m} = a_{k,m} e^{-2 pi (m + e_k)} the matrix is the diagonal e^{pi (n + e_i)} minus a matrix with entries of
 * size at most one that decay with m: a square, well-conditioned real system.
 *
 * The first coefficients a_{.,0} are the parameters.  For each unit vector of first coefficients the equations of the
 * levels n >= 1 are solved for the other coefficients (LU in midpoint arithmetic, d (N - 1) unknowns); the equations of
 * level 0 are then residuals, linear in the parameters, and the forms are the null space of their Gram matrix G.
 *
 * Input (stdin):   prec d N n_out weight
 *                  num_1 den_1 ... num_d den_d            exponents e_i = num_i / den_i  (> -1)
 *                  d * d decimal numbers                  S, row by row
 * Output (stdout): OK <unknowns> <relative residual of the linear solve>
 *                  d * d lines "G value"                  the Gram matrix, row by row
 *                  d * d * (n_out - 1) lines "X value"    a_{j,n} (n = 1 .. n_out - 1) of the solution with first
 *                                                         coefficients e_t:  for t, for j, for n
 *                  or one line "FAIL reason".
 * The numbers are midpoints; no error bound is claimed (the callers verify what they recognize in the output).
 *
 * The same computation in complex arithmetic, for any S, is c-src/vvmf/vvmf_hejhal (mode w2); for a real S this
 * program gives the same numbers with a quarter of the multiplications.
 *
 * Build: make -C c-src/residue
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/acb.h>
#include <flint/arb_mat.h>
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

/* out = exp(pi mult (n + num/den)) */
static void rexp(arb_t out, slong mult, slong n, slong num, slong den, slong prec)
{
    arb_const_pi(out, prec);
    arb_mul_si(out, out, mult * (n * den + num), prec);
    arb_div_si(out, out, den, prec);
    arb_exp(out, out, prec);
}

int main(void)
{
    slong prec = read_long(), d = read_long(), N = read_long(), n_out = read_long(), weight = read_long();
    if (d < 1 || N < 2 || n_out < 1 || n_out > N || weight % 2)
        die("bad header");
    slong *enm = flint_malloc(d * sizeof(slong)), *eden = flint_malloc(d * sizeof(slong));
    for (slong i = 0; i < d; i++) {
        enm[i] = read_long();
        eden[i] = read_long();
        if (eden[i] <= 0 || enm[i] <= -eden[i])
            die("exponents must be > -1");
    }
    arb_mat_t S, Sinv;
    arb_mat_init(S, d, d);
    arb_mat_init(Sinv, d, d);
    for (slong i = 0; i < d; i++)
        for (slong j = 0; j < d; j++)
            if (arb_set_str(arb_mat_entry(S, i, j), read_token(), prec))
                die("bad S entry");
    if (!arb_mat_inv(Sinv, S, prec))
        die("S is not invertible at this precision");
    slong ncol = d * N, U = d * (N - 1);
    /* horocycle points: the half with x_j > 0 */
    slong J = 2 * N + 8, H = J / 2;
    acb_ptr tp = _acb_vec_init(H), sp = _acb_vec_init(H), tw = _acb_vec_init(H);
    arb_ptr xp = _arb_vec_init(H);
    for (slong j = 0; j < H; j++) {
        arb_set_si(xp + j, 2 * (H + j) + 1 - J);
        arb_div_si(xp + j, xp + j, 2 * J, prec);
        arb_set(acb_realref(tp + j), xp + j);
        arb_set_d(acb_imagref(tp + j), 0.5);
        acb_inv(sp + j, tp + j, prec);
        acb_neg(sp + j, sp + j);
        acb_pow_si(tw + j, tp + j, -weight, prec);
        acb_mul_2exp_si(tw + j, tw + j, 1);
        acb_div_si(tw + j, tw + j, J, prec);
    }
    /* the projection matrix depends on the exponents only: classes of components with the same exponent */
    slong *cls = flint_malloc(d * sizeof(slong)), *crep = flint_malloc(d * sizeof(slong)), E = 0;
    for (slong r = 0; r < d; r++) {
        cls[r] = -1;
        for (slong c = 0; c < E; c++)
            if (enm[r] * eden[crep[c]] == enm[crep[c]] * eden[r]) {
                cls[r] = c;
                break;
            }
        if (cls[r] < 0) {
            crep[E] = r;
            cls[r] = E++;
        }
    }
    slong wcol = E * N;
    /* W = Re(Uf Vf) = UR VR - UI VI,
       Uf[(c, n)][j] = e(-(n + e_c) x_j) t_j^{-w} 2 / J,   Vf[j][(c', m)] = e((m + e_c') s_j) e^{2 pi (m + e_c')} */
    arb_mat_t UR, UI, VR, VI, W, W2;
    arb_mat_init(UR, wcol, H);
    arb_mat_init(UI, wcol, H);
    arb_mat_init(VR, H, wcol);
    arb_mat_init(VI, H, wcol);
    arb_mat_init(W, wcol, wcol);
    arb_mat_init(W2, wcol, wcol);
    {
        acb_t z, t;
        arb_t sc;
        acb_init(z); acb_init(t); arb_init(sc);
        for (slong r = 0; r < E; r++)
            for (slong n = 0; n < N; n++) {
                slong num = enm[crep[r]], den = eden[crep[r]];
                rexp(sc, 2, n, num, den, prec);
                for (slong j = 0; j < H; j++) {
                    acb_set_arb(z, xp + j);
                    acb_neg(z, z);
                    expo(t, z, n, num, den, prec);
                    acb_mul(t, t, tw + j, prec);
                    arb_set(arb_mat_entry(UR, r * N + n, j), acb_realref(t));
                    arb_set(arb_mat_entry(UI, r * N + n, j), acb_imagref(t));
                    expo(t, sp + j, n, num, den, prec);
                    acb_mul_arb(t, t, sc, prec);
                    arb_set(arb_mat_entry(VR, j, r * N + n), acb_realref(t));
                    arb_set(arb_mat_entry(VI, j, r * N + n), acb_imagref(t));
                }
            }
        acb_clear(z); acb_clear(t); arb_clear(sc);
    }
    arb_mat_mul(W, UR, VR, prec);
    arb_mat_mul(W2, UI, VI, prec);
    arb_mat_sub(W, W, W2, prec);
    arb_mat_clear(UR); arb_mat_clear(UI); arb_mat_clear(VR); arb_mat_clear(VI); arb_mat_clear(W2);
    /* coefficient of y_{(k, m)} in the equation (component i, level n):  delta e^{pi (n + e_i)} - Sinv[i][k] W[(i, n), (k, m)] */
#define COEF(out, i, n, k, m) do { \
        arb_mul(out, arb_mat_entry(Sinv, i, k), arb_mat_entry(W, cls[i] * N + (n), cls[k] * N + (m)), prec); \
        arb_neg(out, out); \
        if ((i) == (k) && (n) == (m)) { \
            arb_t d_; arb_init(d_); rexp(d_, 1, n, enm[i], eden[i], prec); \
            arb_add(out, out, d_, prec); arb_clear(d_); } \
    } while (0)
    /* unknowns: (k, m) with m >= 1, at position k (N - 1) + m - 1; right-hand sides: the unit first coefficients */
    arb_mat_t A, B, X;
    arb_mat_init(A, U, U);
    arb_mat_init(B, U, d);
    arb_mat_init(X, U, d);
    arb_ptr y0 = _arb_vec_init(d);                       /* y_{(t, 0)} = e^{-2 pi e_t} */
    for (slong t = 0; t < d; t++)
        rexp(y0 + t, -2, 0, enm[t], eden[t], prec);
    {
        arb_t cf;
        arb_init(cf);
        for (slong i = 0; i < d; i++)
            for (slong n = 1; n < N; n++) {
                slong a = i * (N - 1) + n - 1;
                for (slong k = 0; k < d; k++) {
                    for (slong m = 1; m < N; m++)
                        COEF(arb_mat_entry(A, a, k * (N - 1) + m - 1), i, n, k, m);
                    COEF(cf, i, n, k, 0);
                    arb_mul(cf, cf, y0 + k, prec);
                    arb_neg(arb_mat_entry(B, a, k), cf);
                }
            }
        arb_clear(cf);
    }
    double solve_resid = 0;
    {
        slong *perm = flint_malloc(U * sizeof(slong));
        arb_mat_t LU;
        arb_mat_init(LU, U, U);
        if (!arb_mat_approx_lu(perm, LU, A, prec))
            die("singular system (raise the precision)");
        arb_mat_approx_solve_lu_precomp(X, perm, LU, B, prec);
        flint_free(perm);
        arb_mat_clear(LU);
        /* the residual A X - B for the first two right-hand sides, relative to B */
        arb_t acc, nr, nb;
        arb_init(acc); arb_init(nr); arb_init(nb);
        for (slong a = 0; a < U; a++)
            for (slong t = 0; t < d && t < 2; t++) {
                arb_neg(acc, arb_mat_entry(B, a, t));
                for (slong b = 0; b < U; b++)
                    arb_addmul(acc, arb_mat_entry(A, a, b), arb_mat_entry(X, b, t), prec);
                arb_addmul(nr, acc, acc, 64);
                arb_addmul(nb, arb_mat_entry(B, a, t), arb_mat_entry(B, a, t), 64);
            }
        solve_resid = sqrt(fabs(arf_get_d(arb_midref(nr), ARF_RND_UP)) / (fabs(arf_get_d(arb_midref(nb), ARF_RND_NEAR)) + 1e-300));
        arb_clear(acc); arb_clear(nr); arb_clear(nb);
    }
    arb_mat_clear(A);
    arb_mat_clear(B);
    /* all scaled coefficients Y (ncol x d), column (k, m) at k N + m */
    arb_mat_t Yall, C0, Res, G;
    arb_mat_init(Yall, ncol, d);
    for (slong k = 0; k < d; k++) {
        arb_set(arb_mat_entry(Yall, k * N, k), y0 + k);
        for (slong m = 1; m < N; m++)
            for (slong t = 0; t < d; t++)
                arb_set(arb_mat_entry(Yall, k * N + m, t), arb_mat_entry(X, k * (N - 1) + m - 1, t));
    }
    arb_mat_clear(X);
    /* the level-0 equations of every component, and their residuals for the unit solutions */
    arb_mat_init(C0, d, ncol);
    for (slong i = 0; i < d; i++)
        for (slong k = 0; k < d; k++)
            for (slong m = 0; m < N; m++)
                COEF(arb_mat_entry(C0, i, k * N + m), i, 0, k, m);
    arb_mat_init(Res, d, d);
    arb_mat_init(G, d, d);
    arb_mat_mul(Res, C0, Yall, prec);
    {
        arb_mat_t Rt;
        arb_mat_init(Rt, d, d);
        arb_mat_transpose(Rt, Res);
        arb_mat_mul(G, Rt, Res, prec);
        arb_mat_clear(Rt);
    }
    slong digits = (slong) (prec * 0.30103) / 2 + 10;
    printf("OK %ld %.3e\n", (long) U, solve_resid);
    for (slong a = 0; a < d; a++)
        for (slong b = 0; b < d; b++) {
            printf("G ");
            print_arb(arb_mat_entry(G, a, b), digits);
            printf("\n");
        }
    arb_t sc, v;
    arb_init(sc); arb_init(v);
    for (slong t = 0; t < d; t++)
        for (slong r = 0; r < d; r++)
            for (slong n = 1; n < n_out; n++) {
                rexp(sc, 2, n, enm[r], eden[r], prec);
                arb_mul(v, arb_mat_entry(Yall, r * N + n, t), sc, prec);
                printf("X ");
                print_arb(v, digits);
                printf("\n");
            }
    fflush(stdout);
    return 0;
}
