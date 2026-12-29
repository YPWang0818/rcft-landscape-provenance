#define _GNU_SOURCE
/*
 * vvmf_solve -- vector-valued modular forms of a modular datum in Arb ball arithmetic.
 *
 * The C counterpart of voaclass/vvmf/continuation.py (continue_tables, solution_space), used through
 * voaclass/vvmf/engine.py.  A form F of weight w for the representation with S-matrix S and exponents e_i,
 *
 *     F_i(tau) = sum_n a_{r(i),n} q^{e_i + n},    F(-1/tau) = tau^w S F(tau),
 *
 * truncated at n < N, is imposed at sample points tau around i: one complex equation per
 * (point, primary), i.e. two real equations, linear in the real unknowns x_{r,n} = a_{r,n} q0^n
 * (q0 = e^{-2 pi}: the columns are then of size one).
 *
 * Unlike the Python version this does not form the normal equations (which square the condition
 * number and so need twice the precision): the least-squares problem is solved by Householder QR
 * in midpoint arithmetic (arb_approx_dot on contiguous columns; the column updates run in
 * parallel with OpenMP).  A square system would not do: when the representation is reducible,
 * a sub-representation can have more equations than unknowns at a given set of points.  The
 * residual of the least-squares problem is read off the factorization.  The sample points lie in
 * the quadrant Re tau > 0, |tau| > 1 near i (the equations at tau, -conj tau, -1/tau, 1/conj tau
 * are equivalent; the Python version samples all four and wastes three quarters of its rows).
 *
 *   mode cont   the coefficients of every table (known levels given) are solved; output per table:
 *               the least-squares residual and, per row and level, the nearest integer and the
 *               signed difference value - integer (Arb's radii mean nothing in midpoint
 *               arithmetic: voaclass/vvmf/engine.py compares two precisions instead)
 *   mode w2     for each unit level-0 vector the higher coefficients are solved; output: the Gram
 *               matrix G = Res^T Res of the least-squares residuals (R x R; its null space is the
 *               space of forms) and the coefficients of every unit solution through n_out levels
 *
 * Input on stdin, whitespace separated (see voaclass/vvmf/engine.py, which writes it):
 *     mode prec P R N n_out weight oversample_percent threads
 *     row_of[P]
 *     num den  (P exponents e_i)
 *     re im    (P*P entries of S as decimal strings, row major)
 *   cont:  T, then for each table and each row r: L_r and L_r integers (the known levels)
 * Output on stdout (lines), "FAIL <reason>" when the factorization meets a zero column (raise the
 * precision or the oversampling).
 *
 * Build: make -C c-src/vvmf     (needs FLINT >= 3 with Arb)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/arb.h>
#include <flint/acb.h>
#include <flint/arb_mat.h>
#include <flint/acb_mat.h>
#include <flint/fmpz_vec.h>
#include <flint/arf.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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

/* exp(2 pi i z e) for a rational exponent e = num/den */
static void exp2pii_scaled(acb_t out, const acb_t z, slong num, slong den, slong prec)
{
    acb_t t;
    acb_init(t);
    acb_mul_si(t, z, 2 * num, prec);
    acb_div_si(t, t, den, prec);
    acb_exp_pi_i(out, t, prec);
    acb_clear(t);
}

/*
 * Sample points in the interior of the fundamental domain {0 < Re tau < 1/2, |tau| > 1} of PSL2(Z)
 * extended by tau -> -conj tau: the equations at equivalent points are equivalent (S is an involution
 * up to the conjugation C, the coefficients are real), so no equation is repeated.  The points fill
 * lines Im tau = y_k from just above the unit circle to Im tau = 1.5: points far from i are what
 * rules out the local solutions h + lambda h(-1/tau) of the functional equation that a truncated
 * q-series can imitate near i (they make a sub-representation without stored principal part
 * ill-posed).  `phase` shifts the points.
 */
static void sample_points(acb_ptr pts, slong n, double radius, double phase, slong prec)
{
    (void) radius;
    slong lines = 1;
    while (lines * lines < n)
        lines++;
    slong per = (n + lines - 1) / lines, k = 0;
    for (slong a = 0; a < lines && k < n; a++) {
        for (slong b = 0; b < per && k < n; b++, k++) {
            double x = 0.03 + 0.44 * (b + 0.5 + 0.3 * phase) / per;
            double ymin = sqrt(1.0 - x * x) + 0.03;
            double y = ymin + (1.5 - ymin) * (a + 0.5 + 0.2 * phase) / lines;
            arb_set_d(acb_realref(pts + k), x);
            arb_set_d(acb_imagref(pts + k), y);
        }
    }
    (void) prec;
}

/*
 * The real equations at the points `pts`: rows 2 (point, primary) + {0: real, 1: imaginary},
 * columns r * N + n.  M must have 2 * npts * P rows and R * N columns.
 */
static void build_rows(arb_mat_t M, acb_srcptr pts, slong npts, slong P, slong R, slong N,
                       const slong *row_of, const slong *enum_, const slong *eden, acb_mat_t S,
                       slong weight, slong prec)
{
    acb_t tau, mtau, q, qt, q0inv, lft, rgt, val, tw, tmp;
    acb_ptr qn, qtn, sumS;
    slong *rep = flint_malloc(R * sizeof(slong));
    acb_init(tau); acb_init(mtau); acb_init(q); acb_init(qt); acb_init(q0inv);
    acb_init(lft); acb_init(rgt); acb_init(val); acb_init(tw); acb_init(tmp);
    qn = _acb_vec_init(N);
    qtn = _acb_vec_init(N);
    sumS = _acb_vec_init(R);
    for (slong r = 0; r < R; r++) {
        rep[r] = -1;
        for (slong j = 0; j < P; j++)
            if (row_of[j] == r) { rep[r] = j; break; }
        if (rep[r] < 0)
            die("a row without primaries");
    }
    /* 1/q0 = e^{2 pi} */
    {
        arb_t t;
        arb_init(t);
        arb_const_pi(t, prec);
        arb_mul_2exp_si(t, t, 1);
        arb_exp(t, t, prec);
        acb_set_arb(q0inv, t);
        arb_clear(t);
    }
    for (slong p = 0; p < npts; p++) {
        acb_set(tau, pts + p);
        acb_inv(mtau, tau, prec);
        acb_neg(mtau, mtau);                         /* -1/tau */
        exp2pii_scaled(q, tau, 1, 1, prec);
        exp2pii_scaled(qt, mtau, 1, 1, prec);
        /* (q/q0)^n, (qt/q0)^n */
        acb_one(qn + 0);
        acb_one(qtn + 0);
        acb_mul(tmp, q, q0inv, prec);
        for (slong n = 1; n < N; n++)
            acb_mul(qn + n, qn + n - 1, tmp, prec);
        acb_mul(tmp, qt, q0inv, prec);
        for (slong n = 1; n < N; n++)
            acb_mul(qtn + n, qtn + n - 1, tmp, prec);
        /* tau^{-weight} */
        acb_one(tw);
        for (slong k = 0; k < weight; k++)
            acb_div(tw, tw, tau, prec);
        for (slong i = 0; i < P; i++) {
            slong row_r = 2 * (p * P + i);
            for (slong r = 0; r < R; r++) {
                slong j0 = rep[r];
                /* sum of S_ij over the members j of row r */
                acb_zero(sumS + r);
                for (slong j = 0; j < P; j++)
                    if (row_of[j] == r)
                        acb_add(sumS + r, sumS + r, acb_mat_entry(S, i, j), prec);
                /* right = sumS * q^{e_r}, left = qt^{e_r} tau^{-w} if row_of[i] == r */
                exp2pii_scaled(rgt, tau, enum_[j0], eden[j0], prec);
                acb_mul(rgt, rgt, sumS + r, prec);
                if (row_of[i] == r) {
                    exp2pii_scaled(lft, mtau, enum_[j0], eden[j0], prec);
                    acb_mul(lft, lft, tw, prec);
                } else {
                    acb_zero(lft);
                }
                for (slong n = 0; n < N; n++) {
                    acb_mul(val, lft, qtn + n, prec);
                    acb_mul(tmp, rgt, qn + n, prec);
                    acb_sub(val, val, tmp, prec);
                    arb_set(arb_mat_entry(M, row_r, r * N + n), acb_realref(val));
                    arb_set(arb_mat_entry(M, row_r + 1, r * N + n), acb_imagref(val));
                }
            }
        }
    }
    acb_clear(tau); acb_clear(mtau); acb_clear(q); acb_clear(qt); acb_clear(q0inv);
    acb_clear(lft); acb_clear(rgt); acb_clear(val); acb_clear(tw); acb_clear(tmp);
    _acb_vec_clear(qn, N);
    _acb_vec_clear(qtn, N);
    _acb_vec_clear(sumS, R);
    flint_free(rep);
}

/* q0^{-n} as an arb */
static void q0_pow_inv(arb_t out, slong n, slong prec)
{
    arb_const_pi(out, prec);
    arb_mul_si(out, out, 2 * n, prec);
    arb_exp(out, out, prec);
}

static void print_arb(const arb_t x, slong digits)
{
    char *s = arb_get_str(x, digits, ARB_STR_NO_RADIUS);
    printf("%s", s);
    flint_free(s);
}

int main(void)
{
    char mode[8];
    strncpy(mode, read_token(), 7);
    mode[7] = 0;
    slong prec = read_long(), P = read_long(), R = read_long(), N = read_long(), n_out = read_long();
    slong weight = read_long(), oversample = read_long(), threads = read_long();
    int cont = (strcmp(mode, "cont") == 0);
    if (!cont && strcmp(mode, "w2") != 0)
        die("mode must be cont or w2");
    if (threads > 1)
        flint_set_num_threads(threads);
#ifdef _OPENMP
    omp_set_num_threads(threads > 0 ? threads : 1);
#endif
    slong *row_of = flint_malloc(P * sizeof(slong));
    slong *enm = flint_malloc(P * sizeof(slong)), *eden = flint_malloc(P * sizeof(slong));
    for (slong i = 0; i < P; i++)
        row_of[i] = read_long();
    for (slong i = 0; i < P; i++) {
        enm[i] = read_long();
        eden[i] = read_long();
    }
    acb_mat_t S;
    acb_mat_init(S, P, P);
    for (slong i = 0; i < P; i++)
        for (slong j = 0; j < P; j++) {
            if (arb_set_str(acb_realref(acb_mat_entry(S, i, j)), read_token(), prec))
                die("bad S entry");
            if (arb_set_str(acb_imagref(acb_mat_entry(S, i, j)), read_token(), prec))
                die("bad S entry");
        }
    slong ncol = R * N;
    /* which columns are known (cont: stored levels; w2: level 0) */
    char *known = calloc(ncol, 1);
    slong T = 0;
    fmpz *kval = NULL;                  /* T x ncol known values (cont) */
    if (cont) {
        T = read_long();
        kval = _fmpz_vec_init(T * ncol);
        slong *len0 = NULL;
        for (slong t = 0; t < T; t++) {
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
        }
        flint_free(len0);
    } else {
        for (slong r = 0; r < R; r++)
            known[r * N] = 1;
    }
    slong U = 0, K = 0;
    slong *ucol = flint_malloc(ncol * sizeof(slong)), *kcol = flint_malloc(ncol * sizeof(slong));
    for (slong k = 0; k < ncol; k++) {
        if (known[k])
            kcol[K++] = k;
        else
            ucol[U++] = k;
    }
    slong nrhs = cont ? T : R;
    slong npts = (oversample * U + 200 * P - 1) / (200 * P) + 2;
    slong m = 2 * npts * P;
    if (m < U + 1)
        die("too few equations");
    acb_ptr pts = _acb_vec_init(npts);
    sample_points(pts, npts, 0.32, 0.0, prec);
    arb_mat_t M;
    arb_mat_init(M, m, ncol);
    build_rows(M, pts, npts, P, R, N, row_of, enm, eden, S, weight, prec);
    /* known values V (K x nrhs): cont the scaled stored levels, w2 the unit level-0 vectors */
    arb_mat_t V;
    arb_mat_init(V, K, nrhs);
    {
        arb_t sc;
        arb_init(sc);
        for (slong a = 0; a < K; a++) {
            slong k = kcol[a], n = k % N;
            for (slong t = 0; t < nrhs; t++) {
                if (cont) {
                    q0_pow_inv(sc, n, prec);
                    arb_set_fmpz(arb_mat_entry(V, a, t), kval + t * ncol + k);
                    arb_div(arb_mat_entry(V, a, t), arb_mat_entry(V, a, t), sc, prec);
                } else {
                    arb_set_si(arb_mat_entry(V, a, t), (k / N) == t ? 1 : 0);
                }
            }
        }
        arb_clear(sc);
    }
    /* columns of [A_u | B] contiguous: AT[j] = column j, length m; B = -A_k V */
    slong W = U + nrhs;
    arb_ptr *AT = flint_malloc(W * sizeof(arb_ptr));
    for (slong j = 0; j < W; j++)
        AT[j] = _arb_vec_init(m);
    for (slong j = 0; j < U; j++)
        for (slong i = 0; i < m; i++)
            arf_set(arb_midref(AT[j] + i), arb_midref(arb_mat_entry(M, i, ucol[j])));
    {
        arb_ptr col = _arb_vec_init(K);
        for (slong i = 0; i < m; i++) {
            for (slong a = 0; a < K; a++)
                arb_set(col + a, arb_mat_entry(M, i, kcol[a]));
            for (slong t = 0; t < nrhs; t++) {
                arb_ptr dst = AT[U + t] + i;
                arb_zero(dst);
                for (slong a = 0; a < K; a++)
                    arb_addmul(dst, col + a, arb_mat_entry(V, a, t), prec);
                arb_neg(dst, dst);
                mag_zero(arb_radref(dst));
            }
        }
        _arb_vec_clear(col, K);
    }
    arb_mat_clear(M);
    /* Householder QR, midpoint arithmetic */
    arb_ptr diag = _arb_vec_init(U);
    arb_t nrm, vnorm2, alpha;
    arb_init(nrm);
    arb_init(vnorm2);
    arb_init(alpha);
    for (slong k = 0; k < U; k++) {
        slong len = m - k;
        arb_ptr x = AT[k] + k;
        arb_approx_dot(nrm, NULL, 0, x, 1, x, 1, len, prec);
        if (arf_sgn(arb_midref(nrm)) <= 0)
            die("zero column in the factorization (raise the oversampling)");
        arb_sqrt(nrm, nrm, prec);
        mag_zero(arb_radref(nrm));
        /* alpha = -sign(x0) |x|; v = x - alpha e0 (stored in place) */
        arb_set(alpha, nrm);
        if (arf_sgn(arb_midref(x)) > 0)
            arb_neg(alpha, alpha);
        arb_sub(x, x, alpha, prec);
        mag_zero(arb_radref(x));
        arb_approx_dot(vnorm2, NULL, 0, x, 1, x, 1, len, prec);
        arb_set(diag + k, alpha);
        /* reflect the trailing columns: y -= (2 (v.y) / (v.v)) v */
#pragma omp parallel
        {
            arb_t sdot;
            arb_init(sdot);
#pragma omp for schedule(dynamic, 4)
            for (slong j = k + 1; j < W; j++) {
                arb_ptr y = AT[j] + k;
                arb_approx_dot(sdot, NULL, 0, x, 1, y, 1, len, prec);
                arb_mul_2exp_si(sdot, sdot, 1);
                arb_div(sdot, sdot, vnorm2, prec);
                arb_neg(sdot, sdot);
                mag_zero(arb_radref(sdot));
                for (slong i = 0; i < len; i++)
                    arf_addmul(arb_midref(y + i), arb_midref(x + i), arb_midref(sdot), prec, ARF_RND_NEAR);
            }
            arb_clear(sdot);
        }
    }
    /* back substitution: R[k][j] = AT[j][k] (j > k), R[k][k] = diag[k] */
    arb_mat_t X, Res;
    arb_mat_init(X, U, nrhs);
    arb_mat_init(Res, m - U, nrhs);
    {
        arb_t acc;
        arb_init(acc);
        for (slong t = 0; t < nrhs; t++) {
            for (slong k = U - 1; k >= 0; k--) {
                arb_set(acc, AT[U + t] + k);
                for (slong j = k + 1; j < U; j++)
                    arb_submul(acc, AT[j] + k, arb_mat_entry(X, j, t), prec);
                arb_div(arb_mat_entry(X, k, t), acc, diag + k, prec);
                mag_zero(arb_radref(arb_mat_entry(X, k, t)));
            }
            for (slong i = U; i < m; i++)
                arb_set(arb_mat_entry(Res, i - U, t), AT[U + t] + i);
        }
        arb_clear(acc);
    }
    slong nchk = m - U;
    /* conditioning of the factor R: min and max |R_kk| (an ill-posed system has a tiny ratio) */
    double rmin = 1e300, rmax = 0;
    for (slong k = 0; k < U; k++) {
        double v = fabs(arf_get_d(arb_midref(diag + k), ARF_RND_NEAR));
        double lv = arf_is_zero(arb_midref(diag + k)) ? -1e300 : 0;
        (void) lv;
        if (v < rmin) rmin = v;
        if (v > rmax) rmax = v;
    }
    /* doubles underflow for tiny pivots: report log2 as well */
    slong lmin = WORD_MAX, lmax = WORD_MIN;
    for (slong k = 0; k < U; k++) {
        slong e = arf_is_zero(arb_midref(diag + k)) ? WORD_MIN : fmpz_get_si(ARF_EXPREF(arb_midref(diag + k)));
        if (e < lmin) lmin = e;
        if (e > lmax) lmax = e;
    }
    slong digits = (slong) (prec * 0.30103) / 2 + 10;
    printf("OK %ld %ld %ld %ld\n", (long) U, (long) nchk, (long) nrhs, (long) (lmax - lmin));
    (void) rmin; (void) rmax;
    arb_t v, s;
    arb_init(v);
    arb_init(s);
    if (cont) {
        for (slong t = 0; t < T; t++) {
            double rmax = 0;
            for (slong i = 0; i < nchk; i++) {
                double x = fabs(arf_get_d(arb_midref(arb_mat_entry(Res, i, t)), ARF_RND_NEAR));
                if (x > rmax)
                    rmax = x;
            }
            printf("TABLE %ld %.6e\n", (long) t, rmax);
            for (slong r = 0; r < R; r++) {
                for (slong n = 0; n < n_out && n < N; n++) {
                    slong k = r * N + n;
                    if (known[k]) {
                        printf("K ");
                        fmpz_print(kval + t * ncol + k);
                        printf("\n");
                        continue;
                    }
                    slong j = 0;
                    while (ucol[j] != k)
                        j++;
                    q0_pow_inv(s, n, prec);
                    arb_mul(v, arb_mat_entry(X, j, t), s, prec);
                    fmpz_t near;
                    arf_t d;
                    fmpz_init(near);
                    arf_init(d);
                    arf_get_fmpz(near, arb_midref(v), ARF_RND_NEAR);
                    arf_set_fmpz(d, near);
                    arf_sub(d, arb_midref(v), d, 64, ARF_RND_NEAR);
                    printf("V ");
                    fmpz_print(near);
                    printf(" %.17e\n", arf_get_d(d, ARF_RND_NEAR));
                    fmpz_clear(near);
                    arf_clear(d);
                }
            }
        }
    } else {
        /* Gram matrix of the residuals and the unit solutions */
        arb_mat_t G, Rt;
        arb_mat_init(G, R, R);
        arb_mat_init(Rt, R, nchk);
        arb_mat_transpose(Rt, Res);
        arb_mat_mul(G, Rt, Res, prec);
        for (slong i = 0; i < R; i++)
            for (slong j = 0; j < R; j++) {
                printf("G ");
                print_arb(arb_mat_entry(G, i, j), digits);
                printf("\n");
            }
        for (slong t = 0; t < R; t++)
            for (slong r = 0; r < R; r++)
                for (slong n = 1; n < n_out && n < N; n++) {
                    slong k = r * N + n, j = 0;
                    while (ucol[j] != k)
                        j++;
                    q0_pow_inv(s, n, prec);
                    arb_mul(v, arb_mat_entry(X, j, t), s, prec);
                    printf("X ");
                    print_arb(v, digits);
                    printf(" %.6e\n", mag_get_d(arb_radref(v)));
                }
        arb_mat_clear(G);
        arb_mat_clear(Rt);
    }
    arb_clear(v);
    arb_clear(s);
    fflush(stdout);
    return 0;
}
