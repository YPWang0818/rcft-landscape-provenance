/* Relations of the C_2-algebra of the even model B_0' (c = 17/10) of No. 341, exactly over Q.
 *   usage: nilp_q P [12]            P: a prime that only selects independent words; exit status 0 if every relation holds
 * With s_(-k) x, s in {T, W, Q}, k >= 2, x in the span B'' of the negative-mode words (all of them elements of C_2(B_0')):
 *   weight 18:  T^3 (W - a T^2)^3  and  (Q - b T^3)^3  lie in the span of these elements,  a = -22725/244, b = 516425625/7442;
 *   weight 12:  W^3 lies in that span + T_(-1) B'' + Q_(-1) B''            (products: nested (-1)-products on the vacuum).
 * Each is an exact identity target = sum c_i v_i: the v_i are independent modulo P, hence over Q; c is solved on pivot coordinates and the
 * identity is then compared on every coordinate of the Fock space.  Only the membership is claimed: a smaller B'' or a smaller spanning set
 * would make the statement stronger, so neither the choice of the words nor P has to be justified.  An error or a failed comparison is fatal.
 * Output: "dim w d n" (words independent modulo P, Fock space), "relation NAME weight rank coordinates non-zero-coefficients digits". */
#include "ffq.h"
#include <flint/fmpq_mat.h>
#include <flint/fmpq_vec.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *m) { fprintf(stderr, "nilp_q: %s\n", m); exit(2); }
static unsigned long long P;
static unsigned long long modp_q(const fmpq_t q) {
    fmpz_t n, d; fmpz_init(n); fmpz_init(d); fmpz_mod_ui(n, fmpq_numref(q), P); fmpz_mod_ui(d, fmpq_denref(q), P);
    unsigned long long a = fmpz_get_ui(n), b = fmpz_get_ui(d); fmpz_clear(n); fmpz_clear(d);
    if (!b) die("denominator divisible by P");
    unsigned long long inv = 1, e = P - 2, base = b; while (e) { if (e & 1) inv = inv * base % P; base = base * base % P; e >>= 1; }
    return a * inv % P;
}
typedef struct { int n, r; unsigned long long **rows; int *piv; } mech;
static int mech_add(mech *E, unsigned long long *v) {
    for (int i = 0; i < E->r; i++) { int j = E->piv[i]; if (v[j]) { unsigned long long f = v[j]; for (int k = 0; k < E->n; k++) if (E->rows[i][k]) v[k] = (v[k] + (P - f) * E->rows[i][k]) % P; } }
    int j = -1; for (int k = 0; k < E->n; k++) if (v[k]) { j = k; break; }
    if (j < 0) return 0;
    unsigned long long inv = 1, e = P - 2, base = v[j]; while (e) { if (e & 1) inv = inv * base % P; base = base * base % P; e >>= 1; }
    for (int k = 0; k < E->n; k++) v[k] = v[k] * inv % P;
    for (int i = 0; i < E->r; i++) { unsigned long long f = E->rows[i][j]; if (f) for (int k = 0; k < E->n; k++) if (v[k]) E->rows[i][k] = (E->rows[i][k] + (P - f) * v[k]) % P; }
    E->rows[E->r] = v; E->piv[E->r] = j; E->r++; return 1;
}

#define WMAX 15
static fq_ctx *c;
static fq_field *gens[3];
static const int hs[3] = { 2, 4, 6 };
static int D[WMAX + 1];
static qe_struct **B[WMAX + 1];

typedef struct { int n, d, cap; qe_struct **v; mech E; } span;

static span span_new(int w) {
    int n = c->sp[2 * w].n;
    span s = { n, 0, 0, NULL, { n, 0, malloc(sizeof(void *) * (n + 1)), malloc(sizeof(int) * (n + 1)) } };
    return s;
}

static void span_add(span *s, qe_struct *y) {            /* takes y; keeps it if it is independent modulo P */
    if (!y) return;
    unsigned long long *m = malloc(sizeof *m * s->n);
    for (int k = 0; k < s->n; k++) {
        if (!fmpq_is_zero(y[k].b)) die("an irrational vacuum vector");
        m[k] = fmpq_is_zero(y[k].a) ? 0 : modp_q(y[k].a);
    }
    if (!mech_add(&s->E, m)) { free(m); fq_vec_free(y, s->n); return; }
    if (s->d == s->cap) { s->cap = s->cap ? 2 * s->cap : 64; s->v = realloc(s->v, sizeof(void *) * s->cap); }
    s->v[s->d++] = y;
}

/* g_(k) x for the basis vectors x of B'' and k in [k0, k1], as elements of weight w */
static void span_modes(span *s, int w, int gi, int k0, int k1) {
    for (int k = k1; k >= k0; k--) {
        int lo = w - (hs[gi] - k - 1), t2;               /* wt g_(k) x = wt x + h - k - 1 */
        if (lo < 0) break;
        if (lo > WMAX) die("B'' is needed beyond WMAX");
        for (int u = 0; u < D[lo]; u++) {
            qe_struct *y = fq_apply(c, gens[gi], k, 2 * lo, B[lo][u], &t2);
            if (y && t2 != 2 * w) die("a mode of the wrong weight");
            span_add(s, y);
        }
    }
}

/* z += f * (g1_(-1))^n1 (T_(-1))^n2 |0> */
static void add_word(fmpq *z, int w, const fmpq_t f, int gi, int n1, int n2) {
    int cur = 0, t2;
    qe_struct *y = fq_vec_new(1);
    qe_set_si(&y[0], 1);
    for (int i = 0; i < n1 + n2; i++) {
        int g = i < n2 ? 0 : gi;
        qe_struct *q = fq_apply(c, gens[g], -1, 2 * cur, y, &t2);
        fq_vec_free(y, c->sp[2 * cur].n);
        cur += hs[g];
        if (!q || t2 != 2 * cur) die("a (-1)-product vanishes");
        y = q;
    }
    if (cur != w) die("a word of the wrong weight");
    for (int k = 0; k < c->sp[2 * w].n; k++) {
        if (!fmpq_is_zero(y[k].b)) die("an irrational word");
        fmpq_addmul(z + k, f, y[k].a);
    }
    fq_vec_free(y, c->sp[2 * w].n);
}

/* z = T^e (G - r T^m)^3 */
static fmpq *cube(int w, int gi, const char *r, int m, int e) {
    static const long bin[4] = { 1, 3, 3, 1 };
    fmpq *z = _fmpq_vec_init(c->sp[2 * w].n);
    fmpq_t q, f; fmpq_init(q); fmpq_init(f);
    if (fmpq_set_str(q, r, 10)) die("bad fraction");
    fmpq_neg(q, q);
    for (int j = 0; j <= 3; j++) {
        fmpq_set_si(f, bin[j], 1);
        for (int i = 0; i < 3 - j; i++) fmpq_mul(f, f, q);
        if (!fmpq_is_zero(f)) add_word(z, w, f, gi, j, e + m * (3 - j));
    }
    fmpq_clear(q); fmpq_clear(f);
    return z;
}

static void member(const span *s, int w, const char *name, const fmpq *z) {
    int d = s->d, n = s->n, nz = 0, support = 0; size_t dig = 0;
    fmpq_mat_t A, b, x; fmpq_mat_init(A, d, d); fmpq_mat_init(b, d, 1); fmpq_mat_init(x, d, 1);
    for (int k = 0; k < d; k++) {
        for (int i = 0; i < d; i++) fmpq_set(fmpq_mat_entry(A, k, i), s->v[i][s->E.piv[k]].a);
        fmpq_set(fmpq_mat_entry(b, k, 0), z + s->E.piv[k]);
    }
    if (!fmpq_mat_solve(x, A, b)) die("the independent elements are singular on the pivots");
    fmpq_t t; fmpq_init(t);
    for (int k = 0; k < n; k++) {
        fmpq_zero(t);
        for (int i = 0; i < d; i++) if (!fmpq_is_zero(s->v[i][k].a)) fmpq_addmul(t, fmpq_mat_entry(x, i, 0), s->v[i][k].a);
        if (!fmpq_equal(t, z + k)) { fprintf(stderr, "relation %s: coordinate %d\n", name, k); die("not in the span"); }
        support += !fmpq_is_zero(z + k);
    }
    if (!support) die("the target vanishes");
    for (int i = 0; i < d; i++) if (!fmpq_is_zero(fmpq_mat_entry(x, i, 0))) {
        size_t l = fmpz_sizeinbase(fmpq_numref(fmpq_mat_entry(x, i, 0)), 10) + fmpz_sizeinbase(fmpq_denref(fmpq_mat_entry(x, i, 0)), 10);
        nz++; if (l > dig) dig = l;
    }
    printf("relation %s %d %d %d %d %zu\n", name, w, d, n, nz, dig); fflush(stdout);
    fmpq_clear(t); fmpq_mat_clear(A); fmpq_mat_clear(b); fmpq_mat_clear(x);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) die("usage: nilp_q P [WEIGHT]   (WEIGHT 12: only the relation of weight 12)");
    P = strtoull(argv[1], 0, 10);
    const int only12 = argc == 3 && atoi(argv[2]) == 12, top = only12 ? 12 : 18;
    if (P < 1000 || P >= (1ULL << 31)) die("P out of range");
    fmpq_t x0; fmpq_init(x0);
    c = fq_new(x0, 0, 2 * top + 12);
    fq_b0 M; fq_b0_build(c, &M);
    gens[0] = M.T; gens[1] = M.W; gens[2] = M.Q;
    D[0] = 1; B[0] = malloc(sizeof(void *)); B[0][0] = fq_vec_new(1); qe_set_si(&B[0][0][0], 1);
    for (int w = 1; w <= top - 2; w++) {
        if (w > WMAX) break;
        span s = span_new(w);
        for (int g = 0; g < 3; g++) span_modes(&s, w, g, -w, -1);
        D[w] = s.d; B[w] = s.v;
        printf("dim %d %d %d\n", w, s.d, s.n); fflush(stdout);
    }
    {
        span s = span_new(12);
        for (int g = 0; g < 3; g++) span_modes(&s, 12, g, -12, -2);
        span_modes(&s, 12, 0, -1, -1); span_modes(&s, 12, 2, -1, -1);
        fmpq *z = cube(12, 1, "0", 2, 0);
        member(&s, 12, "W3", z);
    }
    if (only12) return 0;
    span s = span_new(18);
    for (int g = 0; g < 3; g++) span_modes(&s, 18, g, -18, -2);
    member(&s, 18, "X", cube(18, 1, "-22725/244", 2, 3));
    member(&s, 18, "Y", cube(18, 2, "516425625/7442", 3, 0));
    return 0;
}
