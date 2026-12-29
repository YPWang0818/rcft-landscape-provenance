/*
 * The products a_(m) b of basis states of a lattice vertex algebra V_L (L integral, basis alpha_i, Gram matrix G)
 * (voaclass/exotic/lvoa.py loads it).  Vertex operators (Frenkel-Lepowsky-Meurman):
 *     Y(alpha_{i_1}(-n_1) ... alpha_{i_k}(-n_k) e^gamma, z) = : d^(n_1-1) alpha_{i_1}(z) ... d^(n_k-1) alpha_{i_k}(z) Y(e^gamma, z) :,
 *     Y(e^gamma, z) = exp(sum_{n>0} gamma(-n) z^n / n) exp(-sum_{n>0} gamma(n) z^-n / n) e_gamma z^gamma(0),
 * with d^(j) = (d/dz)^j / j! and the bilinear cocycle eps(alpha_i, alpha_j) = -1 for i = j, (-1)^{G_ij} for i < j, 1 for i > j.
 * Basis states alpha_{i_1}(-n_1) ... alpha_{i_k}(-n_k) e^beta, oscillators sorted by decreasing (mode, index).
 *
 * A state is encoded in L = r + 1 + 2 * maxosc signed bytes:  beta_0 .. beta_{r-1}, k, n_1, i_1, ..., n_k, i_k, 0, ...
 *
 *   lvoa_new(r, G, maxosc)          a handle
 *   lvoa_set_out(h, states, n)      the basis of the target space: products are returned with the index of each state
 *   lvoa_set_modulus(h, p)          p = 0: exact rationals (the default); a prime MAXW < p < 2^62: every coefficient modulo p
 *                                   (num = the residue, den = 1; products in 128 bits), which cannot overflow
 *   lvoa_block(h, a, m, B, nb, cap, rows, cols, num, den)
 *                                   a_(m) b_j for the nb states b_j of B: entries (row = index of the target state, col = j,
 *                                   num / den) -- returns the number of entries, or -(needed) if cap is too small,
 *                                   or LVOA_ERR_* (< -2^40)
 *
 * Exact mode: every product of coefficients is checked (LVOA_ERR_OVERFLOW, never a silent wrap), fractions are reduced in
 * 128 bits before the 64-bit range test.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXR 16
#define MAXOSC 16
#define MAXW 24
#define LVOA_ERR_MISSING (-((int64_t)1 << 41))      /* a product has a component outside the target basis */
#define LVOA_ERR_OVERFLOW (-((int64_t)1 << 42))
#define LVOA_ERR_SIZE (-((int64_t)1 << 43))

typedef __int128 i128;

typedef struct { int n; int8_t mode[MAXOSC], idx[MAXOSC]; int64_t num, den; } Term;
typedef struct { Term *t; int n, cap; } TermList;

typedef struct {
    int r, maxosc, L;
    int64_t G[MAXR * MAXR];
    int8_t *out;            /* n_out * L */
    int64_t n_out, hsize;   /* hash size (power of two) */
    int64_t *hash;          /* index + 1, 0 = empty */
    TermList ex[MAXW + 1];  /* scratch: the weight-w parts of exp(sum gamma(-n) z^n / n) for the current a */
    int ex_ready[MAXW + 1];
    int8_t gamma_cur[MAXR];
    int have_gamma;
    int64_t p;              /* 0: exact; else the modulus */
    int64_t inv[MAXW + 2];  /* inverses of 1 .. MAXW modulo p */
} LVOA;

static int64_t binom_tab[64][64];
static int binom_ready = 0;
static void init_binom(void) {
    if (binom_ready) return;
    for (int n = 0; n < 64; n++) {
        binom_tab[n][0] = 1;
        for (int k = 1; k <= n; k++) binom_tab[n][k] = binom_tab[n - 1][k - 1] + (k <= n - 1 ? binom_tab[n - 1][k] : 0);
    }
    binom_ready = 1;
}

static int64_t gcd64(int64_t a, int64_t b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { int64_t t = a % b; a = b; b = t; } return a; }
static i128 gcd128(i128 a, i128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) {
        if (a <= INT64_MAX && b <= INT64_MAX) return gcd64((int64_t)a, (int64_t)b);
        i128 t = a % b; a = b; b = t;
    }
    return a;
}
static inline int64_t mred(int64_t x, int64_t p) { x %= p; return x < 0 ? x + p : x; }
static inline int64_t mmul(int64_t a, int64_t b, int64_t p) { return (int64_t)((i128)a * b % p); }   /* a, b in [0, p) */

static uint64_t hash_key(const int8_t *k, int L) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < L; i++) { h ^= (uint8_t)k[i]; h *= 1099511628211ULL; }
    return h;
}

LVOA *lvoa_new(int r, const int64_t *G, int maxosc) {
    if (r < 1 || r > MAXR || maxosc < 1 || maxosc > MAXOSC) return NULL;
    init_binom();
    LVOA *h = calloc(1, sizeof(LVOA));
    if (!h) return NULL;
    h->r = r; h->maxosc = maxosc; h->L = r + 1 + 2 * maxosc;
    memcpy(h->G, G, sizeof(int64_t) * r * r);
    return h;
}

static void free_ex(LVOA *h) {
    for (int w = 0; w <= MAXW; w++) { free(h->ex[w].t); h->ex[w].t = NULL; h->ex[w].n = h->ex[w].cap = 0; h->ex_ready[w] = 0; }
}

int lvoa_set_modulus(LVOA *h, int64_t p) {
    if (p != 0 && (p <= MAXW || p >= ((int64_t)1 << 62))) return -1;
    free_ex(h);
    h->p = p;
    if (p) for (int k = 1; k <= MAXW; k++) {            /* k^(p-2) */
        int64_t r = 1, b = k % p, e = p - 2;
        while (e) { if (e & 1) r = mmul(r, b, p); b = mmul(b, b, p); e >>= 1; }
        if (mmul(r, k, p) != 1) { h->p = 0; return -2; }    /* p is not prime */
        h->inv[k] = r;
    }
    return 0;
}

void lvoa_free(LVOA *h) {
    if (!h) return;
    free_ex(h); free(h->out); free(h->hash); free(h);
}

int lvoa_set_out(LVOA *h, const int8_t *states, int64_t n) {
    free(h->out); free(h->hash);
    h->out = malloc((size_t)(n > 0 ? n : 1) * h->L);
    int64_t hs = 16; while (hs < 2 * n + 8) hs <<= 1;
    h->hash = calloc((size_t)hs, sizeof(int64_t));
    if (!h->out || !h->hash) return -1;
    memcpy(h->out, states, (size_t)n * h->L);
    h->n_out = n; h->hsize = hs;
    for (int64_t i = 0; i < n; i++) {
        uint64_t p = hash_key(h->out + i * h->L, h->L) & (uint64_t)(hs - 1);
        while (h->hash[p]) p = (p + 1) & (uint64_t)(hs - 1);
        h->hash[p] = i + 1;
    }
    return 0;
}

static int64_t lookup(const LVOA *h, const int8_t *key) {
    uint64_t p = hash_key(key, h->L) & (uint64_t)(h->hsize - 1);
    while (h->hash[p]) {
        int64_t i = h->hash[p] - 1;
        if (!memcmp(h->out + i * h->L, key, (size_t)h->L)) return i;
        p = (p + 1) & (uint64_t)(h->hsize - 1);
    }
    return -1;
}

/* ---- the weight-w part of exp(sum_n gamma(-n) z^n / n): multisets of (p, i), coefficient prod (gamma_i / p)^c / c! ---- */
static int push_term(TermList *tl, const Term *t) {
    if (tl->n == tl->cap) {
        int nc = tl->cap ? 2 * tl->cap : 64;
        Term *nt = realloc(tl->t, sizeof(Term) * nc);
        if (!nt) return -1;
        tl->t = nt; tl->cap = nc;
    }
    tl->t[tl->n++] = *t;
    return 0;
}

/* enumerate (p, i) in decreasing order (p from pmax down, i from r-1 down), multiplicity c >= 1 */
static int ex_rec(LVOA *h, TermList *tl, int rem, int p, int i, Term *cur) {
    if (rem == 0) return push_term(tl, cur);
    /* next (p, i) strictly below the last one used: iterate over all (p', i') <= (p, i) in the order */
    for (int pp = p; pp >= 1; pp--) {
        int istart = (pp == p) ? i : h->r - 1;
        for (int ii = istart; ii >= 0; ii--) {
            int g = h->gamma_cur[ii];
            if (!g) continue;
            Term save = *cur;
            for (int c = 1; c * pp <= rem; c++) {
                if (cur->n >= MAXOSC) { *cur = save; return -2; }
                cur->mode[cur->n] = (int8_t)pp; cur->idx[cur->n] = (int8_t)ii; cur->n++;
                /* coefficient: times gamma_i / (p * c) */
                if (h->p) {
                    cur->num = mmul(mmul(mmul(cur->num, mred(g, h->p), h->p), h->inv[pp], h->p), h->inv[c], h->p);
                    cur->den = 1;
                } else {
                    i128 nn = (i128)cur->num * g, dd = (i128)cur->den * pp * c, gg = gcd128(nn, dd);
                    nn /= gg; dd /= gg;
                    if (nn > INT64_MAX || nn < -INT64_MAX || dd > INT64_MAX) { *cur = save; return -3; }
                    cur->num = (int64_t)nn; cur->den = (int64_t)dd;
                }
                /* continue with strictly smaller (p, i) */
                int np = pp, ni = ii - 1;
                if (ni < 0) { np = pp - 1; ni = h->r - 1; }
                int rc;
                if (rem - c * pp == 0) rc = push_term(tl, cur);
                else if (np >= 1) rc = ex_rec(h, tl, rem - c * pp, np, ni, cur);
                else rc = 0;
                if (rc) { *cur = save; return rc; }
            }
            *cur = save;
        }
    }
    return 0;
}

static int ex_get(LVOA *h, int w, TermList **out) {
    if (w < 0 || w > MAXW) return -4;
    if (!h->ex_ready[w]) {
        Term cur; memset(&cur, 0, sizeof cur); cur.num = 1; cur.den = 1;
        h->ex[w].n = 0;
        int rc;
        if (w == 0) rc = push_term(&h->ex[w], &cur);
        else rc = ex_rec(h, &h->ex[w], w, w, h->r - 1, &cur);
        if (rc) return rc;
        h->ex_ready[w] = 1;
    }
    *out = &h->ex[w];
    return 0;
}

/* ---- one product a_(m) b ---- */
typedef struct { int8_t key[MAXR + 1 + 2 * MAXOSC]; int64_t num, den; int32_t slot; } Res;
typedef struct {
    LVOA *h;
    int kA, kB;
    int modeA[MAXOSC], idxA[MAXOSC], modeB[MAXOSC], idxB[MAXOSC];
    int64_t g_dot[MAXR], d_dot[MAXR];
    int8_t new_beta[MAXR];
    int64_t tw2, nb2;       /* twice the target weight, norm of the new momentum */
    int sign;
    Res *res; int nres, rescap;
    int32_t *rh; int rhsize;    /* open addressing over the results of the current product: index + 1, 0 = empty */
    int err;
    /* current assignment */
    int role[MAXOSC];
} Ctx;

/* a * b / d for an exact quotient (multinomial factors): modulo p, or exactly */
static inline int64_t cmuldiv(Ctx *c, int64_t a, int64_t b, int64_t d);

/* a * b: modulo p (a in [0, p)), or exactly with the overflow flag */
static inline int64_t cmul(Ctx *c, int64_t a, int64_t b) {
    int64_t p = c->h->p, r;
    if (p) return mmul(a, mred(b, p), p);
    if (__builtin_mul_overflow(a, b, &r)) { c->err = 2; return 0; }
    return r;
}

static void add_result(Ctx *c, const int *modes, const int *idxs, int n, int64_t num, int64_t den) {
    LVOA *h = c->h;
    if (!num || c->err) return;
    if (n > h->maxosc) { c->err = 1; return; }
    int8_t key[MAXR + 1 + 2 * MAXOSC];
    int sm[MAXOSC], si[MAXOSC];
    for (int i = 0; i < n; i++) {                      /* insertion sort, decreasing (mode, index) */
        int m_ = modes[i], x_ = idxs[i], j = i;
        while (j > 0 && (sm[j - 1] < m_ || (sm[j - 1] == m_ && si[j - 1] < x_))) { sm[j] = sm[j - 1]; si[j] = si[j - 1]; j--; }
        sm[j] = m_; si[j] = x_;
    }
    memset(key, 0, (size_t)h->L);
    memcpy(key, c->new_beta, (size_t)h->r);
    key[h->r] = (int8_t)n;
    for (int i = 0; i < n; i++) { key[h->r + 1 + 2 * i] = (int8_t)sm[i]; key[h->r + 2 + 2 * i] = (int8_t)si[i]; }
    uint32_t slot = (uint32_t)hash_key(key, h->L) & (uint32_t)(c->rhsize - 1);
    for (; c->rh[slot]; slot = (slot + 1) & (uint32_t)(c->rhsize - 1)) {
        int i = c->rh[slot] - 1;
        if (!memcmp(c->res[i].key, key, (size_t)h->L)) {
            if (h->p) { c->res[i].num = (c->res[i].num + num) % h->p; return; }   /* both < p < 2^62 */
            int64_t g0 = gcd64(c->res[i].den, den);
            i128 nn = (i128)c->res[i].num * (den / g0) + (i128)num * (c->res[i].den / g0), dd = (i128)(c->res[i].den / g0) * den;
            if (nn == 0) { c->res[i].num = 0; c->res[i].den = 1; return; }
            i128 g = gcd128(nn, dd);
            nn /= g; dd /= g;
            if (nn > INT64_MAX || nn < -INT64_MAX || dd > INT64_MAX) { c->err = 2; return; }
            c->res[i].num = (int64_t)nn; c->res[i].den = (int64_t)dd;
            return;
        }
    }
    if (c->nres == c->rescap) {                       /* grow: twice the results, a new table four times their number */
        int nc = 2 * c->rescap;
        Res *nr = realloc(c->res, sizeof(Res) * nc);
        if (!nr) { c->err = 3; return; }
        c->res = nr; c->rescap = nc;
        int32_t *nh = calloc((size_t)4 * nc, sizeof(int32_t));
        if (!nh) { c->err = 3; return; }
        free(c->rh); c->rh = nh; c->rhsize = 4 * nc;
        for (int i = 0; i < c->nres; i++) {
            uint32_t q = (uint32_t)hash_key(c->res[i].key, h->L) & (uint32_t)(c->rhsize - 1);
            while (c->rh[q]) q = (q + 1) & (uint32_t)(c->rhsize - 1);
            c->rh[q] = i + 1; c->res[i].slot = (int32_t)q;
        }
        slot = (uint32_t)hash_key(key, h->L) & (uint32_t)(c->rhsize - 1);
        while (c->rh[slot]) slot = (slot + 1) & (uint32_t)(c->rhsize - 1);
    }
    c->rh[slot] = c->nres + 1; c->res[c->nres].slot = (int32_t)slot;
    memcpy(c->res[c->nres].key, key, (size_t)h->L);
    if (h->p) { c->res[c->nres].num = num; c->res[c->nres].den = 1; }
    else {
        int64_t g = gcd64(num, den);
        c->res[c->nres].num = num / g; c->res[c->nres].den = den / g;
    }
    c->nres++;
}

static inline int64_t cmuldiv(Ctx *c, int64_t a, int64_t b, int64_t d) {
    int64_t p = c->h->p, r;
    if (b == d) return a;
    if (p) return mmul(mmul(a, mred(b, p), p), c->h->inv[d], p);  /* d <= MAXOSC <= MAXW */
    if (__builtin_mul_overflow(a, b, &r)) { c->err = 2; return 0; }
    if (r % d) { c->err = 2; return 0; }                           /* cannot happen: a carries the prefix multinomial */
    return r / d;
}

/* distribute the weight `budget` among the creators (modes t_s >= n_s) and the exponential */
static void distribute(Ctx *c, int s, int ncre, const int *cre_n, const int *cre_i, int budget, int64_t coef,
                       int *modes, int *idxs, int nfix, int prev_t, int cnt, int rpos) {
    if (c->err || !coef) return;
    if (s == ncre) {
        TermList *tl;
        int rc = ex_get(c->h, budget, &tl);
        int64_t p = c->h->p;
        if (rc) { c->err = (rc == -3) ? 2 : 4; return; }
        for (int e = 0; e < tl->n; e++) {
            const Term *t = &tl->t[e];
            if (nfix + t->n > MAXOSC) { c->err = 1; return; }
            for (int i = 0; i < t->n; i++) { modes[nfix + i] = t->mode[i]; idxs[nfix + i] = t->idx[i]; }
            if (p) add_result(c, modes, idxs, nfix + t->n, mmul(coef, t->num, p), 1);
            else {
                int64_t g = gcd64(coef, t->den);
                i128 nn = (i128)(coef / g) * t->num;
                if (nn > INT64_MAX || nn < -INT64_MAX) { c->err = 2; return; }
                add_result(c, modes, idxs, nfix + t->n, (int64_t)nn, t->den / g);
            }
            if (c->err) return;
        }
        return;
    }
    /* equal creators (same oscillator of a) are interchangeable: their modes are taken in non-decreasing order, each multiset
       once with its multinomial number of orders (built up as pos / (length of the current run of equal modes)) */
    int same = s > 0 && cre_n[s] == cre_n[s - 1] && cre_i[s] == cre_i[s - 1];
    int pos = same ? rpos + 1 : 1;
    int rest_min = 0;
    for (int q = s + 1; q < ncre; q++) rest_min += cre_n[q];
    for (int t = same && prev_t > cre_n[s] ? prev_t : cre_n[s]; t + rest_min <= budget; t++) {
        if (t - 1 >= 64) { c->err = 2; return; }
        int ncnt = (same && t == prev_t) ? cnt + 1 : 1;
        modes[nfix] = t; idxs[nfix] = cre_i[s];
        int64_t cf = cmuldiv(c, cmul(c, coef, binom_tab[t - 1][cre_n[s] - 1]), pos, ncnt);
        if (c->err) return;
        distribute(c, s + 1, ncre, cre_n, cre_i, budget - t, cf, modes, idxs, nfix + 1, t, ncnt, pos);
    }
}

/* The oscillators of b that are not contracted with a, grouped by (mode, index): of a group of cnt equal oscillators k are kept
 * and cnt - k are contracted with the momentum of a (factor -(gamma, alpha) each), binom(cnt, k) ways with the same result. */
typedef struct {
    int ng, gm[MAXOSC], gi[MAXOSC], gc[MAXOSC];
    int ncre, cre_n[MAXOSC], cre_i[MAXOSC], min_need;
} Groups;

static void keep_rec(Ctx *c, const Groups *G, int g, int64_t c2, int *modes, int *idxs, int nk, int sumk) {
    if (c->err || !c2) return;
    if (g == G->ng) {
        int64_t b2 = c->tw2 - c->nb2 - 2 * (int64_t)sumk;
        if (b2 < 0 || (b2 & 1)) return;
        int budget = (int)(b2 / 2);
        if (budget < G->min_need) return;
        if (nk + G->ncre > MAXOSC) { c->err = 1; return; }
        distribute(c, 0, G->ncre, G->cre_n, G->cre_i, budget, c2, modes, idxs, nk, 0, 0, 0);
        return;
    }
    int cnt = G->gc[g];
    int64_t gd = -c->g_dot[G->gi[g]];
    for (int t = 0; t < cnt; t++) { modes[nk + t] = G->gm[g]; idxs[nk + t] = G->gi[g]; }
    if (gd == 0) {                                              /* all of them are kept */
        keep_rec(c, G, g + 1, c2, modes, idxs, nk + cnt, sumk + cnt * G->gm[g]);
        return;
    }
    int64_t pw = 1;                                             /* gd^(cnt - k) */
    for (int k = cnt; k >= 0; k--) {
        int64_t cc = cmul(c, cmul(c, c2, binom_tab[cnt][k]), pw);
        if (c->err) return;
        keep_rec(c, G, g + 1, cc, modes, idxs, nk + k, sumk + k * G->gm[g]);
        if (c->err) return;
        if (k > 0) { pw = cmul(c, pw, gd); if (c->err) return; }
    }
}

static void finish_roles(Ctx *c, int64_t coef) {
    int used[MAXOSC] = {0};
    Groups G;
    G.ng = 0; G.ncre = 0; G.min_need = 0;
    for (int s = 0; s < c->kA; s++) {
        if (c->role[s] >= 0) used[c->role[s]] = 1;
        else if (c->role[s] == -2) { G.cre_n[G.ncre] = c->modeA[s]; G.cre_i[G.ncre] = c->idxA[s]; G.min_need += c->modeA[s]; G.ncre++; }
    }
    for (int j = 0; j < c->kB; j++) {
        if (used[j]) continue;
        int q = 0;
        while (q < G.ng && !(G.gm[q] == c->modeB[j] && G.gi[q] == c->idxB[j])) q++;
        if (q == G.ng) { G.gm[q] = c->modeB[j]; G.gi[q] = c->idxB[j]; G.gc[q] = 0; G.ng++; }
        G.gc[q]++;
    }
    int modes[MAXOSC], idxs[MAXOSC];
    keep_rec(c, &G, 0, cmul(c, coef, c->sign), modes, idxs, 0, 0);
}

/* Roles of the oscillators of a: created (-2), zero mode (-1), contracted with an oscillator of b (its index).  Equal oscillators
 * of a are interchangeable: within a run of them the roles are taken in non-decreasing order of the key (-2, -1, the first index
 * of the group of b), each multiset once with its multinomial number of orders; equal oscillators of b are interchangeable too
 * (the first unused one, times the number of unused copies). */
static void assign_roles(Ctx *c, int s, int64_t coef, unsigned usedmask, int prevkey, int cnt, int rpos) {
    if (c->err || !coef) return;
    if (s == c->kA) { finish_roles(c, coef); return; }
    LVOA *h = c->h;
    int n_s = c->modeA[s], i_s = c->idxA[s];
    int sg = ((n_s - 1) & 1) ? -1 : 1;
    int same = s > 0 && c->modeA[s - 1] == n_s && c->idxA[s - 1] == i_s;
    int pos = same ? rpos + 1 : 1, minkey = same ? prevkey : -3;
    /* creation */
    if (minkey <= -2) {
        int ncnt = (same && prevkey == -2) ? cnt + 1 : 1;
        c->role[s] = -2;
        assign_roles(c, s + 1, cmuldiv(c, coef, pos, ncnt), usedmask, -2, ncnt, pos);
    }
    /* zero mode */
    int64_t z = sg * c->d_dot[i_s];
    if (z && minkey <= -1) {
        int ncnt = (same && prevkey == -1) ? cnt + 1 : 1;
        c->role[s] = -1;
        assign_roles(c, s + 1, cmuldiv(c, cmul(c, coef, z), pos, ncnt), usedmask, -1, ncnt, pos);
    }
    /* contraction with oscillator j of b */
    for (int j = 0; j < c->kB; j++) {
        if (usedmask & (1u << j)) continue;
        int mj = c->modeB[j], kj = c->idxB[j];
        if (mj + n_s - 1 >= 64) { c->err = 2; return; }
        int64_t gk = h->G[i_s * h->r + kj];
        if (!gk) continue;
        int first = 1, mult = 0, g0 = -1;                       /* the unused copies of this oscillator; the key of its group */
        for (int j2 = 0; j2 < c->kB; j2++) {
            if (c->modeB[j2] != mj || c->idxB[j2] != kj) continue;
            if (g0 < 0) g0 = j2;
            if (usedmask & (1u << j2)) continue;
            if (j2 < j) { first = 0; break; }
            mult++;
        }
        if (!first || g0 < minkey) continue;
        int ncnt = (same && prevkey == g0) ? cnt + 1 : 1;
        int64_t cc = cmul(c, cmul(c, cmul(c, cmul(c, coef, binom_tab[mj + n_s - 1][n_s - 1]), mj), sg * gk), mult);
        cc = cmuldiv(c, cc, pos, ncnt);
        if (c->err) return;
        c->role[s] = j;
        assign_roles(c, s + 1, cc, usedmask | (1u << j), g0, ncnt, pos);
    }
}

int64_t lvoa_block(LVOA *h, const int8_t *a, int m, const int8_t *B, int64_t nb, int64_t cap,
                   int32_t *rows, int32_t *cols, int64_t *num, int64_t *den) {
    int r = h->r, L = h->L;
    Ctx c; memset(&c, 0, sizeof c);
    c.h = h;
    c.rescap = 256; c.res = malloc(sizeof(Res) * c.rescap);
    c.rhsize = 4 * c.rescap; c.rh = calloc((size_t)c.rhsize, sizeof(int32_t));
    if (!c.res || !c.rh) { free(c.res); free(c.rh); return LVOA_ERR_SIZE; }
    /* a */
    int gamma[MAXR];
    int64_t na2 = 0, wa = 0;
    for (int i = 0; i < r; i++) gamma[i] = a[i];
    c.kA = a[r];
    if (c.kA < 0 || c.kA > h->maxosc) { free(c.res); free(c.rh); return LVOA_ERR_SIZE; }
    for (int s = 0; s < c.kA; s++) { c.modeA[s] = a[r + 1 + 2 * s]; c.idxA[s] = a[r + 2 + 2 * s]; wa += c.modeA[s]; }
    for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) na2 += (int64_t)gamma[i] * h->G[i * r + j] * gamma[j];
    for (int k = 0; k < r; k++) { int64_t t = 0; for (int i = 0; i < r; i++) t += (int64_t)gamma[i] * h->G[i * r + k]; c.g_dot[k] = t; }
    /* the exponential depends on gamma only */
    int same = h->have_gamma;
    for (int i = 0; i < r && same; i++) if (h->gamma_cur[i] != (int8_t)gamma[i]) same = 0;
    if (!same) { free_ex(h); for (int i = 0; i < r; i++) h->gamma_cur[i] = (int8_t)gamma[i]; h->have_gamma = 1; }
    int64_t count = 0;
    for (int64_t jb = 0; jb < nb; jb++) {
        const int8_t *b = B + jb * L;
        int delta[MAXR];
        int64_t nd2 = 0, wb = 0;
        for (int i = 0; i < r; i++) delta[i] = b[i];
        c.kB = b[r];
        if (c.kB < 0 || c.kB > h->maxosc) { free(c.res); free(c.rh); return LVOA_ERR_SIZE; }
        for (int s = 0; s < c.kB; s++) { c.modeB[s] = b[r + 1 + 2 * s]; c.idxB[s] = b[r + 2 + 2 * s]; wb += c.modeB[s]; }
        for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) nd2 += (int64_t)delta[i] * h->G[i * r + j] * delta[j];
        c.tw2 = na2 + 2 * wa + nd2 + 2 * wb - 2 * (int64_t)m - 2;
        if (c.tw2 < 0) continue;
        c.nb2 = 0;
        for (int i = 0; i < r; i++) c.new_beta[i] = (int8_t)(gamma[i] + delta[i]);
        for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) c.nb2 += (int64_t)c.new_beta[i] * h->G[i * r + j] * c.new_beta[j];
        if (c.nb2 > c.tw2) continue;
        /* cocycle */
        int64_t sp = 0;
        for (int i = 0; i < r; i++) if (gamma[i]) for (int j = 0; j < r; j++) if (delta[j])
            if (i == j || (i < j && (h->G[i * r + j] & 1))) sp += (int64_t)gamma[i] * delta[j];
        c.sign = (sp & 1) ? -1 : 1;
        for (int k = 0; k < r; k++) { int64_t t = 0; for (int i = 0; i < r; i++) t += (int64_t)delta[i] * h->G[i * r + k]; c.d_dot[k] = t; }
        for (int i = 0; i < c.nres; i++) c.rh[c.res[i].slot] = 0;
        c.nres = 0; c.err = 0;
        assign_roles(&c, 0, 1, 0u, -3, 0, 0);
        if (c.err) { free(c.res); free(c.rh); return c.err == 2 ? LVOA_ERR_OVERFLOW : LVOA_ERR_SIZE; }
        for (int i = 0; i < c.nres; i++) {
            if (!c.res[i].num) continue;
            int64_t row = lookup(h, c.res[i].key);
            if (row < 0) { free(c.res); free(c.rh); return LVOA_ERR_MISSING; }
            if (count < cap) { rows[count] = (int32_t)row; cols[count] = (int32_t)jb; num[count] = c.res[i].num; den[count] = c.res[i].den; }
            count++;
        }
    }
    free(c.res); free(c.rh);
    return count <= cap ? count : -count;
}

/* lvoa_block for several acting states at once (the rows of A, na of them): the entries of all of them in the order of A, with
   aidx = the row of A.  Same return convention as lvoa_block: the number of entries, or minus the number needed when cap is too
   small (the arrays then hold the first cap entries), or an error code.  The per-state loop of the Python caller in C. */
int64_t lvoa_block_many(LVOA *h, const int8_t *A, int64_t na, int m, const int8_t *B, int64_t nb, int64_t cap,
                        int32_t *rows, int32_t *cols, int64_t *aidx, int64_t *num, int64_t *den) {
    int64_t total = 0;
    for (int64_t ia = 0; ia < na; ia++) {
        int64_t off = total < cap ? total : cap;
        int64_t n = lvoa_block(h, A + ia * h->L, m, B, nb, cap - off, rows + off, cols + off, num + off, den + off);
        if (n == LVOA_ERR_MISSING || n == LVOA_ERR_OVERFLOW || n == LVOA_ERR_SIZE) return n;
        int64_t got = n < 0 ? -n : n;
        int64_t kept = got < cap - off ? got : cap - off;
        for (int64_t t = 0; t < kept; t++) aidx[off + t] = ia;
        total += got;
    }
    return total <= cap ? total : -total;
}
