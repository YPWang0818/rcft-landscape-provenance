/* gap: the exact check of the gap of No. 298 (Proposition ex298-gap): for a module whose lowest space T is g2-trivial, Zhu's
 * homomorphism rho : A(U) -> End(T) kills the 36 elements r_j of a recipe, and
 *     v - sum_j c_j r_j,   v = omega*(omega*omega) - 27/55 omega*omega + 2/55 omega,
 * has zero G2-invariant projection, exactly over F = Q(sqrt -11); then rho(v) = h (h - 1/11)(h - 2/5) = 0.
 *
 *   c298_gap GENS_EXACT RECIPE COEFFS
 *
 * GENS_EXACT: the exact generators (voaclass.exotic.c298_cert.write_exact); RECIPE: the expressions (a DAG over the generators:
 * MODE a_(m) b, CIRC a o b = sum_k C(wt a, k) a_(k-2) b, STAR a * b = sum_k C(wt a, k) a_(k-1) b, LIN rational combinations), the
 * relations and v; COEFFS: c_j = a_j + b_j sqrt(-11).  Every relation must be "certified" (rho vanishes on it for every T that is
 * g2-trivial, of any dimension): a o b; a * b with a factor of non-zero torus weight or a Cartan current; a * b with a certified
 * factor; an associator; a combination of certified elements; an element of non-zero torus weight.  The invariant projection is
 * tested exactly as prod_l (C - lambda_l) x = 0 at each level (C the Casimir of the current zero modes, lambda_l its values on the
 * non-zero dominant torus weights of that level).  Every vector lives in V_{A6} by blocks; lattice products through c-src/lvoa in
 * exact mode.  Output: one JSON object on stdout.  The exact mode of the program of the original computation. */
#include "core.h"
#include <flint/fmpq.h>
#include <flint/fmpz.h>
#include <flint/fmpq_mat.h>

/* ---------------- exact lattice products ---------------- */
static LVOA **HX;
static LVOA *hx(int bi) {
    if (!HX[bi]) { Block *B = &BL[bi]; HX[bi] = lvoa_new(RK, GM, MAXO); if (!HX[bi] || lvoa_set_out(HX[bi], B->enc, B->size)) DIE("lvoa handle"); }
    return HX[bi];
}
static i64 kprod(int dbi, const int8_t *akey, int m, const int8_t *benc, int nb) {
    if (BUF.cap == 0) { buf_alloc(1 << 16); }
    for (;;) {
        i64 c = lvoa_block(hx(dbi), akey, m, benc, nb, BUF.cap, BUF.rows, BUF.cols, BUF.num, BUF.den);
        if (c >= 0) return c;
        if (c < -((i64)1 << 40)) DIE("lvoa error %lld (m=%d -> block %d)", (long long)c, m, dbi);
        buf_alloc(-c + 1024);
    }
}
static i64 binom_(int n, int k) { if (k < 0 || k > n) return 0; i64 r = 1; for (int i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }

/* modes and coefficients of a product kind for a left factor of weight i */
enum { X_VAC, X_GEN, X_MODE, X_CIRC, X_STAR, X_COMM, X_LIN };
static int kind_terms(int kind, int mm, int i, int *ms, i64 *cs) {
    int n = 0;
    if (kind == X_MODE) { ms[0] = mm; cs[0] = 1; return 1; }
    if (kind == X_CIRC) for (int k = 0; k <= i; k++) { ms[n] = k - 2; cs[n++] = binom_(i, k); }
    if (kind == X_STAR) for (int k = 0; k <= i; k++) { ms[n] = k - 1; cs[n++] = binom_(i, k); }
    if (kind == X_COMM) for (int k = 0; k <= i - 1; k++) { ms[n] = k; cs[n++] = binom_(i - 1, k); }
    return n;
}

/* ---------------- generators (exact) ---------------- */
typedef struct { int g, bi, nt; int *idx; fmpq *ca, *cb; } XGen;
static XGen XG[32]; static int NXG; static fmpq_t ABA, ABB;   /* ab = ABA + ABB r */
static void read_gens(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) DIE("open %s", path);
    char tok[64]; int r, nf; i64 D;
    if (fscanf(f, "%63s %d", tok, &r) != 2 || r != RK) DIE("rank");
    if (fscanf(f, "%63s", tok) != 1) DIE("G");
    for (int i = 0; i < RK * RK; i++) if (fscanf(f, "%lld", (long long *)&GM[i]) != 1) DIE("G entries");
    if (fscanf(f, "%63s %d %lld", tok, &nf, (long long *)&D) != 3 || nf != 2 || D != 1) DIE("forms");
    for (int k = 0; k < 2; k++) for (int j = 0; j < RK; j++) if (fscanf(f, "%lld", (long long *)&FORM[k][j]) != 1) DIE("forms");
    enum_lattice(); enum_monos(); build_blocks();
    HX = xcalloc((size_t)NB, sizeof(LVOA *));
    long tot = 0; int big = 0; for (int b = 0; b < NB; b++) { tot += BL[b].size; if (BL[b].size > big) big = BL[b].size; }
    LOG("lattice vectors %d, blocks %d, states %ld, largest block %d", NLV, NB, tot, big);
    if (fscanf(f, "%63s %d", tok, &NXG) != 2) DIE("gens");
    fmpq_init(ABA); fmpq_init(ABB);
    for (int gi = 0; gi < NXG; gi++) {
        XGen *G = &XG[gi]; int nt; char ty[8];
        if (fscanf(f, "%63s %d %d %7s", tok, &G->g, &nt, ty) != 4) DIE("gen header");
        int isY = ty[0] == 'Y';
        if (isY) { long a0, a1, d0; if (fscanf(f, "%ld %ld %ld", &a0, &a1, &d0) != 3) DIE("ab"); fmpq_set_si(ABA, a0, d0); fmpq_set_si(ABB, a1, d0); }
        G->nt = nt; G->bi = -1; G->idx = xmalloc(sizeof(int) * nt); G->ca = xmalloc(sizeof(fmpq) * nt); G->cb = xmalloc(sizeof(fmpq) * nt);
        for (int t = 0; t < nt; t++) {
            int8_t key[KL]; memset(key, 0, KL); int x;
            for (int i = 0; i < RK; i++) { if (fscanf(f, "%d", &x) != 1) DIE("key"); key[i] = (int8_t)x; }
            int k; if (fscanf(f, "%d", &k) != 1 || k > MAXO) DIE("osc"); key[RK] = (int8_t)k;
            for (int s = 0; s < 2 * k; s++) { if (fscanf(f, "%d", &x) != 1) DIE("osc"); key[RK + 1 + s] = (int8_t)x; }
            char s1[256], s2[256];
            fmpq_init(G->ca + t); fmpq_init(G->cb + t);
            if (fscanf(f, "%255s", s1) != 1 || fmpq_set_str(G->ca + t, s1, 10)) DIE("coef");
            if (isY) {       /* c0 * ab + c1 */
                if (fscanf(f, "%255s", s2) != 1) DIE("coef2");
                fmpq_t c0, c1; fmpq_init(c0); fmpq_init(c1); fmpq_set(c0, G->ca + t); if (fmpq_set_str(c1, s2, 10)) DIE("coef2");
                fmpq_mul(G->ca + t, c0, ABA); fmpq_add(G->ca + t, G->ca + t, c1); fmpq_mul(G->cb + t, c0, ABB);
                fmpq_clear(c0); fmpq_clear(c1);
            }
            i64 w0 = 0, w1 = 0; for (int j = 0; j < RK; j++) { w0 += FORM[0][j] * key[j]; w1 += FORM[1][j] * key[j]; }
            int bi = block_of(G->g, (int)w0, (int)w1); if (bi < 0) DIE("generator outside the blocks");
            if (G->bi < 0) G->bi = bi; else if (G->bi != bi) DIE("generator not torus-homogeneous");
            int id = (int)lookup(hx(bi), key); if (id < 0) DIE("generator key not in block");
            G->idx[t] = id;
        }
    }
    fclose(f);
    LOG("%d generators read", NXG);
}

/* ---------------- expressions ---------------- */
typedef struct { int kind, a, b, m, gen; int w0, w1; int nl; int la[3]; i64 ln[3], ld[3]; } Ex;
static Ex *EX; static int NEX, CEX; static int VAC_ID;
static int ex_new(int kind) {
    if (NEX == CEX) { CEX = CEX ? 2 * CEX : 1024; EX = realloc(EX, sizeof(Ex) * CEX); if (!EX) DIE("ex"); }
    Ex *e = &EX[NEX]; memset(e, 0, sizeof(Ex)); e->kind = kind; e->a = e->b = -1; return NEX++;
}
static int ex_gen(int g) { int id = ex_new(X_GEN); EX[id].gen = g; Block *B = &BL[XG[g].bi]; EX[id].w0 = B->w0; EX[id].w1 = B->w1; return id; }
static int ex_bin(int kind, int a, int m, int b) {
    int id = ex_new(kind); Ex *e = &EX[id]; e->a = a; e->b = b; e->m = m; e->w0 = EX[a].w0 + EX[b].w0; e->w1 = EX[a].w1 + EX[b].w1;
    return id;
}
static int ex_lin(int n, const int *ids, const i64 *num, const i64 *den) {
    int id = ex_new(X_LIN); Ex *e = &EX[id]; e->nl = n; e->w0 = EX[ids[0]].w0; e->w1 = EX[ids[0]].w1;
    for (int t = 0; t < n; t++) { e->la[t] = ids[t]; e->ln[t] = num[t]; e->ld[t] = den[t]; } return id;
}
/* bitmask of the levels an expression can occupy */
static unsigned ex_mask(int id) {
    Ex *e = &EX[id];
    if (e->kind == X_VAC) return 1u;
    if (e->kind == X_GEN) return 1u << XG[e->gen].g;
    if (e->kind == X_LIN) { unsigned m = 0; for (int t = 0; t < e->nl; t++) m |= ex_mask(e->la[t]); return m; }
    unsigned ma = ex_mask(e->a), mb = ex_mask(e->b), r = 0;
    for (int i = 0; i <= TOPMAX; i++) if (ma >> i & 1) for (int j = 0; j <= TOPMAX; j++) if (mb >> j & 1) {
        int ms[16]; i64 cs[16]; int nt = kind_terms(e->kind, e->m, i, ms, cs);
        for (int t = 0; t < nt; t++) { int n = i + j - ms[t] - 1; if (n >= 0 && cs[t]) r |= 1u << (n > 31 ? 31 : n); }
    }
    return r;
}
static int ex_top(int id) { unsigned m = ex_mask(id); int t = -1; for (int n = 0; n < 32; n++) if (m >> n & 1) t = n; return t; }

static int bsize(int n, int w0, int w1) { int bi = block_of(n, w0, w1); return bi < 0 ? 0 : BL[bi].size; }

/* ---------------- exact vectors over K: a + b r ---------------- */
typedef struct { int w0, w1; fmpq *a[TOPMAX + 1], *b[TOPMAX + 1]; } EV;
static fmpq *qvec(int n) { fmpq *v = xmalloc(sizeof(fmpq) * (n ? n : 1)); for (int q = 0; q < n; q++) fmpq_init(v + q); return v; }
static void qvec_free(fmpq *v, int n) { if (!v) return; for (int q = 0; q < n; q++) fmpq_clear(v + q); free(v); }
static void ev_free(EV *x) { for (int n = 0; n <= TOP; n++) { int s = bsize(n, x->w0, x->w1); qvec_free(x->a[n], s); qvec_free(x->b[n], s); x->a[n] = x->b[n] = NULL; } }
static void ev_trim(EV *x) {
    for (int n = 0; n <= TOP; n++) if (x->a[n]) { int s = bsize(n, x->w0, x->w1), nz = 0;
        for (int q = 0; q < s && !nz; q++) if (!fmpq_is_zero(x->a[n] + q) || !fmpq_is_zero(x->b[n] + q)) nz = 1;
        if (!nz) { qvec_free(x->a[n], s); qvec_free(x->b[n], s); x->a[n] = x->b[n] = NULL; } }
}
static long EV_ENTRIES;
static void ev_prod(EV *out, int kind, int mm, const EV *A, const EV *B) {
    fmpq_t q, t1, t2, pa, pb, ca, cb; fmpq_init(q); fmpq_init(t1); fmpq_init(t2); fmpq_init(pa); fmpq_init(pb); fmpq_init(ca); fmpq_init(cb);
    for (int i = 0; i <= TOP; i++) {
        if (!A->a[i]) continue;
        Block *Ab = &BL[block_of(i, A->w0, A->w1)];
        int ms[16]; i64 cs[16]; int nt = kind_terms(kind, mm, i, ms, cs);
        for (int j = 0; j <= TOP; j++) {
            if (!B->a[j]) continue;
            Block *Sb = &BL[block_of(j, B->w0, B->w1)];
            int ns = 0; int *supp = xmalloc(sizeof(int) * Sb->size);
            for (int s = 0; s < Sb->size; s++) if (!fmpq_is_zero(B->a[j] + s) || !fmpq_is_zero(B->b[j] + s)) supp[ns++] = s;
            int8_t *enc = xmalloc((size_t)(ns ? ns : 1) * KL); for (int s = 0; s < ns; s++) memcpy(enc + (size_t)s * KL, Sb->enc + (size_t)supp[s] * KL, KL);
            for (int t = 0; t < nt; t++) {
                if (!cs[t]) continue;
                int n = i + j - ms[t] - 1; if (n < 0) continue;
                if (n > TOP) DIE("product beyond TOP");
                int dbi = block_of(n, out->w0, out->w1); if (dbi < 0) continue;
                int dsz = BL[dbi].size;
                if (!out->a[n]) { out->a[n] = qvec(dsz); out->b[n] = qvec(dsz); }
                for (int ka = 0; ka < Ab->size; ka++) {
                    if (fmpq_is_zero(A->a[i] + ka) && fmpq_is_zero(A->b[i] + ka)) continue;
                    fmpq_mul_si(ca, A->a[i] + ka, cs[t]); fmpq_mul_si(cb, A->b[i] + ka, cs[t]);
                    int bz = fmpq_is_zero(cb);
                    i64 ne = kprod(dbi, Ab->enc + (size_t)ka * KL, ms[t], enc, ns);
                    EV_ENTRIES += ne;
                    for (i64 e = 0; e < ne; e++) {
                        const fmpq *xa = B->a[j] + supp[BUF.cols[e]], *xb = B->b[j] + supp[BUF.cols[e]];
                        fmpq_set_si(q, BUF.num[e], (ulong)BUF.den[e]);
                        /* (ca + cb r)(xa + xb r) = ca xa - 11 cb xb + (ca xb + cb xa) r */
                        fmpq_mul(pa, ca, xa); fmpq_mul(pb, ca, xb);
                        if (!bz) { fmpq_mul(t1, cb, xb); fmpq_mul_si(t1, t1, -11); fmpq_add(pa, pa, t1); fmpq_mul(t2, cb, xa); fmpq_add(pb, pb, t2); }
                        fmpq_addmul(out->a[n] + BUF.rows[e], pa, q);
                        if (!fmpq_is_zero(pb)) fmpq_addmul(out->b[n] + BUF.rows[e], pb, q);
                    }
                }
            }
            free(supp); free(enc);
        }
    }
    fmpq_clear(q); fmpq_clear(t1); fmpq_clear(t2); fmpq_clear(pa); fmpq_clear(pb); fmpq_clear(ca); fmpq_clear(cb);
    ev_trim(out);
}
static EV **QC; static int CQC;
static EV *ev_eval(int id) {
    if (id >= CQC) { int nc = NEX + 4096; QC = realloc(QC, sizeof(EV *) * nc); for (int q = CQC; q < nc; q++) QC[q] = NULL; CQC = nc; }
    if (QC[id]) return QC[id];
    EV *x = xcalloc(1, sizeof(EV)); Ex *e = &EX[id]; x->w0 = e->w0; x->w1 = e->w1;
    if (e->kind == X_VAC) { x->a[0] = qvec(1); x->b[0] = qvec(1); fmpq_one(x->a[0]); }
    else if (e->kind == X_GEN) {
        XGen *G = &XG[e->gen]; Block *B = &BL[G->bi]; x->a[G->g] = qvec(B->size); x->b[G->g] = qvec(B->size);
        for (int t = 0; t < G->nt; t++) { fmpq_set(x->a[G->g] + G->idx[t], G->ca + t); fmpq_set(x->b[G->g] + G->idx[t], G->cb + t); }
    } else if (e->kind == X_LIN) {
        fmpq_t c; fmpq_init(c);
        for (int t = 0; t < e->nl; t++) { EV *y = ev_eval(e->la[t]); fmpq_set_si(c, e->ln[t], (ulong)e->ld[t]);
            for (int n = 0; n <= TOP; n++) if (y->a[n]) { int s = bsize(n, x->w0, x->w1); if (!x->a[n]) { x->a[n] = qvec(s); x->b[n] = qvec(s); }
                for (int q = 0; q < s; q++) { fmpq_addmul(x->a[n] + q, y->a[n] + q, c); fmpq_addmul(x->b[n] + q, y->b[n] + q, c); } } }
        fmpq_clear(c); ev_trim(x);
    } else {
        EV *a = ev_eval(e->a), *b = ev_eval(e->b);
        ev_prod(x, e->kind, e->m, a, b);
    }
    QC[id] = x; return x;
}

/* ---------------- the currents and the Casimir on the torus-zero blocks Z_n ---------------- */
static int NCUR, CUR[14];                  /* expression ids of the currents (generators of weight 1) */
static int CURG[14];
typedef struct { int nnz; int *row, *col; fmpq *val; } Coo;
static Coo OUTM[14][TOPMAX + 1], INM[14][TOPMAX + 1];  /* OUTM[a][n]: x_a(0): Z_n -> (n; wt a);  INM[a][n]: x_a(0): (n; -wt a) -> Z_n */
static fmpq_mat_t KINV; static fmpq_t LADJ;   /* Casimir eigenvalue on the adjoint */
static int NLAM[TOPMAX + 1]; static fmpq *LAMS[TOPMAX + 1];   /* distinct Casimir eigenvalues of the nonzero dominant weights at level n */

typedef struct { int r, c; i64 num, den; } Trip;
static int trip_cmp(const void *x, const void *y) { const Trip *a = x, *b = y; if (a->r != b->r) return a->r - b->r; return a->c - b->c; }
static void build_coo(Coo *M, int g, int n, int sw0, int sw1) {    /* x_g(0): block (n, sw) -> block (n, sw + wt g) */
    XGen *G = &XG[g]; Block *Gb = &BL[G->bi]; memset(M, 0, sizeof *M);
    int sbi = block_of(n, sw0, sw1), dbi = block_of(n, sw0 + Gb->w0, sw1 + Gb->w1); if (sbi < 0 || dbi < 0) return;
    Block *S = &BL[sbi];
    Trip *T = NULL; long nt = 0, ct = 0;
    fmpq **cf = xmalloc(sizeof(fmpq *) * G->nt);
    for (int t = 0; t < G->nt; t++) {
        if (!fmpq_is_zero(G->cb + t)) DIE("current not rational");
        i64 ne = kprod(dbi, Gb->enc + (size_t)G->idx[t] * KL, 0, S->enc, S->size);
        for (i64 e = 0; e < ne; e++) {
            if (nt == ct) { ct = ct ? 2 * ct : 4096; T = realloc(T, sizeof(Trip) * ct); }
            /* store with the key index in den's sign? keep (num, den) per key: combine below with the coefficient */
            T[nt].r = BUF.rows[e]; T[nt].c = BUF.cols[e] * 8 + t; T[nt].num = BUF.num[e]; T[nt].den = BUF.den[e]; nt++;
            if (G->nt > 8) DIE("current with more than 8 keys");
        }
    }
    free(cf);
    /* merge equal (row, col) over keys: value = sum_t ca_t num/den */
    for (long q = 0; q < nt; q++) { if (T[q].den <= 0 || T[q].den > ((i64)1 << 58)) DIE("coo den %lld", (long long)T[q].den); int t = T[q].c % 8; T[q].c /= 8; T[q].den = T[q].den * 16 + t; }
    qsort(T, nt, sizeof(Trip), trip_cmp);
    M->row = xmalloc(sizeof(int) * (nt ? nt : 1)); M->col = xmalloc(sizeof(int) * (nt ? nt : 1)); M->val = qvec((int)nt);
    fmpq_t x; fmpq_init(x);
    for (long q = 0; q < nt; ) {
        long q2 = q; fmpq_zero(M->val + M->nnz);
        while (q2 < nt && T[q2].r == T[q].r && T[q2].c == T[q].c) { int t = (int)(T[q2].den % 16); fmpq_set_si(x, T[q2].num, (ulong)(T[q2].den / 16));
            fmpq_addmul(M->val + M->nnz, x, G->ca + t); q2++; }
        if (!fmpq_is_zero(M->val + M->nnz)) { M->row[M->nnz] = T[q].r; M->col[M->nnz] = T[q].c; M->nnz++; }
        q = q2;
    }
    fmpq_clear(x); free(T);
}
static int cas3(int a, int b) { return 2 * a * a + 6 * a * b + 6 * b * b + 10 * a + 18 * b; }
/* exact: y <- C y on Z_n (pairs) */
static void cas_apply_exact(int n, fmpq *ya, fmpq *yb, fmpq *za, fmpq *zb) {
    int zs = bsize(n, 0, 0);
    for (int q = 0; q < zs; q++) { fmpq_zero(za + q); fmpq_zero(zb + q); }
    fmpq_t c; fmpq_init(c);
    for (int a = 0; a < NCUR; a++) {
        Block *Ga = &BL[XG[CURG[a]].bi]; if (!Ga->w0 && !Ga->w1) continue;
        Coo *O = &OUTM[a][n]; if (!O->nnz) continue;
        int ms = bsize(n, Ga->w0, Ga->w1);
        fmpq *ua = qvec(ms), *ub = qvec(ms);
        for (int e = 0; e < O->nnz; e++) { fmpq_addmul(ua + O->row[e], O->val + e, ya + O->col[e]); fmpq_addmul(ub + O->row[e], O->val + e, yb + O->col[e]); }
        for (int b = 0; b < NCUR; b++) {
            if (fmpq_is_zero(fmpq_mat_entry(KINV, a, b))) continue;
            Block *Gb = &BL[XG[CURG[b]].bi]; if (Gb->w0 != -Ga->w0 || Gb->w1 != -Ga->w1) DIE("Kinv pairs non-opposite weights");
            Coo *I = &INM[b][n];
            for (int e = 0; e < I->nnz; e++) {
                fmpq_mul(c, I->val + e, fmpq_mat_entry(KINV, a, b));
                fmpq_addmul(za + I->row[e], c, ua + I->col[e]); fmpq_addmul(zb + I->row[e], c, ub + I->col[e]);
            }
        }
        qvec_free(ua, ms); qvec_free(ub, ms);
    }
    fmpq_clear(c);
}
static void casimir_setup(void) {
    NCUR = 0; for (int g = 0; g < NXG; g++) if (XG[g].g == 1) { if (NCUR == 14) DIE(">14 currents"); CURG[NCUR] = g; CUR[NCUR] = ex_gen(g); NCUR++; }
    if (NCUR != 14) DIE("%d currents", NCUR);
    /* K(a, b): x_a(1) x_b = K 1 */
    fmpq_mat_t K; fmpq_mat_init(K, 14, 14); fmpq_mat_init(KINV, 14, 14);
    for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) {
        Block *A = &BL[XG[CURG[a]].bi], *B = &BL[XG[CURG[b]].bi]; if (A->w0 + B->w0 || A->w1 + B->w1) continue;
        EV o; memset(&o, 0, sizeof o); o.w0 = 0; o.w1 = 0;
        ev_prod(&o, X_MODE, 1, ev_eval(CUR[a]), ev_eval(CUR[b]));
        for (int n = 1; n <= TOP; n++) if (o.a[n]) DIE("x_(1) y has a component at level %d", n);
        if (o.a[0]) { if (!fmpq_is_zero(o.b[0])) DIE("form not rational"); fmpq_set(fmpq_mat_entry(K, a, b), o.a[0]); }
        ev_free(&o);
    }
    for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) if (!fmpq_equal(fmpq_mat_entry(K, a, b), fmpq_mat_entry(K, b, a))) DIE("form not symmetric");
    if (!fmpq_mat_inv(KINV, K)) DIE("form degenerate");
    fmpq_mat_clear(K);
    long nnz = 0;
    for (int a = 0; a < 14; a++) { Block *Ga = &BL[XG[CURG[a]].bi];
        for (int n = 0; n <= TOP; n++) { build_coo(&OUTM[a][n], CURG[a], n, 0, 0); build_coo(&INM[a][n], CURG[a], n, -Ga->w0, -Ga->w1); nnz += OUTM[a][n].nnz + INM[a][n].nnz; } }
    LOG("current zero modes on the torus-zero blocks: %ld exact entries", nnz);
    /* the adjoint eigenvalue from a Cartan current at level 1 */
    int zs = bsize(1, 0, 0); fmpq *ya = qvec(zs), *yb = qvec(zs), *za = qvec(zs), *zb = qvec(zs);
    int hc = -1; for (int a = 0; a < 14; a++) { Block *Ga = &BL[XG[CURG[a]].bi]; if (!Ga->w0 && !Ga->w1) { hc = a; break; } }
    EV *h = ev_eval(CUR[hc]); for (int q = 0; q < zs; q++) fmpq_set(ya + q, h->a[1] + q);
    cas_apply_exact(1, ya, yb, za, zb);
    fmpq_init(LADJ); int set = 0;
    for (int q = 0; q < zs; q++) { if (fmpq_is_zero(ya + q)) { if (!fmpq_is_zero(za + q)) DIE("C h not proportional to h"); continue; }
        fmpq_t r; fmpq_init(r); fmpq_div(r, za + q, ya + q); if (!set) { fmpq_set(LADJ, r); set = 1; } else if (!fmpq_equal(LADJ, r)) DIE("C h not proportional"); fmpq_clear(r); }
    qvec_free(ya, zs); qvec_free(yb, zs); qvec_free(za, zs); qvec_free(zb, zs);
    char *s = fmpq_get_str(NULL, 10, LADJ); LOG("Casimir on the adjoint: %s", s); flint_free(s);
    /* eigenvalues at each level: every dominant mu != 0 that is a torus weight of V at level n */
    for (int n = 0; n <= TOP; n++) {
        NLAM[n] = 0; LAMS[n] = qvec(256); int cv[256]; int nc = 0;
        for (int b = 0; b < NB; b++) { Block *B = &BL[b]; if (B->n != n || B->w0 < 0 || B->w1 < 0 || (!B->w0 && !B->w1) || !B->size) continue;
            int c = cas3(B->w0, B->w1), k; for (k = 0; k < nc; k++) if (cv[k] == c) break; if (k < nc) continue; cv[nc++] = c;
            { fmpq_t c24; fmpq_init(c24); fmpq_set_si(c24, c, 24); fmpq_mul(LAMS[n] + NLAM[n], LADJ, c24); fmpq_clear(c24); } NLAM[n]++; }
        fprintf(stderr, "           level %d: %d Casimir values (dominant weights:", n, NLAM[n]);
        for (int b = 0; b < NB; b++) { Block *B = &BL[b]; if (B->n == n && B->w0 >= 0 && B->w1 >= 0 && (B->w0 || B->w1)) fprintf(stderr, " (%d,%d)", B->w0, B->w1); }
        fprintf(stderr, ")\n");
    }
}
/* exact: is the G2-invariant projection of x zero?  prod (C - lambda) x^(n) == 0 for every level */
static int pinv_zero_exact(const EV *x) {
    int ok = 1;
    if (x->w0 || x->w1) DIE("pinv on nonzero torus weight");
    for (int n = 0; n <= TOP; n++) {
        if (!x->a[n]) continue;
        int zs = bsize(n, 0, 0); fmpq *ya = qvec(zs), *yb = qvec(zs), *za = qvec(zs), *zb = qvec(zs);
        for (int q = 0; q < zs; q++) { fmpq_set(ya + q, x->a[n] + q); fmpq_set(yb + q, x->b[n] + q); }
        double t0 = now();
        for (int l = 0; l < NLAM[n]; l++) {
            cas_apply_exact(n, ya, yb, za, zb);
            for (int q = 0; q < zs; q++) { fmpq_submul(za + q, LAMS[n] + l, ya + q); fmpq_submul(zb + q, LAMS[n] + l, yb + q); }
            fmpq *t = ya; ya = za; za = t; t = yb; yb = zb; zb = t;
            /* keep the numbers small: divide by the content */
            fmpz_t g; fmpz_init(g); fmpq_t s; fmpq_init(s);
            /* content = gcd of numerators / lcm of denominators */
            for (int q = 0; q < zs; q++) { fmpz_gcd(g, g, fmpq_numref(ya + q)); fmpz_gcd(g, g, fmpq_numref(yb + q)); }
            if (!fmpz_is_zero(g)) { for (int q = 0; q < zs; q++) { fmpz_divexact(fmpq_numref(ya + q), fmpq_numref(ya + q), g); fmpq_canonicalise(ya + q);
                fmpz_divexact(fmpq_numref(yb + q), fmpq_numref(yb + q), g); fmpq_canonicalise(yb + q); } }
            fmpz_clear(g); fmpq_clear(s);
        }
        int nz = 0; for (int q = 0; q < zs; q++) if (!fmpq_is_zero(ya + q) || !fmpq_is_zero(yb + q)) nz++;
        LOG("  level %d: prod over %d Casimir values of (C - lambda) x: %d nonzero entries [%.1f s]", n, NLAM[n], nz, now() - t0);
        if (nz) ok = 0;
        qvec_free(ya, zs); qvec_free(yb, zs); qvec_free(za, zs); qvec_free(zb, zs);
    }
    return ok;
}


/* ---------------- recipes ---------------- */
static int is_cartan_current(int id) { Ex *e = &EX[id]; return e->kind == X_GEN && XG[e->gen].g == 1 && !e->w0 && !e->w1; }
static int certified(int id) {      /* rho vanishes on id for every module whose lowest space T is g2-trivial, of any dimension */
    Ex *e = &EX[id];
    if (e->kind == X_CIRC) return 1;                 /* a o b in O(U) (a commutator is NOT certified: T need not be one-dimensional) */
    if (e->kind == X_STAR) {
        if (EX[e->b].w0 || EX[e->b].w1 || EX[e->a].w0 || EX[e->a].w1) return 1;
        if (is_cartan_current(e->a) || is_cartan_current(e->b)) return 1;
        return certified(e->a) || certified(e->b);
    }
    if (e->kind == X_LIN && e->nl == 2 && e->ln[0] == 1 && e->ld[0] == 1 && e->ln[1] == -1 && e->ld[1] == 1) {   /* associator u*(a*b) - (u*a)*b in O(U) */
        Ex *p = &EX[e->la[0]], *q = &EX[e->la[1]];
        if (p->kind == X_STAR && q->kind == X_STAR && EX[p->b].kind == X_STAR && EX[q->a].kind == X_STAR &&
            EX[q->a].a == p->a && EX[q->a].b == EX[p->b].a && q->b == EX[p->b].b) return 1;
    }
    if (e->kind == X_LIN) { for (int t = 0; t < e->nl; t++) if (!certified(e->la[t])) return 0; return 1; }
    if (e->w0 || e->w1) return 1;
    return 0;
}
static void read_recipe(const char *path, int **rels, int *k, int *vid) {
    FILE *f = fopen(path, "r"); if (!f) DIE("open %s", path);
    int nn; if (fscanf(f, "nodes %d", &nn) != 1) DIE("recipe");
    int base = NEX;
    for (int i = 0; i < nn; i++) {
        int kind, a, b, m, gen, nl; if (fscanf(f, "%d %d %d %d %d %d", &kind, &a, &b, &m, &gen, &nl) != 6) DIE("recipe node");
        int id = ex_new(kind); Ex *e = &EX[id]; e->a = a >= 0 ? base + a : -1; e->b = b >= 0 ? base + b : -1; e->m = m; e->gen = gen; e->nl = nl;
        for (int t = 0; t < nl; t++) { int la; long long ln, ld; if (fscanf(f, "%d %lld %lld", &la, &ln, &ld) != 3) DIE("lin"); e->la[t] = base + la; e->ln[t] = ln; e->ld[t] = ld; }
        if (kind == X_VAC) { e->w0 = e->w1 = 0; }
        else if (kind == X_GEN) { Block *B = &BL[XG[gen].bi]; e->w0 = B->w0; e->w1 = B->w1; }
        else if (kind == X_LIN) { e->w0 = EX[e->la[0]].w0; e->w1 = EX[e->la[0]].w1; }
        else { e->w0 = EX[e->a].w0 + EX[e->b].w0; e->w1 = EX[e->a].w1 + EX[e->b].w1; }
    }
    if (fscanf(f, " rels %d", k) != 1) DIE("rels"); *rels = xmalloc(sizeof(int) * (*k ? *k : 1));
    for (int j = 0; j < *k; j++) { if (fscanf(f, "%d", *rels + j) != 1) DIE("rel"); (*rels)[j] += base; }
    if (fscanf(f, " v %d", vid) != 1) DIE("v"); *vid += base;
    fclose(f);
}

/* ---------------- common setup ---------------- */
static int OM, OO, OOO, VV;
static void build_v(void) {
    int gw = -1; for (int g = 0; g < NXG; g++) if (XG[g].g == 2) gw = g; if (gw < 0) DIE("no omega");
    OM = ex_gen(gw); OO = ex_bin(X_STAR, OM, 0, OM); OOO = ex_bin(X_STAR, OM, 0, OO);
    int ids[3] = {OOO, OO, OM}; i64 nu[3] = {1, -27, 2}, de[3] = {1, 55, 55}; VV = ex_lin(3, ids, nu, de);
}


int main(int argc, char **argv) {
    if (argc < 4) DIE("usage: c298_gap GENS_EXACT RECIPE COEFFS");
    T0 = now(); TOP = 6; P = 0;
    read_gens(argv[1]);
    VAC_ID = ex_new(X_VAC);
    int *rels, k, vid; read_recipe(argv[2], &rels, &k, &vid);
    LOG("recipe: %d nodes, %d relations", NEX, k);
    for (int i = 1; i < NEX; i++) { Ex *e = &EX[i];
        if (e->a >= i || e->b >= i) DIE("forward reference at node %d", i);
        for (int t = 0; t < e->nl; t++) if (e->la[t] >= i) DIE("forward reference at node %d", i);
        if (e->kind == X_GEN && (e->gen < 0 || e->gen >= NXG)) DIE("generator index at node %d", i);
        if (e->kind < 0 || e->kind > X_LIN) DIE("kind at node %d", i);
        if (e->kind == X_LIN) for (int t = 0; t < e->nl; t++) { if (EX[e->la[t]].w0 != e->w0 || EX[e->la[t]].w1 != e->w1) DIE("LIN of mixed weights at node %d", i); if (e->ld[t] <= 0) DIE("LIN denominator"); } }
    int ncirc = 0, nstar = 0, nother = 0;
    for (int j = 0; j < k; j++) { Ex *e = &EX[rels[j]];
        if (e->w0 || e->w1) DIE("relation %d has non-zero torus weight", j);
        if (!certified(rels[j])) DIE("relation %d is not certified", j);
        if (e->kind == X_CIRC) ncirc++; else if (e->kind == X_STAR) nstar++; else nother++; }
    build_v();
    { Ex *a = &EX[vid], *b = &EX[VV]; if (a->kind != X_LIN || a->nl != 3) DIE("v has the wrong shape");
      for (int t = 0; t < 3; t++) if (a->ln[t] != b->ln[t] || a->ld[t] != b->ld[t]) DIE("v has the wrong coefficients");
      for (int t = 0; t < 3; t++) { Ex *x = &EX[a->la[t]], *y = &EX[b->la[t]]; if (x->kind != y->kind) DIE("v has the wrong terms"); } }
    casimir_setup();
    double t0 = now();
    EV *ve = ev_eval(VV);
    for (int j = 0; j < k; j++) ev_eval(rels[j]);
    LOG("v and the relations evaluated exactly [%.1f s, %ld lattice entries]", now() - t0, EV_ENTRIES);
    fmpq *ca = qvec(k), *cb = qvec(k);
    FILE *cf = fopen(argv[3], "r"); if (!cf) DIE("cannot open %s", argv[3]);
    for (int j = 0; j < k; j++) { int jj; char sa[4096], sb[4096];
        if (fscanf(cf, "%d %4095s %4095s", &jj, sa, sb) != 3 || jj != j) DIE("coefficient line %d", j);
        if (fmpq_set_str(ca + j, sa, 10) || fmpq_set_str(cb + j, sb, 10)) DIE("coefficient %d", j);
        fmpq_canonicalise(ca + j); fmpq_canonicalise(cb + j); }
    fclose(cf);
    EV x; memset(&x, 0, sizeof x); x.w0 = x.w1 = 0;
    fmpq_t t, u; fmpq_init(t); fmpq_init(u);
    for (int n = 0; n <= TOP; n++) { int s = bsize(n, 0, 0); if (!s) continue; x.a[n] = qvec(s); x.b[n] = qvec(s);
        if (ve->a[n]) for (int q = 0; q < s; q++) { fmpq_set(x.a[n] + q, ve->a[n] + q); fmpq_set(x.b[n] + q, ve->b[n] + q); }
        for (int j = 0; j < k; j++) { EV *y = QC[rels[j]]; if (!y->a[n]) continue;
            for (int q = 0; q < s; q++) {   /* x -= (ca + cb r)(ya + yb r) */
                fmpq_mul(t, ca + j, y->a[n] + q); fmpq_mul(u, cb + j, y->b[n] + q); fmpq_mul_si(u, u, -11); fmpq_add(t, t, u); fmpq_sub(x.a[n] + q, x.a[n] + q, t);
                fmpq_mul(t, ca + j, y->b[n] + q); fmpq_mul(u, cb + j, y->a[n] + q); fmpq_add(t, t, u); fmpq_sub(x.b[n] + q, x.b[n] + q, t); } } }
    ev_trim(&x);
    int levels = 0; for (int n = 0; n <= TOP; n++) if (x.a[n]) levels |= 1 << n;
    int ok = pinv_zero_exact(&x);
    /* control: the invariant projection of v itself is not zero (the relations are needed) */
    int v_alone = pinv_zero_exact(ve);
    printf("{\"relations\": %d, \"circ\": %d, \"star\": %d, \"other\": %d, \"nodes\": %d, \"residual_levels_mask\": %d, "
           "\"invariant_projection_zero\": %s, \"v_alone_zero\": %s, \"lattice_entries\": %ld, \"time_s\": %.1f}\n",
           k, ncirc, nstar, nother, NEX, levels, ok ? "true" : "false", v_alone ? "true" : "false", EV_ENTRIES, now() - T0);
    return 0;
}
