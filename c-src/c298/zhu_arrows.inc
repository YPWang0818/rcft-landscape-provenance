/* zhu_arrows.inc -- the arrow model and the loop model of a top T of a module of U (included by zhu.c).
 *
 * The letters: X5 (14 vectors of weight 5), Y (7 of weight 3), omega, J (the 14 currents).  A monomial is a Zhu product of letters
 * (a * b = sum_k binom(wt a, k) a_(k-1) b, nested from the right, starting at the vacuum); its degree is the sum of the weights.
 * The torus-weight-zero monomials of degree <= TOP and the commutator words [l1, l2] of degree TOP + 1 (as reduced commutators,
 * of weight <= TOP) are computed in V_{A6} as vectors of E, checked to lie in U, and reduced modulo O(U) (the closed ideal of the
 * setup): their linear relations z (sum_m z_m [m] = 0 in E / O(U)) hold for the zero modes on any top.
 * On T = sum_sigma sigma (x) M_sigma (sigma in 1, 7, 14, 27) the currents act by the G2-action, omega by h, and Y, X5 by
 * Clebsch-Gordan maps (7 (x) sigma -> sigma', 14 (x) sigma -> sigma') tensored with linear maps M_sigma -> M_sigma' (arrows). */

typedef struct { int w0, w1; u64 *v[TOPMAX + 1]; } MV;           /* a vector of V_{A6}, by level, of one torus weight */
static void mv_free(MV *m) { for (int n = 0; n <= TOPMAX; n++) { free(m->v[n]); m->v[n] = NULL; } }
static MV mv_single(int n, int w0, int w1, const u64 *vec) {
    MV m; memset(&m, 0, sizeof m); m.w0 = w0; m.w1 = w1; int bi = block_of(n, w0, w1); if (bi < 0) DIE("mv_single block");
    m.v[n] = xmalloc(sizeof(u64) * BL[bi].size); memcpy(m.v[n], vec, sizeof(u64) * BL[bi].size); return m;
}
static MV mv_prod(Block *A, const u64 *a, const MV *b, int comm) {     /* a * b, or the reduced commutator */
    int i = A->n; MV r; memset(&r, 0, sizeof r); r.w0 = b->w0 + A->w0; r.w1 = b->w1 + A->w1;
    u64 *acc[TOPMAX + 1] = {0};
    for (int j = 0; j <= TOP; j++) { if (!b->v[j]) continue; Block *S = &BL[block_of(j, b->w0, b->w1)];
        int kmax = comm ? i - 1 : i;
        for (int k = 0; k <= kmax; k++) { int m = comm ? k : k - 1, n = comm ? j + i - k - 1 : j + i - k;
            if (n > TOP) DIE(comm ? "commutator beyond TOP" : "monomial beyond TOP"); if (n < 0) continue;
            int di = block_of(n, r.w0, r.w1); if (di < 0) continue; Block *D = &BL[di]; if (!D->size) continue;
            if (!acc[n]) acc[n] = xcalloc(D->size, sizeof(u64));
            apply_mode(A, a, m, S, b->v[j], 1, D, acc[n], (u64)((comm ? binom_(i - 1, k) : binom_(i, k)) % (i64)P)); } }
    for (int n = 0; n <= TOP; n++) if (acc[n]) { Block *D = &BL[block_of(n, r.w0, r.w1)]; int nz = 0;
        for (int s = 0; s < D->size; s++) if (acc[n][s]) { nz = 1; break; }
        if (nz) r.v[n] = acc[n]; else free(acc[n]); (void)D; }
    return r;
}
/* x_(0) v for a vector v over block (n, w): the result over block (n, w + wt x), or NULL when zero */
static u64 *zero_mode(Block *X, const u64 *x, int n, int w0, int w1, const u64 *v) {
    int si = block_of(n, w0, w1), di = block_of(n, w0 + X->w0, w1 + X->w1); if (si < 0 || di < 0) return NULL;
    Block *S = &BL[si], *D = &BL[di]; u64 *o = xcalloc(D->size ? D->size : 1, sizeof(u64));
    apply_mode(X, x, 0, S, v, 1, D, o, 1);
    int nz = 0; for (int s = 0; s < D->size; s++) if (o[s]) { nz = 1; break; }
    if (!nz) { free(o); return NULL; } return o;
}
/* a G2-copy: basis vectors with their weights (blocks of level n); optionally a model copy (level nm) mapped in parallel */
typedef struct { int n, nm, cnt; int w[32][2]; u64 *v[32]; u64 *mv[32]; } Copy;
static int irr_mult_at(const char *irr, int a, int b) { WSet t; t.n = 0; ws_irrep(&t, irr, 1); return ws_mult(&t, a, b); }
static int indep_add(u64 **vs, int cnt, const u64 *x, int size) {   /* is x independent of vs[0..cnt) ? */
    nmod_mat_t M; nmod_mat_init(M, cnt + 1, size, (mp_limb_t)P);
    for (int i = 0; i < cnt; i++) for (int s = 0; s < size; s++) nmod_mat_entry(M, i, s) = vs[i][s];
    for (int s = 0; s < size; s++) nmod_mat_entry(M, cnt, s) = x[s];
    slong r = nmod_mat_rank(M); nmod_mat_clear(M); return r == cnt + 1;
}
static void copy_bfs(Copy *C, const char *irr, int n, int w0, int w1, const u64 *hv, int nm, const u64 *hm) {
    WSet t; t.n = 0; ws_irrep(&t, irr, 1); int dim = 0; for (int i = 0; i < t.n; i++) dim += t.mult[i];
    C->n = n; C->nm = nm; C->cnt = 1; C->w[0][0] = w0; C->w[0][1] = w1;
    int sz0 = BL[block_of(n, w0, w1)].size; C->v[0] = xmalloc(sizeof(u64) * sz0); memcpy(C->v[0], hv, sizeof(u64) * sz0);
    C->mv[0] = NULL; if (hm) { int sz = BL[block_of(nm, w0, w1)].size; C->mv[0] = xmalloc(sizeof(u64) * sz); memcpy(C->mv[0], hm, sizeof(u64) * sz); }
    for (int q = 0; q < C->cnt && C->cnt < dim; q++) for (int x = 0; x < 14 && C->cnt < dim; x++) {
        Block *X = &BL[GENS[CUR[x]].bi]; int a = C->w[q][0] + X->w0, b = C->w[q][1] + X->w1;
        int want = irr_mult_at(irr, a, b); if (!want) continue;
        int have = 0; u64 *same[4]; u64 *samem[4]; for (int r = 0; r < C->cnt; r++) if (C->w[r][0] == a && C->w[r][1] == b) { samem[have] = C->mv[r]; same[have++] = C->v[r]; }
        if (have >= want) continue;
        u64 *y = zero_mode(X, GENS[CUR[x]].v, n, C->w[q][0], C->w[q][1], C->v[q]); if (!y) continue;
        u64 *ym = NULL; if (hm) { ym = zero_mode(X, GENS[CUR[x]].v, nm, C->w[q][0], C->w[q][1], C->mv[q]); if (!ym) DIE("model vanishes where the copy does not"); }
        int ok = hm ? indep_add(samem, have, ym, BL[block_of(nm, a, b)].size) : indep_add(same, have, y, BL[block_of(n, a, b)].size);
        if (!ok) { free(y); free(ym); continue; }
        C->w[C->cnt][0] = a; C->w[C->cnt][1] = b; C->v[C->cnt] = y; C->mv[C->cnt] = ym; C->cnt++;
    }
    if (C->cnt != dim) DIE("copy of %s: %d of %d vectors", irr, C->cnt, dim);
}
/* x_(0) on the 7 (one-dimensional weight spaces): R[c][b], x e_b = sum_c R[c][b] e_c */
static void rep_matrix(const Copy *C, Block *X, const u64 *x, u64 R[7][7]) {
    for (int b = 0; b < 7; b++) for (int c = 0; c < 7; c++) R[c][b] = 0;
    for (int b = 0; b < 7; b++) {
        u64 *y = zero_mode(X, x, C->n, C->w[b][0], C->w[b][1], C->v[b]); if (!y) continue;
        int a = C->w[b][0] + X->w0, bb = C->w[b][1] + X->w1, c = -1; for (int r = 0; r < 7; r++) if (C->w[r][0] == a && C->w[r][1] == bb) c = r;
        if (c < 0) DIE("rep_matrix: weight outside the 7");
        int sz = BL[block_of(C->n, a, bb)].size, s0 = -1; for (int s = 0; s < sz; s++) if (C->v[c][s]) { s0 = s; break; }
        u64 lam = mulm(y[s0], invm(C->v[c][s0]));
        for (int s = 0; s < sz; s++) if (y[s] != mulm(lam, C->v[c][s])) DIE("rep_matrix: not proportional");
        R[c][b] = lam; free(y);
    }
}
/* ---------------- the monomials ---------------- */
#define MAXL 64
static int NLET; static Block *LB[MAXL]; static const u64 *LETV[MAXL]; static int LW[MAXL]; static char LNAME[MAXL][8];
static int NMONO, CMONO; static int (*MSEQ)[9]; static u64 *MCLS; static int D0; static Quot Q0;
static void record_mono(const int *seq, int len, const MV *m) {
    if (NMONO == CMONO) { CMONO = CMONO ? 2 * CMONO : 1024; MSEQ = realloc(MSEQ, sizeof(int[9]) * CMONO); MCLS = realloc(MCLS, sizeof(u64) * (size_t)CMONO * (D0 ? D0 : 1)); if (!MSEQ || !MCLS) DIE("mono"); }
    u64 *g = xcalloc(DIMU ? DIMU : 1, sizeof(u64));
    for (int n = 0; n <= TOP; n++) { if (!m->v[n]) continue; Block *Z = &BL[ZB[n]]; Span *U = &UB(ZB[n]); u64 lhs = 0, rhs = 0;
        for (int s = 0; s < Z->size; s++) lhs = addm(lhs, mulm(RHO[n][s], m->v[n][s]));
        for (int q = 0; q < U->rank; q++) { u64 c = m->v[n][U->piv[q]]; g[OFFU[n] + q] = c; rhs = addm(rhs, mulm(c, RHOROW[n][q])); }
        if (lhs != rhs) DIE("monomial leaves U at level %d", n); }
    class_of(&Q0, g, MCLS + (size_t)NMONO * (D0 ? D0 : 1)); free(g);
    MSEQ[NMONO][0] = len; for (int i = 0; i < len; i++) MSEQ[NMONO][1 + i] = seq[i]; NMONO++;
}
static long NNODE;
static void dfs(int *seq, int len, int deg, const MV *suf, int maxidx) {   /* seq = the letters left to right; prepend */
    for (int l = 0; l <= maxidx; l++) {
        if (deg + LW[l] > TOP) continue;
        MV nm = mv_prod(LB[l], LETV[l], suf, 0); NNODE++;
        int seq2[8]; seq2[0] = l; for (int i = 0; i < len; i++) seq2[1 + i] = seq[i];
        int any = 0; for (int n = 0; n <= TOP; n++) if (nm.v[n]) any = 1;
        if (any) { if (nm.w0 == 0 && nm.w1 == 0) record_mono(seq2, len + 1, &nm);
                   if (deg + LW[l] < TOP) dfs(seq2, len + 1, deg + LW[l], &nm, l); }
        mv_free(&nm);
    }
}
/* ---------------- representations, Clebsch-Gordan maps ---------------- */
typedef struct { int dim; int w[32][2]; u64 R[14][32][32]; } Rep;   /* R[x][c][b]: x e_b = sum_c R[c][b] e_c */
static void rep_from_copy(Rep *Rp, const Copy *C, int usemodel) {
    int n = usemodel ? C->nm : C->n; Rp->dim = C->cnt;
    for (int i = 0; i < C->cnt; i++) { Rp->w[i][0] = C->w[i][0]; Rp->w[i][1] = C->w[i][1]; }
    for (int x = 0; x < 14; x++) { Block *X = &BL[GENS[CUR[x]].bi];
        for (int c = 0; c < C->cnt; c++) for (int b = 0; b < C->cnt; b++) Rp->R[x][c][b] = 0;
        for (int b = 0; b < C->cnt; b++) {
            const u64 *vb = usemodel ? C->mv[b] : C->v[b];
            u64 *y = zero_mode(X, GENS[CUR[x]].v, n, C->w[b][0], C->w[b][1], vb); if (!y) continue;
            int a = C->w[b][0] + X->w0, bb = C->w[b][1] + X->w1; int idx[4], k = 0;
            for (int r = 0; r < C->cnt; r++) if (C->w[r][0] == a && C->w[r][1] == bb) idx[k++] = r;
            if (!k) DIE("rep: weight outside the copy");
            int sz = BL[block_of(n, a, bb)].size;
            nmod_mat_t M; nmod_mat_init(M, sz, k + 1, (mp_limb_t)P);
            for (int s = 0; s < sz; s++) { for (int t = 0; t < k; t++) nmod_mat_entry(M, s, t) = (usemodel ? C->mv[idx[t]] : C->v[idx[t]])[s]; nmod_mat_entry(M, s, k) = y[s]; }
            slong rk = nmod_mat_rref(M); if (rk != k) DIE("rep: y not in the span (rank %ld, k %d)", (long)rk, k);
            for (int t = 0; t < k; t++) { if (nmod_mat_entry(M, t, t) != 1) DIE("rep: pivot"); Rp->R[x][idx[t]][b] = nmod_mat_entry(M, t, k); }
            nmod_mat_clear(M); free(y);
        }
    }
}
/* Hom_G2(A (x) B, C) as a tensor K[a][b][c]: returns its dimension (0 or 1; dies otherwise) */
static int cg_map(const Rep *A, const Rep *B, const Rep *Cc, u64 *K) {
    int na = A->dim, nb = B->dim, nc = Cc->dim; int nv = na * nb * nc;
    int *var = xmalloc(sizeof(int) * nv), nu = 0;
    for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) for (int c = 0; c < nc; c++) { int id = (a * nb + b) * nc + c;
        var[id] = (A->w[a][0] + B->w[b][0] == Cc->w[c][0] && A->w[a][1] + B->w[b][1] == Cc->w[c][1]) ? nu++ : -1; }
    nmod_mat_t M; nmod_mat_init(M, 14 * nv, nu ? nu : 1, (mp_limb_t)P); long row = 0;
    for (int x = 0; x < 14; x++) for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) for (int c = 0; c < nc; c++, row++) {
        for (int a2 = 0; a2 < na; a2++) { u64 v = A->R[x][a2][a]; int id = var[(a2 * nb + b) * nc + c]; if (v && id >= 0) { mp_limb_t *e = &nmod_mat_entry(M, row, id); *e = addm(*e, v); } }
        for (int b2 = 0; b2 < nb; b2++) { u64 v = B->R[x][b2][b]; int id = var[(a * nb + b2) * nc + c]; if (v && id >= 0) { mp_limb_t *e = &nmod_mat_entry(M, row, id); *e = addm(*e, v); } }
        for (int c2 = 0; c2 < nc; c2++) { u64 v = Cc->R[x][c][c2]; int id = var[(a * nb + b) * nc + c2]; if (v && id >= 0) { mp_limb_t *e = &nmod_mat_entry(M, row, id); *e = nmod_sub(*e, v, MOD); } } }
    nmod_mat_t X; nmod_mat_init(X, nu ? nu : 1, nu ? nu : 1, (mp_limb_t)P); slong k = nu ? nmod_mat_nullspace(X, M) : 0;
    if (k > 1) DIE("CG space of dimension %ld", (long)k);
    for (int i = 0; i < nv; i++) K[i] = (k == 1 && var[i] >= 0) ? nmod_mat_entry(X, var[i], 0) : 0;
    nmod_mat_clear(M); nmod_mat_clear(X); free(var); return (int)k;
}
static Rep REP[4];   /* 1, 7, 14, 27 */
static int rep_index(const char *nm) { return !strcmp(nm, "1") ? 0 : !strcmp(nm, "7") ? 1 : !strcmp(nm, "14") ? 2 : !strcmp(nm, "27") ? 3 : -1; }
static u64 *RELZ; static slong RELNUL; static int NRELZ;

/* the arrow model of a top SHAPE (multiplicity one): a Singular script over the arrows and h */
static void write_general(const char *prefix, const char *shape) {
    int comp[4], nc = 0; { char tc[64]; snprintf(tc, sizeof tc, "%s", shape); char *sv; for (char *t = strtok_r(tc, "+", &sv); t; t = strtok_r(NULL, "+", &sv)) { int r = rep_index(t); if (r < 0 || nc == 4) DIE("shape"); comp[nc++] = r; } }
    int off[5]; off[0] = 0; for (int i = 0; i < nc; i++) off[i + 1] = off[i] + REP[comp[i]].dim; int N = off[nc];
    int nar = 0; char arn[64][16]; int ark[64], ari[64], arj[64]; u64 *arK[64];
    for (int kind = 0; kind < 2; kind++) for (int i = 0; i < nc; i++) for (int j = 0; j < nc; j++) {
        const Rep *L = kind == 0 ? &REP[1] : &REP[2]; int sz = L->dim * REP[comp[i]].dim * REP[comp[j]].dim;
        u64 *K = xmalloc(sizeof(u64) * sz); int k = cg_map(L, &REP[comp[i]], &REP[comp[j]], K);
        if (!k) { free(K); continue; }
        snprintf(arn[nar], 16, "%s%d%d", kind == 0 ? "y" : "x", i, j); ark[nar] = kind; ari[nar] = i; arj[nar] = j; arK[nar] = K; nar++;
    }
    char path[1100]; snprintf(path, sizeof path, "%s_arrows_%s.sing", prefix, shape); for (char *q = path + strlen(prefix); *q; q++) if (*q == '+') *q = 'p';
    FILE *f = fopen(path, "w"); if (!f) DIE("write %s", path);
    fprintf(f, "ring R = %llu, (", (unsigned long long)P); for (int a = 0; a < nar; a++) fprintf(f, "%s, ", arn[a]); fprintf(f, "h), (dp(%d), dp(1));\noption(redSB);\nlist L;\n", nar);
    for (int l = 0; l < NLET; l++) {
        fprintf(f, "matrix M%d[%d][%d];\n", l, N, N);
        if (LNAME[l][0] == 'W') { for (int r = 0; r < N; r++) fprintf(f, "M%d[%d,%d] = h;\n", l, r + 1, r + 1); continue; }
        if (LNAME[l][0] == 'J') { int x = l - (NLET - 14);
            for (int i = 0; i < nc; i++) { const Rep *Rp = &REP[comp[i]]; for (int c = 0; c < Rp->dim; c++) for (int b = 0; b < Rp->dim; b++) if (Rp->R[x][c][b])
                fprintf(f, "M%d[%d,%d] = %llu;\n", l, off[i] + c + 1, off[i] + b + 1, (unsigned long long)Rp->R[x][c][b]); } continue; }
        int kind = LNAME[l][0] == 'Y' ? 0 : 1; int a = kind == 0 ? l - 14 : l;   /* the index of the letter in its copy */
        for (int t = 0; t < nar; t++) { if (ark[t] != kind) continue; int i = ari[t], j = arj[t]; const Rep *Ri = &REP[comp[i]], *Rj = &REP[comp[j]];
            for (int b = 0; b < Ri->dim; b++) for (int c = 0; c < Rj->dim; c++) { u64 v = arK[t][((size_t)a * Ri->dim + b) * Rj->dim + c]; if (!v) continue;
                fprintf(f, "M%d[%d,%d] = M%d[%d,%d] + %llu*%s;\n", l, off[j] + c + 1, off[i] + b + 1, l, off[j] + c + 1, off[i] + b + 1, (unsigned long long)v, arn[t]); } }
    }
    fprintf(f, "matrix IDM[%d][%d];\n", N, N); for (int r = 0; r < N; r++) fprintf(f, "IDM[%d,%d] = 1;\n", r + 1, r + 1);
    for (int m = 0; m < NMONO; m++) { int len = MSEQ[m][0]; fprintf(f, "L[%d] = ", m + 1);
        if (len == -2) fprintf(f, "M%d*M%d-M%d*M%d", MSEQ[m][1], MSEQ[m][2], MSEQ[m][2], MSEQ[m][1]);
        else if (!len) fprintf(f, "IDM"); else for (int i = 0; i < len; i++) fprintf(f, "%sM%d", i ? "*" : "", MSEQ[m][1 + i]); fprintf(f, ";\n"); }
    fprintf(f, "ideal I = 0;\nmatrix E[%d][%d];\n", N, N);
    for (int k = 0; k < NRELZ; k++) { fprintf(f, "E = 0;\n"); for (int m = 0; m < NMONO; m++) if (RELZ[(size_t)k * NMONO + m]) fprintf(f, "E = E + %llu*L[%d];\n", (unsigned long long)RELZ[(size_t)k * NMONO + m], m + 1);
        fprintf(f, "I = I + ideal(E);\n"); }
    fprintf(f, "ideal J = std(I); print(\"ARROWS dim\"); print(dim(J));\nideal EH = eliminate(J, ");
    for (int a = 0; a < nar; a++) fprintf(f, "%s%s", a ? "*" : "", arn[a]); if (!nar) fprintf(f, "1");
    fprintf(f, "); print(\"ARROWS h\"); print(EH); if (EH[1] != 0) { print(factorize(EH[1])); }\nquit;\n");
    fclose(f); LOG("arrows %s: T of dimension %d, %d arrows; wrote %s", shape, N, nar, path);
    fprintf(JS, "%s{\"shape\": \"%s\", \"dim_T\": %d, \"arrows\": %d, \"script\": \"%s\"}", JFIRST ? "" : ", ", shape, N, nar, path); JFIRST = 0;
    for (int t = 0; t < nar; t++) free(arK[t]);
}

#include "zhu_loop.inc"

static void arrows_main(const char *prefix, const char *shapes, const char *loopspec, const Span *ideal0) {
    if (TOP < 5) DIE("the arrow and loop models need TOP >= 5 (the letters X5 have weight 5)");
    quot_init(&Q0, ideal0); D0 = Q0.d;
    LOG("arrows: E / O(U) has dimension %d", D0);
    int gY = -1; for (int g = 0; g < NGEN; g++) if (GENS[g].g == 3 && BL[GENS[g].bi].w0 == 1 && BL[GENS[g].bi].w1 == 0) gY = g;
    if (gY < 0) DIE("no vector of Y of weight (1,0)");
    Block *BY = &BL[GENS[gY].bi]; Copy CY; copy_bfs(&CY, "7", 3, BY->w0, BY->w1, GENS[gY].v, 0, NULL);
    LOG("seven-plet: from the vector of weight (%d,%d), %d vectors", BY->w0, BY->w1, CY.cnt);
    /* X5: a random combination of the highest weight vectors of type 14 in U[(0,1)]_5, with the currents as model copy */
    int gT = -1; for (int a = 0; a < 14; a++) { Block *X = &BL[GENS[CUR[a]].bi]; if (X->w0 == 0 && X->w1 == 1) gT = a; } if (gT < 0) DIE("no highest root current");
    int b5 = block_of(5, 0, 1); Iso *I5 = iso_get(b5); Block *B5 = &BL[b5]; Span *U5 = &UB(b5);
    u64 *x5 = xcalloc(B5->size, sizeof(u64)); int n14 = 0;
    for (int e = 0; e < I5->R; e++) { if (I5->ev[e] != eig_of(0, 1)) continue; n14++; u64 g = rndp();
        for (int k = 0; k < I5->R; k++) { u64 w = mulm(g, I5->E[(size_t)e * I5->R + k]); if (!w) continue;
            for (int s = 0; s < B5->size; s++) if (U5->rows[(size_t)k * B5->size + s]) x5[s] = addm(x5[s], mulm(w, U5->rows[(size_t)k * B5->size + s])); } }
    LOG("weight 5: %d highest weight vectors of type 14; X5 = a random combination", n14);
    Copy CX; copy_bfs(&CX, "14", 5, 0, 1, x5, 1, GENS[CUR[gT]].v);
    static u64 RJ[14][7][7];
    for (int a = 0; a < 14; a++) rep_matrix(&CY, &BL[GENS[CUR[a]].bi], GENS[CUR[a]].v, RJ[a]);
    NLET = 0;                               /* letters: X5 (14), Y (7), omega, J (14) */
    for (int k = 0; k < 14; k++) { LB[NLET] = &BL[block_of(5, CX.w[k][0], CX.w[k][1])]; LETV[NLET] = CX.v[k]; LW[NLET] = 5; snprintf(LNAME[NLET], 8, "X%d", k + 1); NLET++; }
    for (int k = 0; k < 7; k++) { LB[NLET] = &BL[block_of(3, CY.w[k][0], CY.w[k][1])]; LETV[NLET] = CY.v[k]; LW[NLET] = 3; snprintf(LNAME[NLET], 8, "Y%d", k + 1); NLET++; }
    LB[NLET] = &BL[GENS[OMEGA_GEN].bi]; LETV[NLET] = GENS[OMEGA_GEN].v; LW[NLET] = 2; snprintf(LNAME[NLET], 8, "W"); NLET++;
    for (int a = 0; a < 14; a++) { LB[NLET] = &BL[GENS[CUR[a]].bi]; LETV[NLET] = GENS[CUR[a]].v; LW[NLET] = 1; snprintf(LNAME[NLET], 8, "J%d", a + 1); NLET++; }
    { u64 one = 1; MV vac = mv_single(0, 0, 0, &one); record_mono(NULL, 0, &vac);
      int seq[8]; dfs(seq, 0, 0, &vac, NLET - 1); mv_free(&vac); }
    int nwords = NMONO;
    { int nc0 = NMONO;
      for (int l1 = 0; l1 < NLET; l1++) for (int l2 = l1 + 1; l2 < NLET; l2++) {
          if (LW[l1] + LW[l2] != TOP + 1) continue; if (LB[l1]->w0 + LB[l2]->w0 || LB[l1]->w1 + LB[l2]->w1) continue;
          MV b = mv_single(LB[l2]->n, LB[l2]->w0, LB[l2]->w1, LETV[l2]); MV c = mv_prod(LB[l1], LETV[l1], &b, 1); mv_free(&b);
          int seq[2] = {l1, l2}; record_mono(seq, 2, &c); MSEQ[NMONO - 1][0] = -2; mv_free(&c); }
      LOG("commutator words of degree %d: %d", TOP + 1, NMONO - nc0); }
    LOG("monomials of torus weight zero and degree <= %d: %d (%ld products)", TOP, nwords, NNODE);
    nmod_mat_t A, X; nmod_mat_init(A, D0 ? D0 : 1, NMONO, (mp_limb_t)P);
    for (int m = 0; m < NMONO; m++) for (int q = 0; q < D0; q++) nmod_mat_entry(A, q, m) = MCLS[(size_t)m * D0 + q];
    nmod_mat_init(X, NMONO, NMONO, (mp_limb_t)P); slong nul = nmod_mat_nullspace(X, A);
    LOG("relations among the monomials and the commutator words: %ld (rank %ld of %d)", (long)nul, (long)(NMONO - nul), D0);
    /* the arrow model: 48 random combinations of the relations among the monomials (without the commutator words) */
    slong nul1;
    { nmod_mat_t A1, X1; nmod_mat_init(A1, D0 ? D0 : 1, nwords, (mp_limb_t)P); nmod_mat_init(X1, nwords, nwords, (mp_limb_t)P);
      for (int m = 0; m < nwords; m++) for (int q = 0; q < D0; q++) nmod_mat_entry(A1, q, m) = MCLS[(size_t)m * D0 + q];
      nul1 = nmod_mat_nullspace(X1, A1);
      LOG("relations among the monomials: %ld (rank of the monomials %ld of %d)", (long)nul1, (long)(nwords - nul1), D0);
      RELNUL = nul1; NRELZ = (int)(nul1 < 48 ? nul1 : 48); RELZ = xcalloc((size_t)(NRELZ ? NRELZ : 1) * NMONO, sizeof(u64));
      for (int k = 0; k < NRELZ; k++) for (slong j = 0; j < nul1; j++) { u64 g = rndp(); for (int m = 0; m < nwords; m++) { u64 x = nmod_mat_entry(X1, m, j); if (x) RELZ[(size_t)k * NMONO + m] = addm(RELZ[(size_t)k * NMONO + m], mulm(g, x)); } }
      nmod_mat_clear(A1); nmod_mat_clear(X1); }
    /* the representations: 1, 7 (the copy Y), 14 (the currents, model of X5), 27 (a copy at weight 2) */
    REP[0].dim = 1; REP[0].w[0][0] = REP[0].w[0][1] = 0; memset(REP[0].R, 0, sizeof REP[0].R);
    rep_from_copy(&REP[1], &CY, 0); rep_from_copy(&REP[2], &CX, 1);
    { int b2 = block_of(2, 2, 0); Iso *I2 = iso_get(b2); Block *B2 = &BL[b2]; Span *U2 = &UB(b2); u64 *v = xcalloc(B2->size, sizeof(u64)); int n27 = 0;
      for (int e = 0; e < I2->R; e++) { if (I2->ev[e] != eig_of(2, 0)) continue; n27++;
          for (int k = 0; k < I2->R; k++) { u64 w = I2->E[(size_t)e * I2->R + k]; if (!w) continue; for (int s = 0; s < B2->size; s++) if (U2->rows[(size_t)k * B2->size + s]) v[s] = addm(v[s], mulm(w, U2->rows[(size_t)k * B2->size + s])); } }
      if (n27 != 1) DIE("weight 2: %d copies of 27", n27);
      Copy C27; copy_bfs(&C27, "27", 2, 2, 0, v, 0, NULL); rep_from_copy(&REP[3], &C27, 0); free(v); }
    for (int x = 0; x < 14; x++) for (int c = 0; c < 7; c++) for (int b = 0; b < 7; b++) if (RJ[x][c][b] != REP[1].R[x][c][b]) DIE("rep mismatch");
    printf(", \"dim_E_mod_OU\": %d, \"monomials\": %d, \"commutator_words\": %d, \"relations\": %ld, \"relations_with_commutators\": %ld, \"arrows\": [", D0, nwords, NMONO - nwords, (long)nul1, (long)nul);
    JFIRST = 1;
    if (shapes[0]) { char tc[512]; snprintf(tc, sizeof tc, "%s", shapes); char *sv; for (char *t = strtok_r(tc, ",", &sv); t; t = strtok_r(NULL, ",", &sv)) write_general(prefix, t); }
    printf("]");
    if (loopspec) loop_main(prefix, loopspec, X, nul);
    nmod_mat_clear(A); nmod_mat_clear(X);
}
