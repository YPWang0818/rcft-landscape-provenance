/* zhu.c -- No. 298: the finite systems for the lowest weight h of a second summand of V_{A6 + omega_1} restricted to U, and the
 * Cartan quotient of Zhu's algebra at the trivial torus weight, modulo one prime ideal of F = Q(sqrt -11) (any prime < 2^62; the
 * Singular scripts it writes need p < 2^31).  Run by voaclass.exotic.c298_split.
 *
 *   c298_zhu INPUT TOP PREFIX [ucache=FILE] ITEM ...
 *
 * INPUT is the input of c298_cert (the 14 currents, omega and the seed reduced at the ideal).  U is built as in c298_cert: the seed is
 * replaced by the basis of its g2-orbit Y, U_n (n <= min(TOP, 5), every torus block) is the span of the raising letters on the U_k,
 * k < n (every candidate reduced against the basis found so far: an exact span); for TOP = 6 only the 13 blocks (6; delta), delta = 0
 * or a root of g2, are built (only (6; 0) without the items common and case); they are all the blocks of weight 6 that the relations
 * below use.  ucache=FILE stores the U
 * blocks (reused when FILE exists and matches p and TOP).  E = U[0]_{<=TOP} (torus weight 0) in the coordinates of the pivots of the
 * reduced row echelon bases of the blocks.
 *
 * The relations (as elements of E): a o b (O(U)), a * b, and the reduced commutators sum_{k<i} binom(i-1,k) a_(k) b (i = wt a) for
 * a in U[-lambda], b in U[lambda], computed as products in V_{A6} and checked to lie in U (a random functional on every block).
 * Every product used is computed, none is assumed.  Items:
 *
 *   common                     the rank of O(U) + span{a * b : b of positive torus weight} (closed under * with U[0]_1, U[0]_2):
 *                              the relations valid on the highest weight space of every top
 *   case:NAME:A,B:TOPS:RSPEC   the Cartan quotient Zf(nu0), nu0 = (A,B) (Dynkin labels), for a top whose G2-types are TOPS
 *                              (e.g. 7, 1+7, 2x14): E modulo O(U), a * b (nu0 + lambda not a weight of the types up to nu0),
 *                              the reduced commutators (nu0 +- lambda both not weights), (x - nu0(x)) * z, closed under * with
 *                              U[0]_1, U[0]_2 from both sides.  Writes PREFIX_NAME.sing (ideals P: chi(1) = 1, chi(omega * b) =
 *                              h chi(b) (the pencil, linear in chi); M: chi(a * b) = chi(a) chi(b); K: the Schur conditions at nu0
 *                              and the rank conditions rank [chi(a * b)] <= dim T_mu (random projected minors); RSPEC "none"
 *                              omits K) and PREFIX_NAME.pencil (the pencil: class of 1, classes of omega * b and of b).
 *   arrows:SHAPE               the arrow model of a top SHAPE (e.g. 1+7): the letters J (currents), omega, Y, X5 (the g2-orbit of a
 *                              highest weight vector of type 14 at weight 5, a random combination of those in U[(0,1)]_5) act on T
 *                              by Clebsch-Gordan maps times unknown scalars; the relations sum_m z_m m in O(U) among the
 *                              torus-weight-zero monomials m of degree <= TOP (and the commutator words of degree TOP + 1) give
 *                              sum z_m rho(m) = 0.  Writes PREFIX_arrows_SHAPE.sing (48 random combinations of the relations).
 *   ublocks                    only the U blocks (their dimensions); with ucache=FILE they are stored
 *   loopu:L,R                  the loop model of a top with sigma_0 = 27 (any multiplicities of the other types): PREFIX_loops.txt,
 *                              PREFIX_eqs.sing (the equations in h and the loop variables after the linear elimination of the
 *                              longest loops).
 *
 * Output: one JSON object on stdout; log on stderr.  Linear algebra modulo p by FLINT; products of residues by Shoup multiplication. */
#define main c298_cert_main_unused
#include "cert.c"
#undef main
#include <flint/nmod_poly.h>
#include <flint/nmod_poly_factor.h>

#define UB(bi) (SP[0][bi])                  /* the U span of a block (index) */
#define BU(Bp) (SP[0][(Bp) - BL])           /* the U span of a block (pointer) */
static u64 shoupmul(u64 a, u64 b, u64 bs) { return n_mulmod_shoup(b, a, bs, P); }      /* a * b with bs = precomp(b) */
static u64 powm(u64 a, u64 e) { return nmod_pow_ui(a, e, MOD); }

/* ================================================================ U blocks ================================================== */
static const int DL13[13][2] = {{0,0},{2,-1},{-2,1},{-3,2},{3,-2},{-1,1},{1,-1},{1,0},{-1,0},{3,-1},{-3,1},{0,1},{0,-1}};
static void seven_plet(void) {                      /* the seed -> the basis of its g2-orbit (as c298_cert) */
    int seed = -1;
    for (int g = 0; g < NGEN; g++) if (GENS[g].g == 3) seed = g;
    if (seed < 0) DIE("no seed");
    Span *X = xcalloc((size_t)NB, sizeof(Span)); for (int b = 0; b < NB; b++) span_init(&X[b], BL[b].size);
    span_add(&X[GENS[seed].bi], GENS[seed].v, 1);
    orbit_close(X, 3);
    int dim = 0; for (int b = 0; b < NB; b++) if (BL[b].n == 3) dim += X[b].rank;
    LOG("seven-plet orbit: dimension %d", dim); if (dim != 7) DIE("seven-plet");
    Gen *G2 = xcalloc((size_t)(NGEN + 7), sizeof(Gen)); int k = 0;
    for (int g = 0; g < NGEN; g++) if (g != seed) G2[k++] = GENS[g];
    for (int b = 0; b < NB; b++) if (BL[b].n == 3) for (int i = 0; i < X[b].rank; i++) {
        G2[k].g = 3; G2[k].bi = b; G2[k].v = xmalloc(sizeof(u64) * BL[b].size);
        memcpy(G2[k].v, X[b].rows + (size_t)i * BL[b].size, sizeof(u64) * BL[b].size); k++; }
    GENS = G2; NGEN = k; NB_GEN = k;
    for (int b = 0; b < NB; b++) span_free(&X[b]); free(X);
}
static int NACT6;                                   /* the number of blocks of weight 6 built (13, or 1: (6; 0) only) */
static int load_ucache(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    u64 p; int top, nb, nact;
    if (fread(&p, sizeof p, 1, f) != 1 || fread(&top, sizeof top, 1, f) != 1 || fread(&nb, sizeof nb, 1, f) != 1 || fread(&nact, sizeof nact, 1, f) != 1) DIE("ucache header");
    if (p != P || top != TOP || nb != NB || nact < NACT6) { fclose(f); LOG("ucache %s does not match (p, TOP, blocks): rebuilt", path); return 0; }
    for (int b = 0; b < NB; b++) {
        int hdr[4]; if (fread(hdr, sizeof(int), 4, f) != 4) DIE("ucache block");
        if (hdr[0] != BL[b].n || hdr[1] != BL[b].w0 || hdr[2] != BL[b].w1) DIE("ucache block order");
        Span *s = &UB(b); span_free(s); span_init(s, BL[b].size); if (!hdr[3]) continue;
        s->rank = s->cap = hdr[3]; s->piv = xmalloc(sizeof(int) * hdr[3]); s->rows = xmalloc(sizeof(u64) * (size_t)hdr[3] * BL[b].size);
        if (fread(s->piv, sizeof(int), hdr[3], f) != (size_t)hdr[3] || fread(s->rows, sizeof(u64), (size_t)hdr[3] * BL[b].size, f) != (size_t)hdr[3] * BL[b].size) DIE("ucache rows");
    }
    fclose(f); LOG("U blocks loaded from %s", path); return 1;
}
static void save_ucache(const char *path) {
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) DIE("cannot write %s", tmp);
    fwrite(&P, sizeof P, 1, f); fwrite(&TOP, sizeof TOP, 1, f); fwrite(&NB, sizeof NB, 1, f); fwrite(&NACT6, sizeof NACT6, 1, f);
    for (int b = 0; b < NB; b++) { Span *s = &UB(b); int hdr[4] = {BL[b].n, BL[b].w0, BL[b].w1, s->rank}; fwrite(hdr, sizeof(int), 4, f);
        if (s->rank) { fwrite(s->piv, sizeof(int), s->rank, f); fwrite(s->rows, sizeof(u64), (size_t)s->rank * BL[b].size, f); } }
    fclose(f); if (rename(tmp, path)) DIE("rename %s", tmp);
}
/* exact span building: each chunk of candidates is reduced against the current reduced echelon basis (one matrix product), the nonzero
   residues are brought to reduced echelon form and appended, and the old rows are cleared at the new pivot columns (a second product);
   at the end the rows are sorted by their pivots, so the basis is the reduced row echelon form of the span (unique) */
static void span_append_reduced(Span *T, const u64 *V, int ns, int size) {
    if (ns <= 0) return;
    if (T->rank == 0) { span_add(T, V, ns); return; }
    int r = T->rank;
    nmod_mat_t C, Rw, Pm; nmod_mat_init(C, ns, r, (mp_limb_t)P); nmod_mat_init(Rw, r, size, (mp_limb_t)P); nmod_mat_init(Pm, ns, size, (mp_limb_t)P);
    for (int v = 0; v < ns; v++) for (int i = 0; i < r; i++) nmod_mat_entry(C, v, i) = V[(size_t)v * size + T->piv[i]];
    for (int i = 0; i < r; i++) memcpy(Rw->rows[i], T->rows + (size_t)i * size, sizeof(u64) * size);
    nmod_mat_mul(Pm, C, Rw);
    int nn = 0;
    for (int v = 0; v < ns; v++) { int nz = 0; u64 *pm = Pm->rows[v]; const u64 *x = V + (size_t)v * size;
        for (int j = 0; j < size; j++) { pm[j] = nmod_sub(x[j], pm[j], MOD); if (pm[j]) nz = 1; }
        if (nz) { if (nn != v) memcpy(Pm->rows[nn], pm, sizeof(u64) * size); nn++; } }
    nmod_mat_clear(C); nmod_mat_clear(Rw);
    if (!nn) { nmod_mat_clear(Pm); return; }
    nmod_mat_t Z; nmod_mat_init(Z, nn, size, (mp_limb_t)P);
    for (int v = 0; v < nn; v++) memcpy(Z->rows[v], Pm->rows[v], sizeof(u64) * size);
    nmod_mat_clear(Pm);
    slong r2 = nmod_mat_rref(Z);
    if (r2 > 0) {
        int *np = xmalloc(sizeof(int) * r2);
        for (slong k = 0; k < r2; k++) { np[k] = -1; for (int j = 0; j < size; j++) if (nmod_mat_entry(Z, k, j)) { np[k] = j; break; } }
        nmod_mat_t Oc, Zw, Up; nmod_mat_init(Oc, r, r2, (mp_limb_t)P); nmod_mat_init(Zw, r2, size, (mp_limb_t)P); nmod_mat_init(Up, r, size, (mp_limb_t)P);
        int any = 0;
        for (int i = 0; i < r; i++) for (slong k = 0; k < r2; k++) { u64 x = T->rows[(size_t)i * size + np[k]]; nmod_mat_entry(Oc, i, k) = x; if (x) any = 1; }
        for (slong k = 0; k < r2; k++) memcpy(Zw->rows[k], Z->rows[k], sizeof(u64) * size);
        if (any) { nmod_mat_mul(Up, Oc, Zw);
            for (int i = 0; i < r; i++) { u64 *t = T->rows + (size_t)i * size; const u64 *u = Up->rows[i]; for (int j = 0; j < size; j++) if (u[j]) t[j] = nmod_sub(t[j], u[j], MOD); } }
        if (r + r2 > T->cap) { T->cap = (int)(r + r2) + 64; T->rows = realloc(T->rows, sizeof(u64) * (size_t)T->cap * size); T->piv = realloc(T->piv, sizeof(int) * T->cap);
            if (!T->rows || !T->piv) DIE("span realloc"); }
        for (slong k = 0; k < r2; k++) { memcpy(T->rows + (size_t)(r + k) * size, Z->rows[k], sizeof(u64) * size); T->piv[r + k] = np[k]; }
        T->rank = r + (int)r2;
        nmod_mat_clear(Oc); nmod_mat_clear(Zw); nmod_mat_clear(Up); free(np);
    }
    nmod_mat_clear(Z);
}
static int cmp_piv_rows_size; static const int *cmp_piv_rows_piv;
static int cmp_piv(const void *a, const void *b) { int x = cmp_piv_rows_piv[*(const int *)a], y = cmp_piv_rows_piv[*(const int *)b]; return (x > y) - (x < y); }
static void span_sort(Span *T, int size) {
    int r = T->rank; if (r < 2) return;
    int *ord = xmalloc(sizeof(int) * r); for (int i = 0; i < r; i++) ord[i] = i;
    cmp_piv_rows_piv = T->piv; cmp_piv_rows_size = size; qsort(ord, r, sizeof(int), cmp_piv);
    u64 *rows = xmalloc(sizeof(u64) * (size_t)r * size); int *piv = xmalloc(sizeof(int) * r);
    for (int i = 0; i < r; i++) { memcpy(rows + (size_t)i * size, T->rows + (size_t)ord[i] * size, sizeof(u64) * size); piv[i] = T->piv[ord[i]]; }
    free(T->rows); free(T->piv); T->rows = rows; T->piv = piv; T->cap = r; free(ord);
}
static void build_block_exact(int b, int n) {         /* U_n at block b: the span of every raising letter on every U_k, k < n */
    Block *D = &BL[b]; Span *T = &UB(b);
    for (int g = 0; g < NGEN; g++) {
        Block *A = &BL[GENS[g].bi]; int gw = GENS[g].g;
        for (int k = 0; k < n; k++) {
            int m = gw + k - n - 1; if (m > gw - 2) continue;
            int si = block_of(k, D->w0 - A->w0, D->w1 - A->w1); if (si < 0) continue;
            Span *src = &UB(si); if (src->rank == 0) continue;
            Block *S = &BL[si];
            int chunk = (int)((size_t)(32u << 20) / (size_t)(D->size ? D->size : 1)); if (chunk < 32) chunk = 32;
            for (int c0 = 0; c0 < src->rank; c0 += chunk) {
                int ns = src->rank - c0 < chunk ? src->rank - c0 : chunk;
                u64 *out = apply_rows(g, m, S, src, D, c0, ns);
                span_append_reduced(T, out, ns, D->size);
                free(out);
            }
        }
    }
    span_sort(T, D->size);
}
static long DIMUN[TOPMAX + 1];
static void build_u(const char *cache, int all13) {
    ACTIVE = xcalloc((size_t)NB, 1);
    NACT6 = 0;
    if (TOP >= 6) for (int i = 0; i < (all13 ? 13 : 1); i++) { int b = block_of(6, DL13[i][0], DL13[i][1]); if (b >= 0) { ACTIVE[b] = 1; NACT6++; } }
    for (int f = 0; f < 3; f++) { SP[f] = xcalloc((size_t)NB, sizeof(Span)); for (int b = 0; b < NB; b++) span_init(&SP[f][b], BL[b].size); }
    if (!(cache && load_ucache(cache))) {
        int b0 = block_of(0, 0, 0); u64 one = 1; span_add(&UB(b0), &one, 1);
        for (int n = 1; n <= TOP; n++) {
            double t0 = now();
            for (int b = 0; b < NB; b++) {
                if (BL[b].n != n) continue;
                if (n <= 5 || ACTIVE[b]) build_block_exact(b, n);
            }
            long dim = 0; for (int b = 0; b < NB; b++) if (BL[b].n == n) dim += UB(b).rank;
            LOG("U_%d: dimension %ld%s [%.0f s]", n, dim, n > 5 ? (NACT6 == 13 ? " (the 13 blocks (6; delta))" : " (the block (6; 0))") : "", now() - t0);
        }
        if (cache) save_ucache(cache);
    }
    for (int n = 0; n <= TOP; n++) { DIMUN[n] = 0; for (int b = 0; b < NB; b++) if (BL[b].n == n) DIMUN[n] += UB(b).rank; }
}

/* ================================================================ E = U[0]_{<=TOP} ========================================= */
static int DIMU;                 /* dim U[0]_{<=TOP} */
static int OFFU[TOPMAX + 2];     /* coordinate offsets per weight */
static int ZB[TOPMAX + 1];       /* block index of (n; 0, 0) */
static int *PIVIDX[TOPMAX + 1];  /* per weight: state index -> pivot row or -1 */
static u64 *RHO[TOPMAX + 1];     /* a random functional on each weight-zero block */
static u64 *RHOROW[TOPMAX + 1];  /* rho . row_i */
static int OMEGA_GEN = -1;
static void index_u(void) {
    DIMU = 0;
    for (int n = 0; n <= TOP; n++) {
        OFFU[n] = DIMU; ZB[n] = block_of(n, 0, 0);
        Block *Z = ZB[n] >= 0 ? &BL[ZB[n]] : NULL;
        int r = Z ? UB(ZB[n]).rank : 0; DIMU += r;
        if (!Z) continue;
        Span *U = &UB(ZB[n]);
        PIVIDX[n] = xmalloc(sizeof(int) * Z->size); for (int s = 0; s < Z->size; s++) PIVIDX[n][s] = -1;
        for (int i = 0; i < r; i++) PIVIDX[n][U->piv[i]] = i;
        RHO[n] = xmalloc(sizeof(u64) * Z->size); for (int s = 0; s < Z->size; s++) RHO[n][s] = rndp();
        RHOROW[n] = xcalloc((size_t)(r ? r : 1), sizeof(u64));
        for (int i = 0; i < r; i++) { u64 a = 0; for (int s = 0; s < Z->size; s++) a = addm(a, mulm(RHO[n][s], U->rows[(size_t)i * Z->size + s])); RHOROW[n][i] = a; }
    }
    OFFU[TOP + 1] = DIMU;
    LOG("U[0] dimensions by weight: %d %d %d %d %d %d %d (weights <= %d), total %d", OFFU[1] - OFFU[0], OFFU[2] - OFFU[1], OFFU[3] - OFFU[2],
        TOP >= 3 ? OFFU[4] - OFFU[3] : 0, TOP >= 4 ? OFFU[5] - OFFU[4] : 0, TOP >= 5 ? OFFU[6] - OFFU[5] : 0, TOP >= 6 ? OFFU[7] - OFFU[6] : 0, TOP, DIMU);
}

static i64 binom_(int n, int k) { if (k < 0 || k > n) return 0; i64 r = 1; for (int i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }

enum { CIRC, STAR, COMM };
static int NPROJ = 8;
/* coordinates (in E) of P(a, b) for the na rows a (over block A, weight i) and nb rows b (over block S, weight j):
   CIRC: sum_{k=0}^{i} binom(i,k) a_(k-2) b;  STAR: sum_{k=0}^{i} binom(i,k) a_(k-1) b;  COMM: sum_{k=0}^{i-1} binom(i-1,k) a_(k) b.
   out: na*nb rows of DIMU, row index a*nb + b.  Returns 0 if a component lies above weight TOP (out untouched).  Every component is
   checked to lie in U (the random functional of the target block). */
static long NCHECK, NPROD;
static int product(Block *A, const u64 *ar, int na, Block *S, const u64 *br, int nb, int kind, u64 *out) {
    int i = A->n, j = S->n, shift = kind == CIRC ? 2 : (kind == STAR ? 1 : 0);
    int kmax = kind == COMM ? i - 1 : i;
    if (A->w0 + S->w0 != 0 || A->w1 + S->w1 != 0) DIE("product: weights do not add to zero");
    for (int k = 0; k <= kmax; k++) { int m = k - shift, nt = j + i - m - 1; if (nt > TOP) return 0; }
    memset(out, 0, sizeof(u64) * (size_t)na * nb * DIMU);
    if (i == 0) {          /* a = a multiple of the vacuum: 1_(m) b = delta_{m,-1} b */
        for (int k = 0; k <= kmax; k++) {
            int m = k - shift; if (m != -1) continue;
            u64 coef = (u64)(binom_(i, k) % (i64)P);
            if (ZB[j] < 0 || &BL[ZB[j]] != S) DIE("vacuum product outside weight zero");
            Span *U = &BU(S);
            for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) {
                u64 *o = out + ((size_t)a * nb + b) * DIMU;
                u64 sc = mulm(ar[(size_t)a * A->size], coef);
                for (int q = 0; q < U->rank; q++) o[OFFU[j] + q] = addm(o[OFFU[j] + q], mulm(sc, br[(size_t)b * S->size + U->piv[q]]));
            }
        }
        return 1;
    }
    for (int k = 0; k <= kmax; k++) {
        int m = k - shift, nt = j + i - m - 1;
        if (nt < 0) continue;
        i64 cf = kind == COMM ? binom_(i - 1, k) : binom_(i, k);
        if (!cf) continue;
        if (ZB[nt] < 0) continue;
        Block *D = &BL[ZB[nt]];
        int r = UB(ZB[nt]).rank, W = r + 1;              /* coordinates + the check */
        int *used = xmalloc(sizeof(int) * A->size); int nu = 0;
        for (int t = 0; t < A->size; t++) { int z = 0; for (int a = 0; a < na; a++) if (ar[(size_t)a * A->size + t]) { z = 1; break; } if (z) used[nu++] = t; }
        if (!nu) { free(used); continue; }
        nmod_mat_t Y, Am, R;
        nmod_mat_init(Y, nu, (slong)nb * W, (mp_limb_t)P);
        for (int u = 0; u < nu; u++) {
            int t = used[u];
            i64 ne = key_mode(D, A->enc + (size_t)t * KL, m, S);
            for (i64 e = 0; e < ne; e++) {
                i64 nv = BUF.num[e] % (i64)P; if (nv < 0) nv += (i64)P;
                if (BUF.den[e] != 1) { i64 dv = BUF.den[e] % (i64)P; if (dv < 0) dv += (i64)P; nv = (i64)mulm((u64)nv, invm((u64)dv)); }
                if (!nv) continue;
                int d = BUF.rows[e], s = BUF.cols[e];
                int pq = PIVIDX[nt][d];
                u64 rv = mulm((u64)nv, RHO[nt][d]);
                u64 nvs = n_mulmod_precomp_shoup((u64)nv, P), rvs = n_mulmod_precomp_shoup(rv, P);
                for (int b = 0; b < nb; b++) {
                    u64 x = br[(size_t)b * S->size + s]; if (!x) continue;
                    if (pq >= 0) { mp_limb_t *y = &nmod_mat_entry(Y, u, (slong)b * W + pq); *y = addm(*y, shoupmul(x, (u64)nv, nvs)); }
                    mp_limb_t *c = &nmod_mat_entry(Y, u, (slong)b * W + r); *c = addm(*c, shoupmul(x, rv, rvs));
                }
            }
        }
        nmod_mat_init(Am, na, nu, (mp_limb_t)P);
        for (int a = 0; a < na; a++) for (int u = 0; u < nu; u++) nmod_mat_entry(Am, a, u) = ar[(size_t)a * A->size + used[u]];
        nmod_mat_init(R, na, (slong)nb * W, (mp_limb_t)P);
        nmod_mat_mul(R, Am, Y);
        u64 cfm = (u64)(cf % (i64)P);
        for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) {
            u64 *o = out + ((size_t)a * nb + b) * DIMU + OFFU[nt];
            u64 chk = 0;
            for (int q = 0; q < r; q++) { u64 v = nmod_mat_entry(R, a, (slong)b * W + q); chk = addm(chk, mulm(v, RHOROW[nt][q])); o[q] = addm(o[q], mulm(v, cfm)); }
            u64 cv = nmod_mat_entry(R, a, (slong)b * W + r);
            NCHECK++;
            if (cv != chk) DIE("a product component leaves U (weight %d, mode %d, A=(%d;%d,%d), S=(%d;%d,%d))", nt, m, A->n, A->w0, A->w1, S->n, S->w0, S->w1);
        }
        nmod_mat_clear(Y); nmod_mat_clear(Am); nmod_mat_clear(R); free(used);
    }
    NPROD += (long)na * nb;
    return 1;
}

/* ---------------- spans in E ---------------- */
static void span_copy(Span *d, const Span *s) { span_init(d, s->ncols); if (s->rank) span_add(d, s->rows, s->rank); }
static int topw(const u64 *v) { for (int n = TOP; n >= 0; n--) for (int q = OFFU[n]; q < OFFU[n + 1]; q++) if (v[q]) return n; return -1; }
static void add_rows(Span *sp, const u64 *rows, int n) { for (int c = 0; c < n; c += 256) span_add(sp, rows + (size_t)c * DIMU, n - c < 256 ? n - c : 256); }

/* products of the basis of E: MT[a][b] for wt a + wt b <= TOP (both orders) */
static u64 **MT; static int *WTU;
static u64 *mt(int a, int b) { return MT[(size_t)a * DIMU + b]; }
static void build_mult(void) {
    MT = xcalloc((size_t)DIMU * DIMU, sizeof(u64 *));
    WTU = xmalloc(sizeof(int) * (DIMU ? DIMU : 1));
    for (int n = 0; n <= TOP; n++) for (int q = OFFU[n]; q < OFFU[n + 1]; q++) WTU[q] = n;
    long cnt = 0;
    for (int g = 0; g <= TOP; g++) for (int n = 0; g + n <= TOP; n++) {
        if (ZB[g] < 0 || ZB[n] < 0) continue;
        Block *A = &BL[ZB[g]], *S = &BL[ZB[n]];
        int na = UB(ZB[g]).rank, nb = UB(ZB[n]).rank; if (!na || !nb) continue;
        u64 *out = xmalloc(sizeof(u64) * (size_t)na * nb * DIMU);
        if (!product(A, UB(ZB[g]).rows, na, S, UB(ZB[n]).rows, nb, STAR, out)) DIE("mult product out of range");
        for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) {
            u64 *v = xmalloc(sizeof(u64) * DIMU); memcpy(v, out + ((size_t)a * nb + b) * DIMU, sizeof(u64) * DIMU);
            MT[(size_t)(OFFU[g] + a) * DIMU + OFFU[n] + b] = v; cnt++;
        }
        free(out);
    }
    LOG("products of the basis of E (wt a + wt b <= %d): %ld", TOP, cnt);
}

/* an echelon basis with pivots at the LAST nonzero coordinate (coordinates ordered by weight): its rows of top weight <= T span every
   element of the span of top weight <= T; the non-pivot columns are a complement of minimal weights */
static void rev_echelon(const Span *sp, u64 **rows_out, int *n_out, int **piv_out) {
    int r = sp->rank; u64 *rv = xmalloc(sizeof(u64) * (size_t)(r ? r : 1) * DIMU);
    for (int i = 0; i < r; i++) for (int q = 0; q < DIMU; q++) rv[(size_t)i * DIMU + q] = sp->rows[(size_t)i * DIMU + (DIMU - 1 - q)];
    Span t; span_init(&t, DIMU); if (r) span_add(&t, rv, r);
    for (int i = 0; i < t.rank; i++) for (int q = 0; q < DIMU; q++) rv[(size_t)i * DIMU + q] = t.rows[(size_t)i * DIMU + (DIMU - 1 - q)];
    if (piv_out) { *piv_out = xmalloc(sizeof(int) * (size_t)(t.rank > 0 ? t.rank : 1)); for (int i = 0; i < t.rank; i++) (*piv_out)[i] = DIMU - 1 - t.piv[i]; }
    *rows_out = rv; *n_out = t.rank; span_free(&t);
}
/* closure of a span under * with U[0]_1 and U[0]_2 (from both sides, or from the left only); every product within weight TOP */
static void close_span(Span *sp, int left_only) {
    for (int it = 0; it < 50; it++) {
        int r0 = sp->rank;
        u64 *rv; int nr; rev_echelon(sp, &rv, &nr, NULL);
        for (int n = 1; n <= 2; n++) {
            if (ZB[n] < 0) continue;
            int lim = OFFU[TOP - n + 1];                 /* coordinates of weight <= TOP - n */
            int k = 0; int *sel = xmalloc(sizeof(int) * (nr ? nr : 1));
            for (int i = 0; i < nr; i++) { int tv = topw(rv + (size_t)i * DIMU); if (tv >= 0 && tv + n <= TOP) sel[k++] = i; }
            if (!k) { free(sel); continue; }
            nmod_mat_t V, M, R; nmod_mat_init(V, k, lim, (mp_limb_t)P);
            for (int i = 0; i < k; i++) for (int u = 0; u < lim; u++) nmod_mat_entry(V, i, u) = rv[(size_t)sel[i] * DIMU + u];
            nmod_mat_init(M, lim, DIMU, (mp_limb_t)P); nmod_mat_init(R, k, DIMU, (mp_limb_t)P);
            u64 *buf = xmalloc(sizeof(u64) * (size_t)k * DIMU);
            for (int c = OFFU[n]; c < OFFU[n + 1]; c++) for (int side = left_only ? 1 : 0; side < 2; side++) {
                for (int u = 0; u < lim; u++) { u64 *pr = side == 0 ? mt(u, c) : mt(c, u); if (!pr) DIE("closure: missing product");
                    for (int q = 0; q < DIMU; q++) nmod_mat_entry(M, u, q) = pr[q]; }
                nmod_mat_mul(R, V, M);
                for (int i = 0; i < k; i++) for (int q = 0; q < DIMU; q++) buf[(size_t)i * DIMU + q] = nmod_mat_entry(R, i, q);
                for (int c0 = 0; c0 < k; c0 += 512) span_add(sp, buf + (size_t)c0 * DIMU, k - c0 < 512 ? k - c0 : 512);
            }
            free(buf); nmod_mat_clear(V); nmod_mat_clear(M); nmod_mat_clear(R); free(sel);
        }
        free(rv);
        if (sp->rank == r0) break;
    }
}

/* ---------------- G2 weights (Dynkin labels; alpha_1 = (2,-1) short, alpha_2 = (-3,2) long) ---------------- */
static const int SHORT[3][2] = {{2, -1}, {-1, 1}, {1, 0}}, LONG[3][2] = {{-3, 2}, {3, -1}, {0, 1}};
typedef struct { int n; int w[64][2]; int mult[64]; } WSet;
static void ws_add(WSet *s, int a, int b, int mult) {
    for (int i = 0; i < s->n; i++) if (s->w[i][0] == a && s->w[i][1] == b) { s->mult[i] += mult; return; }
    if (s->n == 64) DIE("WSet full");
    s->w[s->n][0] = a; s->w[s->n][1] = b; s->mult[s->n] = mult; s->n++;
}
static int ws_mult(const WSet *s, int a, int b) { for (int i = 0; i < s->n; i++) if (s->w[i][0] == a && s->w[i][1] == b) return s->mult[i]; return 0; }
static void ws_irrep(WSet *s, const char *nm, int m) {        /* the weights of 1, 7, 14, 27 with multiplicity m */
    if (!strcmp(nm, "1")) { ws_add(s, 0, 0, m); return; }
    if (!strcmp(nm, "7")) { ws_add(s, 0, 0, m); for (int i = 0; i < 3; i++) { ws_add(s, SHORT[i][0], SHORT[i][1], m); ws_add(s, -SHORT[i][0], -SHORT[i][1], m); } return; }
    if (!strcmp(nm, "14")) { ws_add(s, 0, 0, 2 * m); for (int i = 0; i < 3; i++) { ws_add(s, SHORT[i][0], SHORT[i][1], m); ws_add(s, -SHORT[i][0], -SHORT[i][1], m);
            ws_add(s, LONG[i][0], LONG[i][1], m); ws_add(s, -LONG[i][0], -LONG[i][1], m); } return; }
    if (!strcmp(nm, "27")) {   /* 7 (x) 7 = 1 + 7 + 14 + 27 */
        WSet t; t.n = 0; WSet s7; s7.n = 0; ws_irrep(&s7, "7", 1);
        for (int i = 0; i < s7.n; i++) for (int j = 0; j < s7.n; j++) ws_add(&t, s7.w[i][0] + s7.w[j][0], s7.w[i][1] + s7.w[j][1], s7.mult[i] * s7.mult[j]);
        WSet sub; sub.n = 0; ws_irrep(&sub, "1", 1); ws_irrep(&sub, "7", 1); ws_irrep(&sub, "14", 1);
        for (int i = 0; i < t.n; i++) { int mm = t.mult[i] - ws_mult(&sub, t.w[i][0], t.w[i][1]); if (mm > 0) ws_add(s, t.w[i][0], t.w[i][1], m * mm); }
        return;
    }
    DIE("irrep %s", nm);
}
static int height_pos(int a0, int a1) {  /* w > 0 in the height order: w = A alpha_1 + B alpha_2, A = 2w0 + 3w1, B = w0 + 2w1 */
    int A = 2 * a0 + 3 * a1, B = a0 + 2 * a1; int h = A + B;
    return h > 0 || (h == 0 && A > 0);
}
static void hw_of(const char *nm, int *a, int *b) {
    if (!strcmp(nm, "1")) { *a = 0; *b = 0; } else if (!strcmp(nm, "7")) { *a = 1; *b = 0; }
    else if (!strcmp(nm, "14")) { *a = 0; *b = 1; } else if (!strcmp(nm, "27")) { *a = 2; *b = 0; } else DIE("irrep %s", nm);
}
/* multiplicity of tau = (ta, tb) in rho (x) sigma (Brauer-Klimyk), rho in {1, 7, 14, 27}, sigma = (sa, sb) */
static int bk_mult(const char *rho, int sa, int sb, int ta, int tb) {
    WSet w; w.n = 0; ws_irrep(&w, rho, 1); int tot = 0;
    for (int i = 0; i < w.n; i++) {
        int v0 = sa + w.w[i][0] + 1, v1 = sb + w.w[i][1] + 1, sg = 1;
        for (int it = 0; it < 64; it++) {
            if (v0 < 0) { int c = v0; v0 -= 2 * c; v1 += c; sg = -sg; }
            else if (v1 < 0) { int c = v1; v0 += 3 * c; v1 -= 2 * c; sg = -sg; }
            else break;
        }
        if (v0 <= 0 || v1 <= 0) continue;
        if (v0 - 1 == ta && v1 - 1 == tb) tot += sg * w.mult[i];
    }
    return tot;
}
static int cas3(int a, int b) { return 2 * a * a + 6 * a * b + 6 * b * b + 10 * a + 18 * b; }   /* 3 (lambda, lambda + 2 rho) */

/* the currents, their invariant form K (x_(1) y = K(x, y) 1), the Casimir C = sum Kinv[a][b] x_b(0) x_a(0) on U blocks */
static int NCUR, CUR[14]; static u64 KINV[14][14]; static u64 CSCALE;   /* eigenvalue of C on tau = CSCALE * cas3(tau) */
static u64 eig_of(int a, int b) { return mulm(CSCALE, (u64)cas3(a, b)); }
typedef struct { int done, R; u64 *ev; u64 *E; } Iso;   /* E: R x R, row e = coordinates (U basis) of an eigenvector, eigenvalue ev[e] */
static Iso *ISO;
static void currents_setup(void) {
    NCUR = 0; for (int g = 0; g < NGEN; g++) if (GENS[g].g == 1) { if (NCUR == 14) DIE("more than 14 currents"); CUR[NCUR++] = g; }
    if (NCUR != 14) DIE("%d currents", NCUR);
    Block *V0 = &BL[block_of(0, 0, 0)]; if (V0->size != 1) DIE("vacuum block");
    nmod_mat_t K, Ki; nmod_mat_init(K, 14, 14, (mp_limb_t)P); nmod_mat_init(Ki, 14, 14, (mp_limb_t)P);
    for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) {
        Block *A = &BL[GENS[CUR[a]].bi], *S = &BL[GENS[CUR[b]].bi];
        if (A->w0 + S->w0 || A->w1 + S->w1) continue;
        u64 o = 0; apply_mode(A, GENS[CUR[a]].v, 1, S, GENS[CUR[b]].v, 1, V0, &o, 1);
        nmod_mat_entry(K, a, b) = o;
    }
    for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) if (nmod_mat_entry(K, a, b) != nmod_mat_entry(K, b, a)) DIE("current form not symmetric");
    if (!nmod_mat_inv(Ki, K)) DIE("current form degenerate");
    for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) KINV[a][b] = nmod_mat_entry(Ki, a, b);
    nmod_mat_clear(K); nmod_mat_clear(Ki);
    ISO = xcalloc((size_t)NB, sizeof(Iso));
}
static void casimir_matrix(Block *B, nmod_mat_t Cm) {      /* Cm (R x R): C(r_k) = sum_l Cm[k][l] r_l */
    Span *U = &BU(B); int R = U->rank, n = B->n;
    u64 *acc = xcalloc((size_t)R * B->size, sizeof(u64));
    for (int b = 0; b < 14; b++) {
        Block *Xb = &BL[GENS[CUR[b]].bi];
        int di = block_of(n, B->w0 + Xb->w0, B->w1 + Xb->w1); if (di < 0) continue;
        Block *D = &BL[di];
        u64 *y = xcalloc((size_t)R * D->size, sizeof(u64));
        apply_mode(Xb, GENS[CUR[b]].v, 0, B, U->rows, R, D, y, 1);
        for (int a = 0; a < 14; a++) { if (!KINV[a][b]) continue;
            Block *Xa = &BL[GENS[CUR[a]].bi]; if (Xa->w0 + Xb->w0 || Xa->w1 + Xb->w1) DIE("Kinv pairs non-opposite weights");
            apply_mode(Xa, GENS[CUR[a]].v, 0, D, y, R, B, acc, KINV[a][b]); }
        free(y);
    }
    u64 *rho = xmalloc(sizeof(u64) * B->size); for (int s = 0; s < B->size; s++) rho[s] = rndp();
    u64 *rr = xmalloc(sizeof(u64) * (R ? R : 1));
    for (int k = 0; k < R; k++) { u64 t = 0; for (int s = 0; s < B->size; s++) t = addm(t, mulm(rho[s], U->rows[(size_t)k * B->size + s])); rr[k] = t; }
    for (int k = 0; k < R; k++) {
        const u64 *v = acc + (size_t)k * B->size; u64 lhs = 0, rhs = 0;
        for (int s = 0; s < B->size; s++) lhs = addm(lhs, mulm(rho[s], v[s]));
        for (int l = 0; l < R; l++) { u64 c = v[U->piv[l]]; nmod_mat_entry(Cm, k, l) = c; rhs = addm(rhs, mulm(c, rr[l])); }
        if (lhs != rhs) DIE("Casimir leaves U on block (%d;%d,%d)", B->n, B->w0, B->w1);
    }
    free(acc); free(rho); free(rr);
}
static Iso *iso_get(int bi) {
    Iso *I = &ISO[bi]; if (I->done) return I;
    Block *B = &BL[bi]; int R = UB(bi).rank; I->done = 1; I->R = R;
    if (!R) return I;
    nmod_mat_t Cm; nmod_mat_init(Cm, R, R, (mp_limb_t)P); casimir_matrix(B, Cm);
    nmod_poly_t mp; nmod_poly_init(mp, (mp_limb_t)P); nmod_mat_minpoly(mp, Cm);
    nmod_poly_factor_t fc; nmod_poly_factor_init(fc); nmod_poly_factor(fc, mp);
    I->ev = xmalloc(sizeof(u64) * R); I->E = xmalloc(sizeof(u64) * (size_t)R * R); int got = 0;
    for (slong f = 0; f < fc->num; f++) {
        if (nmod_poly_degree(fc->p + f) != 1 || fc->exp[f] != 1) DIE("Casimir on (%d;%d,%d) not split semisimple", B->n, B->w0, B->w1);
        u64 c0 = nmod_poly_get_coeff_ui(fc->p + f, 0), c1 = nmod_poly_get_coeff_ui(fc->p + f, 1);
        u64 e = mulm(c0 ? P - c0 : 0, invm(c1));
        nmod_mat_t A, X; nmod_mat_init(A, R, R, (mp_limb_t)P); nmod_mat_init(X, R, R, (mp_limb_t)P);
        for (int i = 0; i < R; i++) for (int j = 0; j < R; j++) nmod_mat_entry(A, i, j) = nmod_mat_entry(Cm, j, i);
        for (int i = 0; i < R; i++) nmod_mat_entry(A, i, i) = nmod_sub(nmod_mat_entry(A, i, i), e, MOD);
        slong nl = nmod_mat_nullspace(X, A);
        for (slong c = 0; c < nl; c++) { for (int i = 0; i < R; i++) I->E[(size_t)got * R + i] = nmod_mat_entry(X, i, c); I->ev[got++] = e; }
        nmod_mat_clear(A); nmod_mat_clear(X);
    }
    if (got != R) DIE("eigenvectors %d of %d on (%d;%d,%d)", got, R, B->n, B->w0, B->w1);
    nmod_poly_factor_clear(fc); nmod_poly_clear(mp); nmod_mat_clear(Cm);
    return I;
}
static void iso_report(int bi) {      /* the eigenvalue multiset of a block, named by the highest weights */
    Iso *I = iso_get(bi); Block *B = &BL[bi];
    fprintf(stderr, "           block (%d;%d,%d) dim %d:", B->n, B->w0, B->w1, I->R);
    u64 seen[64]; int ns = 0;
    for (int e = 0; e < I->R; e++) { int k; for (k = 0; k < ns; k++) if (seen[k] == I->ev[e]) break; if (k < ns) continue; if (ns < 64) seen[ns++] = I->ev[e];
        int cnt = 0; for (int f = 0; f < I->R; f++) if (I->ev[f] == I->ev[e]) cnt++;
        const char *nm = NULL; char buf[32]; for (int a = 0; a <= 12 && !nm; a++) for (int b = 0; a + b <= 12; b++) if (eig_of(a, b) == I->ev[e]) { snprintf(buf, sizeof buf, "(%d,%d)", a, b); nm = buf; break; }
        fprintf(stderr, " %sx%d", nm ? nm : "?", cnt); }
    fputc('\n', stderr);
}
typedef struct { int n; u64 v[128]; } ESet;          /* a set of Casimir eigenvalues */
static int es_has(const ESet *s, u64 e) { for (int i = 0; i < s->n; i++) if (s->v[i] == e) return 1; return 0; }
static void es_add(ESet *s, u64 e) { if (!es_has(s, e)) { if (s->n == 128) DIE("ESet full"); s->v[s->n++] = e; } }
static void es_tensor(ESet *s, const char *rho, int sa, int sb) {     /* the eigenvalues of the irreps in rho (x) sigma */
    for (int a = 0; a <= 12; a++) for (int b = 0; a + b <= 12; b++) if (bk_mult(rho, sa, sb, a, b) > 0) es_add(s, eig_of(a, b));
}

/* ---------------- the star and commutator relations by the torus weight lambda of b ---------------- */
typedef struct { int w0, w1; Span star, comm; } LamSp;
static LamSp *LAM; static int NLAM;
static LamSp *lam_get(int w0, int w1) {
    for (int i = 0; i < NLAM; i++) if (LAM[i].w0 == w0 && LAM[i].w1 == w1) return &LAM[i];
    LAM = realloc(LAM, sizeof(LamSp) * (NLAM + 1)); if (!LAM) DIE("lam");
    LamSp *L = &LAM[NLAM++]; L->w0 = w0; L->w1 = w1; span_init(&L->star, DIMU); span_init(&L->comm, DIMU); return L;
}

/* classes modulo a span (rref): class(v)[k] = v[comp[k]] - sum_i v[piv_i] row_i[comp[k]]; PI = the DIMU x d matrix of this map */
typedef struct { int d; int *comp; u64 *PI; } Quot;
static void quot_init(Quot *Q, const Span *sp) {
    int d = DIMU - sp->rank; Q->d = d; Q->comp = xmalloc(sizeof(int) * (d ? d : 1));
    char *isp = xcalloc(DIMU ? DIMU : 1, 1); for (int i = 0; i < sp->rank; i++) isp[sp->piv[i]] = 1;
    int *cidx = xmalloc(sizeof(int) * (DIMU ? DIMU : 1)); int k = 0;
    for (int q = 0; q < DIMU; q++) { cidx[q] = -1; if (!isp[q]) { cidx[q] = k; Q->comp[k++] = q; } }
    Q->PI = xcalloc((size_t)DIMU * (d ? d : 1), sizeof(u64));
    for (int q = 0; q < DIMU; q++) if (cidx[q] >= 0) Q->PI[(size_t)q * d + cidx[q]] = 1;
    for (int i = 0; i < sp->rank; i++) { const u64 *r = sp->rows + (size_t)i * DIMU; u64 *pi = Q->PI + (size_t)sp->piv[i] * d;
        for (int kk = 0; kk < d; kk++) { u64 x = r[Q->comp[kk]]; pi[kk] = x ? P - x : 0; } }
    free(isp); free(cidx);
}
static void quot_free(Quot *Q) { free(Q->comp); free(Q->PI); }
static void class_of(const Quot *Q, const u64 *v, u64 *cls) {
    int d = Q->d; for (int k = 0; k < d; k++) cls[k] = 0;
    for (int q = 0; q < DIMU; q++) { u64 x = v[q]; if (!x) continue; const u64 *pi = Q->PI + (size_t)q * d;
        u64 xs = n_mulmod_precomp_shoup(x, P); for (int k = 0; k < d; k++) if (pi[k]) cls[k] = addm(cls[k], shoupmul(pi[k], x, xs)); }
}
static void class_unit(const Quot *Q, int q, u64 *cls) { memcpy(cls, Q->PI + (size_t)q * Q->d, sizeof(u64) * Q->d); }
static void print_lin(FILE *f, const u64 *cls, int d) {   /* sum cls_k x(k) */
    int any = 0;
    for (int k = 0; k < d; k++) if (cls[k]) { fprintf(f, "%s%llu*x(%d)", any ? "+" : "", (unsigned long long)cls[k], k + 1); any = 1; }
    if (!any) fprintf(f, "0");
}

static u64 *OMB; static int NLOW2;                   /* omega * b, b in U[0]_{<=TOP-2} */
static u64 CMAT[2][2];                               /* the Cartan basis of U[0]_1 against the Dynkin labels */
static u64 *OUTB; static size_t OUTCAP;
static int RANK_CIRC, RANK_COMMON_PRODUCTS;          /* ranks before the closure */
static Span CIRC0;                                   /* span{a o b} before the closure */
static void need(size_t n) { if (n > OUTCAP) { free(OUTB); OUTCAP = n; OUTB = xmalloc(sizeof(u64) * OUTCAP); } }

static void setup(int with_lam, Span *ideal0) {
    span_init(ideal0, DIMU);
    long ncirc = 0;
    for (int i = 1; i < TOP; i++) for (int j = 0; j < TOP - i; j++)
        for (int b = 0; b < NB; b++) {
            Block *S = &BL[b]; if (S->n != j || !UB(b).rank) continue;
            int ai = block_of(i, -S->w0, -S->w1); if (ai < 0 || !UB(ai).rank) continue;
            Block *A = &BL[ai];
            need((size_t)UB(ai).rank * UB(b).rank * DIMU);
            if (product(A, UB(ai).rows, UB(ai).rank, S, UB(b).rows, UB(b).rank, CIRC, OUTB)) { add_rows(ideal0, OUTB, UB(ai).rank * UB(b).rank); ncirc += (long)UB(ai).rank * UB(b).rank; }
        }
    LOG("O(U): %ld vectors a o b, rank %d of %d", ncirc, ideal0->rank, DIMU);
    RANK_CIRC = ideal0->rank; span_copy(&CIRC0, ideal0);
    if (with_lam) for (int i = 1; i <= TOP; i++) for (int j = 1; j <= TOP + 1 - i; j++)
        for (int b = 0; b < NB; b++) {
            Block *S = &BL[b]; if (S->n != j || !UB(b).rank || (S->w0 == 0 && S->w1 == 0)) continue;
            int ai = block_of(i, -S->w0, -S->w1); if (ai < 0 || !UB(ai).rank) continue;
            Block *A = &BL[ai]; LamSp *L = lam_get(S->w0, S->w1);
            int na = UB(ai).rank, nb = UB(b).rank;
            need((size_t)na * nb * DIMU);
            if (i < TOP && j <= TOP - i && product(A, UB(ai).rows, na, S, UB(b).rows, nb, STAR, OUTB)) add_rows(&L->star, OUTB, na * nb);
            if (product(A, UB(ai).rows, na, S, UB(b).rows, nb, COMM, OUTB)) add_rows(&L->comm, OUTB, na * nb);
        }
    LOG("stars and commutators for %d torus weights; %ld products, %ld checked components", NLAM, NPROD, NCHECK);
    build_mult();
    close_span(ideal0, 0);
    LOG("O(U) closed under * with U[0]_1, U[0]_2: rank %d", ideal0->rank);
    /* the Cartan currents against the Dynkin labels */
    if (UB(ZB[1]).rank != 2) DIE("U[0]_1 is not 2-dimensional");
    Block *X1 = &BL[ZB[1]];
    { u64 eig[2][2]; const int al[2][2] = {{2, -1}, {-3, 2}};
      for (int s = 0; s < 2; s++) {
          int ei = block_of(1, al[s][0], al[s][1]); Block *E = &BL[ei];
          u64 *o = xcalloc((size_t)2 * E->size, sizeof(u64));
          for (int rr = 0; rr < 2; rr++) apply_mode(X1, UB(ZB[1]).rows + (size_t)rr * X1->size, 0, E, UB(ei).rows, 1, E, o + (size_t)rr * E->size, 1);
          int jn = UB(ei).piv[0];
          for (int rr = 0; rr < 2; rr++) eig[s][rr] = mulm(o[(size_t)rr * E->size + jn], invm(UB(ei).rows[jn]));
          free(o);
      }
      for (int rr = 0; rr < 2; rr++) { CMAT[rr][0] = addm(addm(eig[0][rr], eig[0][rr]), eig[1][rr]); CMAT[rr][1] = addm(addm(mulm(3, eig[0][rr]), eig[1][rr]), eig[1][rr]); } }
    /* omega * b for b in U[0]_{<=TOP-2} */
    NLOW2 = OFFU[TOP - 1];
    OMB = xmalloc(sizeof(u64) * (size_t)(NLOW2 ? NLOW2 : 1) * DIMU);
    { Block *Om = &BL[GENS[OMEGA_GEN].bi];
      for (int n = 0; n <= TOP - 2; n++) {
          Block *S = &BL[ZB[n]]; int nb = UB(ZB[n]).rank; if (!nb) continue;
          need((size_t)nb * DIMU);
          if (!product(Om, GENS[OMEGA_GEN].v, 1, S, UB(ZB[n]).rows, nb, STAR, OUTB)) DIE("omega product");
          memcpy(OMB + (size_t)OFFU[n] * DIMU, OUTB, sizeof(u64) * (size_t)nb * DIMU);
      } }
    LOG("setup done; %ld products in all", NPROD);
    currents_setup();
    { Iso *I = iso_get(block_of(1, 0, 1)); if (I->R != 1) DIE("adjoint highest weight block");
      CSCALE = mulm(I->ev[0], invm((u64)cas3(0, 1)));
      LOG("Casimir scale fixed on the adjoint; G2 tensor check 7x7 -> 1:%d 7:%d 14:%d 27:%d, 7x14 -> 7:%d 27:%d 64:%d, 27x27 -> 27:%d 64:%d",
          bk_mult("7", 1, 0, 0, 0), bk_mult("7", 1, 0, 1, 0), bk_mult("7", 1, 0, 0, 1), bk_mult("7", 1, 0, 2, 0),
          bk_mult("7", 0, 1, 1, 0), bk_mult("7", 0, 1, 2, 0), bk_mult("7", 0, 1, 1, 1), bk_mult("27", 2, 0, 2, 0), bk_mult("27", 2, 0, 1, 1));
      for (int n = 1; n <= TOP && n <= 5; n++) { int bi = block_of(n, 0, 0); if (bi >= 0) iso_report(bi); bi = block_of(n, 1, 0); if (bi >= 0) iso_report(bi); } }
}

/* the relations common to every top: O(U) + a * b, b of positive torus weight (killing the highest weight space), closed */
static int common_rank(const Span *ideal0) {
    Span sp, s0; span_copy(&sp, ideal0); span_copy(&s0, &CIRC0);
    for (int l = 0; l < NLAM; l++) if (height_pos(LAM[l].w0, LAM[l].w1) && LAM[l].star.rank) { add_rows(&sp, LAM[l].star.rows, LAM[l].star.rank); add_rows(&s0, LAM[l].star.rows, LAM[l].star.rank); }
    int r1 = sp.rank; RANK_COMMON_PRODUCTS = s0.rank; span_free(&s0); close_span(&sp, 0);
    LOG("common relations: O(U) + a * b (b of positive torus weight): rank %d, closed %d, of %d", r1, sp.rank, DIMU);
    int r = sp.rank; span_free(&sp); return r;
}

static FILE *JS; static int JFIRST = 1;          /* the JSON output (stdout) */
#include "zhu_arrows.inc"

/* ================================================================ the Cartan cases ========================================= */
static void run_case(const char *spec, const char *prefix, const Span *ideal0) {
    char name[64], tops[64], rspec[64]; int n0a, n0b;
    if (sscanf(spec, "%63[^:]:%d,%d:%63[^:]:%63s", name, &n0a, &n0b, tops, rspec) != 5) DIE("case syntax: %s", spec);
    /* the weights of the types up to nu0 (height order 1 < 7 < 14 < 27) and dim T_mu of the top */
    WSet wts; wts.n = 0; WSet Tm; Tm.n = 0; int NCOMP = 0; char CNAME[4][8]; int CMULT[4];
    { const char *ord[4] = {"1", "7", "14", "27"}; const int hw[4][2] = {{0, 0}, {1, 0}, {0, 1}, {2, 0}}; int found = 0;
      for (int k = 0; k < 4; k++) { ws_irrep(&wts, ord[k], 1); if (hw[k][0] == n0a && hw[k][1] == n0b) { found = 1; break; } }
      if (!found) DIE("nu0 must be the highest weight of 1, 7, 14 or 27"); }
    { char tc[64]; strcpy(tc, tops); char *sv; for (char *t = strtok_r(tc, "+", &sv); t; t = strtok_r(NULL, "+", &sv)) {
          int m = 1; char *x = strchr(t, 'x'); if (x) { *x = 0; m = atoi(t); t = x + 1; } ws_irrep(&Tm, t, m);
          if (NCOMP == 4) DIE("at most 4 top components"); snprintf(CNAME[NCOMP], 8, "%s", t); CMULT[NCOMP] = m; NCOMP++; } }
    ESet AI[4]; for (int i = 0; i < NCOMP; i++) { AI[i].n = 0; es_tensor(&AI[i], CNAME[i], n0a, n0b); }
    ESet S00; S00.n = 0;
    { const char *nm = (n0a == 0 && n0b == 0) ? "1" : (n0a == 1 && n0b == 0) ? "7" : (n0a == 0 && n0b == 1) ? "14" : "27";
      for (int a = 0; a <= 12; a++) for (int b = 0; a + b <= 12; b++) if (bk_mult(nm, n0a, n0b, a, b) > 0) es_add(&S00, eig_of(a, b)); }
    Span sp; span_copy(&sp, ideal0);
    for (int l = 0; l < NLAM; l++) {
        int a0 = n0a + LAM[l].w0, a1 = n0b + LAM[l].w1, b0 = n0a - LAM[l].w0, b1 = n0b - LAM[l].w1;
        int outp = !ws_mult(&wts, a0, a1), outm = !ws_mult(&wts, b0, b1);
        if (outp && LAM[l].star.rank) add_rows(&sp, LAM[l].star.rows, LAM[l].star.rank);
        if (outp && outm && LAM[l].comm.rank) add_rows(&sp, LAM[l].comm.rows, LAM[l].comm.rank);
    }
    for (int rr = 0; rr < 2; rr++) {               /* (x - nu0(x)) * z, z in U[0]_{<=TOP-1} */
        u64 cv = addm(mulm(CMAT[rr][0], (u64)n0a % P), mulm(CMAT[rr][1], (u64)n0b % P));
        int xg = OFFU[1] + rr;
        u64 *rows = xmalloc(sizeof(u64) * (size_t)OFFU[TOP] * DIMU);
        for (int z = 0; z < OFFU[TOP]; z++) {
            u64 *pr = mt(xg, z); if (!pr) DIE("x*z missing");
            u64 *o = rows + (size_t)z * DIMU; memcpy(o, pr, sizeof(u64) * DIMU);
            o[z] = nmod_sub(o[z], cv, MOD);
        }
        add_rows(&sp, rows, OFFU[TOP]); free(rows);
    }
    close_span(&sp, 0);
    int d = DIMU - sp.rank;
    Quot Q; quot_init(&Q, &sp);
    int *cw = xcalloc(TOP + 1, sizeof(int));       /* minimal weights of a complement (the reversed echelon form) */
    { u64 *rv; int nr; int *pv; rev_echelon(&sp, &rv, &nr, &pv); char *isp = xcalloc(DIMU ? DIMU : 1, 1); for (int i = 0; i < nr; i++) isp[pv[i]] = 1;
      for (int q = 0; q < DIMU; q++) if (!isp[q]) cw[WTU[q]]++; free(isp); free(rv); free(pv); }
    fprintf(stderr, "[%8.1f] case %s nu0=(%d,%d) top %s: quotient dimension %d, complement weights", now() - T0, name, n0a, n0b, tops, d);
    for (int n = 0; n <= TOP; n++) for (int k = 0; k < cw[n]; k++) fprintf(stderr, " %d", n); fputc('\n', stderr);
    char path[1100], ppath[1100]; snprintf(path, sizeof path, "%s_%s.sing", prefix, name); snprintf(ppath, sizeof ppath, "%s_%s.pencil", prefix, name);
    int D1 = d ? d : 1;
    u64 *cls = xmalloc(sizeof(u64) * D1), *cl2 = xmalloc(sizeof(u64) * D1), *cl3 = xmalloc(sizeof(u64) * D1);
    /* the pencil file: d nlow2; class of 1; then per b: class(omega * b), class(b) */
    { FILE *pf = fopen(ppath, "w"); if (!pf) DIE("write %s", ppath);
      fprintf(pf, "%d %d\n", d, NLOW2);
      class_unit(&Q, 0, cls); for (int k = 0; k < d; k++) fprintf(pf, "%s%llu", k ? " " : "", (unsigned long long)cls[k]); fputc('\n', pf);
      for (int b = 0; b < NLOW2; b++) { class_of(&Q, OMB + (size_t)b * DIMU, cls); class_unit(&Q, b, cl2);
          for (int k = 0; k < d; k++) fprintf(pf, "%s%llu", k ? " " : "", (unsigned long long)cls[k]);
          for (int k = 0; k < d; k++) fprintf(pf, " %llu", (unsigned long long)cl2[k]); fputc('\n', pf); }
      fclose(pf); }
    FILE *f = fopen(path, "w"); if (!f) DIE("write %s", path);
    fprintf(f, "option(redSB);\nring R = %llu, (h, x(1..%d)), dp;\n", (unsigned long long)P, D1);
    class_unit(&Q, 0, cls);
    fprintf(f, "ideal P = "); print_lin(f, cls, d); fprintf(f, "-1");
    for (int b = 0; b < NLOW2; b++) {
        class_of(&Q, OMB + (size_t)b * DIMU, cls); class_unit(&Q, b, cl2);
        fprintf(f, ",\n  "); print_lin(f, cls, d); fprintf(f, "-h*("); print_lin(f, cl2, d); fprintf(f, ")");
    }
    fprintf(f, ";\n");
    fprintf(f, "ideal M = 0");                        /* multiplicativity (a one-dimensional highest weight space) */
    long nm = 0;
    for (int a = 1; a < DIMU; a++) for (int b = 1; b < DIMU; b++) {
        u64 *pr = mt(a, b); if (!pr) continue;
        class_of(&Q, pr, cls); class_unit(&Q, a, cl2); class_unit(&Q, b, cl3);
        fprintf(f, ",\n  "); print_lin(f, cls, d); fprintf(f, "-("); print_lin(f, cl2, d); fprintf(f, ")*("); print_lin(f, cl3, d); fprintf(f, ")"); nm++;
    }
    fprintf(f, ";\n");
    fprintf(f, "ideal K = 0");
    long nk = 0, nlin = 0;
    if (strcmp(rspec, "none")) {
        /* Schur at nu0: chi(b) = 0 for b in U[0] of a G2-type outside sigma0 (x) sigma0 */
        u64 *gv = xmalloc(sizeof(u64) * (DIMU ? DIMU : 1));
        for (int j = 1; j <= TOP; j++) { if (ZB[j] < 0) continue; Iso *I = iso_get(ZB[j]);
            for (int e = 0; e < I->R; e++) { if (es_has(&S00, I->ev[e])) continue;
                memset(gv, 0, sizeof(u64) * DIMU); for (int k = 0; k < I->R; k++) gv[OFFU[j] + k] = I->E[(size_t)e * I->R + k];
                class_of(&Q, gv, cls); int nz = 0; for (int k = 0; k < d; k++) if (cls[k]) nz = 1;
                if (nz) { fprintf(f, ",\n  "); print_lin(f, cls, d); nlin++; } } }
        free(gv);
        fprintf(stderr, "           Schur at nu0: %ld nonzero linear conditions chi(b) = 0\n", nlin);
        /* rank conditions: for each weight mu of the top, M(a, b) = chi(a * b), a in U[nu0 - mu], b in U[mu - nu0], is M = sum_i M_i,
           rank M_i <= m_i dim (rho_i)_mu, M_i zero on rows and columns of G2-types outside A_i (rho_i (x) sigma0).  For subsets S, S'
           of the components: rank of the rows outside A_i (i not in S) against the columns outside A_i (i not in S') <=
           sum_{i in S and S'} m_i dim (rho_i)_mu.  Random projected minors on complete sub-blocks. */
        for (int wi = 0; wi < Tm.n; wi++) {
            int mu0 = Tm.w[wi][0], mu1 = Tm.w[wi][1];
            if (mu0 == n0a && mu1 == n0b) continue;
            int lb0 = mu0 - n0a, lb1 = mu1 - n0b;
            int dmu_i[4]; for (int i = 0; i < NCOMP; i++) { WSet t; t.n = 0; ws_irrep(&t, CNAME[i], CMULT[i]); dmu_i[i] = ws_mult(&t, mu0, mu1); }
            int nrow = 0, ncol = 0; int *ri = NULL, *ra = NULL, *cj = NULL, *cb = NULL;
            for (int i = 1; i < TOP; i++) { int ai = block_of(i, -lb0, -lb1); if (ai < 0) continue; int rk = UB(ai).rank;
                ri = realloc(ri, sizeof(int) * (nrow + rk + 1)); ra = realloc(ra, sizeof(int) * (nrow + rk + 1)); for (int a = 0; a < rk; a++) { ri[nrow] = i; ra[nrow] = a; nrow++; } }
            for (int j = 1; j < TOP; j++) { int bi = block_of(j, lb0, lb1); if (bi < 0) continue; int rk = UB(bi).rank;
                cj = realloc(cj, sizeof(int) * (ncol + rk + 1)); cb = realloc(cb, sizeof(int) * (ncol + rk + 1)); for (int b = 0; b < rk; b++) { cj[ncol] = j; cb[ncol] = b; ncol++; } }
            if (!nrow || !ncol) { free(ri); free(ra); free(cj); free(cb); continue; }
            u64 *Lm = xcalloc((size_t)nrow * ncol * D1, sizeof(u64)); char *have = xcalloc((size_t)nrow * ncol, 1);
            int *rstart = xcalloc(TOP + 1, sizeof(int)), *cstart = xcalloc(TOP + 1, sizeof(int));
            for (int r = 0; r < nrow; r++) if (r == 0 || ri[r] != ri[r - 1]) rstart[ri[r]] = r;
            for (int c = 0; c < ncol; c++) if (c == 0 || cj[c] != cj[c - 1]) cstart[cj[c]] = c;
            for (int i = 1; i < TOP; i++) for (int j = 1; i + j <= TOP; j++) {
                int ai = block_of(i, -lb0, -lb1), bi = block_of(j, lb0, lb1); if (ai < 0 || bi < 0) continue;
                Block *A = &BL[ai], *S = &BL[bi]; int na = UB(ai).rank, nb = UB(bi).rank; if (!na || !nb) continue;
                need((size_t)na * nb * DIMU);
                if (!product(A, UB(ai).rows, na, S, UB(bi).rows, nb, STAR, OUTB)) continue;
                for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) {
                    int r = rstart[i] + a, c = cstart[j] + b;
                    class_of(&Q, OUTB + ((size_t)a * nb + b) * DIMU, Lm + ((size_t)r * ncol + c) * D1);
                    have[(size_t)r * ncol + c] = 1;
                }
            }
            Iso *RI[TOPMAX + 1] = {0}, *CI[TOPMAX + 1] = {0};
            for (int i = 1; i < TOP; i++) { int ai = block_of(i, -lb0, -lb1); if (ai >= 0 && UB(ai).rank) RI[i] = iso_get(ai);
                int bi = block_of(i, lb0, lb1); if (bi >= 0 && UB(bi).rank) CI[i] = iso_get(bi); }
            int ncond = 0, nmin = 0, nlin2 = 0; char *seenR[256], *seenC[256]; int seenr[256], ns = 0;
            for (int S = 0; S < (1 << NCOMP); S++) for (int S2 = 0; S2 < (1 << NCOMP); S2++) {
                int rb = 0; for (int i = 0; i < NCOMP; i++) if ((S >> i & 1) && (S2 >> i & 1)) rb += dmu_i[i];
                ESet exR, exC; exR.n = exC.n = 0;
                for (int i = 0; i < NCOMP; i++) { if (!(S >> i & 1)) for (int q = 0; q < AI[i].n; q++) es_add(&exR, AI[i].v[q]);
                                                  if (!(S2 >> i & 1)) for (int q = 0; q < AI[i].n; q++) es_add(&exC, AI[i].v[q]); }
                char *selR = xcalloc(nrow, 1), *selC = xcalloc(ncol, 1);
                for (int r = 0; r < nrow; r++) { Iso *I = RI[ri[r]]; selR[r] = !es_has(&exR, I->ev[ra[r]]); }
                for (int c = 0; c < ncol; c++) { Iso *I = CI[cj[c]]; selC[c] = !es_has(&exC, I->ev[cb[c]]); }
                int dup = -1; for (int k = 0; k < ns; k++) if (!memcmp(seenR[k], selR, nrow) && !memcmp(seenC[k], selC, ncol)) { dup = k; break; }
                if (dup >= 0 && seenr[dup] <= rb) { free(selR); free(selC); continue; }
                int stored = 0; if (ns < 256) { seenR[ns] = selR; seenC[ns] = selC; seenr[ns] = rb; ns++; stored = 1; }
                int sz = rb + 1;
                for (int wa = 1; wa < TOP; wa++) {
                    int nr = 0, nc = 0, nrs = 0, ncs = 0;
                    for (int r = 0; r < nrow; r++) if (ri[r] <= wa) { nr++; nrs += selR[r]; }
                    for (int c = 0; c < ncol; c++) if (cj[c] <= TOP - wa) { nc++; ncs += selC[c]; }
                    if (nrs < sz || ncs < sz) continue;
                    int np = sz == 1 ? d + 2 : NPROJ;
                    for (int pj = 0; pj < np; pj++) {
                        u64 *X = xcalloc((size_t)sz * nr, sizeof(u64)), *Y = xcalloc((size_t)nc * sz, sizeof(u64));
                        for (int r = 0; r < nr; r++) if (selR[r]) { Iso *I = RI[ri[r]]; int R = I->R, r0 = rstart[ri[r]];
                            for (int k = 0; k < sz; k++) { u64 g = rndp();
                                for (int q = 0; q < R; q++) X[(size_t)k * nr + r0 + q] = addm(X[(size_t)k * nr + r0 + q], mulm(g, I->E[(size_t)ra[r] * R + q])); } }
                        for (int c = 0; c < nc; c++) if (selC[c]) { Iso *I = CI[cj[c]]; int R = I->R, c0 = cstart[cj[c]];
                            for (int l = 0; l < sz; l++) { u64 g = rndp();
                                for (int q = 0; q < R; q++) Y[(size_t)(c0 + q) * sz + l] = addm(Y[(size_t)(c0 + q) * sz + l], mulm(g, I->E[(size_t)cb[c] * R + q])); } }
                        u64 *Z = xcalloc((size_t)sz * nc * D1, sizeof(u64));
                        for (int r = 0; r < nr; r++) for (int c = 0; c < nc; c++) {
                            if (!have[(size_t)r * ncol + c]) DIE("incomplete block");
                            const u64 *ent = Lm + ((size_t)r * ncol + c) * D1;
                            for (int k = 0; k < sz; k++) { u64 w = X[(size_t)k * nr + r]; if (!w) continue; u64 *z = Z + ((size_t)k * nc + c) * D1;
                                for (int q = 0; q < d; q++) if (ent[q]) z[q] = addm(z[q], mulm(w, ent[q])); } }
                        u64 *Mf = xcalloc((size_t)sz * sz * D1, sizeof(u64));
                        for (int k = 0; k < sz; k++) for (int c = 0; c < nc; c++) { const u64 *z = Z + ((size_t)k * nc + c) * D1;
                            for (int l = 0; l < sz; l++) { u64 w = Y[(size_t)c * sz + l]; if (!w) continue; u64 *mf = Mf + ((size_t)k * sz + l) * D1;
                                for (int q = 0; q < d; q++) if (z[q]) mf[q] = addm(mf[q], mulm(w, z[q])); } }
                        if (sz == 1) { int nz = 0; for (int q = 0; q < d; q++) if (Mf[q]) nz = 1;
                            if (nz) { fprintf(f, ",\n  "); print_lin(f, Mf, d); nlin2++; } }
                        else { fprintf(f, ",\n  det(matrix(ideal(");
                            for (int k = 0; k < sz; k++) for (int l = 0; l < sz; l++) { if (k || l) fprintf(f, ","); print_lin(f, Mf + ((size_t)k * sz + l) * D1, d); }
                            fprintf(f, "),%d,%d))", sz, sz); nmin++; }
                        nk++; free(X); free(Y); free(Z); free(Mf);
                    }
                }
                ncond++;
                if (!stored) { free(selR); free(selC); }
            }
            for (int k = 0; k < ns; k++) { free(seenR[k]); free(seenC[k]); }
            fprintf(stderr, "           mu=(%d,%d) dims", mu0, mu1); for (int i = 0; i < NCOMP; i++) fprintf(stderr, " %s:%d", CNAME[i], dmu_i[i]);
            fprintf(stderr, ": %d x %d products, %d (S,S') conditions, %d minors, %d linear\n", nrow, ncol, ncond, nmin, nlin2);
            free(Lm); free(have); free(ri); free(ra); free(cj); free(cb); free(rstart); free(cstart);
        }
    }
    fprintf(f, ";\n");
    fprintf(f, "poly V = 1;\nint k; for (k = 1; k <= %d; k++) { V = V * x(k); }\n", D1);
    fprintf(f, "ideal I0 = std(P); print(\"PENCIL dim\"); print(dim(I0)); ideal E0 = eliminate(I0, V); print(\"PENCIL h\"); print(E0); if (E0[1] != 0) { print(factorize(E0[1])); }\n");
    fprintf(f, "ideal I1 = std(P + M); print(\"MULT dim\"); print(dim(I1)); ideal E1 = eliminate(I1, V); print(\"MULT h\"); print(E1); if (E1[1] != 0) { print(factorize(E1[1])); }\n");
    fprintf(f, "ideal I2 = std(P + M + K); print(\"RANK dim\"); print(dim(I2)); ideal E2 = eliminate(I2, V); print(\"RANK h\"); print(E2); if (E2[1] != 0) { print(factorize(E2[1])); }\nquit;\n");
    fclose(f);
    LOG("case %s: wrote %s (%ld multiplicativity equations, %ld rank conditions)", name, path, nm, nk);
    fprintf(JS, "%s{\"name\": \"%s\", \"nu0\": [%d, %d], \"tops\": \"%s\", \"rspec\": \"%s\", \"dim\": %d, \"complement_weights\": [", JFIRST ? "" : ", ", name, n0a, n0b, tops, rspec, d);
    { int first = 1; for (int n = 0; n <= TOP; n++) for (int k = 0; k < cw[n]; k++) { fprintf(JS, "%s%d", first ? "" : ", ", n); first = 0; } }
    fprintf(JS, "], \"one_in_ideal\": %s, \"script\": \"%s\", \"pencil\": \"%s\", \"multiplicativity\": %ld, \"rank_conditions\": %ld, \"schur\": %ld}",
            Q.d == 0 ? "true" : "false", path, ppath, nm, nk, nlin);
    JFIRST = 0;
    free(cls); free(cl2); free(cl3); free(cw); quot_free(&Q); span_free(&sp);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: c298_zhu INPUT TOP PREFIX [ucache=FILE] ITEM ...\n"); return 1; }
    T0 = now(); TOP = atoi(argv[2]); if (TOP < 3 || TOP > 6) DIE("TOP must be 3..6");
    const char *prefix = argv[3], *ucache = NULL;
    int ai0 = 4; if (!strncmp(argv[4], "ucache=", 7)) { ucache = argv[4] + 7; ai0 = 5; }
    int with_lam = 0, want_common = 0, only_u = 0; char shapes[512] = ""; const char *loopspec = NULL;
    for (int i = ai0; i < argc; i++) {
        if (!strncmp(argv[i], "case:", 5)) with_lam = 1;
        else if (!strcmp(argv[i], "common")) { with_lam = 1; want_common = 1; }
        else if (!strncmp(argv[i], "arrows:", 7)) { if (shapes[0]) strncat(shapes, ",", sizeof shapes - strlen(shapes) - 1); strncat(shapes, argv[i] + 7, sizeof shapes - strlen(shapes) - 1); }
        else if (!strncmp(argv[i], "loopu:", 6)) loopspec = argv[i];
        else if (!strcmp(argv[i], "ublocks")) only_u = 1;
        else DIE("unknown item %s", argv[i]);
    }
    RNG = 12345;
    read_input(argv[1]);
    seven_plet();
    for (int g = 0; g < NGEN; g++) if (GENS[g].g == 2) OMEGA_GEN = g;
    if (OMEGA_GEN < 0) DIE("no omega");
    build_u(ucache, with_lam);      /* the relations of the Cartan cases use the 13 blocks (6; delta); the monomials only (6; 0) */
    if (only_u) {                   /* item "ublocks": the dimensions of the U blocks only */
        printf("{\"p\": %llu, \"top\": %d, \"dim_U\": [", (unsigned long long)P, TOP);
        for (int n = 0; n <= TOP; n++) printf("%s%ld", n ? ", " : "", DIMUN[n]);
        printf("], \"time_s\": %.1f}\n", now() - T0); return 0;
    }
    index_u();
    Span ideal0; setup(with_lam, &ideal0);
    JS = stdout;
    printf("{\"p\": %llu, \"top\": %d, \"dim_U\": [", (unsigned long long)P, TOP);
    for (int n = 0; n <= TOP; n++) printf("%s%ld", n ? ", " : "", DIMUN[n]);
    printf("], \"dim_U0\": ["); for (int n = 0; n <= TOP; n++) printf("%s%d", n ? ", " : "", OFFU[n + 1] - OFFU[n]);
    printf("], \"dim_E\": %d, \"rank_circ\": %d, \"rank_OU\": %d", DIMU, RANK_CIRC, ideal0.rank);
    if (want_common) { int rc = common_rank(&ideal0); printf(", \"rank_common_products\": %d, \"rank_common\": %d", RANK_COMMON_PRODUCTS, rc); }
    printf(", \"cases\": [");
    for (int i = ai0; i < argc; i++) if (!strncmp(argv[i], "case:", 5)) run_case(argv[i] + 5, prefix, &ideal0);
    printf("]");
    if (shapes[0] || loopspec) arrows_main(prefix, shapes, loopspec, &ideal0);
    printf(", \"products\": %ld, \"checked_components\": %ld, \"time_s\": %.1f}\n", NPROD, NCHECK, now() - T0);
    return 0;
}
