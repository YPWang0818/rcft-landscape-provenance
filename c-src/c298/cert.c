/* cert: closure of the raising-word span of the algebra U of No. 298 modulo one prime ideal of F = Q(sqrt -11), weights <= TOP,
 * for primes p < 2^62 (residues in 64 bits; written by voaclass.exotic.c298_cert).
 *
 *   c298_cert INPUT TOP [p0] [allmodes] [t7 W0 W1]
 *
 * Letters: the 14 currents, omega, the seven-plet Y (the g2-orbit of the seed); all their modes.
 * W'_n (n <= TOP, every torus block) = the span of ALL raising letters (x_(m<=-1), omega_(m<=0), y_(m<=1)) on W'_k, k < n:
 * exact row reduction mod p of every candidate, so W'_n is the reduction of the raising-word span.
 * Closure: the non-raising modes (target weight between 0 and the source weight, L_0 excepted) of the letters map every basis
 * row of W'_n into W'_{n'} (membership by the reduced echelon form); every failure is counted.  Without "allmodes" only a
 * generating set of the non-raising letters is applied: x_(0), x_(1) (all currents), L_1, L_2 and y_(2), y_(3), y_(5) for the
 * highest-weight vector of Y (the others follow modulo p by [f_(0), y_(m)] = (f_(0) y)_(m), [L_1, y_(n)] = (4 - n) y_(n+1),
 * [x_(1), x'_(m-1)] = [x, x']_(m), [L_1, L_(m-1)] = (2 - m) L_m); above TOP (the blocks of "t7") x_(1), L_1, L_2, y_(3), y_(5)
 * of every letter.
 * "t7 W0 W1" (with TOP = 5): in addition the 13 blocks (6; (W0,W1) + delta), delta in {0} and the roots of g2, and the block
 * (7; (W0,W1)); the spans there are computed by a random compression and then every candidate is verified (an exact span).
 * "p0" (one prime ideal): R'_n = the span of the raising letters on N_1 = the non-adjoint part of V_1 under g2 (rank lower bound
 * by random compression), N'_n = the monomial span of {currents, omega, Y, X5} (negative modes only; X5 = the g2-orbit of the
 * highest-weight vector of the 14 in span{y_(0) y'}; rank lower bound), per block rank W' + rank R' >= size and rank N' >= rank W',
 * and the nullity of the conditions x_(0) (root vectors), x_(1) (all currents) on N'_n[0] (an upper bound for the commutant of g2).
 * Output: one JSON object on stdout; log on stderr.  A port to 64-bit residues of the program of the original computation
 * (same letters, blocks, spans and checks; random compressions by a different generator). */
#include "core.h"

static int NB_GEN;
static int REDUCED = 1;   /* number of letters after the orbit replacement */

/* rows (ns x D->size, u64 reduced) -> u64 copy without zero rows; returns count */
static int compact_rows(const u64 *out, int ns, int size, u64 *dst) {
    int k = 0;
    for (int v = 0; v < ns; v++) {
        const u64 *r = out + (size_t)v * size; int nz = 0;
        for (int j = 0; j < size; j++) if (r[j]) { nz = 1; break; }
        if (!nz) continue;
        for (int j = 0; j < size; j++) dst[(size_t)k * size + j] = (u64)r[j];
        k++;
    }
    return k;
}

/* number of rows of V (ns x size, u64 reduced) not in the span S (rref) */
static long not_in_span_f(const Span *S, const u64 *V, int ns, int size, char *flag) {
    if (ns == 0) return 0;
    long bad = 0;
    if (flag) memset(flag, 0, ns);
    if (S->rank == 0) { for (int v = 0; v < ns; v++) for (int j = 0; j < size; j++) if (V[(size_t)v * size + j]) { bad++; if (flag) flag[v] = 1; break; } return bad; }
    nmod_mat_t C, R, Pm; nmod_mat_init(C, ns, S->rank, (mp_limb_t)P); nmod_mat_init(R, S->rank, size, (mp_limb_t)P); nmod_mat_init(Pm, ns, size, (mp_limb_t)P);
    for (int v = 0; v < ns; v++) for (int i = 0; i < S->rank; i++) nmod_mat_entry(C, v, i) = V[(size_t)v * size + S->piv[i]];
    for (int i = 0; i < S->rank; i++) for (int j = 0; j < size; j++) nmod_mat_entry(R, i, j) = S->rows[(size_t)i * size + j];
    nmod_mat_mul(Pm, C, R);
    for (int v = 0; v < ns; v++) for (int j = 0; j < size; j++) if (nmod_mat_entry(Pm, v, j) != V[(size_t)v * size + j]) { bad++; if (flag) flag[v] = 1; break; }
    nmod_mat_clear(C); nmod_mat_clear(R); nmod_mat_clear(Pm);
    return bad;
}
static long not_in_span(const Span *S, const u64 *V, int ns, int size) { return not_in_span_f(S, V, ns, size, NULL); }

/* the spans: W (index 0), R (1), N (2) per block */
static Span *SP[3];

/* add candidates "letter g, mode m, rows of span k at block si" into an accumulator; exact (batches into span_add) or compressed */
typedef struct { int exact; Span *dst; int size; u64 *batch; int nbt, bsz; nmod_mat_t Cm; int kc; } Acc;
static void acc_init(Acc *a, Span *dst, int size, int exact, int kc) {
    a->exact = exact; a->dst = dst; a->size = size; a->nbt = 0;
    if (exact) { a->bsz = 4096 * 1024 / (size ? size : 1); if (a->bsz < 256) a->bsz = 256; if (a->bsz > 4096) a->bsz = 4096; a->batch = xmalloc(sizeof(u64) * (size_t)a->bsz * size); }
    else { a->kc = kc; a->batch = NULL; nmod_mat_init(a->Cm, kc, size, (mp_limb_t)P); }
}
static void acc_add(Acc *a, const u64 *out, int ns) {
    int size = a->size;
    if (a->exact) {
        for (int v = 0; v < ns; v++) {
            const u64 *r = out + (size_t)v * size; int nz = 0;
            for (int j = 0; j < size; j++) if (r[j]) { nz = 1; break; }
            if (!nz) continue;
            for (int j = 0; j < size; j++) a->batch[(size_t)a->nbt * size + j] = (u64)r[j];
            if (++a->nbt == a->bsz) { span_add(a->dst, a->batch, a->nbt); a->nbt = 0; }
        }
    } else {
        nmod_mat_t Rr, Vc, Pr; nmod_mat_init(Rr, a->kc, ns, (mp_limb_t)P); nmod_mat_init(Vc, ns, size, (mp_limb_t)P); nmod_mat_init(Pr, a->kc, size, (mp_limb_t)P);
        for (int i = 0; i < a->kc; i++) for (int v = 0; v < ns; v++) nmod_mat_entry(Rr, i, v) = (mp_limb_t)rndp();
        for (int v = 0; v < ns; v++) for (int j = 0; j < size; j++) nmod_mat_entry(Vc, v, j) = out[(size_t)v * size + j];
        nmod_mat_mul(Pr, Rr, Vc); nmod_mat_add(a->Cm, a->Cm, Pr);
        nmod_mat_clear(Rr); nmod_mat_clear(Vc); nmod_mat_clear(Pr);
    }
}
static void acc_done(Acc *a) {
    int size = a->size;
    if (a->exact) { if (a->nbt) span_add(a->dst, a->batch, a->nbt); free(a->batch); }
    else {
        u64 *rows = xmalloc(sizeof(u64) * (size_t)a->kc * size);
        for (int i = 0; i < a->kc; i++) for (int j = 0; j < size; j++) rows[(size_t)i * size + j] = (u64)nmod_mat_entry(a->Cm, i, j);
        span_add(a->dst, rows, a->kc); free(rows); nmod_mat_clear(a->Cm);
    }
}

/* apply letter g, mode m to the rows of span src (block si), into block D; calls acc or returns rows in *outp */
static u64 *apply_rows(int g, int m, Block *S, const Span *src, Block *D, int c0, int ns) {
    Block *A = &BL[GENS[g].bi];
    u64 *out = xcalloc((size_t)ns * D->size, sizeof(u64));
    apply_mode(A, GENS[g].v, m, S, src->rows + (size_t)c0 * S->size, ns, D, out, 1);
    return out;
}

/* raising candidates into block D (weight n) for span family f; generator filter: all letters (f = W, R) or negative modes
   of letters plus X5 (f = N, handled by the caller through mode filter) */
static char *ACTIVE;   /* blocks of weight >= 6 that are computed */
/* mode: 0 compressed (rank lower bound), 1 exact batches, 2 compressed then every candidate verified (exact span) */
static void build_block_mode(int f, int b, int n, int mode, int negonly, int kc_hint);
static void build_block(int f, int b, int n, int exact, int negonly) { build_block_mode(f, b, n, exact ? 1 : 0, negonly, 0); }
static void build_block_mode(int f, int b, int n, int mode, int negonly, int kc_hint) {
    Block *D = &BL[b];
    int kc = kc_hint > 0 ? kc_hint : D->size + 16; if (kc > D->size + 16) kc = D->size + 16;
    long added_late = 0, cands = 0;
    for (int pass = 0; pass < (mode == 2 ? 2 : 1); pass++) {
    Acc a;
    if (pass == 0) acc_init(&a, &SP[f][b], D->size, mode == 1, kc);
    for (int g = 0; g < NGEN; g++) {
        Block *A = &BL[GENS[g].bi]; int gw = GENS[g].g;
        for (int k = 0; k < n; k++) {
            int m = gw + k - n - 1;
            if (negonly) { if (m > -1) continue; } else if (m > gw - 2) continue;
            int si = block_of(k, D->w0 - A->w0, D->w1 - A->w1); if (si < 0) continue;
            if (k >= 6 && !ACTIVE[si]) DIE("source block (%d;%d,%d) of (%d;%d,%d) was not computed", k, BL[si].w0, BL[si].w1, n, D->w0, D->w1);
            Span *src = &SP[f][si]; if (src->rank == 0) continue;
            Block *S = &BL[si];
            int chunk = (int)((size_t)(32u << 20) / (size_t)(D->size ? D->size : 1)); if (chunk < 32) chunk = 32;
            for (int c0 = 0; c0 < src->rank; c0 += chunk) {
                int ns = src->rank - c0 < chunk ? src->rank - c0 : chunk;
                u64 *out = apply_rows(g, m, S, src, D, c0, ns);
                if (pass == 0) acc_add(&a, out, ns);
                else {
                    /* verify: every candidate in the span; add the ones that are not */
                    cands += ns;
                    Span *T = &SP[f][b];
                    u64 *o32 = xmalloc(sizeof(u64) * (size_t)ns * D->size); int nn = 0;
                    char *fl = xmalloc(ns); not_in_span_f(T, out, ns, D->size, fl);
                    for (int v = 0; v < ns; v++) {
                        if (!fl[v]) continue;
                        for (int j = 0; j < D->size; j++) o32[(size_t)nn * D->size + j] = (u64)out[(size_t)v * D->size + j];
                        nn++;
                    }
                    if (nn) { added_late += span_add(T, o32, nn); }
                    free(o32); free(fl);
                }
                free(out);
            }
        }
    }
    if (pass == 0) acc_done(&a);
    }
    if (mode == 2) LOG("  block (%d;%d,%d) size %d: rank %d (%ld candidates verified, %ld added in the verification)", n, D->w0, D->w1, D->size, SP[f][b].rank, cands, added_late);
}

/* g2 data: current generators by torus weight */
static int cur_at(int w0, int w1) { for (int g = 0; g < NGEN; g++) if (GENS[g].g == 1 && BL[GENS[g].bi].w0 == w0 && BL[GENS[g].bi].w1 == w1) return g; return -1; }

/* g2-orbit closure of the vectors in spans SPX (weight n) under current zero modes */
static void orbit_close(Span *X, int n) {
    for (int it = 0; it < 30; it++) {
        int grow = 0;
        for (int b = 0; b < NB; b++) {
            Block *S = &BL[b]; if (S->n != n || X[b].rank == 0) continue;
            for (int g = 0; g < NGEN; g++) {
                if (GENS[g].g != 1) continue;
                Block *A = &BL[GENS[g].bi];
                int di = block_of(n, S->w0 + A->w0, S->w1 + A->w1); if (di < 0) continue;
                u64 *out = apply_rows(g, 0, S, &X[b], &BL[di], 0, X[b].rank);
                u64 *o32 = xmalloc(sizeof(u64) * (size_t)X[b].rank * BL[di].size);
                int k = compact_rows(out, X[b].rank, BL[di].size, o32);
                grow += span_add(&X[di], o32, k); free(out); free(o32);
            }
        }
        if (!grow) return;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: i2cert INPUT TOP [p0] [t7 W0 W1]\n"); return 1; }
    T0 = now(); TOP = atoi(argv[2]); if (TOP > TOPMAX) DIE("TOP");
    int p0 = 0, t7 = 0, TW0 = 0, TW1 = 0;
    for (int i = 3; i < argc; i++) { if (!strcmp(argv[i], "p0")) p0 = 1; else if (!strcmp(argv[i], "allmodes")) REDUCED = 0; else if (!strcmp(argv[i], "t7") && i + 2 < argc) { t7 = 1; TW0 = atoi(argv[i + 1]); TW1 = atoi(argv[i + 2]); i += 2; } }
    int FULL = TOP; if (t7) { if (TOP != 5) DIE("t7 needs TOP 5"); TOP = 7; }
    RNG = 12345;
    read_input(argv[1]);
    ACTIVE = xcalloc((size_t)NB, 1);
    int TB = -1, B00 = -1;
    if (t7) {
        static const int DL[13][2] = {{0,0},{2,-1},{-2,1},{-3,2},{3,-2},{-1,1},{1,-1},{1,0},{-1,0},{3,-1},{-3,1},{0,1},{0,-1}};
        for (int i = 0; i < 13; i++) { int b = block_of(6, TW0 + DL[i][0], TW1 + DL[i][1]); if (b >= 0) ACTIVE[b] = 1; }
        TB = block_of(7, TW0, TW1); if (TB < 0) DIE("target block"); ACTIVE[TB] = 1;
        if (p0) { B00 = block_of(6, 0, 0); ACTIVE[B00] = 1; }
        int na = 0; for (int b = 0; b < NB; b++) na += ACTIVE[b];
        LOG("t7: target (7;%d,%d) size %d; %d active blocks of weight >= 6", TW0, TW1, BL[TB].size, na);
    }
    /* the seven-plet orbit, as in ublocks.c */
    int seed = -1;
    for (int g = 0; g < NGEN; g++) if (GENS[g].g == 3) seed = g;
    if (seed < 0) DIE("no seed");
    {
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
    }
    for (int f = 0; f < 3; f++) { SP[f] = xcalloc((size_t)NB, sizeof(Span)); for (int b = 0; b < NB; b++) span_init(&SP[f][b], BL[b].size); }
    { int b0 = block_of(0, 0, 0); u64 one = 1; span_add(&SP[0][b0], &one, 1); span_add(&SP[2][b0], &one, 1); }
    printf("{\"p\": %llu, \"top\": %d, \"W\": {", (unsigned long long)P, TOP);
    long dimW[TOPMAX + 1] = {0};
    for (int n = 1; n <= TOP; n++) {
        double t0 = now();
        if (n > FULL) {
            for (int b = 0; b < NB; b++) if (BL[b].n == n && ACTIVE[b]) {
                int kc = BL[b].size / 6 + 64;
                build_block_mode(0, b, n, 2, 0, kc);
            }
        } else
        for (int b = 0; b < NB; b++) if (BL[b].n == n) build_block(0, b, n, 1, 0);
        for (int b = 0; b < NB; b++) if (BL[b].n == n) dimW[n] += SP[0][b].rank;
        LOG("W'_%d: dim %ld [%.0f s]", n, dimW[n], now() - t0);
        printf("%s\"%d\": %ld", n > 1 ? ", " : "", n, dimW[n]); fflush(stdout);
    }
    printf("}");
    /* weight-one sanity: W'_1 must be the 14 currents */
    if (dimW[1] != 14) LOG("WARNING: dim W'_1 = %ld", dimW[1]);
    /* closure under every non-raising mode */
    long checked = 0, failed = 0, tested_letters = 0;
    for (int n = 1; n <= TOP; n++) {
        double t0 = now(); long fn = 0;
        for (int b = 0; b < NB; b++) {
            Block *S = &BL[b]; if (S->n != n || SP[0][b].rank == 0) continue;
            if (n > FULL && !ACTIVE[b]) continue;
            for (int g = 0; g < NGEN; g++) {
                Block *A = &BL[GENS[g].bi]; int gw = GENS[g].g;
                for (int m = gw - 1; ; m++) {
                    int n2 = gw + n - m - 1; if (n2 < 0) break;
                    if (gw == 2 && m == 1) continue;                 /* L_0 */
                    if (n > FULL && n2 >= n) continue;               /* above FULL: strictly lowering modes only */
                    if (n > FULL && REDUCED) {
                        /* above FULL every letter is checked on every active block, but only the modes x_(1), L_1, L_2, y_(3), y_(5);
                           x_(m>=2), L_(m>=3), y_(4), y_(m>=6) follow by the commutators above, whose intermediate vectors lie in
                           active blocks (L_1, x'_(1), y_(3) from (7;T) land in (6;T+delta)) or at weight <= FULL */
                        if (gw == 1 && m > 1) continue;
                        if (gw == 2 && m > 3) continue;
                        if (gw == 3 && (m == 4 || m > 5)) continue;
                    }
                    if (n <= FULL && REDUCED) {
                        /* a generating set of the non-raising letters (the rest follow modulo p by commutators, all blocks of
                           weight <= FULL being present): x_(0), x_(1) (all currents), L_1, L_2, and y_(2), y_(3), y_(5) for the
                           highest-weight vector of Y only ((f.y)_(m) = [f_(0), y_(m)]; [L_1, y_(n)] = (4 - n) y_(n+1) since L_1 y = 0;
                           [x_(1), x'_(m-1)] = [x, x']_(m); [L_1, L_(m-1)] = (2 - m) L_m) */
                        if (gw == 1 && m > 1) continue;
                        if (gw == 2 && m > 3) continue;
                        if (gw == 3 && (m == 4 || m > 5 || A->w0 != 1 || A->w1 != 0)) continue;
                    }
                    int di = block_of(n2, S->w0 + A->w0, S->w1 + A->w1); if (di < 0) continue;
                    if (n2 > FULL && !ACTIVE[di]) DIE("closure target (%d;%d,%d) not computed", n2, BL[di].w0, BL[di].w1);
                    Block *D = &BL[di];
                    u64 *out = apply_rows(g, m, S, &SP[0][b], D, 0, SP[0][b].rank);
                    long bad = not_in_span(&SP[0][di], out, SP[0][b].rank, D->size);
                    free(out);
                    checked += SP[0][b].rank; failed += bad; fn += bad; tested_letters++;
                    if (bad) LOG("  FAIL: letter %d (wt %d) mode %d on block (%d;%d,%d) -> (%d;%d,%d): %ld rows", g, gw, m, n, S->w0, S->w1, n2, D->w0, D->w1, bad);
                }
            }
        }
        LOG("closure at weight %d: %ld failures [%.0f s]", n, fn, now() - t0);
    }
    printf(", \"closure\": {\"rows_checked\": %ld, \"letter_block_pairs\": %ld, \"failures\": %ld}", checked, tested_letters, failed);
    if (p0) {
        /* N_1: V_1 minus its adjoint isotypic part.  The adjoint part is W'_1 (multiplicity one); its complement under g2 is the
           image of prod_{c != c_adj} ... -- computed as: the span of x_(0) v, x in g2, v in V_1, together with the closure; simpler:
           N_1 = the orthogonal complement is g2-stable, = the sum of the g2-submodules generated by the weight vectors of V_1 that are
           highest weights of the 7 and the 27.  We take the highest-weight vectors (killed by e1, e2 zero modes) of weights (1,0)
           and (2,0) in V_1 and their orbits. */
        int e1 = cur_at(2 * 1, -1), e2 = cur_at(-3, 2);   /* forms are scaled by D = 1: Dynkin labels */
        if (e1 < 0 || e2 < 0) DIE("simple root currents");
        Span *X = SP[1];
        int hwts[2][2] = {{1, 0}, {2, 0}};
        for (int h = 0; h < 2; h++) {
            int bi = block_of(1, hwts[h][0], hwts[h][1]); if (bi < 0) DIE("hw block");
            Block *B = &BL[bi];
            /* kernel of e1_(0), e2_(0) on V_1[hw] */
            int sz = B->size; u64 *I = xcalloc((size_t)sz * sz, sizeof(u64)); for (int i = 0; i < sz; i++) I[(size_t)i * sz + i] = 1;
            Span Id; span_init(&Id, sz); span_add(&Id, I, sz); free(I);
            int t1 = block_of(1, B->w0 + 2, B->w1 - 1), t2 = block_of(1, B->w0 - 3, B->w1 + 2);
            int c1 = t1 >= 0 ? BL[t1].size : 0, c2 = t2 >= 0 ? BL[t2].size : 0;
            nmod_mat_t M; nmod_mat_init(M, c1 + c2, sz, (mp_limb_t)P);
            if (t1 >= 0) { u64 *o = apply_rows(e1, 0, B, &Id, &BL[t1], 0, sz); for (int v = 0; v < sz; v++) for (int j = 0; j < c1; j++) nmod_mat_entry(M, j, v) = o[(size_t)v * c1 + j]; free(o); }
            if (t2 >= 0) { u64 *o = apply_rows(e2, 0, B, &Id, &BL[t2], 0, sz); for (int v = 0; v < sz; v++) for (int j = 0; j < c2; j++) nmod_mat_entry(M, c1 + j, v) = o[(size_t)v * c2 + j]; free(o); }
            nmod_mat_t K; nmod_mat_init(K, sz, sz, (mp_limb_t)P); slong nul = nmod_mat_nullspace(K, M);
            LOG("N_1: highest-weight vectors of weight (%d,%d) in V_1: %ld", hwts[h][0], hwts[h][1], (long)nul);
            u64 *rows = xmalloc(sizeof(u64) * (size_t)(nul ? nul : 1) * sz);
            for (slong c = 0; c < nul; c++) for (int i = 0; i < sz; i++) rows[(size_t)c * sz + i] = (u64)nmod_mat_entry(K, i, c);
            span_add(&X[bi], rows, (int)nul); free(rows); nmod_mat_clear(M); nmod_mat_clear(K); span_free(&Id);
        }
        orbit_close(X, 1);
        long dn1 = 0; for (int b = 0; b < NB; b++) if (BL[b].n == 1) dn1 += X[b].rank;
        LOG("N_1: dimension %ld (34 expected)", dn1);
        long dimR[TOPMAX + 1] = {0}; dimR[1] = dn1;
        for (int n = 2; n <= TOP; n++) {
            double t0 = now();
            for (int b = 0; b < NB; b++) if (BL[b].n == n && (n <= FULL || ACTIVE[b])) build_block_mode(1, b, n, 0, 0, BL[b].size - SP[0][b].rank + 32);
            for (int b = 0; b < NB; b++) if (BL[b].n == n) dimR[n] += SP[1][b].rank;
            LOG("R'_%d: rank >= %ld [%.0f s]", n, dimR[n], now() - t0);
        }
        /* X5: highest-weight vector of the 14 in span{y_(0) y'} (block (5; 0,1)), then its orbit; added as a letter (TOP >= 5 only:
           below weight 5 the monomials of S' are those of the other letters) */
        if (block_of(5, 0, 1) >= 0) {
            int bi = block_of(5, 0, 1); Block *D = &BL[bi];
            Span Sy; span_init(&Sy, D->size);
            for (int g = 0; g < NGEN; g++) if (GENS[g].g == 3) for (int h = 0; h < NGEN; h++) if (GENS[h].g == 3) {
                Block *A = &BL[GENS[g].bi], *Bh = &BL[GENS[h].bi];
                if (A->w0 + Bh->w0 != 0 || A->w1 + Bh->w1 != 1) continue;
                u64 *out = xcalloc((size_t)D->size, sizeof(u64));
                apply_mode(A, GENS[g].v, 0, Bh, GENS[h].v, 1, D, out, 1);
                u64 *o = xmalloc(sizeof(u64) * D->size); int k = compact_rows(out, 1, D->size, o);
                span_add(&Sy, o, k); free(o); free(out);
            }
            int sz = Sy.rank;
            int t1 = block_of(5, 2, 0), t2 = block_of(5, -3, 3);
            int c1 = t1 >= 0 ? BL[t1].size : 0, c2 = t2 >= 0 ? BL[t2].size : 0;
            nmod_mat_t M; nmod_mat_init(M, c1 + c2, sz, (mp_limb_t)P);
            if (t1 >= 0) { u64 *o = apply_rows(e1, 0, D, &Sy, &BL[t1], 0, sz); for (int v = 0; v < sz; v++) for (int j = 0; j < c1; j++) nmod_mat_entry(M, j, v) = o[(size_t)v * c1 + j]; free(o); }
            if (t2 >= 0) { u64 *o = apply_rows(e2, 0, D, &Sy, &BL[t2], 0, sz); for (int v = 0; v < sz; v++) for (int j = 0; j < c2; j++) nmod_mat_entry(M, c1 + j, v) = o[(size_t)v * c2 + j]; free(o); }
            nmod_mat_t K; nmod_mat_init(K, sz, sz, (mp_limb_t)P); slong nul = nmod_mat_nullspace(K, M);
            LOG("X5: span{y_(0)y'} at (5;0,1) has rank %d, highest-weight vectors %ld (1 expected)", sz, (long)nul);
            if (nul != 1) DIE("X5");
            Span *XX = xcalloc((size_t)NB, sizeof(Span)); for (int b = 0; b < NB; b++) span_init(&XX[b], BL[b].size);
            u64 *v = xcalloc((size_t)D->size, sizeof(u64));
            for (int i = 0; i < sz; i++) { u64 c = nmod_mat_entry(K, i, 0); if (!c) continue; for (int j = 0; j < D->size; j++) v[j] = addm(v[j], mulm(c, Sy.rows[(size_t)i * D->size + j])); }
            u64 *v32 = xmalloc(sizeof(u64) * D->size); for (int j = 0; j < D->size; j++) v32[j] = (u64)v[j];
            span_add(&XX[bi], v32, 1); free(v); free(v32);
            orbit_close(XX, 5);
            int dim = 0; for (int b = 0; b < NB; b++) if (BL[b].n == 5) dim += XX[b].rank;
            LOG("X5: orbit dimension %d (14 expected)", dim); if (dim != 14) DIE("X5 orbit");
            Gen *G2 = xcalloc((size_t)(NGEN + 14), sizeof(Gen)); memcpy(G2, GENS, sizeof(Gen) * NGEN); int k = NGEN;
            for (int b = 0; b < NB; b++) if (BL[b].n == 5) for (int i = 0; i < XX[b].rank; i++) {
                G2[k].g = 5; G2[k].bi = b; G2[k].v = xmalloc(sizeof(u64) * BL[b].size);
                memcpy(G2[k].v, XX[b].rows + (size_t)i * BL[b].size, sizeof(u64) * BL[b].size); k++; }
            GENS = G2; NGEN = k;
            nmod_mat_clear(M); nmod_mat_clear(K); span_free(&Sy);
        }
        long dimN[TOPMAX + 1] = {0};
        for (int n = 1; n <= TOP; n++) {
            double t0 = now();
            for (int b = 0; b < NB; b++) if (BL[b].n == n && (n <= FULL || ACTIVE[b])) build_block_mode(2, b, n, 0, 1, SP[0][b].rank + 32);
            for (int b = 0; b < NB; b++) if (BL[b].n == n) dimN[n] += SP[2][b].rank;
            LOG("N'_%d (monomials of S'): rank >= %ld [%.0f s]", n, dimN[n], now() - t0);
        }
        long bad_c = 0, bad_n = 0; long dimV[TOPMAX + 1] = {0};
        for (int b = 0; b < NB; b++) {
            int n = BL[b].n; if (n < 1) continue; dimV[n] += BL[b].size;
            if (n > FULL && !ACTIVE[b]) continue;
            if (n > FULL) LOG("  active block (%d;%d,%d): size %d, W' %d, R' >= %d, N' >= %d", n, BL[b].w0, BL[b].w1, BL[b].size, SP[0][b].rank, SP[1][b].rank, SP[2][b].rank);
            if (SP[0][b].rank + SP[1][b].rank < BL[b].size) { bad_c++; LOG("  block (%d;%d,%d): W' %d + R' %d < size %d", n, BL[b].w0, BL[b].w1, SP[0][b].rank, SP[1][b].rank, BL[b].size); }
            if (SP[2][b].rank < SP[0][b].rank) { bad_n++; LOG("  block (%d;%d,%d): N' %d < W' %d", n, BL[b].w0, BL[b].w1, SP[2][b].rank, SP[0][b].rank); }
        }
        printf(", \"C_nullity\": {");
        int firstc = 1;
        for (int b = 0; b < NB; b++) {
            if (BL[b].w0 || BL[b].w1 || BL[b].n < 2) continue;
            if (BL[b].n > FULL && b != B00) continue;
            Span *Nn = &SP[2][b]; int rn = Nn->rank; if (!rn) continue;
            /* images under J_(0) (root currents) and J_(1) (all currents), columns compressed to rn + 8 random combinations */
            int tot = 0; nmod_mat_t *parts = xcalloc(64, sizeof(nmod_mat_t)); int np = 0;
            for (int g = 0; g < NB_GEN; g++) {
                if (GENS[g].g != 1) continue;
                Block *A = &BL[GENS[g].bi];
                for (int m = 0; m <= 1; m++) {
                    if (m == 0 && A->w0 == 0 && A->w1 == 0) continue;
                    int di = block_of(BL[b].n - m, A->w0, A->w1); if (di < 0) continue;
                    if (BL[di].n > FULL && !ACTIVE[di]) {
                        /* the image of a weight-6 block under a root zero mode: compressed directly (rank lower bound needs no span) */
                    }
                    Block *D = &BL[di];
                    u64 *out = apply_rows(g, m, &BL[b], Nn, D, 0, rn);
                    int k = D->size < rn + 8 ? D->size : rn + 8;
                    nmod_mat_t O, Rr; nmod_mat_init(O, rn, D->size, (mp_limb_t)P); nmod_mat_init(Rr, D->size, k, (mp_limb_t)P);
                    for (int v = 0; v < rn; v++) for (int j = 0; j < D->size; j++) nmod_mat_entry(O, v, j) = out[(size_t)v * D->size + j];
                    for (int j = 0; j < D->size; j++) for (int c = 0; c < k; c++) nmod_mat_entry(Rr, j, c) = (mp_limb_t)rndp();
                    nmod_mat_init(parts[np], rn, k, (mp_limb_t)P); nmod_mat_mul(parts[np], O, Rr); tot += k; np++;
                    nmod_mat_clear(O); nmod_mat_clear(Rr); free(out);
                }
            }
            nmod_mat_t Mall; nmod_mat_init(Mall, rn, tot, (mp_limb_t)P); int off = 0;
            for (int q = 0; q < np; q++) { for (int v = 0; v < rn; v++) for (int c = 0; c < parts[q]->c; c++) nmod_mat_entry(Mall, v, off + c) = nmod_mat_entry(parts[q], v, c); off += parts[q]->c; nmod_mat_clear(parts[q]); }
            slong rk = nmod_mat_rank(Mall); nmod_mat_clear(Mall); free(parts);
            LOG("C_%d: nullity of the J_(0), J_(1) conditions on N'_%d[0] (rank %d): <= %ld", BL[b].n, BL[b].n, rn, (long)(rn - rk));
            printf("%s\"%d\": [%d, %ld]", firstc ? "" : ", ", BL[b].n, rn, (long)(rn - rk)); firstc = 0;
        }
        printf("}");
        printf(", \"p0\": {\"dimV\": [");
        for (int n = 1; n <= TOP; n++) printf("%s%ld", n > 1 ? ", " : "", dimV[n]);
        printf("], \"rankR\": ["); for (int n = 1; n <= TOP; n++) printf("%s%ld", n > 1 ? ", " : "", dimR[n]);
        printf("], \"rankN\": ["); for (int n = 1; n <= TOP; n++) printf("%s%ld", n > 1 ? ", " : "", dimN[n]);
        printf("], \"blocks_not_complementary\": %ld, \"blocks_N_short\": %ld, \"active\": [", bad_c, bad_n);
        { int first = 1; for (int b = 0; b < NB; b++) if (BL[b].n > FULL && ACTIVE[b]) {
            printf("%s[%d, %d, %d, %d, %d, %d, %d]", first ? "" : ", ", BL[b].n, BL[b].w0, BL[b].w1, BL[b].size, SP[0][b].rank, SP[1][b].rank, SP[2][b].rank); first = 0; } }
        printf("]}");
    }
    printf(", \"time_s\": %.0f}\n", now() - T0);
    return 0;
}
