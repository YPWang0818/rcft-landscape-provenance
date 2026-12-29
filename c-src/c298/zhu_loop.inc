/* zhu_loop.inc -- the loop model (included by zhu_arrows.inc).
 * Top T = sum_sigma sigma (x) M_sigma, sigma in {1, 7, 14, 27} (components 0..3), dim M_27 = 1, x = the highest weight vector of the 27
 * (weight 2 omega_1, the only vector of T of that weight).  rho(J) = the G2-action, rho(omega) = h, rho(Y^a) = sum CG^Y_{ij}(a) (x) A^Y_{ji},
 * rho(X5^a) = sum CG^X_{ij}(a) (x) A^X_{ji}.  phi(w) = <x*, rho(w) x> is a sum over sequences of components 27 -> ... -> 27 of (G2
 * contraction) x (product of arrows); the latter factor into loops (sequences returning to 27 only at their end), scalars since M_27 is
 * one-dimensional, independent of the bases of the M_sigma, for any multiplicities.  Equations: phi(w r w') = 0 for every relation r
 * among the monomials and all sequences of components passing through at most L (left) and R (right) arrows.  Unknowns: h, the loops.
 * A step of a sequence is (kind << 2 | target component), kind 0 = Y, 1 = X5. */
static int LKIND[MAXL], LIDX[MAXL];   /* 0 = Y, 1 = X5, 2 = omega, 3 = J */
static const int CD[4] = {1, 7, 14, 27};
static const char *CNM[4] = {"1", "7", "14", "27"};
static u64 *KG[2][4][4];               /* KG[k][i][j][(a * D_i + b) * D_j + c]: rho(letter a of kind k) e_b^(i) = sum_c K e_c^(j) */
static int XI = -1;                    /* the index of x in the basis of REP[3] */
#define MAXST 10

typedef struct { int ns; unsigned char st[MAXST]; int comp; u64 v[27]; } St;
typedef struct { int n, cap; St *s; } SL;
static St *sl_get(SL *l, int ns, const unsigned char *st, int comp) {
    for (int i = 0; i < l->n; i++) if (l->s[i].ns == ns && !memcmp(l->s[i].st, st, ns)) return &l->s[i];
    if (l->n == l->cap) { l->cap = l->cap ? 2 * l->cap : 32; l->s = realloc(l->s, sizeof(St) * l->cap); if (!l->s) DIE("sl"); }
    St *s = &l->s[l->n++]; s->ns = ns; memcpy(s->st, st, ns); s->comp = comp; memset(s->v, 0, sizeof s->v); return s;
}
static void sl_copy(SL *d, const SL *s) {
    if (d->cap < s->n) { d->cap = s->n + 32; d->s = realloc(d->s, sizeof(St) * d->cap); if (!d->s) DIE("sl"); }
    memcpy(d->s, s->s, sizeof(St) * s->n); d->n = s->n;
}
static void sl_apply(int l, const SL *in, SL *out) {     /* out = rho(letter l) in (omega letters are counted separately: h^#omega) */
    out->n = 0; int k = LKIND[l], a = LIDX[l];
    for (int i = 0; i < in->n; i++) {
        const St *s = &in->s[i]; int c = s->comp, D = CD[c];
        if (k == 2) { St *t = sl_get(out, s->ns, s->st, c); for (int b = 0; b < D; b++) t->v[b] = addm(t->v[b], s->v[b]); continue; }
        if (k == 3) {
            u64 w[27]; int nz = 0;
            for (int r = 0; r < D; r++) { u64 acc = 0; for (int b = 0; b < D; b++) if (s->v[b] && REP[c].R[a][r][b]) acc = addm(acc, mulm(REP[c].R[a][r][b], s->v[b])); w[r] = acc; if (acc) nz = 1; }
            if (!nz) continue;
            St *t = sl_get(out, s->ns, s->st, c); for (int r = 0; r < D; r++) t->v[r] = addm(t->v[r], w[r]);
            continue;
        }
        if (s->ns >= MAXST) DIE("path too long");
        for (int j = 0; j < 4; j++) {
            const u64 *K = KG[k][c][j]; if (!K) continue; int Dj = CD[j];
            u64 w[27]; int nz = 0;
            for (int cc = 0; cc < Dj; cc++) { u64 acc = 0; for (int b = 0; b < D; b++) { u64 kv = K[((size_t)a * D + b) * Dj + cc]; if (s->v[b] && kv) acc = addm(acc, mulm(kv, s->v[b])); } w[cc] = acc; if (acc) nz = 1; }
            if (!nz) continue;
            unsigned char st2[MAXST]; memcpy(st2, s->st, s->ns); st2[s->ns] = (unsigned char)(k << 2 | j);
            St *t = sl_get(out, s->ns + 1, st2, j); for (int cc = 0; cc < Dj; cc++) t->v[cc] = addm(t->v[cc], w[cc]);
        }
    }
}

/* ---- loops and monomials in the loops (hash tables) ---- */
#define MAXLP 8
typedef struct { int h, n, id[MAXLP]; } Mu;
static u64 *LPKEY; static int *LPLEN; static int NLP, CLP;
static int *LPH; static int LPHS = 1 << 16;
static u64 lp_key(const unsigned char *st, int len) { u64 k = (u64)len; for (int t = 0; t < len; t++) k = k * 16 + st[t]; return k; }
static int loop_id(const unsigned char *st, int len) {
    if (!LPH) { LPH = xmalloc(sizeof(int) * LPHS); for (int i = 0; i < LPHS; i++) LPH[i] = -1; }
    u64 key = lp_key(st, len); u64 hsh = (key * 0x9E3779B97F4A7C15ull) >> 48; int i = (int)(hsh & (LPHS - 1));
    while (LPH[i] >= 0) { if (LPKEY[LPH[i]] == key) return LPH[i]; i = (i + 1) & (LPHS - 1); }
    if (NLP == CLP) { CLP = CLP ? 2 * CLP : 256; LPKEY = realloc(LPKEY, sizeof(u64) * CLP); LPLEN = realloc(LPLEN, sizeof(int) * CLP); if (!LPKEY || !LPLEN) DIE("loops"); }
    if (NLP > LPHS / 2) DIE("too many loops");
    LPKEY[NLP] = key; LPLEN[NLP] = len; LPH[i] = NLP; return NLP++;
}
static void loop_steps(int id, unsigned char *st, int *len) {
    u64 k = LPKEY[id]; int L = LPLEN[id]; for (int t = L - 1; t >= 0; t--) { st[t] = (unsigned char)(k % 16); k /= 16; } *len = L;
}
static void loop_name(int id, char *buf, size_t n) {
    unsigned char st[MAXST]; int L; loop_steps(id, st, &L); size_t o = 0; o += snprintf(buf + o, n - o, "27");
    for (int t = 0; t < L; t++) o += snprintf(buf + o, n - o, " -%c-> %s", (st[t] >> 2) ? 'X' : 'Y', CNM[st[t] & 3]);
}
static Mu *MUS; static int NMU, CMU; static int *MUH; static int MUHS = 1 << 20;
static u64 mu_hash(const Mu *m) { u64 h = (u64)m->h * 1000003u + (u64)m->n; for (int i = 0; i < m->n; i++) h = h * 0x100000001B3ull + (u64)m->id[i] + 7; return (h * 0x9E3779B97F4A7C15ull) >> 40; }
static int mu_id(const Mu *m) {
    if (!MUH) { MUH = xmalloc(sizeof(int) * MUHS); for (int i = 0; i < MUHS; i++) MUH[i] = -1; }
    int i = (int)(mu_hash(m) & (MUHS - 1));
    while (MUH[i] >= 0) { if (!memcmp(&MUS[MUH[i]], m, sizeof(Mu))) return MUH[i]; i = (i + 1) & (MUHS - 1); }
    if (NMU == CMU) { CMU = CMU ? 2 * CMU : 4096; MUS = realloc(MUS, sizeof(Mu) * CMU); if (!MUS) DIE("mus"); }
    if (NMU > MUHS / 2) DIE("too many monomials");
    MUS[NMU] = *m; MUH[i] = NMU; return NMU++;
}
static int cmp_int(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static int path_mu(const unsigned char *st, int ns, int hp) {    /* the monomial of a closed sequence with hp factors h */
    Mu m; memset(&m, 0, sizeof m); m.h = hp; int start = 0;
    for (int t = 0; t < ns; t++) if ((st[t] & 3) == 3) { if (m.n == MAXLP) DIE("too many loops in a path"); m.id[m.n++] = loop_id(st + start, t - start + 1); start = t + 1; }
    if (start != ns) DIE("path does not close");
    qsort(m.id, m.n, sizeof(int), cmp_int);
    return mu_id(&m);
}
static int mu_len(int u) { int s = 0; for (int i = 0; i < MUS[u].n; i++) s += LPLEN[MUS[u].id[i]]; return s; }
static int mu_maxlen(int u) { int s = 0; for (int i = 0; i < MUS[u].n; i++) if (LPLEN[MUS[u].id[i]] > s) s = LPLEN[MUS[u].id[i]]; return s; }

/* ---- probe words (for the validation) ---- */
typedef struct { int n; int l[4]; int w0, w1; } Probe;
static Probe *PL, *PRB; static int NPL, NPR;
static void probes_build(Probe **out, int *nout, int level) {
    int cap = 1024; Probe *p = xmalloc(sizeof(Probe) * cap); int n = 0;
    p[n].n = 0; p[n].w0 = p[n].w1 = 0; n++;
    int ar[64], na = 0; for (int l = 0; l < NLET; l++) if (LKIND[l] <= 1) ar[na++] = l;
    if (level >= 1) for (int i = 0; i < na; i++) { p[n].n = 1; p[n].l[0] = ar[i]; p[n].w0 = LB[ar[i]]->w0; p[n].w1 = LB[ar[i]]->w1; n++; }
    if (level >= 2) for (int i = 0; i < na; i++) for (int j = 0; j < na; j++) {
        if (n == cap) { cap *= 2; p = realloc(p, sizeof(Probe) * cap); if (!p) DIE("probes"); }
        p[n].n = 2; p[n].l[0] = ar[i]; p[n].l[1] = ar[j]; p[n].w0 = LB[ar[i]]->w0 + LB[ar[j]]->w0; p[n].w1 = LB[ar[i]]->w1 + LB[ar[j]]->w1; n++; }
    *out = p; *nout = n;
}
static void word_apply(const int *seq, int len, SL *a, SL *tmp) {     /* a := rho(seq[0]) ... rho(seq[len-1]) a */
    for (int i = len - 1; i >= 0; i--) { sl_apply(seq[i], a, tmp); SL t = *a; *a = *tmp; *tmp = t; }
}
static int word_hp(const int *seq, int len) { int k = 0; for (int i = 0; i < len; i++) if (LKIND[seq[i]] == 2) k++; return k; }

/* ---- sparse equation rows ---- */
typedef struct { int nnz; int *c; u64 *v; } Row;
static Row *ROWS; static int NROWS, CROWS;
static void row_push(int nnz, const int *c, const u64 *v) {
    if (NROWS == CROWS) { CROWS = CROWS ? 2 * CROWS : 4096; ROWS = realloc(ROWS, sizeof(Row) * CROWS); if (!ROWS) DIE("rows"); }
    Row *r = &ROWS[NROWS++]; r->nnz = nnz; r->c = xmalloc(sizeof(int) * (nnz ? nnz : 1)); r->v = xmalloc(sizeof(u64) * (nnz ? nnz : 1));
    memcpy(r->c, c, sizeof(int) * nnz); memcpy(r->v, v, sizeof(u64) * nnz);
}

/* ---- direct evaluation with explicit multiplicities (the validation of the loop expansion) ---- */
typedef struct { int mult[4], off[5], N; u64 *A[2][4][4]; u64 h; } Model;   /* A[k][i][j]: mult[j] x mult[i] */
static void model_apply(const Model *M, int l, const u64 *v, u64 *o) {
    memset(o, 0, sizeof(u64) * M->N); int k = LKIND[l], a = LIDX[l];
    for (int c = 0; c < 4; c++) for (int mu = 0; mu < M->mult[c]; mu++) {
        const u64 *x = v + M->off[c] + (size_t)mu * CD[c]; int D = CD[c];
        if (k == 2) { u64 *y = o + M->off[c] + (size_t)mu * D; for (int b = 0; b < D; b++) y[b] = addm(y[b], mulm(M->h, x[b])); continue; }
        if (k == 3) { u64 *y = o + M->off[c] + (size_t)mu * D; for (int r = 0; r < D; r++) { u64 acc = 0; for (int b = 0; b < D; b++) acc = addm(acc, mulm(REP[c].R[a][r][b], x[b])); y[r] = addm(y[r], acc); } continue; }
        for (int j = 0; j < 4; j++) { const u64 *K = KG[k][c][j]; if (!K || !M->mult[j] || !M->A[k][c][j]) continue; int Dj = CD[j];
            u64 w[27]; for (int cc = 0; cc < Dj; cc++) { u64 acc = 0; for (int b = 0; b < D; b++) acc = addm(acc, mulm(K[((size_t)a * D + b) * Dj + cc], x[b])); w[cc] = acc; }
            for (int nu = 0; nu < M->mult[j]; nu++) { u64 g = M->A[k][c][j][(size_t)nu * M->mult[c] + mu]; if (!g) continue; u64 *y = o + M->off[j] + (size_t)nu * Dj;
                for (int cc = 0; cc < Dj; cc++) y[cc] = addm(y[cc], mulm(g, w[cc])); } }
    }
}
static u64 model_word(const Model *M, const int *seq, int len, u64 *buf1, u64 *buf2) {   /* <x*, rho(word) x> */
    memset(buf1, 0, sizeof(u64) * M->N); buf1[M->off[3] + XI] = 1;
    for (int i = len - 1; i >= 0; i--) { model_apply(M, seq[i], buf1, buf2); memcpy(buf1, buf2, sizeof(u64) * M->N); }
    return buf1[M->off[3] + XI];
}
static u64 model_loop(const Model *M, int id) {
    unsigned char st[MAXST]; int L; loop_steps(id, st, &L); u64 v[64]; int cur = 3; v[0] = 1;
    for (int t = 0; t < L; t++) { int k = st[t] >> 2, j = st[t] & 3; if (!M->mult[j] || !M->A[k][cur][j]) return 0;
        u64 w[64]; for (int nu = 0; nu < M->mult[j]; nu++) { u64 acc = 0; for (int mu = 0; mu < M->mult[cur]; mu++) acc = addm(acc, mulm(M->A[k][cur][j][(size_t)nu * M->mult[cur] + mu], v[mu])); w[nu] = acc; }
        memcpy(v, w, sizeof(u64) * M->mult[j]); cur = j; }
    if (cur != 3) DIE("loop does not close");
    return v[0];
}
static u64 model_mu(const Model *M, int u) { u64 r = powm(M->h, (u64)MUS[u].h); for (int i = 0; i < MUS[u].n; i++) r = mulm(r, model_loop(M, MUS[u].id[i])); return r; }
static void model_init(Model *M, const int *mult) {
    memset(M, 0, sizeof *M); M->off[0] = 0; for (int c = 0; c < 4; c++) { M->mult[c] = mult[c]; M->off[c + 1] = M->off[c] + mult[c] * CD[c]; } M->N = M->off[4];
    for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) if (KG[k][i][j] && mult[i] && mult[j]) {
        M->A[k][i][j] = xmalloc(sizeof(u64) * mult[i] * mult[j]); for (int q = 0; q < mult[i] * mult[j]; q++) M->A[k][i][j][q] = rndp(); }
    M->h = rndp();
}
static void model_free(Model *M) { for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) free(M->A[k][i][j]); }
typedef struct { int n, cap; int *mu; u64 *val; } Exp;          /* an expansion: (monomial in the loops, coefficient) pairs */
static void exp_add(Exp *e, int mu, u64 v) { if (!v) return; if (e->n == e->cap) { e->cap = e->cap ? 2 * e->cap : 64; e->mu = realloc(e->mu, sizeof(int) * e->cap); e->val = realloc(e->val, sizeof(u64) * e->cap); } e->mu[e->n] = mu; e->val[e->n++] = v; }
static void contract(const SL *s, int hp, u64 sign, Exp *e) {
    for (int i = 0; i < s->n; i++) { const St *t = &s->s[i]; if (t->comp != 3 || !t->v[XI]) continue; exp_add(e, path_mu(t->st, t->ns, hp), mulm(t->v[XI], sign)); }
}

/* ---- the equations: with the Casimir projectors the sequences p (27 -> c_in, length <= kL) and q (c_out -> 27, length <= kR) are
 * separated, so for every relation-state of (c_in, e_b), every p, q and every b'': sum_pi T[hp, pi, c_out, b''] mu(hp, p pi q) = 0 ---- */
typedef struct { int hp, ns; unsigned char st[MAXST]; int comp, off; } PK;
static PK *PKS; static int NPK, CPK; static int *PKH; static const int PKHS = 1 << 18;
static u64 pk_hash(int hp, int ns, const unsigned char *st) { u64 h = (u64)hp * 31 + (u64)ns; for (int i = 0; i < ns; i++) h = h * 0x100000001B3ull + st[i] + 1; return (h * 0x9E3779B97F4A7C15ull) >> 30; }
static int pk_get(int hp, int ns, const unsigned char *st, int comp, int *ncoord) {
    int i = (int)(pk_hash(hp, ns, st) & (PKHS - 1));
    while (PKH[i] >= 0) { PK *p = &PKS[PKH[i]]; if (p->hp == hp && p->ns == ns && !memcmp(p->st, st, ns)) return PKH[i]; i = (i + 1) & (PKHS - 1); }
    if (NPK == CPK) { CPK = CPK ? 2 * CPK : 1024; PKS = realloc(PKS, sizeof(PK) * CPK); if (!PKS) DIE("pks"); }
    if (NPK > PKHS / 2) DIE("too many paths");
    PK *p = &PKS[NPK]; memset(p, 0, sizeof *p); p->hp = hp; p->ns = ns; memcpy(p->st, st, ns); p->comp = comp; p->off = *ncoord; *ncoord += CD[comp];
    PKH[i] = NPK; return NPK++;
}
typedef struct { int ns; unsigned char st[MAXST]; int c0, c1; } Path;
static Path *paths_enum(int from_any, int kmax, int *np) {   /* from_any = 0: sequences 27 -> any; 1: any -> 27 */
    int cap = 1024, n = 0; Path *ps = xmalloc(sizeof(Path) * cap);
    for (int c0 = 0; c0 < 4; c0++) { if (!from_any && c0 != 3) continue;
        Path st0; memset(&st0, 0, sizeof st0); st0.c0 = st0.c1 = c0;
        Path *stack = xmalloc(sizeof(Path) * 200000); int sp = 0; stack[sp++] = st0;
        while (sp) { Path cur = stack[--sp];
            if (!from_any || cur.c1 == 3) { if (n == cap) { cap *= 2; ps = realloc(ps, sizeof(Path) * cap); if (!ps) DIE("paths"); } ps[n++] = cur; }
            if (cur.ns == kmax) continue;
            for (int k = 0; k < 2; k++) for (int j = 0; j < 4; j++) { if (!KG[k][cur.c1][j]) continue;
                Path nx = cur; nx.st[nx.ns++] = (unsigned char)(k << 2 | j); nx.c1 = j; if (sp == 200000) DIE("path stack"); stack[sp++] = nx; } }
        free(stack); }
    *np = n; return ps;
}
static void eqs_unit(nmod_mat_t Z, slong nul, int kL, int kR) {
    int npp, nqq; Path *PP = paths_enum(0, kL, &npp), *QQ = paths_enum(1, kR, &nqq);
    LOG("loop: %d sequences 27 -> * of length <= %d, %d sequences * -> 27 of length <= %d", npp, kL, nqq, kR);
    PKH = xmalloc(sizeof(int) * PKHS);
    SL base = {0}, cur = {0}, tmp = {0}; unsigned char z0[1] = {0};
    long tot = 0; int nst = 0;
    int *acc_mu = NULL; u64 *acc_v = NULL; int acc_cap = 0; int *mpos = NULL; int mpos_n = 0;
    for (int cin = 0; cin < 4; cin++) for (int b = 0; b < CD[cin]; b++) {
        int anyp = 0; for (int i = 0; i < npp; i++) if (PP[i].c1 == cin) anyp = 1; if (!anyp) continue;
        base.n = 0; St *s0 = sl_get(&base, 0, z0, cin); s0->v[b] = 1;
        for (int i = 0; i < PKHS; i++) PKH[i] = -1; NPK = 0; int ncoord = 0;
        long nt = 0, ct = 0; int *tm = NULL, *tc = NULL; u64 *tv = NULL;
        for (int m = 0; m < NMONO; m++) { int len = MSEQ[m][0], nw = len == -2 ? 2 : 1;
            for (int w = 0; w < nw; w++) {
                int seq[8], n = 0; if (len == -2) { seq[n++] = MSEQ[m][1 + w]; seq[n++] = MSEQ[m][2 - w]; } else for (int i = 0; i < len; i++) seq[n++] = MSEQ[m][1 + i];
                sl_copy(&cur, &base); word_apply(seq, n, &cur, &tmp);
                int hp = word_hp(seq, n); u64 sg = w ? P - 1 : 1;
                for (int i = 0; i < cur.n; i++) { St *t = &cur.s[i]; int id = pk_get(hp, t->ns, t->st, t->comp, &ncoord); int off = PKS[id].off;
                    for (int k = 0; k < CD[t->comp]; k++) if (t->v[k]) {
                        if (nt == ct) { ct = ct ? 2 * ct : 65536; tm = realloc(tm, sizeof(int) * ct); tc = realloc(tc, sizeof(int) * ct); tv = realloc(tv, sizeof(u64) * ct); if (!tm || !tc || !tv) DIE("terms"); }
                        tm[nt] = m; tc[nt] = off + k; tv[nt] = mulm(t->v[k], sg); nt++; } } } }
        if (!ncoord) { free(tm); free(tc); free(tv); continue; }
        int *cpk = xmalloc(sizeof(int) * ncoord), *cbb = xmalloc(sizeof(int) * ncoord);
        for (int p = 0; p < NPK; p++) for (int k = 0; k < CD[PKS[p].comp]; k++) { cpk[PKS[p].off + k] = p; cbb[PKS[p].off + k] = k; }
        nmod_mat_t S, T; nmod_mat_init(S, NMONO, ncoord, (mp_limb_t)P);
        for (long q = 0; q < nt; q++) { mp_limb_t *x = &nmod_mat_entry(S, tm[q], tc[q]); *x = addm(*x, tv[q]); }
        free(tm); free(tc); free(tv);
        nmod_mat_init(T, nul, ncoord, (mp_limb_t)P); nmod_mat_mul(T, Z, S); nmod_mat_clear(S);
        slong r = nmod_mat_rref(T); nst += (int)r;
        for (slong rr = 0; rr < r; rr++) {
            for (int cout = 0; cout < 4; cout++) for (int bb = 0; bb < CD[cout]; bb++) {
                int any = 0; for (int x = 0; x < ncoord; x++) if (nmod_mat_entry(T, rr, x) && cbb[x] == bb && PKS[cpk[x]].comp == cout) { any = 1; break; }
                if (!any) continue;
                for (int ip = 0; ip < npp; ip++) { if (PP[ip].c1 != cin) continue;
                    for (int iq = 0; iq < nqq; iq++) { if (QQ[iq].c0 != cout) continue;
                        int na = 0;
                        for (int x = 0; x < ncoord; x++) { u64 v = nmod_mat_entry(T, rr, x); if (!v || cbb[x] != bb) continue; PK *pk = &PKS[cpk[x]]; if (pk->comp != cout) continue;
                            unsigned char st[3 * MAXST]; int L = 0; memcpy(st, PP[ip].st, PP[ip].ns); L += PP[ip].ns; memcpy(st + L, pk->st, pk->ns); L += pk->ns; memcpy(st + L, QQ[iq].st, QQ[iq].ns); L += QQ[iq].ns;
                            if (L > MAXST) DIE("path too long (%d)", L);
                            int u = path_mu(st, L, pk->hp);
                            if (u >= mpos_n) { int o = mpos_n; mpos_n = u + 65536; mpos = realloc(mpos, sizeof(int) * mpos_n); for (int z = o; z < mpos_n; z++) mpos[z] = -1; }
                            if (mpos[u] < 0) { if (na == acc_cap) { acc_cap = acc_cap ? 2 * acc_cap : 256; acc_mu = realloc(acc_mu, sizeof(int) * acc_cap); acc_v = realloc(acc_v, sizeof(u64) * acc_cap); }
                                mpos[u] = na; acc_mu[na] = u; acc_v[na] = 0; na++; }
                            acc_v[mpos[u]] = addm(acc_v[mpos[u]], v); }
                        int *c = xmalloc(sizeof(int) * (na ? na : 1)); u64 *vv = xmalloc(sizeof(u64) * (na ? na : 1)); int nz = 0;
                        for (int a = 0; a < na; a++) { mpos[acc_mu[a]] = -1; if (acc_v[a]) { c[nz] = acc_mu[a]; vv[nz] = acc_v[a]; nz++; } }
                        if (nz) { row_push(nz, c, vv); tot++; }
                        free(c); free(vv);
                    } }
            } }
        nmod_mat_clear(T); free(cpk); free(cbb);
        LOG("loop: (c_in %s, b %d): %d internal sequences, %d coordinates, relation-state rank %ld; %ld equations, %d loops, %d monomials", CNM[cin], b, NPK, ncoord, (long)r, tot, NLP, NMU);
    }
    LOG("loop: %d relation-states, %ld equations", nst, tot);
    free(PP); free(QQ); free(mpos); free(acc_mu); free(acc_v); free(base.s); free(cur.s); free(tmp.s);
}

static void loop_main(const char *prefix, const char *spec, nmod_mat_t X, slong nul) {
    int levL = 2, levR = 2; { const char *q = strchr(spec, ':'); if (q) sscanf(q + 1, "%d,%d", &levL, &levR); }
    for (int l = 0; l < NLET; l++) { char c = LNAME[l][0]; LKIND[l] = c == 'Y' ? 0 : c == 'X' ? 1 : c == 'W' ? 2 : 3;
        LIDX[l] = (c == 'Y' || c == 'X' || c == 'J') ? atoi(LNAME[l] + 1) - 1 : 0; }
    for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
        const Rep *L = k == 0 ? &REP[1] : &REP[2]; int sz = L->dim * CD[i] * CD[j];
        u64 *K = xmalloc(sizeof(u64) * sz); int d = cg_map(L, &REP[i], &REP[j], K);
        if (d) KG[k][i][j] = K; else free(K);
        int bk = bk_mult(k == 0 ? "7" : "14", i == 0 ? 0 : i == 1 ? 1 : i == 2 ? 0 : 2, i == 2 ? 1 : 0, j == 0 ? 0 : j == 1 ? 1 : j == 2 ? 0 : 2, j == 2 ? 1 : 0);
        if (bk != d) DIE("CG dimension %d but Brauer-Klimyk %d for %s (x) %s -> %s", d, bk, k ? "14" : "7", CNM[i], CNM[j]);
    }
    { char b[256]; int o = 0; for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) if (KG[k][i][j]) o += snprintf(b + o, sizeof b - o, " %c:%s>%s", k ? 'X' : 'Y', CNM[i], CNM[j]);
      LOG("loop: arrows%s", b); }
    for (int b = 0; b < 27; b++) if (REP[3].w[b][0] == 2 && REP[3].w[b][1] == 0) { if (XI >= 0) DIE("weight 2w1 twice in the 27"); XI = b; }
    if (XI < 0) DIE("no highest weight in the 27");
    probes_build(&PL, &NPL, levL); probes_build(&PRB, &NPR, levR);
    nmod_mat_t Z; nmod_mat_init(Z, nul, NMONO, (mp_limb_t)P);
    for (slong j = 0; j < nul; j++) for (int m = 0; m < NMONO; m++) nmod_mat_entry(Z, j, m) = nmod_mat_entry(X, m, j);
    /* validation: explicit multiplicities and random arrows, the words evaluated directly against the loop expansion */
    long ntest = 0, nbad = 0;
    { int mults[3][4] = {{2, 3, 2, 1}, {1, 2, 3, 1}, {3, 1, 1, 1}};
      u64 *b1 = xmalloc(sizeof(u64) * 512), *b2 = xmalloc(sizeof(u64) * 512);
      SL a = {0}, tmp = {0};
      for (int t = 0; t < 3; t++) {
          Model M; model_init(&M, mults[t]);
          for (int it = 0; it < 400; it++) {
              const Probe *pl = &PL[rndp() % (u64)NPL], *pr = &PRB[rndp() % (u64)NPR]; int m = (int)(rndp() % (u64)NMONO); int len = MSEQ[m][0];
              int nw = len == -2 ? 2 : 1; u64 dsum = 0; Exp e = {0};
              for (int w = 0; w < nw; w++) {
                  int seq[16], n = 0; for (int i = 0; i < pr->n; i++) seq[n++] = pr->l[i];
                  if (len == -2) { seq[n++] = MSEQ[m][1 + w]; seq[n++] = MSEQ[m][2 - w]; } else for (int i = 0; i < len; i++) seq[n++] = MSEQ[m][1 + i];
                  for (int i = 0; i < pl->n; i++) seq[n++] = pl->l[i];
                  u64 sg = w ? P - 1 : 1;
                  dsum = addm(dsum, mulm(sg, model_word(&M, seq, n, b1, b2)));
                  unsigned char z1[1] = {0}; a.n = 0; St *s0 = sl_get(&a, 0, z1, 3); s0->v[XI] = 1; word_apply(seq, n, &a, &tmp);
                  contract(&a, word_hp(seq, n), sg, &e);
              }
              u64 esum = 0; for (int i = 0; i < e.n; i++) esum = addm(esum, mulm(e.val[i], model_mu(&M, e.mu[i])));
              ntest++; if (esum != dsum) nbad++;
              free(e.mu); free(e.val);
          }
          model_free(&M);
      }
      LOG("loop expansion validated against explicit multiplicities (2,3,2,1), (1,2,3,1), (3,1,1,1): %ld words, %ld mismatches", ntest, nbad);
      if (nbad) DIE("the loop expansion disagrees with the direct evaluation");
      free(b1); free(b2); free(a.s); free(tmp.s); }
    eqs_unit(Z, nul, levL, levR);
    /* the global reduction: the monomials containing a longest loop first (they occur linearly and are solved for) */
    int Lmax = 0; for (int i = 0; i < NLP; i++) if (LPLEN[i] > Lmax) Lmax = LPLEN[i];
    int *ord = xmalloc(sizeof(int) * (NMU ? NMU : 1)); for (int u = 0; u < NMU; u++) ord[u] = u;
    #define MUKEY(x) ((mu_maxlen(x) == Lmax ? 100000 : 0) + mu_len(x) * 100 + MUS[x].h)
    for (int i = 1; i < NMU; i++) { int u = ord[i], j = i; int ku = MUKEY(u);
        while (j > 0 && MUKEY(ord[j - 1]) < ku) { ord[j] = ord[j - 1]; j--; } ord[j] = u; }
    int *pos = xmalloc(sizeof(int) * (NMU ? NMU : 1)); for (int i = 0; i < NMU; i++) pos[ord[i]] = i;
    int nA = 0, nonlin = 0; for (int u = 0; u < NMU; u++) if (mu_maxlen(u) == Lmax) { nA++; if (MUS[u].n != 1 || MUS[u].h) nonlin++; }
    if (nonlin) DIE("%d monomials with a longest loop are not linear", nonlin);
    LOG("loop: %d loops (longest %d), %d monomials (%d with a longest loop), %d equation rows", NLP, Lmax, NMU, nA, NROWS);
    Span S; span_init(&S, NMU);
    { int B = NMU < 2048 ? 2048 : NMU; u64 *buf = xcalloc((size_t)B * NMU, sizeof(u64)); int nb = 0;
      for (int r = 0; r < NROWS; r++) { u64 *o = buf + (size_t)nb * NMU; memset(o, 0, sizeof(u64) * NMU); for (int k = 0; k < ROWS[r].nnz; k++) o[pos[ROWS[r].c[k]]] = ROWS[r].v[k]; nb++;
          if (nb == B || r == NROWS - 1) { span_add(&S, buf, nb); nb = 0; } }
      free(buf); }
    int nelim = 0; for (int i = 0; i < S.rank; i++) if (S.piv[i] < nA) nelim++;
    LOG("loop: equation space rank %d; %d rows solve for longest loops (linear), %d remain", S.rank, nelim, S.rank - nelim);
    int *used = xcalloc(NLP ? NLP : 1, sizeof(int)); int maxh = 0;
    for (int i = 0; i < S.rank; i++) { if (S.piv[i] < nA) continue; const u64 *r = S.rows + (size_t)i * NMU;
        for (int c = 0; c < NMU; c++) if (r[c]) { int u = ord[c]; for (int k = 0; k < MUS[u].n; k++) used[MUS[u].id[k]] = 1; if (MUS[u].h > maxh) maxh = MUS[u].h; } }
    int *vn = xmalloc(sizeof(int) * (NLP ? NLP : 1)), nv = 0; for (int i = 0; i < NLP; i++) vn[i] = used[i] ? ++nv : 0;
    LOG("loop: the remaining equations involve %d loop variables and h (h-degree <= %d)", nv, maxh);
    char path[1100], lpath[1100];
    snprintf(lpath, sizeof lpath, "%s_loops.txt", prefix); FILE *f = fopen(lpath, "w"); if (!f) DIE("write %s", lpath);
    for (int i = 0; i < NLP; i++) { char nm[256]; loop_name(i, nm, sizeof nm); fprintf(f, "%d %s len %d  %s\n", i, vn[i] ? "var" : "---", LPLEN[i], nm);
        if (vn[i]) fprintf(f, "   = l(%d)\n", vn[i]); }
    fclose(f);
    snprintf(path, sizeof path, "%s_eqs.sing", prefix); f = fopen(path, "w"); if (!f) DIE("write %s", path);
    fprintf(f, "ring R = %llu, (l(1..%d), h), (dp(%d), dp(1));\noption(redSB);\nideal I = 0", (unsigned long long)P, nv ? nv : 1, nv ? nv : 1);
    int neq = 0;
    for (int i = 0; i < S.rank; i++) { if (S.piv[i] < nA) continue; fprintf(f, ",\n  "); neq++;
        const u64 *row = S.rows + (size_t)i * NMU; int any = 0;
        for (int c = 0; c < NMU; c++) { u64 x = row[c]; if (!x) continue; int u = ord[c];
            fprintf(f, "%s%llu", any ? "+" : "", (unsigned long long)x); any = 1;
            for (int k = 0; k < MUS[u].n; k++) fprintf(f, "*l(%d)", vn[MUS[u].id[k]]);
            if (MUS[u].h) fprintf(f, "*h^%d", MUS[u].h); }
        if (!any) fprintf(f, "0"); }
    fprintf(f, ";\n");
    fclose(f);
    LOG("loop: wrote %s, %s", lpath, path);
    int cnt[MAXST + 1] = {0}; for (int i = 0; i < NLP; i++) cnt[LPLEN[i]]++;
    printf(", \"loop\": {\"levels\": [%d, %d], \"loops\": %d, \"longest\": %d, \"loops_by_length\": [", levL, levR, NLP, Lmax);
    for (int L = 1; L <= Lmax; L++) printf("%s%d", L > 1 ? ", " : "", cnt[L]);
    printf("], \"monomials\": %d, \"equation_rows\": %d, \"rank\": %d, \"solved_linearly\": %d, \"equations\": %d, \"variables\": %d, \"h_degree\": %d, "
           "\"validation_words\": %ld, \"script\": \"%s\", \"legend\": \"%s\"}", NMU, NROWS, S.rank, nelim, neq, nv, maxh, ntest, path, lpath);
    span_free(&S); free(ord); free(pos); free(used); free(vn); nmod_mat_clear(Z);
}
