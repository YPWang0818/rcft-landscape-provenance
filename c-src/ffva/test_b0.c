/* sanity test of ffva + b0model against the exact model (modulo p): c = 17/10, (W, W) = 21377925/244, W primary, and timing of
 * modes at high weight.   usage: test_b0 P */
#include "b0model.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char **argv) {
    u64 p = argc > 1 ? strtoull(argv[1], 0, 10) : 2096221;
    int s2max = argc > 2 ? atoi(argv[2]) : 40;
    ff_ctx *c = ff_new(p, 0, 0, s2max);
    c->kappa = ff_frac(c, -1, 15);
    b0model M; b0_build(c, &M);
    u64 vac[1] = {1}; int t2;
    u64 *Ts = ff_apply(c, M.T, -1, 0, vac, &t2);                              /* T state, weight 2 */
    u64 *c2 = ff_apply(c, M.T, 3, 4, Ts, &t2);                               /* T_(3) T = c/2 */
    printf("c = %llu  (17/10 = %llu)\n", (unsigned long long)ff_mul(c, 2, c2[0]), (unsigned long long)ff_frac(c, 17, 10));
    u64 *Ws = ff_apply(c, M.W, -1, 0, vac, &t2);
    u64 *NW = ff_apply(c, M.W, 7, 8, Ws, &t2);
    printf("(W,W) = %llu  (21377925/244 = %llu)\n", (unsigned long long)NW[0], (unsigned long long)ff_frac(c, 21377925, 244));
    u64 *L1W = ff_apply(c, M.T, 2, 8, Ws, &t2); int nz = 0; for (int i = 0; i < c->sp[t2].n; i++) nz += L1W[i] != 0;
    u64 *L2W = ff_apply(c, M.T, 3, 8, Ws, &t2); int nz2 = 0; for (int i = 0; i < c->sp[t2].n; i++) nz2 += L2W[i] != 0;
    printf("L1 W nonzero entries %d, L2 W nonzero entries %d\n", nz, nz2);
    clock_t t0 = clock();
    u64 *Qs = ff_apply(c, M.Q, -1, 0, vac, &t2);
    u64 *L1Q = ff_apply(c, M.T, 2, 12, Qs, &t2); int nz3 = 0; for (int i = 0; i < c->sp[t2].n; i++) nz3 += L1Q[i] != 0;
    printf("Q state built (%.1fs), L1 Q nonzero entries %d\n", (double)(clock() - t0) / CLOCKS_PER_SEC, nz3);
    t0 = clock();
    u64 *Q2 = ff_apply(c, M.Q, -1, 12, Qs, &t2);
    printf("Q_(-1) Q (weight %d/2) built (%.1fs)\n", t2, (double)(clock() - t0) / CLOCKS_PER_SEC);
    t0 = clock();
    u64 *Q3 = ff_apply(c, M.Q, -1, 24, Q2, &t2);
    long nnz = 0; for (int i = 0; i < c->sp[t2].n; i++) nnz += Q3[i] != 0;
    printf("Q^3 (weight %d/2, Fock %d) built (%.1fs), %ld nonzero\n", t2, c->sp[t2].n, (double)(clock() - t0) / CLOCKS_PER_SEC, nnz);
    free(Ts); free(c2); free(Ws); free(NW); free(L1W); free(L2W); free(Qs); free(L1Q); free(Q2); free(Q3);
    ff_free(c);
    return 0;
}
