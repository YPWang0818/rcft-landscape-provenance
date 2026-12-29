/* The c = 17/10 model of No. 341 on ffva (rescaled boson: kappa = -1/15; T = -15/2 :JJ: - 1/2 dJ + 1/2 :dpsi psi:), with the
 * exact structure constants of voaclass/exotic/c341_model.py: G' = sum g_s (field of state s), W = G'_(0)G' + a d^2T + b :TT:,
 * Q = W_(1)W + al d^2 W_(3)W + ga d^4 W_(5)W. */
#include "b0model.h"
#include <stdlib.h>

static ff_field *scaled(ff_ctx *c, ff_field *F, u64 s) { return ff_lin(c, 1, &s, &F); }

void b0_build(ff_ctx *c, b0model *M) {
    M->J = ff_bos(c); M->Ps = ff_fer(c);
    ff_field *JJ = ff_nop(c, M->J, M->J), *dJ = ff_der(c, M->J, 1), *dPsPs = ff_nop(c, ff_der(c, M->Ps, 1), M->Ps);
    u64 tc[3] = { ff_frac(c, -15, 2), ff_frac(c, -1, 2), ff_frac(c, 1, 2) };
    ff_field *tf[3] = { JJ, dJ, dPsPs };
    M->T = ff_lin(c, 3, tc, tf);
    /* G': psi_{-5/2} (1), a_{-1} psi_{-3/2} (30), a_{-2} psi_{-1/2} (-45/4), a_{-1}^2 psi_{-1/2} (225/4) */
    ff_field *g1 = scaled(c, ff_der(c, M->Ps, 2), ff_frac(c, 1, 2));
    ff_field *g2 = ff_nop(c, M->J, ff_der(c, M->Ps, 1));
    ff_field *g3 = ff_nop(c, ff_der(c, M->J, 1), M->Ps);
    ff_field *g4 = ff_nop(c, M->J, ff_nop(c, M->J, M->Ps));
    u64 gc[4] = { 1, 30, ff_frac(c, -45, 4), ff_frac(c, 225, 4) };
    ff_field *gf[4] = { g1, g2, g3, g4 };
    M->Gp = ff_lin(c, 4, gc, gf);
    M->TT = ff_nop(c, M->T, M->T);
    u64 wc[3] = { 1, ff_frac(c, -2835, 488), ff_frac(c, -18225, 122) };
    ff_field *wf[3] = { ff_iter(c, M->Gp, 0, M->Gp), ff_der(c, M->T, 2), M->TT };
    M->W = ff_lin(c, 3, wc, wf);
    u64 qc[3] = { 1, ff_frac(c, -5, 36), ff_frac(c, 5, 336) };
    ff_field *qf[3] = { ff_iter(c, M->W, 1, M->W), ff_der(c, ff_iter(c, M->W, 3, M->W), 2), ff_der(c, ff_iter(c, M->W, 5, M->W), 4) };
    M->Q = ff_lin(c, 3, qc, qf);
}
