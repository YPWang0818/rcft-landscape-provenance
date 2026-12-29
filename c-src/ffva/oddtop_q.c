/* No. 341: N(x) = <v| G'_{1/2} G'_{-1/2} |v> on the top v = |lambda> of the Fock module of weight x,
 * exactly (G'_{-1/2} = G'_(1), G'_{1/2} = G'_(2); g_(n) = g_{n-h+1}, h = 5/2).  The odd top of L(x) is the image of G'_{-1/2} v
 * (equivalently of psi_{-1/2} v) when N(x) != 0.   usage: oddtop_q x1 x2 ...   -> lines "x N(x)" (N = a|b, b must be 0) */
#include "ffq.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    for (int a = 1; a < argc; a++) {
        fmpq_t x; fmpq_init(x); if (fmpq_set_str(x, argv[a], 10)) { fprintf(stderr, "bad x\n"); return 2; }
        fmpq_canonicalise(x);
        fq_ctx *c = fq_new(x, 1, 12); fq_b0 M; fq_b0_build(c, &M);
        qe_struct *top = fq_vec_new(1); qe_set_si(&top[0], 1); int t2, t3;
        qe_struct *g1 = fq_apply(c, M.Gp, 1, 0, top, &t2);              /* G'_{-1/2} v, doubled weight 1 */
        qe_struct *g2 = g1 ? fq_apply(c, M.Gp, 2, t2, g1, &t3) : NULL;   /* G'_{1/2} G'_{-1/2} v */
        char *s = g2 ? qe_get_str(&g2[0]) : NULL;
        printf("%s %s\n", argv[a], s ? s : "0|0"); fflush(stdout);
        free(s); fq_free(c);
    }
    return 0;
}
