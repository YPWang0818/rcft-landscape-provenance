#ifndef B0MODEL_H
#define B0MODEL_H
#include "ffva.h"
typedef struct { ff_field *J, *Ps, *T, *Gp, *TT, *W, *Q; } b0model;
void b0_build(ff_ctx *c, b0model *M);
#endif
