# hejhal_real: spaces of vector-valued modular forms for a real S-matrix, in Arb (FLINT >= 3).
#   make -C c-src/residue        builds ./hejhal_real (used by voaclass/residue/solver.py; without it the package
#                                falls back to c-src/vvmf/vvmf_hejhal, which does the same in complex arithmetic)
CC      ?= gcc
CFLAGS  ?= -O2 -march=native -Wall -Wextra -std=c11
FLINT_CFLAGS ?= -I/usr/include/flint
LDLIBS  = -lflint -lmpfr -lgmp -lm

all: hejhal_real

hejhal_real: hejhal_real.c
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f hejhal_real

.PHONY: all clean
