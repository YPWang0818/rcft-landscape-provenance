# vvmf_solve: continuation of character tables and weight-2 spaces in Arb (FLINT >= 3).
#   make -C c-src/vvmf          builds ./vvmf_solve (used by voaclass/vvmf/engine.py)
CC      ?= gcc
CFLAGS  ?= -O2 -march=native -fopenmp -Wall -Wextra -std=c11
FLINT_CFLAGS ?= -I/usr/include/flint
LDLIBS  = -lflint -lmpfr -lgmp -lm -fopenmp

all: vvmf_solve vvmf_hejhal

vvmf_solve: vvmf_solve.c
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@ $< $(LDLIBS)

vvmf_hejhal: vvmf_hejhal.c
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f vvmf_solve vvmf_hejhal

.PHONY: all clean
