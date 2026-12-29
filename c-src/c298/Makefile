# No. 298: the strong-generation certificate modulo a prime ideal (p < 2^62) its magnitude bound and the exact
# check of the gap, run by voaclass/exotic/c298_cert.py as ../build/c298_cert, ../build/c298_bound, ../build/c298_gap (built on first use).  FLINT and GMP.
# `make zhu`: ../build/c298_zhu, the Zhu quotient at h = 0 and the finite systems (Cartan quotients, arrow and loop models), run by
# voaclass/exotic/c298_split.py (built on first use; not part of `all`).
CC           ?= gcc
CFLAGS       ?= -O3 -march=native -Wall -Wextra -Wno-unused-function -Wno-misleading-indentation -std=gnu11
FLINT_CFLAGS ?= -I/usr/include
LDLIBS        = -lflint -lgmp -lm
BUILD        := ../build

all: $(BUILD)/c298_cert $(BUILD)/c298_bound $(BUILD)/c298_gap

$(BUILD)/c298_cert: cert.c core.h ../lvoa/lvoa.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@.tmp cert.c $(LDLIBS) && mv -f $@.tmp $@

$(BUILD)/c298_bound: bound.c core.h ../lvoa/lvoa.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@.tmp bound.c $(LDLIBS) && mv -f $@.tmp $@

$(BUILD)/c298_gap: gap.c core.h ../lvoa/lvoa.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@.tmp gap.c $(LDLIBS) && mv -f $@.tmp $@

zhu: $(BUILD)/c298_zhu

$(BUILD)/c298_zhu: zhu.c zhu_arrows.inc zhu_loop.inc cert.c core.h ../lvoa/lvoa.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -o $@.tmp zhu.c $(LDLIBS) && mv -f $@.tmp $@

clean:
	rm -f $(BUILD)/c298_cert $(BUILD)/c298_bound $(BUILD)/c298_gap $(BUILD)/c298_zhu

.PHONY: all clean zhu
