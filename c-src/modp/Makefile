# Linear algebra modulo p < 2^62 on FLINT (voaclass/exotic/modp.py loads ../build/libmodp.so with ctypes; built on first use).
CC          ?= gcc
CFLAGS      ?= -O3 -march=native -fPIC -Wall -Wextra -std=c11
FLINT_CFLAGS ?= -I/usr/include
LDLIBS       = -lflint -lgmp
BUILD       := ../build

$(BUILD)/libmodp.so: modp.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(FLINT_CFLAGS) -shared -o $@.tmp modp.c $(LDLIBS) && mv -f $@.tmp $@

clean:
	rm -f $(BUILD)/libmodp.so
