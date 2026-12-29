# Certified lower bounds for ranks modulo p (voaclass/exotic/ranks.py loads ../build/libranks.so with ctypes; built on first use).
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fPIC -Wall -Wextra -std=c11 -fopenmp
BUILD   := ../build

$(BUILD)/libranks.so: ranks.c terms.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -shared -o $@.tmp ranks.c -lflint -lgmp && mv -f $@.tmp $@

$(BUILD)/ranks_terms: terms_main.c terms.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ terms_main.c

clean:
	rm -f $(BUILD)/libranks.so
