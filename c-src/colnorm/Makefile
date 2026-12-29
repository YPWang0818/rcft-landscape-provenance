# Column-sum norms of mode tables (voaclass/exotic/certificate.py loads ../build/libcolnorm.so with ctypes; built on first use).
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fPIC -Wall -Wextra -std=c11
BUILD   := ../build

$(BUILD)/libcolnorm.so: colnorm.c ../lvoa/lvoa.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -shared -o $@.tmp colnorm.c -lm && mv -f $@.tmp $@

clean:
	rm -f $(BUILD)/libcolnorm.so
