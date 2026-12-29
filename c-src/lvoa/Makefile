# The lattice-VOA mode kernel (voaclass/exotic/lvoa.py loads ../build/liblvoa.so with ctypes; built on first use).
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fPIC -Wall -Wextra -std=c11
BUILD   := ../build

$(BUILD)/liblvoa.so: lvoa.c
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -shared -o $@.tmp lvoa.c && mv -f $@.tmp $@

clean:
	rm -f $(BUILD)/liblvoa.so
