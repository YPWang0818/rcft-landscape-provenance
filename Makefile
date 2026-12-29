# Build of the repository: the C programs of c-src/ and the check of every dependency (Python packages, FLINT, Singular).
#
#   make env          create ./.env from environment.yml (conda-forge: Python, FLINT, GMP, MPFR, Singular, a C compiler)
#   make              build every C program, against ./.env if it exists, else against $(PREFIX) (default /usr)
#   make check-deps   test the dependencies (Python packages, FLINT headers and libraries, the C programs, Singular >= 4.3)
#   make clean        remove the builds
#
# Without conda: install FLINT >= 3 (with Arb), GMP, MPFR and Singular >= 4.3 from the system and run `make PREFIX=/usr`
# (or the prefix of your FLINT); Singular is found on PATH, or set SINGULAR=/path/to/Singular.

ENV_DIR ?= $(CURDIR)/.env
ifneq ($(wildcard $(ENV_DIR)/include/flint/flint.h),)
  PREFIX ?= $(ENV_DIR)
  export PATH := $(ENV_DIR)/bin:$(PATH)
else ifneq ($(CONDA_PREFIX),)
  PREFIX ?= $(CONDA_PREFIX)
else
  PREFIX ?= /usr
endif

FLINT_CFLAGS := -I$(PREFIX)/include -I$(PREFIX)/include/flint
RPATH        := $(if $(filter /usr,$(PREFIX)),,-L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib)
LIBS         := $(RPATH) -lflint -lmpfr -lgmp -lm
MAMBA        ?= $(shell command -v micromamba || command -v mamba || command -v conda)
PYTHON       ?= $(if $(wildcard $(ENV_DIR)/bin/python),$(ENV_DIR)/bin/python,python3)

.PHONY: all c env check-deps clean

all: c

c:
	$(MAKE) -C c-src/c298 all FLINT_CFLAGS="$(FLINT_CFLAGS)" LDLIBS="$(LIBS)"
	$(MAKE) -C c-src/c298 zhu FLINT_CFLAGS="$(FLINT_CFLAGS)" LDLIBS="$(LIBS)"
	$(MAKE) -C c-src/lvoa
	$(MAKE) -C c-src/colnorm
	$(MAKE) -C c-src/modp FLINT_CFLAGS="$(FLINT_CFLAGS)" LDLIBS="$(LIBS)"
	$(MAKE) -C c-src/ffva FLINT_CFLAGS="$(FLINT_CFLAGS)" LDLIBS="$(LIBS)"
	$(MAKE) -C c-src/ranks CFLAGS="-O3 -march=native -fPIC -Wall -Wextra -std=c11 -fopenmp $(FLINT_CFLAGS) $(RPATH)"
	$(MAKE) -C c-src/residue FLINT_CFLAGS="$(FLINT_CFLAGS)" LDLIBS="$(LIBS)"
	$(MAKE) -C c-src/vvmf FLINT_CFLAGS="$(FLINT_CFLAGS)" LDLIBS="$(LIBS) -fopenmp"

env:
	@test -n "$(MAMBA)" || { echo "no micromamba, mamba or conda found: install micromamba (https://mamba.readthedocs.io), or install the packages of environment.yml from the system"; exit 1; }
	$(MAMBA) create -y -p $(ENV_DIR) -f environment.yml
	@echo "created $(ENV_DIR): now run make, then make check-deps (python: $(ENV_DIR)/bin/python)"

check-deps:
	$(PYTHON) scripts/check_deps.py

clean:
	for d in c298 lvoa colnorm modp ffva ranks residue vvmf; do $(MAKE) -C c-src/$$d clean; done
