# rcft-landscape-provenance

Paper and verification code for the classification of the unitary, strongly rational vertex operator
algebras with central charge 1 < c <= 8 on the modular data of rank <= 12 (as listed in the Anyon Atlas).

This repository accompanies *The Landscape of Rational Conformal Field Theories II: Constructing VOAs* by Yu-Ping Wang,
Yu-tin Huang and Sungjay Lee (in preparation): its 596 candidates, the ten exclusions, the 586 identifications and the
data and certificates the paper refers to. The tests that make the candidate list are those of Part I, *The Landscape
of Rational Conformal Field Theories I: Bootstrapping Characters* (same authors, in preparation), implemented here
independently (`voaclass.viable`, `doc/stage-b-viable.md`).

- `paper/` -- the full write-up of the proofs (LaTeX).
- `data/candidates.json` -- the candidate character vectors the classification starts from (conventions in the file).
- `data/modular_data.json` -- the modular data (spins and fusion rules).
- `voaclass/` -- the verification code: programs that reproduce the computations used in the proofs.
- `doc/` -- documentation; start at `doc/README.md`.

[INDEX.md](INDEX.md) says what is certified, candidate by candidate.
`doc/certificates.md` lists every certificate and record in `data/`: what it proves, how to check it, and where it comes from.
The paper gives the argument; `doc/trust-base.md` lists what it takes on trust (software, cited theorems, preprints,
hypotheses, data).

## Building

Linux on x86-64 (the C programs are compiled with `-march=native` and OpenMP). Two tested routes:

**A. Ubuntu 24.04 / Debian packages** (they ship exactly the versions needed: FLINT 3.0.1, Singular 4.3.2):

```bash
sudo apt install build-essential python3.12-venv libflint-dev libgmp-dev libmpfr-dev singular
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
make PREFIX=/usr                                # the C programs of c-src/ (about a minute)
make check-deps PYTHON=.venv/bin/python         # Python packages, the 23 C programs, Singular: all present?
source .venv/bin/activate
```

**B. Any Linux with conda, mamba or micromamba** (everything from conda-forge, in `./.env`):

```bash
make env                                        # ./.env from environment.yml: Python 3.12, FLINT 3.0, Singular 4.3.2
make                                            # the C programs, against ./.env
make check-deps
export PATH=$PWD/.env/bin:$PATH
```

Versions matter: the C programs need **FLINT 3.0** (they use matrix internals that later versions changed; FLINT 3.6, for one, does
not work), Singular must be **4.3 or later** (found on `PATH`, or set `SINGULAR=/path/to/Singular`), and
python-flint is **0.9** (pinned in `requirements.txt`; its wheel carries its own FLINT, independent of the system one).
Tested with Python 3.12, numpy 2.6, scipy 1.18, sympy 1.14, mpmath 1.3, gcc 13.3. `make clean` removes the builds.

To check the build: `pytest` (the 1806 fast tests, about 40 minutes; tests that need a missing C program are skipped).
`pytest -m slow` runs the slow tests in addition.

## Reproducing the results

```bash
python -m voaclass                              # recomputes the 10 exclusions and the 12 vectors of stage B (7 min)
python -m voaclass --identifications            # recomputes the 574 identifications (about 1 min)
python -m voaclass.classify all --jobs 4        # the classification of these 574 candidates (about 10 min)
python -m voaclass.exotic 333                   # an exotic candidate; long computations are read from shipped records
python -m voaclass.stage_a.run --jobs 5         # stage A: the 608 character vectors from the modular data (after
                                                #   python -m voaclass.stage_a.spaces --jobs 5, 16 min)
```

Candidate numbers are those of the papers: 596 candidates, numbered 1..596. Vectors without a number (excluded before the
list is made) are named `<Atlas identifier>/<a>` by their datum and principal coordinates.

How much CPU time and memory each check needs: `doc/resources.md` (the commands above take about 2.3 CPU hours and at most 7 GB;
the long computations of Part III, which the shipped records spare you, about 400 CPU hours).

## Citation

Please cite the paper (`CITATION.cff`):

```bibtex
@unpublished{LandscapeII,
  author = {Wang, Yu-Ping and Huang, Yu-tin and Lee, Sungjay},
  title  = {The Landscape of Rational Conformal Field Theories {II}: Constructing {VOAs}},
  year   = {2026},
  note   = {in preparation}
}
```

## License

The code, the text and the data computed here are under the [MIT license](LICENSE). It does **not** cover the Anyon Atlas records in
`data/atlas/`, which are the work of the authors of the Atlas (arXiv:2610.25439, arXiv:2611.24752); we know of no license for them.
`data/modular_data.json`, `data/modular_data_rank12.json` and the modular data quoted elsewhere are derived from these records. Please cite
the Atlas when you use them.

