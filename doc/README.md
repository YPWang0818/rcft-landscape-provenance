# Documentation

This repository holds the paper *Classification of VOA for rank <= 12 and 1 < c <= 8* (`paper/`) and the code that
verifies the computations its proofs rely on (`voaclass/`). The argument is in the paper; what it takes on trust (software, cited
theorems, preprints, hypotheses, data) is listed in [trust-base.md](trust-base.md).

| Document | Contents |
|---|---|
| [../INDEX.md](../INDEX.md) | **What is certified**, candidate by candidate: result, number of algebras, method, hypotheses (written by `scripts/make_index.py`) |
| [certificates.md](certificates.md) | **The certificates and records** in `data/`: what each file proves, how it is checked, its origin; what is not certified |
| [data.md](data.md) | The data files: candidate character vectors, modular data; conventions and the Python loader |
| [vvmf.md](vvmf.md) | Vector-valued modular forms: continuation of a character vector, spaces of forms of weight w, certified upper bounds on their dimensions in weights 0 and 2 (ball arithmetic), the certified residue test |
| [affine.md](affine.md) | Affine vertex operator algebras: root data and exact characters |
| [verification.md](verification.md) | The exclusions as code (`voaclass.exclusions`): the 10 excluded candidates and the 12 vectors that stage B excludes, from the current algebras left by stage A, certified; the second arguments and controls |
| [identifications.md](identifications.md) | The identifications as code: specifications, kinds, why each algebra lies on its datum, and the hypotheses used (`identify.conditions`) |
| [exotic.md](exotic.md) | The exotic candidates of Part III: exact, modular and ball computations in lattice VOAs; modes mock / smoke / full; Nos. 163, 269, 297, 333, 399, 400, 401 (every stage of the proofs; heavy ones mocked from shipped records until the full run), No. 298 (certificate, bound and ranks computable by `c-src/c298`; the Zhu quotient at `h = 0` and the finite-check polynomials shipped as records) and No. 359 (every stage, conditional on Hypothesis ex359, the randomised kernels); the full verification run: work-unit checkpoints and locks, `--plan`, the server driver (independent entries, one stage each) and its systemd unit |
| [category.md](category.md) | Which modular data determine their category: the splitting into prime factors, the types and their sources (`voaclass.gluing.category`) |
| [classification.md](classification.md) | The classification of the 574 identified candidates: method groups, hypotheses, the hook for each group; group T (the current-algebra theorems A, A', B, B') and group G with hosts of central charge 8, 16 (the gluing principle, `data/partners.json`); group L (lattices and their Z_2 orbifolds); group O (twisted doubles at c = 8, inverse orbifolds in certified ball arithmetic); group S (structure computations in small weight-two spaces of lattice VOAs, `data/classify/structure/`); group R (reductions: fermion ladder by free fermions, boson condensation by automorphism classes, semion reductions, tensor splitting, the commutant test of No. 93) computed and compared with `data/classifications.json` |
| [stage-a.md](stage-a.md) | Stage A: from the Anyon Atlas records (`data/atlas/`) to the 608 consistent character vectors (`data/stage_a/`; 596 of them are the numbered candidates): fundamental matrix, proved box, selection with gluing, MLDE check, exclusion tests; relation to the 596 candidates of `data/candidates.json`; stage A again from certified enclosures (`voaclass.stage_a.certified`, no fundamental matrix trusted) and the certificate of the gluing test (`voaclass.stage_a.holomorphic24`) |
| [stage-b-viable.md](stage-b-viable.md) | Stage B (viable): the companion paper's tests from the currents, gluing and commutant test reimplemented (`voaclass.viable`) and run on all admissible vectors of stage A: 597 candidates, 596 viable (the ten hand exclusions stay viable); hosts of central charge 8 and 16 as a separate extra (No. 220); certificates, check, validation at 8 < c < 16, resources |
| [resources.md](resources.md) | How much computing each check needs: CPU time and peak memory of stage A, Parts I and II, the exotic candidates in mock, smoke and full mode, the long stages, and stage B, measured with `/usr/bin/time -v` |
| [paper.md](paper.md) | How the paper is built; generated tables; the rules for referring to candidates and modular data |

## Quick start

```bash
pip install -r requirements.txt        # numpy, scipy, mpmath, sympy, python-flint, pytest
make -C c-src/vvmf                     # the C programs of the modular-form engine (needs FLINT >= 3 with Arb)
make -C c-src/residue                  # optional: a faster solver for the residue test
make -C c-src/ranks                    # No. 341: certified rank bounds modulo p (built on first use; FLINT)
make -C c-src/c298                     # No. 298: certificate, bound and exact gap (built on first use; FLINT)
python -m voaclass.stage_a.atlas --check  # stage A, input: the 614 Atlas data of rank <= 12, axioms checked exactly (15 s)
python -m voaclass.stage_a.spaces --jobs 5  # stage A, step 1: the fundamental matrices of the 542 data (16 min; resumable)
python -m voaclass.stage_a.run --jobs 5     # stage A, steps 2-5: selection, gluing, MLDE check, exclusion tests -> 608 vectors (5 min)
python -m voaclass.stage_a.certified --jobs 3  # stage A from certified enclosures, compared with selection.json (about 2 h)
python -m voaclass.stage_a.holomorphic24   # the certificate of the gluing test (data/stage_a/gluing.json)
python -m voaclass                     # end to end: the 10 excluded candidates and the 12 vectors of stage B, second arguments, controls
python -m voaclass --identifications   # end to end: every identification with its hypotheses, about 40 s
python -m voaclass.classify T --jobs 3 # the 387 classifications by the current-algebra theorems, compared with the data
python -m voaclass.exotic 333          # Part III, one candidate (163, 269, 297, 298, 333, 341, 359, 360, 399, 400, 401): every statement of its section
                                       #   (--mode mock: heavy stages from records; smoke: reduced; full: everything, for the server)
pytest tests/                          # tests that need a C program are skipped when it is not built;
                                       # tests marked slow (minutes each) run with  pytest -m slow
```

## Layout

```
data/        atlas/ (the Atlas records of rank <= 12: the input of stage A), stage_a/ (its results: spaces, selection, the 608
             consistent vectors; partners.json.gz is its second input), candidates.json (the 596 candidates), viable/ (stage B),
             exclusions.json, identifications.json, classifications.json, exotic/ (records of Part III), modular_data.json (the 542 data of
             the paper), modular_data_rank12.json (all 614 of rank <= 12; both reproduced from atlas/)
voaclass/    the Python package (data, affine, vvmf, and one sub-package per family of exclusion arguments)
c-src/       C sources (vvmf: modular-form solvers; residue: the same method in real arithmetic; lvoa, modp: lattice VOA
             products and linear algebra modulo 62-bit primes for voaclass.exotic)
scripts/     generators of files used by the paper; exotic-full-run.sh (+ queue, exotic-run-one.sh for one entry, systemd unit installer): the full run of Part III
tests/       pytest
paper/       main.tex (preamble, front matter, \part lines, \input of the sections), sections/*.tex (one file per
             section, generated tables included), references.bib
doc/         this documentation
```

## Conventions used everywhere

- A **candidate** is a vector of characters that stage A leaves (`stage-a.md`; Section 2 of the paper). It is
  identified by its number, the `index` of `data/candidates.json`, which is the number printed in Appendix A.
- A **modular datum** is identified by its identifier in the Anyon Atlas (arXiv:2610.25439), `Brr-nnnnn`; its simple
  objects are in the order of the Atlas record, object 0 being the unit.
- Characters are q-series coefficients (dimensions of graded pieces), never Virasoro-primary multiplicities.
- Exactness: integers and rationals are exact; real and complex numbers are balls of python-flint (Arb) unless a
  function says it is a floating-point screen.
