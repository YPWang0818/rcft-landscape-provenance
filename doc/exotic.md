# The exotic candidates of Part III (`voaclass.exotic`)

The exotic candidates are identified by explicit subalgebras `U` of lattice vertex operator algebras `V_L`, given by vectors
with coordinates in a multiquadratic field `K`. Their verification is computed in three kinds of arithmetic:

- **exact**: integers of `K` over common denominators, rational matrices (python-flint), no reduction modulo primes;
- **modulo prime ideals**: `K` reduced at a prime ideal of degree one over a prime `p < 2^62` that splits completely in
  `K` (residue field `F_p`). A rank modulo `P` is a lower bound for the rank over `K`, a kernel dimension an upper bound
  ("safe direction"); exact statements follow from a multimodular certificate with an a priori bound, or from a lift
  (Chinese remainder theorem and rational reconstruction) followed by an exact check;
- **ball arithmetic**: python-flint `arb`/`acb`, and the C solvers of `voaclass.vvmf`.

```bash
python -m voaclass.exotic 333                 # mock mode (default): every statement of the section, about 5 minutes
python -m voaclass.exotic 333 --mode smoke    # the heavy stages with reduced parameters, compared with the records
python -m voaclass.exotic 333 --mode full     # everything with the full parameters (see the run times below)
python -m voaclass.exotic 333 --mode full --plan                  # the work units of the heavy stages, which are done; runs nothing
python -m voaclass.exotic 333 --mode full --stages certificate    # only these stages (no statements)
```
`c333.verify(mode)` returns `{"candidate", "mode", "statements", "ok", "seconds"}`; a statement is
`{"label", "claim", "value", "how", "ok"}` (`label` is the label of the section or theorem of the paper).

## Status

Every stage of the proofs of all eleven candidates with code (Nos. 163, 269, 297, 298, 333, 341, 359, 360, 399, 400, 401; No. 366
rests on the literature) is computable by this package, and `python -m voaclass.exotic <n>` confirms every statement in mock mode
(heavy stages read from the shipped records) and in smoke mode (heavy stages recomputed with reduced parameters, compared with the
records; the statements then read the records, `stage.statement_record`).  Light stages are computed in every mode: all exact checks,
ball arithmetic, the light computations modulo primes.  The full run (`--mode full`) recomputes the heavy stages; it is for a
server, checkpointed by work units and driven by `scripts/exotic-full-run.sh` (section "Full verification run").  Times and memory
of every mode: `doc/resources.md`.

**Origin of the shipped records** (`doc/certificates.md`, column "origin").  Computed by this repository: every record of Nos.
297, 298, 333, 359, 399, 401, and all of Nos. 163, 269, 341 except the following, converted from the original computation:
- No. 163 `coset_dims`, `coset_ring`, `coset_zhu`: they served only a second argument that the paper no longer contains (the
  statements labelled "extra" below); not on the path of Theorem ex163.
- No. 269 `weight6`: from the original computation; `--mode full --stages weight6` recomputes it (`doc/resources.md`); `zhu` is recomputed
  in every mode and compared with its record.
- No. 341 `dims` (confirmed by a full run except weight 5, whose bound is Lemma ex341-ranks), `counts` (superseded by Lemma
  ex341-ranks and the smoke run for `n <= 3`), `crossing` (a certificate: every run solves the systems again and recomputes
  every uniqueness certificate exactly).

## Stages and modes (`stage.py`)

A verification is a list of stages; each returns a JSON record. A stage that takes more than about ten minutes on a
4-core machine is **heavy**:

| Mode | Light stages | Heavy stages |
|---|---|---|
| `mock` | computed | the shipped record `data/exotic/records/<candidate>/<stage>.json`, after the stage's consistency check |
| `smoke` | computed | computed with reduced parameters (one prime ideal, a lower weight), compared with the shipped record |
| `full` | computed | computed with the full parameters; written to `logs/exotic/<candidate>/` (untracked), resumed if present; inside a stage every work unit is checkpointed (next section) |

A heavy stage whose record is **still to be shipped** (`Stage(pending=check)`, listed in the module's `PENDING`, not in `ORDER`) is
run only with `--stages`: its smoke run is checked by `check` alone until the record exists, mock mode needs the record, and
`verify()` and its statements do not use it.  At present: No. 359, `blocks`.

## Full verification run

The heavy stages take from minutes to days; the full run is meant for a server. Each heavy stage is split into its natural
work units, and each finished unit is written to disk, so a crash, a reboot or a stop loses at most the unit in progress.

**Checkpoints (`stage.py`).** In full mode `stage.run` gives the stage's computation a `stage.Units` object for the directory
`logs/exotic/<candidate>/<stage>_<hash>/` (`<hash>`: the hash of the full parameters, as for the result file
`<stage>_<hash>.json`). The computation calls `stage.unit(key, fn)`: the value of `fn()` is stored as `<key>.json` (and
`<key>.npz` for numpy arrays; temporary file, fsync, rename), and a rerun loads it instead of calling `fn`. Values are nested
dicts, lists, tuples, numbers, strings, Fractions, numpy scalars and arrays, restored with the same types and dtypes (integer
arrays with entries in `[0, 2^32)` are stored as uint32). A loop that carries state from unit to unit (a span grown weight by
weight, a random generator) stores that state with the unit (`Units.save` / `Units.load`), so a resumed run computes exactly
what an uninterrupted one computes; only timings differ (`tests/test_exotic_stage.py` checks this for a toy stage interrupted
after every number of units and for reduced runs of the real stages). `stage.unit(key, fn, group=G)` uses the directory
`logs/exotic/<candidate>/G/`, shared by stages that need the same computation. In mock and smoke mode and in light stages the
units are pass-through: nothing is written and nothing changes. A unit file that cannot be read (a power loss during the write)
is recomputed.

**One process per unit.** A unit is computed under a lock file `<key>.lock` (host, process id, time; created together with its
content, as a hard link of a temporary file). A second process that needs the unit gets `stage.Busy` instead of computing it
again; the lock of a process that no longer runs on this host is stale and taken over, the lock of another host is respected. A
stage is held in the same way by one process (`<stage>_<hash>.lock`), except the stages marked `shared`: their units are
independent of each other and are taken through `stage.each(items, fn)`, which comes back to the units held elsewhere until every
unit is done. Several processes started on a shared stage therefore divide its units among themselves, and each of them ends with
the complete record. Shared stages: `weight6` of No. 269 (its blocks), `weight6` and `weight7` of No. 359 (their orbits; the
sector kernels they need are units of a shared group, so a kernel is also computed once). `python -m voaclass.exotic N --stages
...` exits with status 75 when a stage or a unit it needs is held by another process; nothing is recorded then.

| Candidate | Stage | Work unit (key) |
|---|---|---|
| 333, 297, 401 | `certificate` | one prime with its ideals (`p<p>`; the ideals of a prime share their mode tables, so they stay together) |
| 298 | `certificate` | one prime with its two ideals (`p<p>`: two runs of `c-src/c298` `c298_cert`); `bound`, `ranks`: one run each (the stage itself) |
| 163, 399 | `certificate` | `p<p>` per prime, `p0_complement` (`R_w`, `D'_w` at `p0`), `bound` |
| 269 | `certificate`, `xclose` | `p<p>` per prime, in the shared directory `ideal_runs_<hash>`: one engine run gives both stages |
| 297, 401 | `singular` | `sector<k>` (the record of a sector), `k<k>_head` (spans of `U_3`, ..., top commutant, allowed pairs), `k<k>_L<level>_J<J>` per block; the spans of `U_3`, ... are recomputed on a rerun only when a block is left |
| 269 | `weight6` | `generators` (`S_3`, `S_4`), `block_<nu>` per target block (independent: shared stage); `W_5` is rebuilt on a rerun only in the blocks the unfinished targets need |
| 163 | `coset_dims` | `RW<n>` per weight (the sketched rank of the raising words; the words that raise it, as 32-bit rows `RW<n>.u32`), `QP<n>` per weight (the sketched rank of the quasi-primary vectors of the module `C.V_K[1]`; their rows `QP<n>.u32`) |
| 163 | `coset_strong` | `W<n>`, `S<n>_u5` per weight (`N_n(S)` and the generators chosen; shared directory `coset_strong_<hash>`) |
| 163 | `coset_ring` | `W<n>`, `S<n>_u5` (shared), `R<n>` per weight (`C_2(C)_n`, the monomials, the relations), `Q<n>` per degree (the ideal on the live monomials, below) |
| 163 | `coset_zhu` | `W<n>`, `S<n>_u5` (shared), `O_prime` (with the checkpoints `O_prime_w<weight>`), `standard` (the standard monomials), `rewriting` (the left multiplications); the structure computations after them take minutes |
| 163 | `zhu_u` | `blocks_L3`, `blocks_L4` (the blocks of `U` by level, in the directory `c163_zhu_blocks_<hash>` shared with `zhu_coset`), `relations_<labels>` (the charge-independent relations of each D4 label, closed), `nu_<label>_<z>` per highest weight (124 units) |
| 163 | `zhu_coset` | `blocks_L3`, `blocks_L4` (shared with `zhu_u`), `W<n>` of the coset engine (shared `coset_W_<hash>`); the relations and the three quotients are not split further (about an hour in the original run) |
| 269 | `coset_lower`, `coset_upper` | `W<n>`, resp. `QP<n>` (with the state of the random generator) per weight |
| 269 | `c2ring` | `class<i>` per glue class (its record, the spans `I_n`, the random state); `C_2(C)` before the classes is not checkpointed |
| 297, 401, 269 | `bound`, `ranks`, `row_sums` | one unit: the stage itself (its result file) |
| 359 | `commutant` / `sector_dims` / `pairs` | `p<p>` per prime (its eight ideals) / `<class>_L<level>` per sector level / `mu_<class>` per sector of `K^*/K` (the spectra of `T` on its levels `0..2`; group `c359_pairs_p<p>_l<lmax>`) |
| 359 | `weight6`, `weight7` | `w<n>_<torus weight>` per orbit (independent: shared stages); the sector kernels `sector_c<class>_L<level>` in the group `p362_sector_kernels`, the generators `S<n>` in `p362_gens_<hash>` |
| 359 | `ring` / `tops` | `pair<i>` per pair `{a, -a}` (its record, the spans `I'_n` after it) / `p<p>_class_<a>` per charged class (its modules and all products of weight `<= 6`), `p<p>_<order>` per prime and order (the 91 quotients); both share the kernels `C_L<n>`, `<a><+->_L<level>` in the group `c359_kernels_p<p>_d3000` |

**The plan.** `python -m voaclass.exotic <n> --mode full --plan [--verbose] [--json FILE]` runs nothing: for every heavy stage it
prints the result file (DONE when present), the units with their sizes (block states, `dim V_K[n]`, `dim V_6[nu]`, ideals per
prime; taken from the shipped records, which list the same blocks), which units are finished, and, once some are, an estimate of
the time left (the finished units' seconds extrapolated with cost ~ size^2 for blocks and weights; rough). Sizes now: No. 401
`singular` 747 units (blocks of 1 to 106233 states; 65866 s for 599 units in the run here, 2026-12-27); No. 269 `weight6` 127 blocks of
2498 to 21692 states; No. 163 `dim V_K[n]` up to 113559 at `n = 14`. **Memory.** `coset_dims` (163) keeps the module `N_n`
dense: `(dim V_K[n] - dim C[n]) x dim V_K[n]` entries of 8 bytes, about 30 GB at `n = 13` and 90 GB at `n = 14` -- no longer:
`coset_dims` now computes both bounds in bounded memory (`coset.raising_bounded`, `coset.module_upper_qp`; see the section of
Nos. 163, 399, 400), about 8 GB at `n = 14`. The `W_n` of the coset that `coset_ring` and `coset_zhu` use take about 13 GB at
`n = 14`. `coset_zhu` at `TOP = 14`: its first unit `O_prime` is some 1700 products `P_n x_(m)` of matrices of up to 14477 x
8301 x 4712, done as exact float64 products (`coset._mulmod`, BLAS, for `p < 2^21`; through the reduction kernel they would take
days). The mode table of the engine for `(g, m, k)` is the same for all generators of weight `g`: their operators are made
at once, and the table is never held as a whole but applied in 32 groups of the acting states whose images are added
(`CosetEngine.act_coords(..., pieces=)`; the tables of the modes `m >= -1` that the unit `standard` needs have up to 9 10^8
triples, 45 GB while they are built, and the tables of one unit together do not fit either); the unit `O_prime` prints one
line per generator and saves the span when the generators of one weight are done (`O_prime_w<weight>`), so an interrupted run
goes on from there. With the bases (20 GB) and the operators (11 GB) the stage holds about 45 GB. Above weight 14 `coset_ring` keeps the ideal of the relations only on the *live* monomials: `I_n = sum_i x_i
I_{n - g_i}` has no relations of its own there, a monomial `x_i w` with `w` in a degree where the quotient vanishes (or `w`
itself such a monomial) is in the ideal, and the rest of the ideal is a span over the other monomials
(`coset.CosetEngine._ideal_live`; in degree 18 the ideal on all 41417 monomials is a 14 GB matrix, several copies of which
exhausted 64 GiB). The blocks of No. 359 have up to `1.4 * 10^6` states and operators with `10^9` structure constants: no
operator is assembled; `chunked.images` computes the structure constants for a slice of the source states at a time, multiplies
the chunk by the sketch (a dense matrix of at most `5 * 10^7` entries) and by the matching columns of the source basis, and
drops it; the sector operators of the randomized kernels are kept as their chunks (`chunked.ChunkedOp`, 12 bytes per entry).
`dim P_n(w)` is the sum of the dimensions of the sector kernels (`PKernels.dim`), not the number of rows of a basis that is
built (3624 vectors of `1.4 * 10^6` coordinates in the largest block of weight 7), and the generators are applied in the order of
their weights until the rank reaches that dimension. The bases `P_n(w)` of the source blocks, the sector kernels and the
enumerated blocks are kept up to fixed budgets (the oldest dropped first) and rebuilt or reloaded on demand.

**The driver.** `scripts/exotic-full-run.sh` works off a queue (default `scripts/exotic-full-queue.txt`) of independent
entries, one stage each: a line `CANDIDATE STAGE [mem=G] [procs=N] [after=STAGE,...]` is one process `python -m voaclass.exotic N
--mode full --stages STAGE` with its own `ulimit -v` (`mem`, GiB), log and status; `procs=N` starts `N` processes on a shared
stage; `after=...` makes the entry wait for stages of the same candidate that compute the same work units (the spans `W_n` of
No. 163, the generators of No. 359, the engine runs of No. 269). A line `CANDIDATE all` is the complete verification with every
statement, run after all other entries of the candidate (it writes `logs/exotic/run/<candidate>-statements.json`). An entry
that fails stops nothing but the entries that wait for it.

```bash
scripts/exotic-full-run.sh --dry-run                     # the entries with their state (done, to run, waits, failed)
scripts/exotic-full-run.sh --plan                        # the work units of every candidate of the queue
scripts/exotic-full-run.sh --jobs 8 --python /path/to/python              # run (in the foreground)
scripts/exotic-full-run.sh --jobs 8 --total-mem-gb 90                     # under a memory cap of 100 GB for the account
scripts/exotic-full-run.sh --only 362_weight7,163 --jobs 4               # some entries only
scripts/exotic-run-one.sh 359 weight7 --mem-gb 64 --background            # one entry by itself, also while the driver runs
```
Options: `--jobs N` processes at a time (default 2), `--mem-gb G` the default `ulimit -v` of a process (default 24; an entry's
`mem=` overrides it), `--total-mem-gb G` (default 0: no bound) the limits of the processes running at a time add up to at most
`G` GiB: for a machine or an account with a memory cap (a cgroup limit, say), where the kernel otherwise kills the largest process
of the account when the sum reaches the cap, whichever process grew; with the bound a process that outgrows its own limit fails
by itself with a `MemoryError` and the others are untouched (an entry with `mem` above `G` runs alone under the limit `G`; an
entry that does not fit now is passed over until it does), `--nice N` (default 10), `--threads T` BLAS threads per process (default 1), `--attempts K` (default 3: an
entry that failed K times is given up), `--queue FILE`, `--only LIST`, `--python PY` (default `$PYTHON`, else
`.venv/bin/python`, else `python3`), `--state DIR` (default `logs/exotic/run`). State in `logs/exotic/run/`:
`<CANDIDATE>_<STAGE>.log` (`.p<k>.log` for the processes of a shared stage), `driver.log`, `status/<entry>.done`, `.failed`,
`.attempts`, `.running.<k>`, and `driver.lock` (one driver at a time). An entry is done when its stage's result exists, so an
entry whose result is on disk is marked done in seconds and the status files may be deleted at any time. A process that ends with
status 75 (held elsewhere) costs no attempt; the driver comes back to it. The driver exits 0 when the queue is worked off (open
entries are listed in `driver.log`), 130 on a signal (it stops its processes).

**One entry by itself.** `scripts/exotic-run-one.sh CANDIDATE STAGE|all [--mem-gb G] [--nice N] [--threads T] [--python PY]
[--state DIR] [--suffix S] [--background]` is what the driver starts, and it can be used directly: to run a failed entry again
with another memory limit, to add a process to a shared stage, or to run a single stage without the queue. It resumes from the
work units on disk, writes the same log and status files, and returns the status of the computation (75: held by another
process, nothing recorded; 143: stopped by a signal).

**The systemd unit.** `scripts/install-exotic-full-run-unit.sh [--memory-max 90G] [--enable] [--start] [--dry-run] [-- DRIVER
OPTIONS]` writes `~/.config/systemd/user/exotic-full-run.service` (`Restart=on-failure` with 10 minutes between restarts,
`KillMode=control-group`, `MemoryMax` for all processes of the run, `Nice=10`, `WorkingDirectory` = the repository). It starts
nothing unless `--start` is given; with `--enable` the unit starts at boot (without a login session only when lingering is
enabled: `loginctl enable-linger`). `--dry-run` prints the unit. Paths with spaces are not supported in the unit.

```bash
scripts/install-exotic-full-run-unit.sh --enable --start -- --jobs 3 --mem-gb 28 --python /path/to/python
systemctl --user status exotic-full-run; tail -f logs/exotic/run/driver.log
systemctl --user stop exotic-full-run        # stop; the next start resumes
```

**Resuming.** Run the driver again, start the unit, or start the entry with `scripts/exotic-run-one.sh`: entries marked done are
skipped; the others restart, and inside a stage every finished unit is loaded instead of computed (the log says `N units reused,
M computed`). To give an entry that is out of attempts another try, delete its `status/<entry>.attempts` (the stage results stay
and are reused); to recompute a stage, delete its result file
`logs/exotic/<candidate>/<stage>_<hash>.json` and its unit directory (and the shared `coset_*` / `ideal_runs_*` directories if
they should go too). Changing the full parameters of a stage changes `<hash>`: a fresh directory.

**Replacing the shipped records.** After the run: (1) `python -m voaclass.exotic <n> --mode full` (or the `all` lines of the
queue) confirms every statement with the full records. (2) `python -m voaclass.exotic <n> --mode full --promote [--stages ...]`
copies the full-mode result of each heavy stage to `data/exotic/records/<n>/<stage>.json` after the stage's own check (the
check of the mock mode; `--force` skips it); the record it replaces is kept once as
`data/exotic/records/<n>/previous/<stage>.json` for comparison. A stage may merge the new result with the record it replaces
(`Stage.merge`). (3) Run `pytest
tests/test_exotic_*.py` and `pytest -m slow tests/test_exotic_*.py`. (4) Update the "Mocked" paragraphs above, the paper's numbers
(primes, bounds, products); the `previous/` copies are for the comparison only.

**The checks accept both kinds of record.** Each check verifies the mathematical consistency of a record, whatever its primes:
the 21-bit records converted from the paper's runs and the 62-bit results of this repository (field names of the full run).
- Certificates (`certificate.check_ideals`, used by Nos. 163, 269, 297, 333, 399, 401): the words of the stated weight; at every
  ideal the ranks of `W_w` = the dimensions, no failure (and the conditions of Proposition ex-next for 297, 401); every ideal a
  prime ideal of degree one of `K` over a prime splitting completely, none twice; the stated product is that of the complete
  primes (all `2^k` ideals present); it exceeds `2B`, with `B` from the stage bound (No. 333: `10^63.62`, its value rounded up;
  297, 401: the shipped bound record; 163, 399: the stage `bound` (heavy, `Engine.pairing_bound`), compared in the statement
  "Step 1, bound" with the complete primes of `certificate` and `certificate_extra`; 269: the light stage `bound`, recomputed from
  the norm tables of the stage `norms`). The number of ideals and
  primes of the paper's run (26 / 13, 36 / 18, 56 / 14, the counts 202501, 25772, 155903 of non-zero images) is required only of
  a converted record (`source` other than `computed`); a computed one must have the same count at all its ideals.
- (E2) of No. 269 (`check_xclose`): no failure, every pair `(w, i)` where listed, the ideals as above; a record marked complete
  needs complete primes whose product exceeds `2B` (any primes, not the 56 ideals of the 21-bit run).
- Bound records of Nos. 163, 399 (`glued.check_bound`), 297, 401 (`principal.check_bound`) and norm tables of No. 269
  (`c269.check_norms`): `B` recomputed from the norm entries (`certificate.check_bound_record`: every entry finite,
  `colsum >= 0`, `delta` a positive integer, its target that of its mode, the chains of `bound_from_norms`); the entries are
  exactly the expected tables (`expected_entries`: every raising transition `0 <= k < kt <= 5` of every letter except from the
  vacuum to `kt < g`, and every letter `zeta` of the stated rule -- a dropped table fails); the acting vectors are the letters;
  the sources (`h`-perp of weight 1 and den 1, and `x0` for 163, 399) recomputed exactly.  The smoke run (`w_max = 3`, for 297
  and 401 `w_max = 4`) must give the same entries as the record on its transitions (`certificate.compare_bound_records`).
  The certificates of 163 and 399 (`glued.check_certificate`) compare their product of primes with `2B` of the bound record.
  The bound records of 297 and 401 also list the least set of 62-bit primes this `B` needs (`primes_62bit_needed`); the
  shipped certificates use at least as many.
- The smoke comparison of No. 333 uses the record's `smoke_reference` when it has one (the 21-bit record), the runs of the
  record when their `w_max` is the smoke run's, and otherwise the dimensions of the paper.

`tests/test_exotic_stage.py` checks every adapted check on a synthetic record of the full run's form (passes) and on corrupted
ones (an ideal missing or twice, too few primes for `2B`, a failure, a wrong rank), checks the norm tables of No. 269 (tampered
entries, a dropped table, a wrong `zeta` flag or source fail), promotes a norm-tables result through the command line (the bound
recomputed from the promoted record is the shipped `10^73.505`), and (slow) runs the stage `ranks` of No. 297 at its
full parameters, promotes it and confirms all statements of No. 297 in mock mode with it.

## Infrastructure

| Module | Contents |
|---|---|
| `lvoa.py` (`c-src/lvoa`) | the products `a_(m) b` of basis states of `V_L` (Frenkel-Lepowsky-Meurman vertex operators, a bilinear cocycle), exact or modulo `p < 2^62`; `Target.block_many` (C `lvoa_block_many`): the loop over the acting keys in C, used by `Sector.modes` for more than one key (the same entries in the same order as one `block` call per key, the reference; `tests/test_exotic_163.py`) |
| `modp.py` (`c-src/modp`) | linear algebra modulo `p < 2^62` on FLINT: reduced echelon form, reduction against an echelon basis, spans, kernels; `apply` / `apply_t`: images of many vectors under sparse mode tables combined with letter coefficients (`apply_t`: sources as columns, Shoup multiplication, equal entries merged) |
| `sector.py` | blocks of `V_L` or `V_{L+shift}` by level and torus weight; `form_mod` takes the torus weights modulo an integer (a grading by a finite subgroup of the torus) |
| `chunked.py` | a mode operator modulo `p` in chunks of the source states (its table of structure constants is never assembled): `chunks`, `images` (images of many vectors, sketched per chunk), `ChunkedOp` (the operator as its chunks, used through `T @ V`), `mulmod` (exact products modulo `p < 2^21` through float64) |
| `field.py` | multiquadratic fields: arithmetic, embeddings, the `2^k` ideals over a split prime, reductions, `from_residues` and `lift` (CRT + rational reconstruction) |
| `exact.py` | `KVec` (vectors of `V_L` over `K`) and `Algebra.prod(x, m, y)`: exact products |
| `inner.py` | `V_{A_{n-1}}`: `sl_n = V_1` (checked on all pairs), `Ad(g)` for rational `g` and its extension to `V_2` (checked on all products `x_(-1) y`, `x_(-2) 1`) |
| `certificate.py` | the multimodular strong-generation engine (below) |
| `moment.py` | the moment certificate in ball arithmetic |

### The certificate engine (`certificate.Engine`)

Input: the Gram matrix of `L`, the field, the letters (vectors with integral coordinates and their weights), `w_max`, and
optionally a torus grading (forms, modulus). Letters are grouped by (weight, torus weight); a mode table is computed once
per prime, per (group, mode, source block), and used for the `2^k` ideals above the prime.

- `ideal_run(p, ideals)`: `W_w` (spans of raising words on the vacuum, block by block) and the closure of every
  non-raising mode (`t_(m)`, `m >= g - 1`, down to weight 0; the weight-preserving modes of letters of weight `>= 2` are
  not applied at `w_max`): number of non-zero images, failures.
- `complement_ranks(p, r, V1_rows)`: ranks of `R_w` (raising words on given vectors of `V_1`; random combinations of large
  sources, stopping at the complement of `W_w`: lower bounds) and of `D'_w`.
- `bound()` (No. 333 only; `U_1 = 0`, so the coordinates of `l zeta r 1` vanish modulo `P` and no pairing factor is needed):
  `log10 B`, the product of the column sums of rigorous entrywise bounds of the scaled mode tables `Delta t_(m)` (as in
  `mode_norms`; tables keyed by mode, source and target weight) along the worst path `0 -> n` (raising), one weight-preserving
  letter at `n < w_max`, `n -> 1` (lowering).
- `pairing_bound(sources, zeta)`: the bound of Proposition ex-strong exactly for its numbers `I = (r's, zeta r 1)` (raising
  words `r`, `r'` in all letters; `s` a source of `R`: the integral basis of `h`-perp from `hperp_integral`, or an extra
  vector; `zeta` empty or one of the letters given by `zeta`, by default the weight-preserving letters of weight `>= 2` below
  `w_max`): `|iota(Delta I)| <= g_w |r's|_1 |zeta r 1|_1` with `g_w = gram_entry_bound(G, w)` (the largest Gram entry of `V_w`
  in the monomial basis: `prod c_m! (m g)^c_m` over the partitions, `g = max |G_ij|`, checked against the exact form in
  `tests/test_exotic_bound.py`) and the `l1` norms grown along the words by the scaled column sums of the raising tables
  (`mode_norms`; `Delta` = the denominator of each table; every complex embedding up to conjugation; 1% margin per table).
  Only raising tables and the tables of the letters `zeta` are computed.  `mode_norms(engine="cjobs")` runs every product and
  column sum of a target block in one call of `c-src/colnorm` (the lvoa kernel compiled in; `make -C c-src/colnorm`); `engine="c"`
  (block_many + C column sums) and `engine="numpy"` (the reference) give the same entries (test).  The record (entries per
  letter, mode and source weight) lets `bound_from_norms` recompute `B` without the tables (`check_bound_record`).
- `hperp_integral(A, K, h, S)`: an integral basis of `h`-perp in `V_1` exactly over `K` (elimination over `K` per torus block),
  checked to pair to zero with `h`, and its `l1` norm.
- `primes_needed(log10_B, K)`: the largest primes `< 2^62` splitting completely in `K` with `prod p > 2B`.

## No. 333 (`c333.py`)

`U` = the vertex subalgebra of `V_{A5}` generated by the orbit of an Ising vector `e` under `G = S5` acting by inner
automorphisms, `K = Q(i, sqrt 6)`. Data: `data/exotic/333/construction.json` (Gram matrix, field, the generators `tau`,
`five` of `G`, `e`, the fifteen orbit vectors, the reduced basis of `U_2`, the polynomial of the moment certificate; keys
`"beta|n:i,..."`, fractions as strings).

| Stage | Statement of the paper | How | Time |
|---|---|---|---|
| `group` | `G = <tau, five>` is S5, irreducible on `Q^6`, S4 by signed block permutations; centralizer orbits 2, 4, 8 (orders 2, 3, 5) | exact | < 1 s |
| `orbit` | (a): `G.e` = the fifteen stored vectors; `Stab(e)` of order 8 with centre `<t_e>`; the labels are the 15 double transpositions | exact | 4 s |
| `relations` | (i)-(vi) of "The fifteen Ising vectors", the 2A triples = Klein four-groups, `U_2` closed in weight two | exact (rank 20 modulo one ideal) | 18 s |
| `unitarity` | `theta_std` respects the products of weight `<= 2`; the Hermitian form is positive definite on `V_1`, `V_2` | exact | 1 s |
| `two_a` | the lowest weights of `U_2A`; `1/10 <= h <= 5/2` | exact | < 1 s |
| `certificate` (heavy) | rank `W_w` = 1, 0, 20, 80, 335, 1101 and closure at every ideal | modulo primes | full: 4 primes x 4 ideals, about 45 s per ideal (12 min) |
| `bound` (heavy) | `B = 10^63.618` (the weight-preserving letter only below `w_max`, as the proof uses it; rigorous entrywise bounds); 4 primes of 62 bits give `10^74.66 > 2B` | floating point, rigorous: column sums of entrywise bounds `sum |iota(c_a)| |q_a|` (ball-arithmetic `|iota(c_a)|`), 1% factor covers the rounding; mock: the record `bound.json` with its norm table (`Engine.bound` records every table it visits; `check_bound`: the table complete, `certificate.adjoint_tables`, `B` recomputed by `certificate.adjoint_bound_from_norms`, `63.62` its value rounded up, the four primes); smoke: `w_max = 4`, its tables equal to the record's | 75-270 s; smoke about 1 min |
| `ranks` | `R_w` = 35, 240, 1175, 4575, 15465 (complementary to `W_w`); `D'_w` = 20, 285, 1101 at one ideal `p_0` over the largest split prime `< 2^62` | one ideal (lower bounds) | 165 s |
| `sectors` | lowest-weight vectors in `V_A5` and `V_{A5+omega_k}` (lowering modes of `U_2`, `U_3 = W_3`, `U_4 = W_4` modulo `p_0`), also with `U_2` alone; commutants of `o(U_2)` on the tops; invariant forms on the tops of `omega_1`, `omega_2` and commutant and forms on `Lambda^3 C^6` lifted from 2 primes (8 ideals) and verified exactly; `Theta^2 = -38/3 + 8 i sqrt6` | one ideal (upper bounds); exact lifts | 45 s |
| `moment` | negative bounds at `sigma^2 = 2/13, 1/6` (also through weight 4 with `h_min = 1/16`) | ball arithmetic | < 1 s |
| `category` | `kappa`, `sigma^2`, `d_N`, `dim C = 672 + 384 sqrt3`, the unique solution of the rank equations | exact | < 1 s |
| `datum` | the data with `D^2 = 672 + 384 sqrt3` and `c = 5 mod 8` | ball arithmetic | < 1 s |
| `polar` | `dim V(rho; e) <= 1` for `B11-00079` and `B11-00075`, every element determined by its vacuum constant term; `B11-00079`: the element with constant term 1 has vacuum `q^1` coefficient in a ball around 8 (excludes 0: `dim U_1 = 0` impossible); `B11-00075`: the element with constant term 1 (20 levels) has every stored coefficient of No. 333 as the only integer in its ball | `voaclass.exotic.vvspace` = `voaclass.vvmf.certify` (16 / 20 levels, 256 bits) | about 1 min |

**Mocked.** The stages `certificate` and `bound` are heavy (the bound takes a few minutes; its
record is a full run of this repository, stamped with its `code_commit`). In mock mode `certificate` reads its record, the full run of this repository on the
four largest primes `< 2^62` splitting completely in `K` (16 ideals). The check of the record verifies that every prime splits
completely in `K` and every ideal lies over it, the ranks `1, 0, 20, 80, 335, 1101` at every ideal, no failure, the same
number of non-zero images (260) everywhere, and the product of the primes (`10^74.66 > 2B`). Smoke: the certificate at one ideal with `w_max = 4` (ranks `1, 0, 20, 80, 335`, 160 non-zero
images, as recorded). Every other stage is computed in every mode; the ranks at `p_0` and the sector computations use a
62-bit prime, where the paper used `p_0 | 2097097` (same values).

**Speed.** The engine takes about 45 s per prime ideal at `w_max = 5` with 62-bit primes (the original computation
took about 3 minutes per ideal with 21-bit primes); with four ideals per prime, 16 ideals suffice instead of 48.

Tests: `tests/test_exotic_333.py`; `tests/test_exotic_core.py` for the infrastructure.

## Nos. 163, 399, 400 (`c163.py`, `c399.py`, `c400.py`; shared code `glued.py`, `coset.py`, `singular.py`, `zhu_cartan.py`, `zhu_slots.py`, `zhu_coset.py`, `residue163.py`, `zhu.py`)

`U = <h, Y>` inside `V_Lambda` for the glued lattices `Lambda = E7 + Zg` (No. 163, `h = D4 + C alpha`, `K = Q(sqrt -15)`) and
`Lambda = D7 + Zg` (No. 399, `h = A1,4 + A1,3 + A1,1`, `K = Q(sqrt -39)`); No. 400 is the inner `Z2`-orbifold `U^g + F` of
No. 399's algebra. `python -m voaclass.exotic 163` (or `python -m voaclass.exotic.c163`), the same for 399 and 400.

**Data** (`data/exotic/{163,399}/construction.json`): the Gram matrix (`X_7` simple roots `alpha_1..alpha_7`, `g` with
`(g, alpha_i) = delta_{i7}`, `(g, g) = 4`), the field, the torus of `h` (vectors `c`: the weight of `e^beta` is
`((c, beta))_c`; the coroots of the simple factors, then the centre), a basis of `h` in `V_1`, `Y` as found, an LLL-reduced
integral basis of `Y` (the letters of the certificate) with the highest-weight vectors, the Chevalley letters, the data of the
compact involution (torus vectors and the values `rho` of the positive character on generating weight differences), the
Virasoro vectors `e'` and the frame of `h`-invariants with the averages and the decomposition of `omega`, the polynomial
`psi` of the moment certificate, and for No. 163 the coset data (`Lambda_C` in `Lambda`, its Gram matrix and cocycle
correction, exact `C[2]`, `C[3]` in `V_{Lambda_C}`) and the 40 vectors of norm 4 of `Lambda cap t`.

**Modules.**
- `glued.py`: `Construction(candidate)` (exact `U_1`, `U_2 = L(h)_2 + Y` by `h`-weight blocks), `KLin` (exact linear algebra
  over a quadratic field through `K -> M_2(Q)`), `unitarity()`, `virasoro()`, `vertex_dims` (exact theta series),
  `moment_certificate` (`moment.certificate(..., gram=G)`), `polar_plane` (numerical: truncated Hejhal system, rationals recognised;
  used only by No. 163's `polar` and the cross-check of its `residue`; the proof steps use `vvspace`), `datum_search` (all 614 data of rank `<= 12`,
  `data.global_dimension_hits`), `hperp_rows` (`h`-perp in `V_1` modulo `p`), `run_certificate` / `compare_certificate`
  (the certificate with `certificate.Engine`: closure at every ideal, at `p0` the complement `R_w` of `h`-perp and `D'_w`),
  `extra_source` / `extra_source_ranks` (the vector `x0 = n_(1)(y_a(0) y_b)` completing `R_2` at `p0`), `run_bound` /
  `check_bound` (the bound `B` with sources `h`-perp and `x0`, letters `zeta` `y_(1)` below `w_max` and `x_(0)`), `bound_statement`.
- `vvspace.py`: the certified spaces `V(rho; e)` of the identification steps (Nos. 269, 297/298/401, 333, 399/400): `space(atlas, c, h,
  free_objects, N, prec)` (`voaclass.vvmf.certify.dimension_bound` with the constant terms of the given rows free, and `enclose`),
  `match_rows` (every stored coefficient of a candidate the only integer in its ball; the rows aligned by `row_shift`, which
  refuses a fractional or negative shift), `integer_of`, `max_radius`, `add` (ball sums of two enclosures).  `enclose` (like
  `certify.enclose`) is conditional: its balls contain the coefficients of any element of `V(rho; e)` with the chosen
  coefficients (at most one); it does not show that one exists.  Lemma ex-line ("the last integer"): `line(sp, j, X, Xp)`
  computes the balls for the chosen values `(1, 0)` and `(0, 1)` (vacuum constant term, constant term of row `j`), their
  `radii` `{X0, X1}` (the largest radius of a coefficient `a` -- not `u` -- over every row and every order `< N`), whether every
  stored coefficient of `X` is the only integer in `ball(1, 0)` and of `Xp` in `ball(1, 0) + ball(0, 1)`, and the currents
  `n_1, n_1'`; `check_line(rec, X, Xp)` raises unless the radii have exact sum `< 1/5`, both matches hold and
  `n_1' >= n_1 + 11`; `ell_from_currents(n_1, n_1', dim U_1)` is the only integer `l >= 0` with
  `|dim U_1 - n_1 - l (n_1' - n_1)| < (2 + 3l)/5` (an exact finite search).  The characters of `U` lie in
  `ball(1, 0) + l ball(0, 1)` because the centres of `certify.enclose` are linear in the chosen values and its error is a
  seminorm of them.  The polar stages of Nos. 297/298/401 (`principal.st_polar`) and 399/400 (`c399.stage_polar`) record
  `line`; their statements (`principal.line_statement`) assert `check_line` and `l` from `dim U_1` (3, 14, 3, 9, 22), and
  claim no membership of a candidate in `V(rho; e)`.  No. 341's `characters` record keeps `kappa_log10` of its second
  certificate (`N = 20`).
- `residual.py`: exact residuals `(x_(m) - lambda) u = 0` over a multiquadratic field for large blocks (No. 341's kernel bases):
  the integral residual `Y` is bounded a priori (floats, doubled) and computed modulo split primes `< 2^25` at their prime ideals
  until the product exceeds `2B`; two passes over the mode table in chunks (memory of one chunk); `residual_fractions` is the
  entry-by-entry oracle over `K`.
- `coset.py`: `Transport` (`V_{Lambda_C} -> V_Lambda`, checked to be a homomorphism) and `CosetEngine` (modulo `p0 = 2097143`,
  `sqrt(-15) -> 810102`; mode tables cached per (weight of the acting vectors, mode, source weight)): `raising` (`W_n`, lower
  bounds for `C^gen[n]`), `module_upper` (upper bounds for `dim C[n]` from `C^gen . V_K[1]`), `quasi_primary`, `strong` (the
  generators of the lemma "recursive strong generation with letters of higher weight"; kept in `E.generators`), `ring` (the
  `C_2`-algebra: `C_2(C)_n` from Li's spanning set, `dim R_n`, the products of lower generators, the relations of the
  normally ordered monomials and the minimal ones, and `Q_n` of the polynomial ring modulo the relations found).
- `singular.py`: the common kernel of the lowering letters `x_(1), x_(2)`, `y_(2), y_(3)`, `z_(3..5)` (`z` the raising words of
  weight 3) on every block of `V_Lambda` and of the cosets `V_{Lambda + k lambda}` up to the bound, and the commutant of the
  zero modes on the tops, modulo `p0`.
- `zhu_cartan.py` (modulo `P` only, `exact=False`; No. 163): Proposition ex-zhu in `U`: `ZhuCartan(C, p, r, top, exact=False,
  blocks=("pairs", top + 1, True))` builds only the blocks the relations use (a block `U_j[w]` when some `U_i[-w]`, `i + j <= s`, pairs
  with it; at the level `top` only the weight 0; lossless), streams the relations into spans in the coordinates of the echelon basis of
  `E` (`relation_spans`: `O(U)`, the `a * b` and commutators allowed by the rule `Omega(nu)` per label, closed under `* U[0]_1`,
  `* U[0]_2` from both sides, batched `star_batch`), and `quotient_at(JB, nu)` adds the Cartan relations, closes from the new directions
  and hands the span to `zhu_slots.quotient`; `build_levels(n, unit)` checkpoints the blocks by level; mode tables within a budget.
- `zhu_slots.py`: the generic part of Proposition ex-zhu and Corollary ex-slots: `TopRule` (Weyl orbits in Dynkin labels, orbit maxima,
  charges first; `d4_rule(C)` for `D4 + C alpha`), `quotient` (`d`, the greedy lowest-weight complement, conditions (b) `m <= TOP - 2`
  and (c) `2m <= TOP`, the factorization of the characteristic polynomial of `[c] -> [omega * c]` modulo `p`; a quotient with `d > 0` and
  1 in the span modulo `p` is not counted as empty), `slots`, `check_quotients`, `match` (bipartite matching of the simple objects of a
  datum with the slots: `h = s_i + k_i` in `[0, H]`, `> 0` off the vacuum, `H = r(r-1)/12 + rc/24`, exact spins reduced modulo `p`),
  `lookup` over the 614 Atlas data, `lowest_weights`.
- `zhu_coset.py`: Proposition ex-zhu-coset: `CosetQuotient(Z, E, transport, rule, top, umax)`: `C_{<= TOP}` from the coset engine
  (raising words of `C[2]`, `C[3]`, exact dimensions required), `Phi_nu` on the torus-neutral blocks of `V_Lambda` (oscillators split
  into the `t`-part, replaced by `(-1)^(n-1) (alpha_i, nu)`, and the `K`-part; the cocycle correction of `coset.Transport`; every image
  checked to lie in `C`), the relations `O(C)`, `Phi_nu(a * b)`, `Phi_nu(a o b)` for all rows of the charged blocks of `U` (through
  `ZhuCartan.act`), the closure under `C[2]`, `C[3]`, and `Phi_nu(omega * c) = (nu, nu)/2 c + omega_C * c`; `_spmul` (one exact
  sparse-dense product in int64 for `p < 2^21`; `_spmul_ref` the oracle).
- `zhu_cartan.py`: Proposition "tops" (a) for No. 399: the Cartan quotient of Zhu's algebra from above on `E = U[0]_{<= 4}`
  (dims 1, 3, 14, 55, 223), the decision tree over the orders `<=_acb`, `<=_bca`, ..., the refinement of a leaf by pairs of
  highest weights; every system made exact: bases and generators are explicit words with a priori bounds (`Meta`), a recipe
  fixed at `P0` (`S + b` a basis of `E` modulo `P0`, hence over `K`), the entries at the pivot coordinates recovered from the
  residues at 8 prime ideals (the conjugate of `P0` and both ideals of three primes `< 2^31`) by the Chinese remainder
  theorem, exact solves (FLINT), the gcd of maximal minors over a fixed sample of row sets (its roots contain every possible
  `h_M`).
- `residue163.py`: the commutant residue test of Proposition ex163-cert for `U^e` = the simple-current extension of
  `D4,1 x V_{sqrt12 Z}` by `J = (8_v; 6)` (`LatticeBlock`, `Extension`: the `J`-local modules up to `J`, `S^e = 2 S`).
  `run_certified()` is the proof (ball arithmetic, `voaclass.residue.certified`): `plane_certificate()` proves `dim <= 2` for
  the plane of Step 6 with the free constants of the vacuum and `j1` (`N = 20`, `kappa < 10^-28.8`), encloses the element
  with constants `1, m` (rows through `q^9`, radius `< 5e-10`; for `m = 3` all 128 stored coefficients of No. 163, radius
  `< 5e-7`, the rows aligned by `vvspace.row_shift`, which refuses a fractional or negative shift); the 5 weight-2 forms of the dual representation (96 components, 56 rows; number from the dimension formula,
  `dim <= 5` certified, `N = 12`, `kappa < 10^-18.9`) give the residue equations as balls (constant terms on the 11 polar rows,
  radius `< 6e-17`; a 5 x 5 minor with determinant ball `-0.0020576... != 0`); for each `m` the 36 points of (B) are
  enumerated exactly and 34 are discarded because a residue sum is a ball without 0; the two left (the same for all `m`) have
  continuations enclosed by the weight-0 certificate (`dim K <= 6` with the six free polar rows, `N = 12`, `kappa < 10^-18.8`):
  every coefficient through `q^9` a ball of radius `< 6e-6` around a non-negative integer, and the reassembled rows exclude the
  vector for `m != 3` (the constants of the rows of `j1`, `j2` are `3 +- 1.4e-15`). About 130 s. `run(rows)` is the numerical
  test with `voaclass.residue` (equations recognized as rationals, duality checked): a cross-check, same two principal parts.
- `zhu.py`: the Zhu algebra from above (port of the method of Step 6): `O_TOP` and the push to weight `TOP`, the standard
  monomials, the direct products, `Normal` (rewriting), the associator closure and the quotient, `structure`.

| Stage | Statement | How | Time |
|---|---|---|---|
| 163 `lattice`, `construction`, `unitarity`, `virasoro`, `exponentials`, `coset_exact` | as before (Steps 2, 3, 5; Theorem ex163) | exact | 10 s |
| 163 `certificate` (heavy) | Step 1 | modulo primes | record: 26 ideals over 13 primes of 21 bits (its own bound of the original run is kept as `bound_superseded`); smoke: `w_max = 3` at `p0`, with `R_w` of `h`-perp and `D'_3` (60 s) |
| 163 `extra_source` | Step 1: `x0 = n_(1)(y_39 (0) y_28)` (`n` = vector 10 of the integral basis of `h`-perp) completes `R_2` in the torus-neutral block of weight 2 at `p0` (27 -> 28 = 50 - 22), no other block short; `|x0|_1 = 3560.1` | one prime ideal (ranks: lower bounds); `x0` exact | 1 min |
| 163 `bound` (heavy) | Step 1: `B` for the numbers of `h`-perp and of `x0`, letters `zeta` `y_(1)` (`w <= 4`) and `x_(0)` (`w <= 5`); `B = 10^76.611` (record `bound.json`; rigorous entrywise bounds; the source `x0` does not raise it: `upR[2]` comes from `h`-perp); the 13 primes give `10^82.18 > 2B`, no ideal added | `Engine.pairing_bound` (`engine="cjobs"`), floating point, 1% margin per table | full: 688 s (hours on a heavily loaded machine); smoke `w_max = 3` (75 s) |
| 163 `certificate_extra` (heavy) | the closure at the 21-bit primes added for the bound (`EXTRA_PRIMES_21`) | modulo primes | record `not needed` (the 13 primes exceed `2B`) |
| 163 `coset_dims_low` | Step 4 through weight 6 (the identification path): `dim C[n]`, `n <= 6` | `p0`, both bounds | 10 s |
| 163 `zhu_u` (heavy) | Proposition ex163-zhu (1): the quotients in `U` | `p0`, valid direction only | record: `TOP = 5`, all 124 highest weights (original run, about 2.5 h); full: the same (about 20 min; a run at 14 highest weights gave the record's values, the spectrum at (0;0) included); smoke: `TOP = 4` at (0;0), (v;0), (s;0), (c;0), (0;1) (1 min) |
| 163 `zhu_coset` (heavy) | Proposition ex163-zhu (2): the quotients in the coset | `p0`, valid direction only | record: `TOP = 6` at (0;0), (0;2), (0;4) (original run, 80 min), with the references at `TOP = 4` and the validation run at `TOP = 5`; full: the same (not run here); smoke: `TOP = 4` at five highest weights (30-70 s) |
| 163 slots (in `verify`) | Corollary ex-slots, the datum and the lowest weights (`derive_slots`) | exact spins modulo `p0`, matching | 1 s |
| 163 `commutants` | Corollary ex163-split: the kernel on `(V_Lambda)_1` (105) and the commutants of the zero modes there and on the tops of the cosets (1) | `p0` (upper bounds) | 1 min |
| 163 `coset_dims` (heavy; second argument above weight 6) | Step 4: `dim C[n]` for `n <= 14` | `p0`, both bounds, sketched ranks in bounded memory | record (weights 13, 14: hours); smoke `n <= 8` (10 s) |
| 163 `coset_strong` (heavy; second argument) | second argument, not in the paper: strong generation of `C^gen` | `p0` | record `w <= 11`; smoke `w <= 9` (25 s) |
| 163 `coset_ring` (heavy; second argument) | second argument, not in the paper: `dim R_n`, minimal relations, `Q_15 .. Q_19 = 0` | `p0` | record (from the log of the original run); full: `n <= 14`, `Q` to 19 (hours); smoke `n <= 9` (20 s, `R_n` and the 46, 161 minimal relations) |
| 163 `coset_zhu` (heavy; second argument) | second argument, not in the paper: 357, 1, 356, centre 96, the 27 eigenvalues | `p0` | record; full: `TOP = 14` (hours, needs `C[13]`, `C[14]`); smoke: the same code on `L_1(sl2)` (`A = C + M_2(C)`, eigenvalues 0, 1/4) |
| 163 `singular` (second argument) | second argument, not in the paper: the kernels up to 27/8 (also: without the letters of `U_3` one vector survives at weight 2) | `p0` (upper bounds) | 3 min |
| 163 `residue` | Proposition ex163-cert: `m != 3` excluded | certified ball arithmetic (`voaclass.vvmf.certify`, weights 0 and 2; no rounding): plane `dim <= 2` and its rows, the 5 forms and their constant terms, a certified superset of the principal parts, their continuations and the reassembled rows; (B) exact. Cross-check: the numerical test (equations recognized, duality checked). Heavy since 2026-12-26: mock reads the shipped record `data/exotic/records/163/residue.json` (the full run, 1502 s on one core of the loaded machine; 135 s unloaded) and checks it; smoke recomputes with the full parameters and compares | record; 135 s unloaded |
| 163 `polar`; `moment`, `category` (second argument) | Step 6 (and `S v = v` exactly); second argument, not in the paper: moment certificate, near-group, global dimension | balls; exact | 3 s |
| 163 `genus`, 399 `genus` | Section "The ambient lattice": the lattice is the only one in its genus (the paper uses it for No. 400). `B08-00283`: `Lambda = E7 + Zg`, det 5; `B12-00281`: `D7 + Zg`, det 9. The discriminant form is the only one with its values (`lattices.genus.forms_with_values`), the 2-neighbours give one class (`genus_classes`), `|O(Lambda)| = 5806080` (`2 |W(E7)|`), resp. `645120` (`2 |W(D7)|`) (`autgroup.order`), and the mass of the genus (`autgroup.mass`, Minkowski-Siegel) is a ball containing `1/|O(Lambda)|`, within Minkowski's bound (`genus_is_complete`) | exact; the mass in ball arithmetic (256 bits) | 10 s each |
| 399 `lattice`, `construction`, `unitarity`, `virasoro` | Theorem ex399, Steps 2, 3 | exact | 8 s |
| 399 `certificate` (heavy) | Step 1 | modulo primes | record: 12 ideals over 6 primes of 62 bits (`10^111.98 > 2B`), computed by this repository; smoke `w_max = 3` with `R_w`, `D'_3` (25 s) |
| 399 `extra_source`, `bound` (heavy), `certificate_extra` (heavy) | Step 1, as for No. 163: `x0 = n_(1)(y_55 (0) y_36)` (`n` = vector 21 of `h`-perp; `|x0|_1 = 9.76e10`) completes `R_2` (53 -> 54 = 68 - 14); `B = 10^106.952` (record `bound.json`; rigorous entrywise bounds); the 6 primes of the certificate give `10^111.98 > 2B`, no ideal added (`certificate_extra`: not needed) | as for No. 163 | `bound`: 400 s; `extra_source` 1 min |
| 399 `tops` (heavy) | Proposition ex399-tops: 50 leaves + 22 refining systems of `(3,0,1)` + both systems of each of the 11 pairs of `(2,1,1)`, all exact; `outcomes` per `nu'` (`tops_outcomes`): `(2,1,1)` 10 of 11 pairs excluded (3 by the system on `T[nu]`, 7 only by the one on `T[nu']`), `(2,2,0)` both `11/13`; `(3,0,1)` 16 of the 22 systems exclude `nu'`, 6 (`nu'` = 011, 020, 110, 121, 130, 220) give polynomials not vanishing at `1718771/1474200`, refined values `1, 11/9`; `check_tops` recomputes the counts from the exact systems | exact (multimodular, bounded) | record `tops.json` (full run 581 s, peak 1.6 GB RSS: one `ZhuCartan` engine held at a time); smoke: the leaf `(3,0,1)`, its refinement and the pairs of `(2,1,1)`, compared with the record (about 6 min) |
| 399 `singular` | Step 4 | `p0` (upper bounds) | 12 s |
| 399 `moment`, `polar`, `category` | Steps 6, 8, 5/7 (`polar`: Lemma ex-line, `vvspace.line`: `dim <= 2` certified with the vacuum and spin-`2/13` constants chosen; radii `0.133 + 0.037 < 1/5`; No. 399 in `ball(1, 0)`, No. 400 in `ball(1, 0) + ball(0, 1)`; currents 9, 22; `dim U_1 = 9` gives `l = 0`, No. 400's `dim tilde U_1 = 22` gives `l = 1`) | balls (`vvspace`); `l` exact | about 1 min |
| 400 `lattice`, `charges`, `weights`, `category`, `e8`, `blocks` | Steps 1, 3, 5, 8, 9, Remark ex400-e8 | exact; `p0` | 70 s |

**No. 163: the identification path.** Theorem ex163 is proved by Step 1 (certificate), Steps 2, 3
(lattice part, unitarity), Step 4 through weight 6 (`coset_dims_low`), Step 5 (positive decomposition, Dong-Jiao-Xu), the Zhu quotients
modulo `p0` (`zhu_u`, `zhu_coset`; Propositions ex-zhu, ex-zhu-coset), the slots and the datum (Corollary ex-slots over the 614 Atlas
data: exactly B01-00000, B03-00000, B03-00001, B08-00283 match; `c = 8` and rank one leave B08-00283), Corollary ex163-split
(`commutants`) and the characters (Step 6, `polar`, `residue`).  Everything modulo `p0` is used in the valid direction only.  The
stages `coset_dims` above weight 6, `coset_strong`, `coset_ring`, `coset_zhu`, `singular`, `moment`, `category` are the second argument,
which the paper no longer contains: still computed or checked, their statements carry `"role": "second argument"`.  Full runs of the two new heavy
stages (one process each; the blocks are shared through `c163_zhu_blocks_<hash>`, so run `zhu_u` first):
```bash
python -m voaclass.exotic 163 --mode full --stages zhu_u       # TOP 5, 124 highest weights: measured here for 14 of them, 17 min
                                                               #   on a heavily loaded machine (blocks 4 min, relations 7 min, label
                                                               #   closures 1 min, 0.5-4 s per highest weight; the original run: 2.5 h)
python -m voaclass.exotic 163 --mode full --stages zhu_coset   # TOP 6 at (0;0), (0;2), (0;4) (the original run: 80 min, 1.3 GB)
python -m voaclass.exotic 163 --mode full --promote --stages zhu_u,zhu_coset
```
Profile of `zhu_u` at `TOP = 5` (cProfile, 14 highest weights, 994 s on a loaded machine): the structure constants of the modes in C
(`lvoa_block_many`) 313 s, FLINT reductions and echelon forms 237 s, `modp.apply_t` 95 s, the sorting of the mode tables (numpy) 98 s, the
exact set-up in Python (lattice vectors and weights with Fractions) about 80 s.  A first profile showed the per-key Python loop of
`Sector.modes` (now `lvoa_block_many`), a membership check by full reduction in `to_c` (now eight random functionals, BLAS) and
repeated `Sector.size` calls (now memoized) as the Python hot spots; the Cartan relations are reduced once per label.
The shipped records `zhu_u.json` and `zhu_coset.json` are full runs of this repository (`"source": "computed"`, promoted 2026-12-26;
`zhu_u` 926 s, `zhu_coset` 1227 s, one core of a loaded machine, under 3 GB; `"replaces"` names the converted records of the original
runs, whose smoke references are kept): `Q = 0` at 121 highest weights, `(0;0)`: dim 2, complement `[0, 2]`, eigenvalues `0, 1/5`;
`(0;2)`: `[0, 2, 2, 3]`, `1/3, 2/3`; `(0;4)` in `U` `[0, 2, 4]`, in the coset `[0, 2]`, `1, 4/5`; the same as the original runs.  The smoke references at `TOP = 4`: the original program; at (0;1)
its final version (an earlier version had more relations at the level `TOP` and gave `d = 2`).

**The coset bounds in bounded memory (`coset_dims`).** The bound is unchanged: `dim C^gen[n] >= rank W_n` (raising words) and
`dim C[n] <= dim V_K[n] - dim N_n`, `N = C^gen . V_K[1]`, which is orthogonal to `C`. The ranks are computed differently:
`dim N_n = sum_{m <= n} dim QP(N)_m` (`N` is stable under `L_-1`, `L_1`, and `L_-1` is injective in positive weights), and
`QP(N)_m` contains the vectors `P_m t_(g-1-j) q` (`t` a letter, `q` in `QP(N)_{m-j}`, `P_m` the projector onto `ker L_1` along
`L_-1 V_K[m-1]`), as in the original computation; every rank is a lower bound obtained from the images of the vectors under a
sparse random map (4 entries per column) to `target + 64` coordinates (ranks can only drop: the safe direction for both
bounds), in a row echelon basis of 3-byte entries (`p0 < 2^24`) built in batches. The vectors that raise the rank are written to
disk as 32-bit rows and streamed back as the sources of the higher weights; the mode tables of a letter are computed for groups
of 4 keys of its support and recomputed per chunk of sources beyond a budget of 0.5 GB. Through `n = 11` the ranks are those of
the original computation (`rank QP(N)_n` = 10, 24, 66, 150, 321, 662, 1304, 2466, 4565, 8200) and both bounds equal the dense
computation through `n = 9` (tests: through 8). Memory (measured: 1.1 GB at `n = 11`; estimated from the block sizes): the
upper-bound echelon `rank x (rank + 64) x 3` bytes is 1.9 GB at `n = 13` (24840 x 24904) and 5.3 GB at `n = 14`
(42058 x 42122), plus at most 0.5 GB of tables, about 1.5 GB of temporaries for a chunk of 256 sources (images, the
`L_1`-chain of the projector, the sketch) and about 0.7 GB for the lattice sectors: about 8 GB at `n = 14`; the lower-bound
echelon is 0.6 GB (14477 x 14541 x 3). Disk: about 6.5 GB of quasi-primary rows and 2.2 GB of raising words at `n = 13` (the
last weight keeps none). Time: the table of the letters of weight 3 on `V_K[13]` (about 1.3 x 10^8 entries, a minute to compute)
does not fit the budget and is recomputed for each of about 100 chunks of sources: about two to three hours at `n = 14` (the
original run: 9468 s).

**Mocked.** Only in mock mode: the certificates of Nos. 163 and 399 (full runs: 62-bit primes, hours), the coset dimensions
through weight 14, strong generation through weight 11, the ring through weight 14 and the Zhu algebra at `TOP = 14` (all
hours; their full modes regenerate them, the ring record of weight 12 included), and the Zhu quotients `zhu_u` (`TOP = 5`, 124
highest weights) and `zhu_coset` (`TOP = 6`). Each has a smoke run (above); the
records are the original full runs, converted, marked with their `"source"`. `TOP = 13` does not suffice for the Zhu
computation as designed: the standard monomials reach weight 12 (`R_12 != 0`), and every product `x_i * B_s` of weight
`<= TOP` is computed on vectors only when the standard monomials stop at `TOP - 2`.

**Fixed here.** `sector.Sector` on a coset: the extra diagonal entry of the extended Gram matrix (the norm of the shift) was
2; the kernel skips a product whose target weight, computed from the norms of the keys, is negative, so for a shift
representative longer than 2 every mode was silently dropped (the coset `2 gen` of No. 399). It is now an even integer
`>= (lam, lam)` (unchanged when `(lam, lam) <= 2`). Extensions: `certificate.Engine.complement_ranks(lowered=True)` and
`moment.certificate(gram=...)`.

Tests: `tests/test_exotic_lattice.py` (light stages, record checks and tamper tests, smoke runs, the extensions, the coset
fix; `-m slow` for the full tree of No. 399, the blocks of No. 400, the singular vectors of No. 163 and `verify("mock")`).

## Nos. 297 and 401 (`principal.py`, `c297.py`, `c401.py`)

`U = <s, Y>` inside `V_{A_{n-1}}`, `s` the principal `sl_2` of `sl_n` and `Y` a space of quasi-primary affine primaries of weight
two: No. 297 (`n = 7`, `K = Q(sqrt -11)`, `dim Y = 45`) and No. 401 (`n = 9`, `K = Q(sqrt -3)`, `dim Y = 114`).
`principal.py` holds everything both share; `c297.py` / `c401.py` hold the parameters (`SPEC`) and the stage list.

**Data** (`data/exotic/<n>/construction.json`, keys `"beta|n:i,..."` as for No. 333, elements of `K` as `[a, b] = a + b sqrt D`):
the shape of `Y` (multiplicities `m_J` of the `s`-types `V_J`); the highest-weight vectors of `Y` (`Y` = the span of their
`f_(0)`-orbits); `letters_Y`, a basis of `Y` with coordinates in `Z[sqrt D]` by blocks of the `h_0`-weight (LLL-reduced
lattice vectors; the letters of the certificate); the Hermitian Virasoro vectors (`1/2`; for No. 401 also `4/5`); for No. 401
the rational `s`-invariant `t` and the Potts vector `w` of weight three; the polynomial of the moment certificate. `s` itself is
not stored: `e = sum e^{alpha_i}`, `h_0 = sum i (n - i) alpha_i(-1) 1 = 2 rho^vee`, `f = -sum i (n - i) e^{-alpha_i}`.
`h_0`-weights grade `V_{A_{n-1}}` and its modules: the blocks are those of `sector.Sector` with the form `c = (i (n - i))`.

**Exact linear algebra over `K`** (`KSpan`): membership in a span by solving on pivot columns (a non-zero minor modulo a prime
ideal is non-zero over `K`) and checking the residual on every coordinate, with `fmpq_mat` on the real form of `K`.

| Stage | Statement of the paper | How | Time 297 / 401 |
|---|---|---|---|
| `weight_two` | the triple and its level (56 / 120), `omega_s`, `omega_C`; the highest-weight vectors are quasi-primary affine primaries; the closure `y_(1) y' in U_2`, `y_(2) y' in s`, `y_(3) y' in C1` for highest-weight `y` and every `y'` (the others by `f_(0)`-equivariance: 225 / 1140 pairs); `omega_C` in the `V_0`-component of `Y`; the letters span `Y` | exact over `K` | 1 s / 16 s |
| `unitarity` | `phi' = theta_0 o conj` maps `s` and `U_2` into themselves; `theta_0(e) = -f`; `conj(U_2) != U_2`, `theta_0(U_2) = conj(U_2)` | exact | 1 s / 2 s |
| `virasoro` | each shipped `e`: in `U_2`, `e_(1) e = 2e`, `e_(2) e = 0`, `c = 2 (e, e)`, `L_1 e = 0`, `h_0`-weight 0, `phi'(e) = e`; its average = projection on the `s`-invariants (`omega_s`, `omega_C`, and `t` for 401; checked `phi'`-fixed); the decomposition `omega = alpha omega_s + sum t_i e_i-bar`; for 401 `e_1/2`, `e_4/5` commute | exact | < 1 s |
| `potts` (401) | `e_4/5(1) w = 3w`, `e_4/5(n) w = 0`, `h_0 w = 0`, and every lowering letter maps `w` into `U_2` resp. `s` (so `w in R_3-perp = U_3`) | exact | 20 s |
| `shape` | the `s`-types of the quasi-primary affine primaries of weight two (kernels over `Q`); the sub-shapes of dimension `dim Y` with the moments `Tr h_0^2`, `Tr h_0^4` of `U_2` (for 401 the paper's values of the table, 11936 and 3203456) | exact | < 1 s / 2 s |
| `top` | the weight-preserving modes `x_(0)`, `y_(1)` have a commutant of dimension 2 on `V_1` modulo `p_0` (upper bound) | one prime ideal | 1 s / 4 s |
| `certificate` (heavy) | Proposition "one weight beyond" with `w = 4`: at both ideals of every prime, rank `W_k`, the closure of all non-raising letters (`certificate.Engine.ideal_run`), and `next_conditions`: `Y` and `Y_(0) Y` spanned by the `f_(0)`-orbits of their highest-weight vectors (29 / 73), `y_(1) W_4 in W_4`, `s_(2) W_4 in W_4` | modulo primes | see below |
| `bound` | `B` for words of weight `<= 5` (`Engine.bound`, letters `s` and the integral basis of `Y`) and the primes needed | floating point, 1% margin | |
| `ranks` | at the ideal over `p_0`: rank `W_w`, `R_w` (raising words on `s`-perp), `D'_w` (`w <= 4`), `D'_5` by blocks, and the count `m_J` at weight 5 (`count_next`: extremal projector, lowering letters modulo `W_k`, random functionals): `sum (J + 1) m_J = rank D'_5` with `m_J` = the multiplicity of `V_J` in `D'_5` | one prime ideal | |
| `singular` (heavy) | Lemma "decomposition of the ambient algebra": for every sector `V_{A_{n-1} + omega_k}`, the allowed blocks `(level, J)` of the bound `h_s(J) <= h <= const + coef h_s(J)`, the `Singular.block` test (projector, kernel of `f_(1)`, lowering modes of random combinations of `Y`, of every letter, of `U_3`, `U_4` spans), the top commutant | one prime ideal (kernels: upper bounds) | |
| `moment` | the moment certificate at the two ends of `sigma^2` (`moment.certificate`) | ball arithmetic | < 1 s |
| `category` | `sigma^2 = k^2 / (n k^2 + 4)`, `d_N` and `dim Rep(U)` for `k = 1` = the global dimension of the datum | exact | < 1 s |
| `datum` | the data of rank `<= 12` with positive quantum dimensions (`data.global_dimension_hits`, all 614 of the Atlas) with this global dimension, their `c` mod 8 and whether their spins contain those of known modules (401: `1/9, 4/9, 7/9`) | ball arithmetic | 1 s |
| `polar` | Lemma ex-line (`vvspace.line`): `dim V(rho; e) <= 2` with the constant terms of the vacuum row and of the polar object chosen (certified); the balls for `(1, 0)` and `(0, 1)` have radii with sum `< 1/5` (`0.027` / `0.166`, largest over all rows and orders `< 20`); every stored coefficient of the candidate is the only integer in `ball(1, 0)`, of No. 298 / 414 in `ball(1, 0) + ball(0, 1)`; currents `3, 14` / `3, 16`; `dim U_1 = 3` gives `l = 0` (No. 298's statement: `dim U_1 = 14` gives `l = 1`) | `voaclass.exotic.vvspace` = `voaclass.vvmf.certify` (20 levels, 256 bits); `l` exact | a few seconds |

The strong-generation route is Proposition "one weight beyond the last strong generator" with `w = 4` for both candidates
(for No. 297 this replaces the `w_max = 5` certificate of the first computation, which needed the spaces of weight 5 at every
ideal). `next_conditions` adds to `Engine.ideal_run` what the proposition needs and the engine does not check: `y_(1) W_4 in
W_4` (the engine omits the weight-preserving letters of weight `>= 2` at `w_max`), the orbit spans of `Y` and `Y_(0) Y`, and
`s_(2) W_4 in W_4` for the highest-weight vectors `s` of `Y_(0) Y` (computed at each ideal from the letters). The count at
weight 5 (`count_next`, in the stage `ranks`) needs `p < 2^21` (exact products through float BLAS, `mulmod`); so do the
singular-vector blocks. `p_0` is the prime of the paper: 2097143 (No. 297), 2097133 (No. 401).

**Results (No. 297).** Everything is computed by this repository. Closure at 3 primes of 62 bits x 2 ideals: ranks
`1, 3, 54, 277, 1338`, no failure, 29 highest-weight vectors of `Y_(0) Y`; `B = 10^50.179` (`Engine.pairing_bound`: raising words of
weight `<= 5` on both sides, source `s`-perp, letters `zeta` `y_(1)` on `W_w`, `w <= 4`, Gram entries, rigorous entrywise bounds; 34 s; the legacy `Engine.bound` gave `10^47.49` without the pairing factor and without the raising letters on weight 0), `prod p = 10^55.99 > 2B`. At `p_0`: `R_w = 45, 435, 2565, 11745`, `D'_3 = 202`, `D'_4 = 1331`,
`D'_5 = 5085` and `sum (J + 1) m_J = 5085` with `m_J` = the multiplicities of `D'_5`. Singular vectors: 68, 66, 65, 65
blocks for `k = 0, 1, 2, 3` (`k = 0` includes the 6 blocks of level 1, where the 5 highest-weight vectors of `s`-perp are
found; the allowed empty pairs are listed: `(8, 42)` for `k = 0`, `(10, 48)` for `k = 1`, `(2, 24)`, `(4, 32)` for `k = 2`);
with the modes of `U_1`, `U_2` alone two blocks of `k = 1` (level 1) and one of `k = 2` keep a vector, killed by `U_3`.

**Results (No. 401).** The light stages are computed.  The certificate was recomputed here in full mode: 6 primes of 62 bits x 2
ideals (`prod p = 10^111.98`), the same ranks as the converted record it replaced (15 primes below `2^21`, `10^94.82`).  The ranks were also recomputed
here in full mode, with the same values; the singular vectors are a converted record (`"source"` says so).  (The bound is recomputed here, `B = 10^56.807` with `Engine.pairing_bound` (rigorous entrywise bounds; 454 s; the bound of the original run was `10^86.5`), 73 highest-weight vectors of
`Y_(0) Y`), the ranks at `p_0` (`R_w = 1253, 10633, 65030`, `D'_4 = 5995`; `D'_3 = 478` computed here), `D'_5` by blocks
and the count `m_J` (29524), and the singular-vector test of the five sectors (154, 147, 146, 146, 144 blocks; about 50
CPU hours). The record checks verify the primes and ideals, the ranks, that no condition failed, the count, and that the only
lowest-weight vectors are the 7 of `s`-perp. Smoke: the certificate at one ideal with `w = 3`, the ranks with `top = 3`
(`D'_3 = 478`), ten singular-vector blocks of sectors 0 and 2 (states, highest-weight vectors, affine kernel and verdict equal
to the record).

| | mock | smoke | full |
|---|---|---|---|
| No. 297 | 10 s | about 3 min | certificate 6 min, bound 4 min, ranks 2 min, singular 8 min |
| No. 401 | 30 s | about 2 min | certificate, bound, ranks: hours; singular: about 18 CPU hours for 599 of the 747 blocks (resumable per block in `logs/exotic/401/`) |

**Not ported** (not needed by the proofs): the numerical search for Virasoro vectors (the 102 / 531 vectors of the
observations), the numerical solution of the closure equations, the observations on `Aut(U)`, the commutant characters and
the orbifold screen of No. 298. The moments `Tr h_0^2 = 11936`, `Tr h_0^4 = 3203456` of the table of No. 401 are taken from
the paper (their derivation from the character vector is the fourth-moment machinery of `voaclass.moments`); the stage
checks that `U_2` has them and that they single out the shape.

Tests: `tests/test_exotic_principal.py`.

## No. 269 (`c269.py`; the commutant `c269_coset.py`, its C_2-algebra and Zhu quotients `c269_ring.py`)

`U = <h, Y>` in `V_Lambda`, `Lambda = E7 + A1`, `K = Q(sqrt5, sqrt-3)`: the weight-one algebra `h = A_{2,1} + u(1)^2` (roots
`+-alpha1, +-theta, +-(theta - alpha1)`, centre `beta, delta`), an 85-dimensional `Y` of weight two, and the letter
`X = Y[11]_(1)(Y[0]_(0) Y[9])` of weight three.  Data: `data/exotic/269/construction.json` (Gram matrix, field, the forms of the
torus grading `alpha1, theta - alpha1, beta, delta`, the bases of `h` and `Y`, `X`), `data/exotic/269/coset.json` (the basis `Kb`
of `K = Lambda_C` in `Lambda`, its Gram matrix, exact bases of `C_[2]`, `C_[3]` and the four vectors of `C_[4]` that the raising
words of `C_[2]`, `C_[3]` miss, in the coordinates of `V_K`).  Records: `data/exotic/records/269/`.

| Stage | Statement of the paper | How | Time |
|---|---|---|---|
| `construction` | `h` = sl3 + u(1)^2 (brackets, centre, roots); 85 rows, 37 types (13 + 12 + 12), `h_(0) Y in Y`, `Y` orthogonal to `L(h)_2`, `dim L(h)_2 = 38` | exact | 2 s |
| `unitarity` | `Y = s phi(Y)`, `s = (4/3)^{H_alpha8(0)}`: every `s phi(y)` is a `K`-multiple of its partner row; `phi(h) = h` | exact | < 1 s |
| `omega` | the row 6 of `Y` is `omega_V - omega_t` | exact | < 1 s |
| `lattice` | `Lambda_A` (rank 4, det 25, `Z_5^2`, generated by the 6 roots and 18 of the 1008 norm-4 vectors in `t_h`), `Lambda_C = L3 + A1` (det 100), glue, the 91 minimal coset vectors, the 18 rows `+-e^gamma` | exact (integer kernels by HNF, Fincke-Pohst) | < 1 s |
| `letters` | `X` = the word (factor 1536), `L_1 X` has 20 non-zero coordinates, `L_1 Y = 0`; sizes `sigma_2 = 4680.82`, `sigma_3 = 406258.98` | exact | 1 s |
| `raising3` | raising words of `h`, `Y`: 1, 10, 123, 937; with `X`: 938 | one ideal over the 62-bit prime `2^62 - 153` (not `P_0`) | 20 s |
| `certificate` (heavy) | (C): `rank W_w` = 10, 123, 938, 5732, 27984 and the closure of the non-raising letters of weight <= 2 at 56 ideals (14 primes) | mock: the 21-bit run; smoke: `w_max = 3`, one 62-bit ideal, all letters (`h`, `Y`, `X`, every mode) | full: hours |
| `xclose` (heavy) | (E2): `X_(i)`, `i >= 2`, on `W_w`, `w <= 5` (not `X_(2)` on `W_5`) | mock: the record (complete: 56 of 56 ideals, no failure); smoke: the run of `certificate` | |
| `ranks` (heavy) | `R_w` (raising words of all letters on an integral basis of `h`-perp) complementary to `W_w` block by block, `rank D'_w` = 687, 5552, 27984 (`D'` without modes of `X`) | mock: the record, at one ideal over `2^62 - 153` (the statement `sec:ex269-strong (one ideal)`); smoke: `w_max = 3`, one 62-bit ideal | smoke 10 s; at `P_0` with `w_max = 4`: 7 min, 0.74 GB; `w_max = 5` would need about 15 GB (the spans `R_w` of all blocks are kept) |
| `ranks_p0` (heavy) | Step 6: at `P_0 = (2097091, (375455, 178091))`, the prime ideal of the record `weight6`, the raising words of all letters have rank 1, 10, 123, 938, 5732, 27984 `= dim W_w`; a rank modulo `P_0` is at most the dimension over `K` block by block, so the words span the reduction of `W_5` in every block, which the weight-six kernels need | `stage_ranks` with `complement: False` (the raising words only, no `R_w`, `D'_w`); mock: the record `ranks_p0.json` (`check_ranks_p0`: the ranks, the ideal that of `weight6.json`); smoke: `w_max = 3` | smoke 1 min; full 48 min, 1.2 GB (on a loaded machine) |
| `norms` (heavy) | the norm tables of the bound (`Engine.pairing_bound` with the letters `h`, `Y`, `X`; letters `zeta` `Y_(1)` on `W_w`, `w <= 4`, `h_(0)` on `W_w`, `w <= 5`, and (E2) `X_(i)`, `i >= 2`, except `X_(2)` on `W_5`; source `h`-perp) | mock: the record (check recomputes `B`, the source exactly); smoke `w_max = 3`, equal to the record | full: 675 s; smoke `w_max = 3` |
| `bound` | `B = 10^73.505` (record `norms.json`; rigorous entrywise bounds; was `10^87.45` with the original row-sum recipe, which missed `y_(0)` on weight one), recomputed from the norm entries; the 14 largest 21-bit split primes give `10^88.50 > 2B`, no prime added; 62-bit primes needed: 4 | floating point from the norm tables | < 2 s |
| `certificate_extra` (heavy) | (C) and (E2) at the added 21-bit primes, all four ideals | modulo primes | record `not needed` (the 14 primes exceed `2B`) |
| `gens` | `S_3` = 251 (X and `Y_(0) Y`), `S_4` = 180 (`Y_(0) S_3`, `X_(0) Y`), no block short | one ideal, `W_w` for `w <= 4` | 100 s |
| `weight6` (heavy) | in the 127 blocks of weight 6: nullity of `v -> (h_(1) v, Y_(2) v) mod W_5` = `rank N_6(S)[nu]` (sum 43288), `X_(0) S_4` in `N_6(S)` | mock: the record (complete); smoke: `S_3`, `S_4`, the 127 target blocks and the smallest block (2498 states: nullity 108 = rank), `W_5` only in the 10% of the blocks it depends on (`Engine.cone`, `raising_spans(only=...)`) | smoke 6 min |
| `coset_data` | `V_K -> V_Lambda` a homomorphism (cocycle correction), `omega_C = omega_K` = the row 6 of `Y`, `C_[2]`, `C_[3]` inside `W_2`, `W_3` | exact; one ideal | 30 s |
| `coset_exact` | the explicit vectors of `C_[3]` and `C_[4]` lie in `C`, exactly over `K`: the projection `pi` keeping the vacuum coefficient of the Heisenberg factor maps `U^0 = F (x) C` onto `C`; at weight 3, `pi` of `xi`, `(omega_C)_(0) omega_C` and the 43 products `y_(0) y'` of opposite charge span dimension 6 = dim `C_[3]`; at weight 4, the raising words of `C_[2]`, `C_[3]`, `pi` of the products `y_(-1) y'` and of two triple products span dimension 21 = dim `C_[4]`; the stored vectors lie in these spans | exact over `K` | about 30 s |
| `coset_lower` (heavy) | raising words of `C_[2]`, `C_[3]`, `C_[4]`-extra: 1, 0, 1, 6, 21, 56, 151, 364, 857 | modulo `p0 = 2097091`; mock: the record; smoke: `n <= 6` | full 4 min |
| `coset_upper` (heavy) | `rank QP(M)_n` = 1653, 3907, 8743 (`n` = 6, 7, 8): `dim C_[n] <= 151, 364, 857` (letters: `omega`, `C_[3]` modulo `L_-1 C_[2]`, the four `C_[4]` vectors) | mock: the record; smoke: `n <= 7` (all ranks equal to the record) | smoke 40 s; full (`n = 8`) about 10 min |
| `c2ring` (heavy) | the 24 glue classes (`h_a` from the lowest weight of `U` at the minimal torus weights: `Y` for 18 classes, `W_3` for the six of `h_a = 12/5`), the line of `C`-singular vectors of weight `h_a` in `V_{K + mu_a}`, the modules `C psi_a` (dims 1, 2, 8, 24, 70; 1, 3, 13, 36, 102; ...), the products `c_(m) c'` inside `C`, `C_2(C)`: `dim B_n <= 1, 5, 6, 0, 0, 0, 0` (`n = 2..8`) | modulo `p0`; mock: the record; smoke: the first class, `n <= 6`, every basis vector of each level (its `B_n` at most the record's after that class) | full about an hour; smoke 80 s |
| `zhu` | the quotients `Q_gamma` of the 91 minimal vectors (maximal-norm and lexicographic variants, the tops of the known modules, eigenvalues of `[omega_C]`) and the level-one relations (rank 6 on `N`, 4 on `(56, 2)`, validation on `(1, 2)`) | modulo `p0`, computed in every mode (`c269_ring.Zhu`, relations of weight <= 6); equal to the record of the original computation | 75 s |
| `pairs` | Lemma "pairs": `e = 1/5` at the norms 2/5, 4/5, 8/5, free at 0 and 6/5; `h_a = 6/5, 8/5, 9/5` read off from `Y` | exact (sympy) | 1 s |
| `datum` | `B10-00112` the only datum of rank <= 10 (343 of the 614 of `data/modular_data_rank12.json`) with `c = 0 mod 8`, spins in {0, 1/4, 2/5, 3/5, 3/4} and two of spin 1/4; `D^2 = 720 + 320 sqrt5`: `B10-00112`, `B10-00189` | exact; balls | 2 s |
| `polar` | `dim V(rho; e) <= 1`, every element determined by its vacuum constant term; the one with constant term 1 has every stored coefficient of No. 269 as the only integer in its ball | `voaclass.exotic.vvspace` = `voaclass.vvmf.certify` (20 levels, 256 bits) | about 1 min |

**The weight-preserving modes on `W_5` (`c269.preserving`).** The certificate does not apply the weight-preserving modes of the
letters of weight >= 2 at `w_max = 5` (their pairings would need `10^97.8` and `10^98.9`, i.e. 16 primes).  They follow from
(C), (E2) and `D'_5 = W_5`: `W_5` is spanned by `t_(-k) w'`, `y'_(-k) w'`, `L_-1 w'`; commuting `a_(g-1)` (`a = y`, then `a = X`)
to the right leaves `a_(g-1)` on `W_{<5}` followed by raising modes, and modes of the elements `a_(j) t`, `a_(j) y'` of `U` that,
expanded by the Borcherds identity, act between weights <= 5 through raising modes, non-raising modes on `W_{<5}`, `h_(0)` on `W_5`
and, for `X`, `y'_(1)` on `W_5` (proved first).  The function checks the inputs and reports `Y1_follows`, `X2_follows`.

**Pending.** `verify()` returns `"pending"` for the statements whose records are incomplete.  None is: the (E2) record covers
all 56 prime ideals (no failure), so `X_(2) W_5 in W_5`, the exactness of `N_6(S) <= K_6` and Theorem (a) are certified, and the
paper carries no [cert. pending] marker.  The record was rebuilt from the per-ideal files
(`..._p<p>[c][d]_xclose.json`, `c`/`d` = the conjugate square roots of 5 / -3):
`python -m voaclass.exotic.c269 import-xclose FILE...` (`c269.import_xclose`: checks every ideal, every pair `(w, i) != (5, 2)`
and the failures, sets `complete` when the 56 ideals of the 14 primes are present).

**Not ported.** The Koszul and residue computations and the numerical search for the construction are not part of the
verification.  The datum lookup runs over `data/modular_data_rank12.json` (the 614 data of rank <= 12 with positive quantum
dimensions, 343 of rank <= 10).

**Engine additions** (`certificate.py`, backward compatible): `raising_spans(..., only=blocks)` computes only the given blocks,
`Engine.cone(blocks)` the blocks they depend on; `complement_ranks(..., dprime_letters=...)` restricts the letters of `D'_w`
and returns `W_blocks_1`.

Tests: `tests/test_exotic_269.py` (smoke runs over a minute: `pytest -m slow`).

## No. 341 (`c341.py`; `c341_alg.py`, `c341_model.py`, `c341_ffva.py`; C: `c-src/ffva`)

`U = Com(Vir(T'), H)`, `H = V_{E8} (x) V_{E8}`, `T' = omega_H - omega_{D4} - T`, with the conformal vector `T` (`c = 12/5`) in
`L_{D4'}(1) (x) L_{G2}(1)`, realized in `V_{D4' + D4''}` (rank 8; `L_{G2}(1)` through the triality-fixed `g2` of the second `so(8)`) over
`K = Q(sqrt5, i)` (`Field(5, -1)`).  Identified (the upper bounds `dim C_4 <= 7`, `dim C_5 <= 9`, `dim C_6 <= 25`, `dim (C_a)_{7/2} <= 4` for `a != v` and the counts (H1) are Lemma ex341-ranks, deterministic ranks on the reduced space `ker X_(1)`, `X = omega_K`; all weights done, record `ranks`), with Hypothesis atlas for the datum (after the positivity of the lowest weights is
proved by the dual pair); not classified.  The characters of No. 341 are an output (stage `characters`), not an input of any other stage.

**Data.**  `data/exotic/341/construction.json`: the Gram matrix of `D4' + D4''` (simple roots, centre node second), `xi` (root
coordinates), the shifts of the three sectors (fundamental weights; the sector of `G_A`, called `v` in the paper, is the shift labelled
`s` here: stage `sectors`), `T` (132 coordinates) and `omega_A` (34) on the `xi`-neutral states of weight 2, the 14 integral currents of
`g2`, and the spectra predicted by the partner (checked, not assumed).  `W.txt.gz` (the `omega_B`-primary `W` of weight 4, 7416 coordinates,
indices in the order of `sector.Sector(G, [xi], lmax=4).keys(4, (0,))`), `tau.txt.gz` (the vector `tau` of weight 6, 166940 coordinates,
order of the weight-6 keys), `uni.txt` (the universal coefficients of the model, the input of `l1inv_q`; stage `model` recomputes and
compares them).

**C programs (`c-src/ffva`, `make -C c-src/ffva`, built on first use into `c-src/build`).**  `ffva.c` (free-field engine modulo `p`),
`ffq.c` (the same exactly over `Q(lambda)`, `15 lambda^2 = lambda - 2x`), and on them `vacuum_q` (`B_0'` by words, its form, the
strong-generation check), `sg_q` (`B'` strongly generated by `T, G', W, Q, H`), `zhu_q` (Zhu relations of `B_0'` / `B'`, exact over `Q`),
`oddtop_q`, `channel_q` (Frenkel-Zhu functionals and channel coefficients, exact over `Q(lambda)`); linked with `c-src/lvoa`: `l1inv_q`
(the invariants of Lemma ex341-B0 in the lattice, exact over `K`; environment `L1_GIVEN_W=1` takes the shipped `W`, `L1_I1_ONLY=1` stops
after `I_1`), `tau_modp`, `tau_cert` (the multimodular `tau` and its norm-bound certificate), `tau_resid` (new: the residuals of `tau`
modulo one prime ideal).  Ports of the programs of the original computation; `c341_model.py` is the exact Python engine of the model
(the test oracle).

| Stage | Statement of the paper | How | Time (mock, loaded machine) |
|---|---|---|---|
| `construction` | `T_(1)T = 2T`, `(T,T) = 6/5`, `T in Com(H_xi)`, `omega_K(m)T = 0`; `g2` closed, `omega_G2` (`c = 14/5`), `omega_K` (`6/5`); `omega_A` (`7/10`), `omega_B` (`17/10`) commuting | exact over `K` (`exact.Algebra`, weights `<= 3`) | 3 s |
| `spectra` | `T_(1)` on the 56 currents by charge (the 42 of `so(8)' + g2`: the partner's spectra; the 14 others: `2/35` x4, `1/5` x10) and on the 8 tops of each sector (the same in the three) | characteristic polynomials over `K` (Faddeev-LeVerrier), factored over `Q`; minimal polynomials | 5 s |
| `unitarity` | `r(gamma)` totally positive, `r(gamma) r(-gamma) = 1`, multiplicative (88 vectors, rank 7, 81 relations) | exact | < 1 s |
| `sectors` | `(C_a)_{3/2}` a line in each sector; `L_0^A = 3/2` in one, `7/16` in two | exact over `K` (restriction of scalars to `Q`) | 9 s |
| `W` | the shipped `W` in `C_4`, `omega_B`-primary, `L_0^A W = 0` | exact over `K` | 45 s |
| `model` | the model over `Q`: `c`, `a, b, alpha, gamma`, `(W,W)`, `I_1 .. I_5`, the universal coefficients (= `uni.txt`), `o(W)`, `o(Q)` on the Fock tops (the even curve) | Python engine `c341_model` | 13 s |
| `model_c` | `B_0'` strongly generated by `T, W, Q` with non-degenerate form (dims through weight 12); `B'` strongly generated by `T, G', W, Q, H` (184 products); `N(y) = 45/4 y(5y+2)`; the Zhu relations of `B'` (`K = 10`) generate the ideal of the curve and the two points (Singular, Groebner bases over `Q`, both inclusions); the Zhu relations of `B_0'` through weight 12 | C engines, exact | 14 s |
| `odd` (in `verify`) | `G'`: `w^2/(W,W) = 6900/1037`, `w C/(W,W)^2 = 70100/3111` (record `gprime` against the model); at `(5/2, w)` the two relations of `B_0'` (weight 12) leave `u = 70725767625/26047` | exact | < 1 s |
| `datum` | `B11-00120` the only datum (rank `<= 12`, positive dimensions, `c = 32/5 mod 8`, twists `2/35`, `3/7`) | exact | < 1 s |
| `anisotropy` | `B11-00120`: complete anisotropy (Section "The ambient lattice", used for orientation only): for every `A = 1 + sum m_i X_i` over the objects `X_i != 1` of twist 1 with `d_A^2 <= dim C` (all multiplicities) some entry of `S b_A` has a certified negative real part, so `A` is not condensable (by (F5) with `M = A`, `S b_A` is a positive combination of the `b_M'`); `3` candidate algebras, all refuted, margin `0.199`; the controls `B10-00224` (keeps `1 + N`) and `B12-00281` (keeps `1 + X_7` and three more) must keep one (`voaclass.exotic.condensable`) | ball arithmetic (S from the balancing equation, certified quantum dimensions, 256 bits) | < 1 s |
| `characters` | `dim V(rho; e) <= 2` (vacuum `q^0`, `q^1` free; `<= 1` fails), the element with `1, 28`: every one of the 176 stored coefficients the only integer in its ball | `voaclass.vvmf.certify` (16 and 20 levels, 256 bits) | 18 s |
| `dims` (heavy) | Theorem ex341(1): exact kernel bases, 8-10 primes `< 2^21` x 4 ideals, norm bounds `10^14 .. 10^35 < 10^50 .. 10^63` | mock: record (converted); smoke: the exact reconstruction of this repository (dense kernels at 2 primes of 62 bits x 4 ideals, CRT + rational reconstruction, `(T_(1) - w) u = 0` checked exactly over `K`) for `C_2, C_3, (C_a)_{3/2}, (C_a)_{5/2}` (80 s); full: `nmax = 4, vmax = 3`, 3 primes (`C_4`: 9924 states dense, about 10 min and 2 GB per ideal: about 2 h); `C_5` (46368 states) needs a sparse method, not covered | |
| `kernels` (heavy) | Theorem ex341(1), lower bounds: the reconstructed bases of the original computation (`data/exotic/341/kernels.json.gz`, converted; the kernels modulo the ideals of the blocks above 2500 states were randomised there) of all 13 blocks `C_2..C_5`, `(C_a)_{3/2, 5/2, 7/2}` satisfy `(T_(1) - w) u = 0` and `omega_K(1) u = 0` exactly and are independent (rank modulo a prime ideal) | `voaclass.exotic.residual`: integral residual bounded a priori (`B <= 10^36.7` at `C_5`), computed at the ideals of at most 5 split primes `< 2^25` until their product exceeds `2B`; the blocks `<= 1728` states also entry by entry over `K` (oracle). Record computed here (1130 s on the loaded machine; `C_5` 919 s, under 4 GB); smoke: the blocks `<= 1728` states | |
| `joint` (heavy) | input (iii): the joint `(L_0^A, L_0^B)` spectrum of `C_n` and `(C_v)_{n+1/2}` equal to that of `SM(3,5) (x) B'` (characters of `L(7/10, h)` and of the model) | computed record (this repository): `n <= 3`, `n + 1/2 <= 7/2` (blocks `<= 4248` states, dense) at 2 primes `< 2^31` (113 s); smoke: one prime, `vmax = 2`; full: adds `C_4` (about 20 min, 2 GB) | |
| `nilpotent` (heavy) | `omega^3 (W - a omega^2)^3`, `(Q - b omega^3)^3 in C_2(B_0')` (weight 18: 444 elements, 2741 coordinates), `W^3 in C_2(B_0') + omega B_0' + Q B_0'` (weight 12) | `c341_nilpotent.py`, `c-src/ffva/nilp_q`: rational combinations compared on every coordinate of the Fock space; a prime only selects independent words; record computed here (130 s, 1.4 GB); smoke: weight 12 (3 s) | |
| `factb` (heavy) | Fact B: each Fock module used (weights 27/5, 10, 67/5, 16, 87/5, 97/5) is generated by its top, and `dim F / C_1(F) = 1` at half-levels `0, 1/2, 3/2, 2`, `0` elsewhere, through the levels used (doubled weights 29, 20, 13, 8, 10, 10) | `c-src/ffva/c1_q` modulo two primes `~2*10^6` each (ranks: lower bounds); record computed here (195 s); smoke: two modules, one prime | |
| `beta2` | `theta^{00}(beta_2) != 0` (channel `L(10)` between tops of type 27/5), invariant `theta^2 / (beta_2, beta_2) = 2425000/2196051` | exact over `Q(lambda)`: `channel_q` with `CHANNEL_BETA2=1` | 9 s |
| `classes` (heavy) | the class-rank blocks of `M x M` (weights `<= 16`, candidates `N_10, M_14, N_16`, and in weight 33/2 the class of `M_14`, which occurs in `N_10 x M`; `class_blocks`: the complete list, required by the check) and `N_10 x M` (`<= 20`, `M_18, P_39/2`), full column rank at two primes | coefficients exact over `Q(lambda)` (`channel_q` with `CHANNEL_CLASSES=kappa_Z`), ranks modulo `p` (flint, deterministic); record computed here (60 s); smoke: `NM` at one prime | |
| `counts` (heavy) | `dim ker L_0^A` on `C_n` `<= 1,0,1,1,3,3,7`, `omega_B`-primaries `1, 0, 1` at `n = 4, 5, 6` (two primes) | mock: record (converted); smoke: `n <= 3` modulo one ideal (32 s) | |
| `l1` (heavy) | `I_1, I_2, I_3, I_5` of `U` exact (module of the top of type `(0, 2/35)`, levels `<= 3`) | mock: record (computed here by `l1inv_q`, full run); smoke: `l1inv_q` with the shipped `W` through `(W,W)`, `(W,W_(3)W)`, `I_1` (exact; 6 CPU minutes, 10 min wall on the loaded machine) | |
| `gprime` (heavy) | the vectors of `(C_a)_{5/2}` with `L_0^A = 0`: a line `G'` for one `a`, none for the others; `W_(3) G' = w G'` on all 582 states; `w^2/(W,W) = 6900/1037`, `w (W,W_(3)W)/(W,W)^2 = 70100/3111` | exact over `K`, from the shipped basis of the block (stage `kernels`), `W`, and the norms of stage `l1`; record computed here (140 s); smoke: the dimensions | |
| `assemble` | the six crossing systems (three functions of `tau`; `c341_crossing.py`: `<phi phi tau tau>`, `<phi phi phi phi>`, `<phi tau tau tau>`) assembled from the channels, the vacuum series and the `c = 7/10` blocks, and compared entry by entry with the shipped matrices; the blocks are derived from the level-3 null vector of `L(7/10, 3/5)` | exact, 2 s | |
| `odd_channels` | every channel of the crossing systems through weight 20 (57 channels: lowest vector of weight 7..20 or 27/5 + k, even or odd; externals 10, 27/5): the Frenkel-Zhu functionals vanish for an odd lowest vector, and for an even one a functional vanishing on it is zero (at most a line; the odd total weights drop out for equal externals by skew symmetry); the list is compared with the unknowns of `crossing` | `c341_oddchannels.py`: whole kernel of the relations of `B_0'` on the levels `<= 8` modulo one prime per channel (an upper bound over `Q(lambda)`), the levels 9..14 spanned by `g_(-k)u`, `L_{-1}u` (rank), and generation of the Fock modules by their tops; every mode; record `odd_channels` | 60 s |
| `crossing` (heavy) | the crossing systems: solution sets, uniqueness certificates, Cauchy-Schwarz equalities | the check solves every shipped system again exactly and recomputes every certificate; the matrices are those of `assemble` | |
| `fibres` (heavy) | step (1): the fibre functionals of `R_a, R_b, R_c` at eleven primes, the contradiction modulo each | `c341_fibres.py`; record computed here (2-5 min); smoke: one prime | |
| `modules` (heavy) | at most twelve lowest types of simple Neveu-Schwarz `A`-modules, one module each | `c341_modules.py`, modulo `p = 2096221`; record `modules_computed`, computed here (1 min); smoke: the same | |
| `tau` (heavy) | `tau` exists over `K` (3 primes of 62 bits x 4 ideals, norm bounds `10^42.8`, `10^36.2 < 10^56.0`) | mock: record (the residuals at the 12 ideals, the bounds); smoke: `tau_resid` at one ideal of a 62-bit prime, both residuals zero (about 6 min) | |
| `channels` (heavy) | the channel coefficients of the crossing (exact over `Q`) | mock: record (the exact tables); smoke: `channel_q` for six channels with `LUSE = 2` (`L = 10`; 2 min), equal to the record | |
| `vacuum` (heavy) | the vacuum series `V_b`, `V_phi`, `S0` of the record `channels` (21 coefficients each, weights 0-20; used by `assemble` and `crossing`) are `chi_x1 G_w^-1 chi_x2` of `B_0'` with `(x1, x2) = (27/5, 27/5), (10, 10), (10, 27/5)`: weights 0-20 recomputed and equal, all 21 coefficients (full mode `nv = 20`; at `nv <= 18`, weight `nv + 1` comes from the symmetry `f(z) = f(z/(z-1))`: for odd `n`, `2 a_n = sum_{w<n} (-1)^w C(n-1, n-w) a_w`; for even `n` the same sum vanishes, checked) | `c341_vacuum.py`: `vacuum_q 20 2096221 x1 x2`, exact over `Q` (the prime only selects independent words), the dimensions of `B_0'` (= `VAC_DIMS`) and strong generation by `T, W, Q` in each run; record computed here (2026-12-28 at `nv = 20`: 463, 452, 450 s, peak 7.5 GB each, one after another; the `nv = 18` run of 2026-12-27: 210, 196, 190 s, 2.3 GB); the check recomputes the symmetry and the derived coefficient and compares with the shipped `channels` (and its digest); smoke: weight 12 (3 s each), equal to the record through weight 13 | |

Mock: 29 statements, 78 s (2026-12-27; about 6 min on a loaded machine).  **Computed vs records.**  Computed in every mode: everything exact about `T`, `omega_A`, `W`, the
sectors and the unitarity; the model in Python and in C (strong generation, Zhu variety with Singular, the odd top); the datum; the
characters; the exact recomputation of the crossing certificates.  Records converted from the original run (`"source": "converted ..."`):
`dims`, `counts`, `crossing` (`tau`, `l1_invariants` and `channels` have been recomputed; the vacuum series inside `channels` are the original ones, all 21 coefficients recomputed in `vacuum`).  Not ported: the assembly of the solution certificates of `crossing` (they are checked exactly) and the lattice comparison of the module weights (not used).  The converted records `nilpotency` (the E1 values) and `modules` are kept only for the comparison in the tests.  **Randomized kernels (history; replaced by Lemma ex341-ranks).**  In the original computation every kernel of a block above 2500 states (`C_4`, `C_5`, `C_6`,
`(C_a)_{7/2}` and up) was found by a randomized method (minimal polynomial of one Krylov sequence, then random vectors): the upper bounds of
`counts` (`n = 4, 5, 6`, hypothesis (H1) of Lemma ex341-B0), of the joint spectrum in weights 4-6 and 9/2, 11/2, and the upper half of
`dim C_4 = 7`, `dim C_5 = 9`, `dim (C_a)_{7/2} = 4` held with high probability only (the records `dims`, `counts` still come from that run).  The joint spectra of `C_n` and `(C_v)_{n+1/2}` for `n >= 4`
were not shipped by the original run at all.  The paper no longer uses these numbers as upper bounds (Lemma ex341-ranks).  The reconstructed vectors of those blocks (and of all the others) were also never residual-checked there; the stage `kernels` (2026-12-26) verifies `(T_(1) - w) u = 0` and `omega_K(1) u = 0` for every one of them exactly, so the lower bounds (existence) are unconditional.

**The universal part of Lemma ex341-B0** (`c341_universal.py`, light, < 1 s; `python -m voaclass.exotic.c341_universal`; not yet a stage of
`verify`).  From the Virasoro algebra alone (exact Shapovalov forms at `c = 17/10`, the factors `f(mu; h_a, n)` of `(L_{-mu}X, a_(n)b) = f (X, a_(n+|mu|)b)`):
the Gram determinants of the words of Steps 0-2 are non-zero (`h = 0`, parts `>= 2`, levels `<= 9`; `h = 4`, levels `<= 5`; `h = 6`, levels `<= 3`);
the coefficients of the expansions (ex341-exp) of the proof equal `data/exotic/341/uni.txt` (which the model stage computes by normalising the
model's expansions); with the zero-mode formula `o(L_{-n}a) v = (-1)^n (wt a + (n-1) y) o(a) v` on a top, `I_2, I_3, I_5` recomputed from the
lattice-side numbers `K, D3, D5, u, w, N4, C` of the record `l1_invariants` are the values of (H2).  Tests: `tests/test_exotic_341_universal.py`.

**Exact lowest lines of the curve types** (`c341_types.py`, light, 6-40 s; `python -m voaclass.exotic.c341_types`; not yet a stage of
`verify`).  The paragraph "A = V" of the paper: the six curve types `(0, 2/35), (0, 3/7), (0, 32/35), (1/10, 1/35), (1/10, 4/35), (1/10, 9/35)`
are realised by exact joint eigenvectors of `(omega_A(1), T_(1))` in blocks of the Neveu-Schwarz modules `V_{L_+ + (0, lambda_b)}` of the lattice
superalgebra `V_{L_+}`, `L_+ = (D4' u (D4' + lambda_v)) + D4''` (`lambda_v` = the key `"s"` of `construction.json`: the sector with `L_0^A = 3/2`,
checked by the test), kernels exact over `K` (restriction of scalars, flint ranks over `Q`); lowest for `A` because every block of lower lattice
weight (same charge) lacks the eigenvalue `h - d` (automatic for `h < 1/2`; for `(0, 32/35)` one block of 8 states).  With the uniqueness of a
rational `y` over a simple residue (stage `modules`) this fixes `y` exactly.  Tests: `tests/test_exotic_341_types.py`.

**The fibre functionals of step (1)** (`c341_fibres.py`, `c341_fz.py`; C: `c-src/ffva/modes_p.c`, built as `libffva.so`).  `python -m
voaclass.exotic.c341_fibres [--primes ...] [--out FILE]` computes, modulo each of eleven primes, the fibres over the point `omega_B = 1`
(`B_0'`: a line; `L(10)`, `L(27/5)`: even part a line, odd part zero; levels `<= 9`) and the values `alpha, beta, gamma` of `R_a, R_b, R_c` at
weight 12 for the pairs (0,0), (1,1) (zero at weights 11, 13).  Fibre dimensions modulo `p` are upper bounds, and the contradiction
(`c341.check_E1`) is a list of non-vanishings modulo `p`; one prime suffices.  The rational numbers in `exact` are reconstructed and only
compare the primes.  Tests: `tests/test_exotic_341_fibres.py`.

**The modules** (`c341_modules.py`).  `python -m voaclass.exotic.c341_modules [--out FILE]` proves modulo `p = 2096221` that there are at most
twelve simple Neveu-Schwarz `A`-modules.  (1) Frenkel-Zhu functionals as kernels of the whole truncated relation matrix, the difference of
the left and right relations included: a line between equal types at every `y` in `F_p` and at `p1, p2`; zero between the curve top and the
point top of one weight; a line on the odd part of `L(27/5)` between the lines of each pair.  Restricted dimensions are not semicontinuous
and are not used.  (2) The normalised functional is a polynomial in `y`, verified as an identity; the Zhu relations are linear in
`(1, kappa', mu', nu', mu'^2)` with coefficients in `F_p[y]`.  (3) A primitive solution reduces to a non-zero kernel vector at the residue of
`y`: the determinant (degree 12; label 1/10) and the common factor of the minors (degree 5; label 0) have only simple roots in `F_p`; the
kernels there and for the two pairs are at most lines.  `check` recomputes (3) from the stored coefficients.  The eliminants of the original
computation (degrees 18, 18, 20 and 8, 8; common factors 9 and 5) and its minors of degrees 8 and 10 (`whole_minor`) are reproduced for
comparison; the double root of the degree-9 factor is an artifact of the elimination (kernel zero there).  Tests:
`tests/test_exotic_341_modules.py`.

**Full runs (by hand; not run here).**  `l1`: `python -m voaclass.exotic 341 --mode full --stages l1` runs `l1inv_q` with the shipped `W`
to the end (exact; about 40 min and < 2 GB, the original 2203 s).  `channels`: `python -m voaclass.exotic 341 --mode full --stages channels` runs the 47 channels of `c341.channel_jobs()` with `channel_q`, one work unit each (`A` at `x = 8..20` and
`27/5 + k`, `F`, `S`, `T` `k = 0..14`, `P` `k = 0, 8, 12, 14`; `L = max(LUSE + 2, 10)`, retried to `L + 3`): most take 6-20 s, `A_8`
11 min (1.3 GB); `A`, `T`, `P` at `x = 27/5` need `L = 16`, up to 3 h and 8 GB each.  The full run was made on 2026-12-27: all 47 channels, 344 coefficients, equal the record.  `vacuum`: `python -m voaclass.exotic 341 --mode full --stages vacuum` runs `vacuum_q` at `NV = 20` for the three series, one work unit each (about 7.5 min and 7.5 GB each, run one after another: 1365 s in all); made on 2026-12-28, all 21 coefficients equal the record `channels`.  (`--stages vacuum` with `nv = 18` fits a small machine: 3.3 min and 2.4 GB each, weight 19 from the symmetry, weight 20 unchecked.)  `tau`: `tau_modp` at 3 primes of 62 bits x 4 ideals (about 650 s wall each with 4
threads, 7 GB), CRT and rational reconstruction, then `tau_cert` with those primes (the bound `10^42.8` against `10^55`); then `tau_resid`
at a further ideal.  `dims` (exact bases) and the record-only stages need the programs listed above.

**Deterministic ranks** (`c341_ranks.py`, `ranks.py`; C: `c-src/ranks`; paper, Lemma ex341-ranks).  `python -m voaclass.exotic.c341_ranks
[4 5 6 v s c] [--threads N] [--scratch DIR] [--out FILE]` proves `dim C_4, C_5, C_6 <= 7, 9, 25`, `dim (ker L_0^A in C_n) <= 3, 3, 7` and
`dim (C_a)_{7/2} <= 4` (`a = v, s, c`) with one prime ideal of `K` above `16777141` and no randomised claim.  Space: the `xi`-neutral states in the
kernel of `X_(1)`, `X = omega_{D4''} - omega_{G2}`, which contains `C_n` (`inclusion`: `X_(k) J = 0`, `k >= 0`, for the currents of `g2`, exact);
`B` its reduced basis modulo the ideal, `M_x = (x_(1) B)[pivots]`.  Bounds: the nullities of `M_T - n` and of `(M_T - n) + t M_A`.  A nullity is
bounded by `n - l`, `l` the linear complexity of a prefix of length `>= 2 l` of `u^T (M D)^(i+1) v`: for every `t, D, u, v` the Hankel matrix factors
through `M`, so a bad choice weakens the bound and cannot make it false (`ranks.bound`; the complexity is computed twice, by Massey's algorithm and by
FLINT).  Record: `data/exotic/records/341/ranks.json` (`check`).  Cost: sectors 4 s each, weight 4 one minute, weight 5 40 min (2 threads), weight 6
50675 rows, 63 M entries: 22 min for the matrices (5 GB) and 45 min for the two sequences (3 threads each).  These can run on a machine without Python or FLINT:
`--remote export` writes the inputs of `c-src/ranks/terms_main.c` (`make -C c-src/ranks ../build/ranks_terms`) to `DIR`, `--remote import` reads its
outputs and recomputes the first terms.  Tests: `tests/test_exotic_341_ranks.py`.

**The vacuum series** (`c341_vacuum.py`, stage `vacuum`; `python -m voaclass.exotic.c341_vacuum [--nv 12]`).  Tests (`tests/test_exotic_341_vacuum.py`): the symmetry identities on `(1-z)^3 + (1-z)^-3` (and their failure on `(1-z)^-3`), the record `channels` symmetric through `z^20`, the shipped record with 17 tamper tests (a coefficient, the derived weight 19, a flag, the dimensions, the weights listed, a changed coefficient of `channels` at weights 5, 19 and 20), and the smoke run against the record.

**Tests** (`tests/test_exotic_341.py`): the light stages (with an exact check that a perturbed `T` violates `T_(1)T = 2T`), the record
checks with tamper tests (a dimension, a bound above the product, a non-split prime, a missing kernel; the crossing certificates with a
changed `lambda`; the counts, `l1`, `tau`, channels, nilpotency, ranks), the C engines against the Python model (`vacuum_q` dims against
the Python span of words; `test_b0` modulo `p` against `c` and `(W, W)`; `oddtop_q` against the formula; `channel_q` against the record),
the smoke run of `dims`; `-m slow`: the characters, the smoke runs of `channels`, `tau`, `l1`, and `verify("mock")`.

## No. 359 (`c359.py`; `c359_alg.py`, `c359_comm.py`, `c359_unitary.py`, `c359_pairs.py`, `c359_sector.py`, `c359_id.py`, `c359_p.py`, `c359_pstages.py`, `c359_ring.py`)

`P = Com(W, H)`, `H = V_{E8} (x) V_{E8} = V_{E8+E8}`, `W = <so(9), J_1, 9 (x) e^{+-beta/2}, Psi_+, Psi_->` over
`K = Q(sqrt2, sqrt7, sqrt-3)` (field coordinates in the order of `Field(2, 7, -3)`).  The identification is conditional on
Hypothesis ex359 of the paper (and Hypothesis atlas for the datum).  The hypothesis, as the paper now states it (narrowed
2026-12-27): modulo the prime ideal above `p = 2097097` only, the kernels found by the randomized method are the true kernels, and
the vectors found span them (in the form the later computations use them, after the rewriting in the monomial basis of
`V_{Gamma_P}`), on (1) the blocks of `V_{Gamma_P}` with more than 2000 states (weights 4 and 5) and (2) the sector spaces with
more than 3000 states, including the 21 sector levels of weight 7 (stages `sector_dims`, `ring`, `weight7`, the weight-4 blocks of
`low_weights`); the statements that use it say **probabilistic**.  It does not cover the second prime `p' = 2097031`: the runs
there (stage `tops`) are not covered by Hypothesis ex359 (a check only).  Nor does it cover the Ising vector (proved, below),
comparisons with random test vectors, or kernels on `H_n` (No. 360 needs none).
Unitarity is exact (stage `unitary`, step (0); it replaces the former numerical Kempf-Ness stage `kn` and Hypothesis (a)), and the count of simple modules is proved (the quotients of `tops` with the pairs realized by stage
`pairs`, step (9); it replaces Hypothesis (c)).  The former part (d), the dimensions of the polar spaces (`polar`), is closed: the
upper bounds are certified in ball arithmetic (`voaclass.vvmf.certify`, doc/vvmf.md).  The former part (b), that the Ising vector
found modulo the prime ideals is the reduction of a vector over `K`, is proved (stage `ising`: the vector written down over `K`).
The datum is read from the list of the Atlas
under Hypothesis atlas of the paper ($P$ is a VOA: all its simple modules are unitary by the dual pair).

**Data.** `data/exotic/359/construction.json`: the basis of `E8 + E8` in orthonormal coordinates (rows 0-11 span `D4 + E8`) and its
Gram matrix, `beta`, `beta_2`, `Psi_+-` (32 and 36 coordinates, keys of `V_{D4+E8}`), `omega_W` (229 coordinates), the bases of
`Gamma_P` (starting with that of `Gamma_7`), `Gamma_7`, `Gamma_4` (fields `Lambda_P_basis`, `Lambda_7_basis`, `Lambda_4_basis`; the fields
and the code's identifiers keep the old letter, the text writes `Gamma` as the paper does), and the 8 exact base vectors of `P` of weight 2;
`data/exotic/359/unitary.json` (3 KB): the parameters of step (0) -- the roots `gamma_1`, `gamma_2`, `v_1`, `v_2` in `K`, the integral
forms `c_k`, the base point, the lattice basis and the values of `D` on them (totally positive elements of `Q(sqrt2, sqrt7)`);
`data/exotic/359/tops3.json.gz` (2.7 MB): the 38 exact base vectors of weight 3 (coordinates of height up to `10^75`; the
largest data file of Part III, needed by step (1')).  The generators of `W` are rebuilt from lattice data (`c359_alg.generators`:
the signs of the short root vectors of `so(9)` fixed by commuting with `so(7)`).

**Products in a rank-16 lattice.**  `voaclass.exotic.sector` enumerates every lattice vector up to a norm (about 8 million of norm
8 in `E8 + E8`).  `c359_alg.MSpace` builds, for each product `a_(m) b`, a target holding exactly the states with the momenta
`beta_a + beta_b` (every oscillator monomial of the right level); exact (`KVec`) or modulo `p` (lvoa with a modulus).

| Stage | Statement of the paper | How | Time |
|---|---|---|---|
| `lattice` | `beta = 2e + 2 alpha` (12), `beta_2` (84; `v` of norm 52 orthogonal to `alpha` and the `sl_4`); `Gamma_P` (11, det 12), `Gamma_U` (5, 12), `Gamma_4` (4, 21, contains `A_3`, `beta_2`), `Gamma_7` (7, 252), glue `Z_21`, the eight minimal norms `nu_a` | exact (HNF, Fincke-Pohst) | < 1 s |
| `construction` | `Psi_+-` `J_1`-primary of charge `+-4`, invariant under `so(9)`, `sl_4`, `beta_2`; the system (norm 1, moment map `-J_1/3`, `Psi_+(0)Psi_+ = Psi_-(0)Psi_- = 0`, `omega_X(1)Psi = 2Psi`, `omega_X(2)Psi = 0`, `omega_X` Virasoro with `c = 7/2`); `omega_W = omega_B4 + omega_X` (Sugawara), `c = 8`, weight and `L_-1` on all 41 generators | exact over K | 2 s |
| `coset` | `omega_C` in `V_{Gamma_7}` (pulled back exactly, `c = 5/2`); the commutant of `omega_C` in `V_{Gamma_7,2}` = the idempotents of `c = 1/2`, `4`; `dim C^(4)_n = 1,0,1,4,14`; the classes, their tops, the summands of weight 2 (`nu = 4/21, 16/21, 4/3`) and 3 | exact; one ideal over `p = 2097097` (dense kernels) | 20 s |
| `bound` | the height bound of step (1'): `10^77.77` (1% margin; the paper: `10^77.8`) | exact structure constants, floats | 35 s |
| `commutant` (heavy) | step (1'): 8776 products `g_(n) v` vanish at every ideal | mock: the paper's 14 primes x 8 ideals (21 bits, `10^88.50`); smoke: one ideal of a 62-bit prime (35 s); full: 5 primes of 62 bits x 8 ideals (unit per prime) | full: 5 x (35 s of tables + 8 ideals); not run here |
| `unitary` | step (0): `Psi_- = N* D N phi(Psi_+)` over `K` (36 coordinates of the block of weight 2, charge -4 of `V_{D4+E8}`); the form symmetric and momentum-preserving, `F_i = E_i*`, `[E_i, F_i] = gamma_i(0)`, the four operators of different `i` commute; the values of `D` positive in the four real embeddings of `Q(sqrt2, sqrt7)`; the `E_i`, `F_i` kill `so(9)`, `J_1`, `e^{+-beta/2}`; the torus element exists with `t = t_c + t_w`, `t_c` orthogonal to the momenta of these generators and `t_w` in the Cartan of `so(9) + C J_1` (an integer system without a relation on the prescribed rows; without `t_w` the relation `X_base^3 X_0^4 X_1^-2 = 1` would be needed and fails); `phi` maps `W_1 + 9 (x) e^{+-beta/2}` (55-dim) to itself | exact over `K` / `Q` (sympy for the integer system and the ranks), positivity in arb balls (200 bits) | 13 s |
| `ising` | The Ising vector exactly (formerly Hypothesis ex359(b), now proved): `omega_I = (1/16) b(-1)^2 1 + (1/4)(e^b - e^-b)` (`b` the fourth basis vector of `Gamma_7`, norm 4; `b = 2 e_5` in the orthonormal coordinates of `construction.json`, `e_5` the Cartan direction of the ninth fermion's pair: the short root vectors of `so(9)` have the momenta `+-e_i +-e_5`, `i <= 4`; both checked) over `K`: a Virasoro vector of central charge 1/2 commuting with `omega_C`, with `omega_Lambda7 - omega_C - omega_I` Virasoro of central charge 4 commuting with both; the kernel of `omega_C(1)` on `V_{Gamma_7,2}` (151 states) has dimension 2 modulo each prime ideal (dense; an upper bound over `K`, `omega_C` being integral there), so it is spanned by `omega_I` and `x` over `K`, and `a omega_I + b x` is Virasoro only for `a, b in {0, 1}`: `omega_I` is the only `c = 1/2` Virasoro vector there, hence the Ising vector of the ninth fermion.  The sign of `e^-b` is that of the cocycle of `sector.Sector` (`eps(b, b) = -1`); the competitor `omega_I^- = (1/16) b(-1)^2 1 - (1/4)(e^b - e^-b)` is a Virasoro vector of central charge 1/2 too but `omega_C_(1) omega_I^- != 0` (recorded with the two sign patterns that are not Virasoro).  The reductions of `omega_I`, `x` equal `Coset.ising`, `Coset.omC2` at all eight prime ideals above `p` and above `p'` (`ideal_000`, the ideal of the computations, among them), so the vector used does not depend on the ideal; that the converted heavy records used it rests on their description of how it was chosen (the `c = 1/2` idempotent of the 2-dimensional kernel), as for every converted record | exact over `K`; dense kernels modulo the 16 ideals | 15 s |
| `low_weights` (heavy) | `P_n = ker T_n`, `dim = 1,16,89,640,3549` (`n <= 4`): the mapped kernels checked against `T` on every block (and dense elimination where small); the words in the exact base vectors (pulled back from `V_{E8+E8}` modulo p, checked by transporting back; all modes from lower weights, closure under the weight-preserving modes) reach the kernel dimensions | one ideal over `p = 2097097`; smoke `n <= 3` (76 s, 1157 blocks, words = kernels = 1,16,89,640) | |
| `generators` (heavy) | `g_n = 16,21,171,305,25`: complements `S_n` of `D_n` in every block below the top weight, ranks of `D_n` in one block per `W(A_3)`-orbit (sketched above 6000 states: lower bounds) | smoke `n = 3` (2 s: 16, 21, 171, `dim D_3 = 469`, 103 orbits, equal to the record) | |
| `condb` (heavy) | step (3): the ranks with `S_2(0) P_{D-1}`, `S_3(0) P_{D-2}` in the orbits where `D_D` is proper; `T_3` | smoke `D = 3` (8 s: 31 orbits, 16 failing, 70 missing, `T_3` = 120) | |
| `weight6`, `weight7` (heavy, shared) | steps (4), (5): `rank D_n(w)` against `dim P_n(w)` per orbit (`dim P_n(w)` from the dimensions of the sector kernels; the operators streamed over chunks of the source states, the generators in the order of their weights until the rank reaches `dim P_n(w)`); for weight 7 the orbits of the brackets `[T_3, S_5]` are derived from the condition-(b) result (83 orbits, 545 blocks, checked against the record); the 21 sector kernels of the top levels (up to 330601 states) take 10 minutes to 6 hours each | smoke: six small orbits of weight 6 with the generators of weight `<= 3`, four of weight 7 with those of weight `<= 2` (10 s, equal to the record) | full: hours to days |
| `ring` (heavy) | Proposition ex359-ring: `dim (C^(4)/I')_n = 1,0,0,0` against `dim (C^(4)/C_2)_n = 1,3,10,22` (`n = 2..5`), `omega^2 in I'_4`; the ten pairs `{a, -a}` (light, every mode: `nu_a`, `top_a`, `s_a = 2 top_a + nu_a` = 2 for eight pairs, 4 for two) | one ideal over `p`; `C^(4)_n = ker T` on `V_{Gamma_7,n}`, the modules `(C^(4))_a = ker T` on the levels of `V_{Gamma_7 + mu_a}` (dense up to 3000 states, randomized above), the intertwining operators (below), every product checked to lie in `C^(4)_n`; smoke `n <= 4` (5 s: `R = 1,3,10`, `B = 1,0,0`, `omega^2 in I'_4`, the four pairs with relations, their modules and new relations `{3: 1, 4: 5}`, `{1, 3}`, `{1, 2}`, `0`, equal to the record) | full (`n <= 5`): `C^(4)_5` (24779 states) and module levels up to 4858 states; not run here |
| `tops` (heavy) | The modules from above at `p` (Proposition ex359-zhu), repeated at `p' = 2097031` (not covered by Hypothesis ex359: a check only): 91 torus weights (light, every mode: the minimal vectors of the 21 classes of `Gamma_4^*/Gamma_4`), the same values at both primes, the eleven lowest weights -- no spanning hypothesis; the lexicographic quotients `A_beta`: non-zero at exactly four torus weights, dimensions `2, 3, 5, 2`, spanned by classes of weight `<= 3`, distinct roots of `[omega_D]` (step (9)(ii)-(iii), `c359.zhu_bound`): at most 12 simple modules, all realized by stage `pairs` | `Q_beta = C_{<=6} / (O(C) + relations)` per torus weight and order (below); smoke: relations of weight `<= 4` at `p` and `p'`, both orders (13 s: all 2 x 2 x 91 quotients equal to the original computation at the same weight, the record's `smoke_reference`; at this weight every quotient is incomplete, so no values) | full (`n <= 6`, 2 primes x 2 orders): `C^(4)_6` (95358 states, `T` with about 2 x 10^8 entries: about 8 GB), products into `V_{Gamma_7,6}`; the original run took about 25 minutes per prime and order with `C^(4)` precomputed; not run here |
| `blocks` (heavy, shipped) | the sector bases on the blocks: for every block `(n, w)` of `V_{Gamma_P}` with `n <= 5` (73 + 315 + 769 + 1355 + 2189 = 4701 blocks) the images of the sector bases under the tensor embedding (`PKernels.basis`) are killed by `T` on the block, are linearly independent, and their number is `sum_m dim F_4[m] d(level)` (`PKernels.dim`; totals 16, 89, 640, 3549, 17342, the table); on the 4331 blocks of at most 3000 states also equal to the nullity of `T` by dense elimination | one ideal over `p` (`c359_pstages.st_blocks`, one unit per block, the sector kernels as stage `sector_dims` computes them, shared units); `check_blocks` recounts every block (counts, totals, flags, the dense blocks), `compare_blocks` compares a smoke run entry by entry with the record; smoke `n <= 3` (1157 blocks, all dense: 27 s, 0.22 GB, checked by itself) | full `n <= 5`: 4022 s and 4.5 GB on one core (record `359/blocks.json`; the outside run of the same modules had compared dense elimination at weights <= 4 only, 2451 blocks) |
| `pairs` (heavy) | step (9)(iv): the characteristic polynomials of `T` on the levels `0..2` of the 252 sectors `V_{K + mu}` (`K = Gamma_7`), each with its class `b(mu)` of `Gamma_4^*/Gamma_4` (glue) and its class `gamma` of `Gamma_P^*/Gamma_P` (12 classes); for each `gamma` and eigenvalue the lowest occurrence `(N, beta, x)` (occurrences that a level above `lmax` could undercut are dropped), one pair hidden under the highest weight; all 12 roots of the quotients of `tops` (lexicographic) realized, every pair a root, largest weight `35/24`, every polynomial split over `F_p` | one ideal over `p` (characteristic polynomials: reductions of the exact ones); smoke: 2 classes `gamma`, levels `<= 1` (42 sectors, 12 s; the pairs are pairs of the record at the same weights) | full: 252 sectors, levels `<= 2` (record `computed`, time in the record) |
| `recognition` | step (10): `h <= 15`, denominators `<= 144` (the spins of the 542 records, Hypothesis atlas); a lowest weight and a value of the list (denominators `<= 9`) with the same residue modulo `p` are equal (`15 * 144 * 9 < p`); the second prime is not needed | exact | |
| `datum` | the data of rank `<= 12` with positive quantum dimensions, `c = 0 mod 8`, all twists in the list: `B01-00000`, `B09-00139`, `B09-00161`, `B12-00057` | exact | |
| `anisotropy` | `B12-00057`: complete anisotropy (Section "The ambient lattice", used for orientation only): for every `A = 1 + sum m_i X_i` over the objects `X_i != 1` of twist 1 with `d_A^2 <= dim C` (all multiplicities) some entry of `S b_A` has a certified negative real part, so `A` is not condensable (by (F5) with `M = A`, `S b_A` is a positive combination of the `b_M'`); `14` candidate algebras, all refuted, margin `0.048`; the controls `B10-00224` (keeps `1 + N`) and `B12-00281` (keeps `1 + X_7` and three more) must keep one (`voaclass.exotic.condensable`) | ball arithmetic (S from the balancing equation, certified quantum dimensions, 256 bits) | < 1 s |
| `polar` | the polar spaces: `dim V <= 1, 1, 2, 2`, certified (`B01-00000`: `1 + 248q`; `B09-00139`: `1 + 92q`; `B09-00161`: `b = -4/7`, `415 != 89`; `B12-00057`: `X_0 + 2X_1` = No. 359 in every row); with the exponents of the list `B12-00057` gives a line (`dim <= 1`, certified), No. 359 | C solver (`vvmf_hejhal`) at 640 bits for the bases (numerical null space: null eigenvalues of the Gram matrix about `10^-94`, the others above `10^-2`), recognized as rationals, the exclusions exact; the upper bounds certified in ball arithmetic (`voaclass.vvmf.certify`, `N = 16` levels, 256 bits: a non-singular minor of the Hejhal system with its truncation and aliasing errors bounded, `kappa <= 10^-22.4`; the bound `d - 1` is not certified); the same minor encloses, from the vacuum coefficients 1 (and 16), every coefficient: the balls exclude `16` at `q^1` (`B01-00000`, `B09-00139`), `89` at `q^2` (`B09-00161`); for `B12-00057` a second certificate with `N = 20` (`enc_N`; `kappa < 10^-27.8`, `10^-28.6` for the list exponents) encloses the element with vacuum coefficients 1, 16 and each of the 192 stored coefficients of No. 359 (16 per character, through `q^15` above each lowest weight) is the only integer in its ball (radius `< 7e-6`; both spaces): beyond `q^15` No. 359 is this certified element | 32 s |

**The blocks of `V_{Gamma_P}` (`c359_p.py`).**  `PSpace` enumerates a block `(n, w)` from `Gamma_7` alone (`beta = gamma +
kappa`, `gamma` fixed by the torus weight `w`, `kappa` in `Gamma_7 + mu_a`); `PKernels.basis` maps the sector kernels of step (2)
into the block (Fock monomials of `Gamma_4` expanded through the integral matrix `CL`, the cocycle sign `(-1)^{v.d}`), and
`check_block` applies `T` to the mapped vectors and compares with dense elimination; `Spans` computes `D_n(w)`, complements and
sketched ranks.  Units (full mode): sector kernels (shared group `p362_sector_kernels`), the generators of each weight (group
`p362_gens_<ntop>`), one unit per orbit.

**Randomized kernels (Hypothesis ex359).**  `c359_sector.krylov_kernel`: `x q(x)` by Berlekamp-Massey, `q(0) != 0` checked (then
`ker T = im q(T)` once `x q(x)` annihilates `T`), `T q(T) v = 0` for 4 uniform `v`, random kernel vectors drawn until the span stops
growing, and 4 fresh ones must lie in it: failure probability `<= 2 p^-4 = 1.03e-25` per kernel, recorded in each unit and summed
in the record (`total_failure_bound`); the statements of steps (2) and (5) give the total (converted records: the 49 sector levels
above 3000 states -- the vacuum class `(C^(4))` at levels 4, 5, 6 (5642, 24779, 95358 states; dimensions 14, 36, 102), which enters
every block of `P`, and 46 levels of the charged classes -- and the 21 top levels, `5.07e-24` and `2.2e-24`), and the checks require
it below `1e-10`.  The `sector_dims` record (computed here) gives for every
level its method and failure bound; `check_randomized` requires the randomized levels to be exactly those above 3000 states (49),
each with the bound of the confirmation rule, and recounts their number and total.  (For a converted record it checks the list
`randomized` instead.)  The smoke run computes the vacuum class at level 4 by the randomized method
(dimension 14, degree 37, equal to the record) besides six charged levels of 3069 and 4858 states (28 s).

**The ring and the modules from above (`c359_ring.py`).**  Everything happens in `V_K`, `K = Gamma_7`, and its modules
`V_{K + mu_a}` (sectors built modulo `p`).  `Coset4(p, N)`: `C_n = (C^(4))_n = ker T` on `V_{K,n}` (`T = (omega_C + omega_Ising)_(1)`
from `c359_sector.Coset` at the ideal of the smallest square roots), `omega_{C^(4)}` (the idempotent of central charge 4) and
`omega_K`; `module(c, S, L)`: `ker T` on the levels of a sector.  Kernels: dense elimination up to 3000 states, the randomized
Krylov kernel above (Hypothesis ex359); every basis vector is checked to lie in `ker T` exactly, so a basis always spans a subspace of
the kernel.  `Product(R, Sp, Sm, mu)`: `u_(m) v` for `u` in `V_{K+mu}`, `v` in `V_{K-mu}`, computed in the even lattice spanned by
`K` and the shift `f` (Gram row `(f, k_i) = (mu, k_i)`, placeholder `(f, f) = d >= |mu|^2`, `d = 2` except `d = 4` for the class
`nu = 12/7`): the product lands in the momenta of `K` with oscillators in eight colours, `f(-j)` is rewritten as `mu(-j)` (the
projection to the vacuum of the direction `f - mu` orthogonal to `K`, which changes the product by a power of `z` and a sign),
and the mode giving weight `n` is `m = d + l1 + l2 - 1 - n`.
- `ring(R, N)`: `C_2(C)_n = L_-1 C_{n-1} + sum_{2 <= g <= (n-1)/2} C_g(-2) C_{n-1-g}`; for each pair `{a, -a}` (the first class of
  each pair in the order of `c359_sector.classes`) the first non-zero level `l0` of `(C^(4))_a`, the modules to the level
  `L = N + 1 - s_a - l0`, and every product `u_(m) v` with `l1 + l2 <= n + 1 - s_a` (i.e. `m <= -nu_a`) in both orders; `R_n`,
  `B_n = dim C_n - rank I'_n`, the new relations per pair, `omega^(n/2) in I'_n` (`omega_(-1)^(n/2-1) omega`).  The quotient dimensions
  are upper bounds over `K`; a module basis need not be complete for this (a smaller module gives fewer relations), but `C_n`
  must be (Hypothesis ex359 for `C_4`, `C_5`).
- `Zhu(R, N)`, `Zhu.run(order)`: the Cartan quotient of Zhu's algebra reduced to `C` (Proposition ex-tops): `O(C)` from
  `a o b = sum_j binom(wt a, j) a_(j-2) b`; for each of the 91 torus weights `beta` and the order `maxnorm` (allowed top weights: the
  minimal vectors of norm `<= |beta|^2`) or `lex` (lexicographically `<= beta`), the relations `pi_beta(y * y') = 0` for every
  `alpha` with `beta - alpha` not allowed (the lattice part with `u, v` in `C`; the charged part with the products of the modules,
  binomial `binom(s_a/2 + l1 + dd + (alpha, beta), m)`); `Q_beta`, the weights of its classes, and, when every class has weight
  `<= N - 2`, the eigenvalues of the map `b -> class of omega * b` on the classes (characteristic polynomial modulo `p`, roots
  recognized as rationals) shifted by `|beta|^2/2`.

**Full runs.**  The full runs were not made (records: the paper's computations, converted, marked `"source"`); every heavy stage has a
working smoke run equal to its record (for `tops` to the record's `smoke_reference`: the original computation repeated with the
relations of weight `<= 4`, both orders at `p`; the smoke run at `p'` is compared with it as well, a check not covered by
Hypothesis ex359).  The checks of `ring` and `tops`
accept a computed record (`"source": "computed"`, then also the total failure bound of its randomized kernels below `1e-10`).
`tests/test_exotic_359.py::test_resume_ring_and_tops` runs both stages in full mode with the smoke parameters, drops units and
resumes (identical records).

Tests: `tests/test_exotic_359.py` (light stages; the record checks with tamper tests; an exact check that a perturbed `Psi_+`
violates the moment map; the commutant run reports failures for a vector outside `Com(W)`; the randomized kernel against dense
elimination; the mapped kernels against `T`; the bracket orbits of weight 7; the 49 randomized sector kernels of the record; the light
parts of ring and tops against their records; stage `blocks` at weight `<= 2` with its check, comparison and tamper tests, and
that it is pending; the intertwining operators of the classes `nu = 12/7` (`d = 4`) and `4/21` (`d = 2`)
land in `C^(4)`; smoke runs of generators, condb, weight6, weight7, ring, tops (with tamper tests of the comparisons); the resumed
full-mode runs of ring and tops; `-m slow`: the bound, the smoke runs of commutant, sector_dims, low_weights, blocks, `verify("mock")`).

## No. 360 (`c360.py`)

`U = Com(P, H)`, `P` the algebra of No. 359 (`c359.py`).  The identification is conditional on Hypothesis commutant of the paper
(for `W = P` in `H` with the unitary structure `phi'` of step (0) of No. 359) and, through Theorem ex359, on Hypothesis ex359 (and
Hypothesis atlas for the datum of `P`); the datum of `U` is the complex conjugate of that of `P`, with no look-up.  Hypothesis ex359
enters only through Theorem ex359; it contains no kernel on `H_n`, and none of the computations below needs it.  The section's own
computations are light and run in every mode:

| Stage | Statement of the paper | How | Time |
|---|---|---|---|
| `u1` | `U_1 = W_1 = B_{4,1} + u(1)`: the 37 generators of `W` of weight 1 are independent (rank 37 modulo a prime ideal: a lower bound), and the kernel of `L_0^W - 1` on `H_1` (496 states) has dimension 37 modulo the prime ideal (an upper bound over `K`) | `omega_W(1)` on `H_1` exactly over `K` (`c359_alg.MSpace`), reduced at one ideal over `p = 2097097` | 10 s |
| `anisotropy` | `B12-00061`: complete anisotropy (Section "The ambient lattice", used for orientation only): for every `A = 1 + sum m_i X_i` over the objects `X_i != 1` of twist 1 with `d_A^2 <= dim C` (all multiplicities) some entry of `S b_A` has a certified negative real part, so `A` is not condensable (by (F5) with `M = A`, `S b_A` is a positive combination of the `b_M'`); `14` candidate algebras, all refuted, margin `0.048`; the controls `B10-00224` (keeps `1 + N`) and `B12-00281` (keeps `1 + X_7` and three more) must keep one (`voaclass.exotic.condensable`) | ball arithmetic (S from the balancing equation, certified quantum dimensions, 256 bits) | < 1 s |
| `conjugate` | `B12-00061` is the complex conjugate of `B12-00057`: the permutation `(1 2)(5 6)(7 9)(10 11)` maps the fusion rules (expanded by `data.fusion_tensor`) to the fusion rules and the spins to their negatives | exact | < 1 s |
| `u4` (heavy) | Proposition ex360-dims, lower bound: the six highest-weight vectors of the 66 states of `U_4` outside `W_4` (spinor charges `+-1, +-3`, singlets `+-2`; 2654 to 10702 terms; `data/exotic/359/tops4.json.gz`, converted from the original computation, whose kernels modulo `p` were randomised; checked exactly here, so the lower bound needs no hypothesis) satisfy `omega_W(1) v = 4 v` exactly over `K`, are non-zero of weight 4 and `J_(0)`-eigenvectors | exact (`c359_alg.MSpace`, no reduction); record `data/exotic/records/359/u4_365.json` (kept with No. 359's records); smoke: `spinor_3` (about 40 s) | about 25 min |
| `polar` | the weight-zero vector-valued modular functions for `B12-00061` with the smallest positive exponents allowed by the spins: `dim <= 3`, the vacuum coefficients of `q^0, q^1, q^2` free (certified, 16 levels, 256 bits); with `ch N_0 = 1 + 37 q + b q^2 + ...` every coefficient is affine in `b`: the lowest coefficient of the class 1/7 (`(b - 284)/28 >= 0`) and of 2/7 (`3 - (b - 284)/14 >= 0`) give `284 <= b <= 326`, and among these only `b = 284` makes every coefficient of the first six levels a non-negative integer; the element with vacuum coefficients `1, 37, 284` (20 levels) has every stored coefficient of No. 360 (192) as the only integer in its ball, lowest weight `8/7` in the class 1/7 | ball arithmetic (`voaclass.vvmf.certify`) | 16 s |

`dim U_2 = 284` is not taken from a kernel computation on `H_2` (randomized above 3000 states): non-negativity and integrality of
the multiplicity characters force it, given `dim U_1 = 37` (with `dim U_1 = 44`, the other integer solution of the coefficients, the
forced value would be `b = 368`: the four integer pairs `(dim U_1, dim U_2)` that the coefficients allow are `(10, 68)`, `(17, 152)`,
`(37, 284)`, `(44, 368)`, so `dim U_1` must be computed; `tests/test_exotic_360.py`).  `L_1 omega_W = 0` is checked exactly in the
stage `construction` of No. 359 (it gives `omega_U = omega_W` and `omega_P = omega_H - omega_W`).  `verify()` adds the statements of No. 359 (Theorem ex359) and the
conditional statement.  Tests: `tests/test_exotic_360.py`.

## No. 298 (`c298.py`; `c298_alg.py`, `c298_cert.py`, `c298_bounds.py`; C: `c-src/c298`)

`U = <g2, omega', Y>` inside `V_{A6}`, `K = F = Q(sqrt -11)`: `g2` of Dynkin index 2 (the 14 currents with rational coordinates),
`omega' = omega - omega_{g2}` (the conformal vector of the commutant of `L_{g2}(2)`, `c = 4/3`), and `Y` the `g2`-module of the seed
`y = (a/b) p1 + p2` of weight three, `a/b = (885 + 336 sqrt -11)/4348`.  Data: `data/exotic/298/construction.json` (Gram matrix,
the two torus forms = Dynkin labels of the `g2`-weights, the currents, `p1`, `p2`, `a/b`, `lambda` of `Theta`, the polynomial `W` of the
bound on `d_A`), `data/exotic/298/gap.json` (the recipe of the gap: a DAG of 106 lines over the 16 generators, the 36 relations, `v`,
and the 36 coefficients `c_j` in `F`).  The C programs (`make -C c-src/c298`, built on first use; FLINT):
`c298_cert` (the closure of the raising-word spans modulo a prime ideal, any prime `< 2^62`, 64-bit residues, Shoup products; with `p0`
the ranks of `R'`, `N'(S')` and the commutant nullities; with `t7 1 1` the 13 blocks `(6; varpi + delta)` and `(7; varpi)`),
`c298_bound` (the magnitude bound: exact integer row sums; the double-precision evaluation with relative margins, table `log10`,
`float_bound_log10`, and since 2026-12-26 the rigorous evaluation in upward-rounded arf, table `log10_rigorous`, `bound_log10_exact_ub`,
`bound_log10` = its upper bound rounded up to 3 decimals; exact checks of `L_1 y = 0`, `x_(1) y = 0`, `rank N_1 = 34`),
`c298_gap` (the exact gap: the expressions evaluated exactly over `F` with the exact mode of `c-src/lvoa`, the relations "certified" --
`a o b`; `a * b` with a factor of non-zero torus weight, a Cartan current or a certified factor; associators; combinations; a commutator
`COMM` is *not* accepted -- and `prod_l (C - lambda_l) (v - sum c_j r_j) = 0` level by level; also reports that the invariant projection
of `v` alone is not zero).  The three are ports of the programs of the original computation (`c298_cert` to 64-bit residues).
`c298_zhu` (`make -C c-src/c298 zhu`, built on first use by `c298_split.binary`; `zhu.c` with `zhu_arrows.inc`, `zhu_loop.inc`; it
includes `cert.c`, unchanged, for the blocks of `V_{A6}`, the seven-plet and the action of the letters): at one prime ideal (the smaller
square root of `-11` modulo `p`, the ideal of the original runs) the blocks of `U` up to `TOP` (the raising letters on the lower blocks,
every candidate reduced against the basis found so far: exact spans; for `TOP = 6` only the 13 blocks `(6; delta)`, or `(6; 0)` alone
when no Cartan case is asked), `E = U[0]_{<= TOP}`, `O(U)` and the products `a * b`, reduced commutators by torus weight (every product
computed in `V_{A6}` and checked to lie in `U` by a random functional), closed under `*` with `U[0]_1, U[0]_2`; items `common` (the rank of
`O(U) + a * b`, `b` of positive torus weight: the relations valid for every top), `case:NAME:A,B:TOPS:RSPEC` (the Cartan quotient `Zf(nu0)`;
a Singular script with the ideals P (the pencil `chi(1) = 1`, `chi(omega * b) = h chi(b)`), M (multiplicativity), K (Schur and the rank
conditions by random projected minors) and the pencil file), `arrows:SHAPE` (the arrow model: the torus-weight-zero monomials of degree
`<= TOP` in the letters `X5, Y, omega, J`, their relations modulo `O(U)`, 48 random combinations of them on `T = SHAPE` with Clebsch-Gordan
maps times unknown arrows), `loopu:L,R` (the loop model of a top with `sigma_0 = 27`: the loops as unknowns, the equations
`<x*, rho(w) rho(r) rho(w') x> = 0` for the relations `r` (with the commutator words of degree `TOP + 1`) and the sequences `w, w'` through
at most `L, R` arrows; validated against explicit multiplicities; the longest loops eliminated linearly), `ublocks`.  A port of the
original programs (64-bit residues, Shoup products, the classes modulo a span by one projection matrix instead of a reduction per
vector); the random choices (the projected minors, the vector `X5`, the 48 combinations) come from the generator of `core.h`, not the
original one, so the polynomials of a full run may differ from the record by spurious roots (never by a root of a module: Lemma
transfer).  `c298_split` runs it and Singular 4.3.2 (`p < 2^31`): `PENCIL h` for the types `1`, `14`, `RANK h` for `7`, `ARROWS h` for
`1+7`, and for `27` Singular's `elimpart` (presolve.lib) then a Groebner basis with the loops before `h` and the elimination of the loops
(not msolve).

| Stage | Statement of the paper | How | Time (mock, loaded 6-core machine) |
|---|---|---|---|
| `construction` | `g2` closed, roots of `G2`; `omega_{g2}` with `k = 2` Virasoro of `c = 14/3`, currents primary of weight 1 (so level 2); `omega'` Virasoro of `c = 4/3`, commutes with `g2`, not in `L(G_{2,2})_2`; the seed a highest-weight vector of weight `(1,0)`, affine primary, quasi-primary, `omega'`-weight `8/3`; `dim Y = 7`; `u_(3) u' in L(G_{2,2})_2 + C omega'`, `u_(4) u' in g2`, `u_(5) u' in C 1`; the pairing on `Y` non-degenerate (7 x 7 determinant over `F`) | exact over `F` | 8 s |
| `forced` | Prop. forced (1): the kernel of the primary conditions in the block `(3; (1,0))` (166 states) is 2-dimensional, spanned by `p1, p2` (exact over `Q`); `rank Z_3 = 512` modulo one ideal over `p_0`; (2) the residuals of `u_(3) u'` for `Y(a,b)` are proportional to `(1, -885/2174, 1863/17392)`, `a/b` a root | exact over `Q`; one prime ideal | 27-56 s |
| `unitarity` | `Theta` = -1 on the Cartan subalgebra, `J(g2) = g2`, `J(omega') = omega'`, `J(Y) = Y`, `Theta(Y)` = the seven-plet of the other root | exact over `F` | 2 s |
| `recoupling` | `Psi_rc` = 0, -2/3, 1/2 on `7, 27, 64` in `7 (x) 14` (`g2` = stabilizer of the associative 3-form; 98 x 98 rational matrices) | exact over `Q` | < 1 s |
| `ward` | the Ward coefficients at `c = 4/3`, `h = 8/3`: 4 (level 2), 2 (level 4), 55/87 (`L_{-2}^3 1`, level 6) | exact (Virasoro vacuum module over `Q`) | < 1 s |
| `certificate` (heavy) | Step 1: at both ideals of every prime `W'_n` = 1, 14, 120, 519, 2130, 7318, the 13 blocks of weight 6 together 4518, `(7; varpi)` 992, no failure; the product of the complete primes > 2B | `c298_cert` | record: 16 ideals over 8 primes near `2^62`, computed by this repository |
| `bound` (heavy) | Step 2: `B = 10^147.233`, `Delta = 120` | `c298_bound` | record computed here (`c298_bound`, 5010 s) |
| `ranks` (heavy) | Steps 3, 5 at `p_0`: `rank W' + rank R' = dim V_n` (n <= 5) and = size in the active blocks of weights 6, 7; `(6; 0)`: 1236 + 8188 = 9424; commutant nullities 1, 1, 2, 2, 4; the raising rank 23412 at weight 6 | `c298_cert ... p0 t7 1 1` | record computed here (5.7 h) |
| `zhu_h0` (heavy) | Prop. lowest (a): the Cartan quotient at `nu = 0`, `E = U[0]_{<=6}` (1846, `I` of rank 1824), quotient dimension 3, at `h = 0` one functional with `chi(1) != 0` (also the quotients at `omega_1`, `omega_2`, `2 omega_1`) | `c298_zhu` at `p_0`, `TOP = 6` (items `common`, four cases), Singular; the kernel of the pencil at each root (`pencil_kernel`) | record computed here; smoke `TOP = 5`, 12 CPU min |
| `finite_systems` (heavy) | the elimination polynomials `E_{p,t}(h)` of the five top types (Cartan quotients, arrow model, loop model) at the primes used | `c298_zhu` + Singular: the Cartan types from the run at `p_0` that `zhu_h0` shares, the arrow and loop models at the four primes | record computed here; smoke: the same run |
| `gap` | Prop. gap: the invariant projection of `v - sum c_j r_j` is zero, of `v` not; 18 `a o b` + 18 `a * b` | `c298_gap`, exact over `F` | 170-210 s (24 s unloaded) |
| `dA` | Prop. dA: `0 <= A + B/d_A` with `A = -0.21923.. < 0 < B = 2.26636..`, so `d_A <= 10.33765`; coefficients of `dim U_n` negative for `2 <= n <= 11` | balls, 400 bits | < 1 s |
| `hbound` | `r <= 748`, lowest weights `<= 46750` | arithmetic | < 1 s |
| `finite_check` | Prop. check: for every top type and `1 <= n <= 46750`, some prime has `E_{p,t}(3/7 + n) != 0` (and the known roots are roots at every prime used: a consistency check of the record) | integers modulo `p` | 3 s |
| `category`, `datum`, `polar` | `k = 1` (`d_A(k=1) = 9.887 <= 10.34 < 30.97 = d_A(k=2)`), `dim C = (693 + 77 sqrt77)/2`; the Atlas data with this global dimension `B10-00224`, `B10-00227`, `c = 6` selects the first; Lemma ex-line with No. 297's `polar` (the same space and balls: 20 levels, 256 bits): `dim U_1 = 14` gives `l = 1`, the characters of No. 298 | arithmetic; balls; `l` exact | 8 s |

Mock: 18 statements, about 220 s.  **Computed vs records.**  Every light stage is computed in every mode (including the exact gap
in C).  The records `certificate`, `bound`, `ranks`, `zhu_h0`, `finite_systems` are computed by this repository (`"source": "computed"`);
the checks also accept the converted records of the original run.  The
record checks verify: every ideal a prime ideal of degree one over a split prime, none twice, the stated product = that of the complete
primes and > 2B, the dimensions at every ideal, no failure, 48 ideals for a converted record (`c298_cert.check_certificate`); the bound
table (`check_bound`); per-weight and per-block complementarity, `(6; 0)`, the nullities (`check_ranks`); the Zhu record at `h = 0`
(`c298_bounds.check_zhu_h0`); the polynomials (monic, stated degree, primes split in `F` and prime to 7, known roots) (`check_finite_check`).

**Smoke** (a few minutes): `certificate` at one ideal over the largest 62-bit prime splitting in `F`, `w <= 4` (W' = 1, 14, 120, 519,
2130, no failure; about 50 s on the loaded machine); `ranks` at `p_0` with `top = 4`; `bound`: the record is checked (no smoke
computation); `zhu_h0` and `finite_systems`: one run of `c298_zhu` at `p_0` with `TOP = 5` (all items; shared by the two stages within the
process), compared with the record: `dim U[0]_n = 1, 2, 12, 39, 138, 418` and the four Cartan quotients of the original computation at
`TOP = 5` (dimensions 3, 6, 4, 6 with complements of weights `0 2 4`, `0 2 3 4 5 5`, `0 2 4 5`, `0 2 3 4 5 5`; the record's `top5`);
every eliminant is zero there (`h` undetermined, as in the original computation at `TOP = 5`), every system consistent; 690 s of CPU
and 1.1 GB (41 min wall on the overloaded machine; the U blocks about 4.5 CPU min, the relations by torus weight 1.5, the cases 1, the
monomials 1, the loop model 2, Singular's `elimpart` on the loop equations 2).  **Full** (not run here; the server): `certificate` = 8 primes `< 2^62` splitting in `F` (`primes_needed`
from the bound record: `prod p = 10^149.3 > 2B = 10^147.53`) x 2 ideals = 16 runs of `c298_cert IN 5 t7 1 1` (work unit `p<p>`, both
ideals); the original 21-bit runs took about 1550 s per ideal under `ulimit -v 6 GB` (8 at a time); with 64-bit residues the rows take
twice the memory and the products are Shoup multiplications: expect 1-1.5 h and up to about 8 GB per ideal, i.e. 16-24 CPU hours.
`bound` = one run of `c298_bound` (about 25 min, a few GB).  `ranks` = one run of `c298_cert IN 5 p0 t7 1 1` at `p_0` (the original:
12313 s; the spans `R'` of weight 5 and of the active blocks are the memory peak: `rank R' x size` residues of 8 bytes, about 1 GB for
`(6; 0)` alone; plan 16 GB).  `zhu_h0` + `finite_systems`: `python -m voaclass.exotic 298 --mode full --stages zhu_h0,finite_systems`
(then `--promote`); work units `p2097143_t6` (shared group `zhu_<hash>`: all items at `p_0`) and `p<p>_t6` for 2097133, 2097041, 2096957
(arrows + loop only), work directories `logs/exotic/298/zhu_p<p>_t6/` (input, the U-block cache, the Singular scripts and outputs).  Not
run at `TOP = 6` here; estimates from the original runs (32-bit residues: U blocks of weight 6 about 2250 s for the 13 blocks, 410 s for
`(6; 0)`; the relations by torus weight about 2050 s, 1.3 GB; 300 s per case; the monomials 520 s; the loop model 80 s) and the `TOP = 5`
smoke: the run at `p_0` about 2-3 h and 3-5 GB (the relation spans by torus weight in 64-bit residues are the peak), each other prime
about 40 min and 2 GB; 4-5 CPU hours in all, one process at a time fits a 15 GB machine.  Singular on the original Cartan scripts at
`TOP = 6` takes under a second; `elimpart` on the loop equations took 2 CPU min at `TOP = 5` (the original loop system after `elimpart`
at `TOP = 6`: 9 variables and `h`, eliminant of degree 30).

**Tests** (`tests/test_exotic_298.py`): every record check and its tamper variants; the light stages; `c298_cert` at `w <= 3` against
the Python oracle `c298_cert.python_raising_ranks` (exact products reduced at the ideal) and with the wrong line `Y = 7 (x) C p2` (failures
at weight 3); `c298_cert` at `w <= 4` (slow); the mock verification (slow); `c298_zhu` at `TOP = 3` against the Python oracle
`c298_split.python_oracle` (`dim U[0]_n`, the ranks of `span{a o b}` and of it with the products `a * b`, `b` of positive torus weight, from
exact products: 1, 2, 12, 39; 21; 46); the Cartan quotients at `TOP = 4` (3, 4, 3 with complements `0 2 4`, `0 2 3 4`, `0 2 4`, as in the
original computation at `TOP = 4`), Singular's output there (zero eliminants) and the pencil file; the parsing of Singular's polynomials,
the roots and the pencil kernel on a small example; the smoke comparisons with their tamper variants (a quotient dimension, `dim U[0]_5`,
an eliminant without a known root, an inconsistent system); a computed record without a polynomial is rejected; the smoke run (slow).
