# How much computing each check needs

CPU time and peak memory of every check of the repository, measured with `/usr/bin/time -v` (CPU = user + system of the
process and its children; peak = the largest resident set of one process).  Two machines:

- **server**: a 64-core x86-64 Linux server, one thread per process, with other jobs of ours running at the same time.  Wall
  times are therefore longer than on an idle machine; CPU times are not affected much.
- **desktop**: a 6-core x86-64 machine with 15 GB of memory, shared with other work (stage B only).

Dependencies: `make env && make && make check-deps` (README).  The numbers below are for the versions of `environment.yml`.

**In short.**  Recomputing stage A and Parts I and II and checking every statement of Part III from the shipped records
(mock mode) takes about 2.3 CPU hours and at most 7 GB; stage B's re-verification adds 2 CPU hours.  The smoke runs of the
exotic candidates add about 1 CPU hour.  The light heavy stages of Part III, recomputed in full, take about 18 CPU hours
and at most 14 GB; the long ones take about 390 CPU hours more (section 4), some of them with 20-30 GB per process.

## 1. Stage A, Parts I and II (server)

| Command | CPU | Wall | Peak |
|---|---|---|---|
| `python -m voaclass.stage_a.atlas --check` | 1 s | 11 s | 0.2 GB |
| `python -m voaclass.stage_a.certified --jobs 3` | 38 min | 13 min | 0.6 GB |
| `python -m voaclass.stage_a.holomorphic24` | 15 s | 15 s | 0.3 GB |
| `python -m voaclass.stage_a.run --jobs 3` | 15 min | 5 min | 0.3 GB |
| `python -m voaclass` (the 22 exclusions) | 4 min | 4.5 min | 6.8 GB |
| `python -m voaclass --identifications` | 1 min | 1 min | 0.5 GB |
| `python -m voaclass.classify all --jobs 3` | 12 min | 4 min | 3.4 GB |
| `python -m voaclass.classify.searches` | 46 min | 46 min | 1.6 GB |
| `python -m voaclass.viable --check` (stage B, desktop, 3 processes) | 2.0 h | 42 min | 0.3 GB |

Stage B in detail (desktop, 3 processes; `doc/stage-b-viable.md`): the tests from the currents 34 min CPU, gluing 9 min,
the commutant test 78 min, all under 0.35 GB.

## 2. The exotic candidates: mock and smoke (server)

`python -m voaclass.exotic N --mode mock` (heavy stages read from the shipped records) and `--mode smoke` (heavy stages
recomputed with reduced parameters and compared with the records).  Nos. 298 and 341 call Singular.

| No. | mock CPU | mock peak | smoke CPU | smoke peak |
|---|---|---|---|---|
| 163 | 3.6 min | 0.3 GB | 6 min | 1.0 GB |
| 269 | 3.6 min | 0.4 GB | 14 min | 1.5 GB |
| 297 | 5 s | 0.2 GB | 1.8 min | 0.3 GB |
| 298 | 1 min | 0.3 GB | 6 min | 1.0 GB |
| 333 | 3.6 min | 1.0 GB | 4.2 min | 1.0 GB |
| 341 | 40 s | 0.4 GB | 6.5 min | 1.1 GB |
| 359 | 1.2 min | 1.0 GB | 4.8 min | 1.0 GB |
| 360 | 1.8 min | 1.1 GB | 5.4 min | 1.1 GB |
| 399 | 36 s | 0.2 GB | 4.8 min | 1.5 GB |
| 400 | 1.2 min | 0.8 GB | 1.2 min | 0.8 GB |
| 401 | 36 s | 0.4 GB | 1.8 min | 0.4 GB |
| **all** | **18 min** | **1.1 GB** | **56 min** | **1.5 GB** |

## 3. The exotic candidates: light heavy stages in full mode (server)

`python -m voaclass.exotic N --mode full --stages S`, one stage at a time (the stages it depends on were computed just before).

| No. | Stage | CPU | Peak |
|---|---|---|---|
| 163 | `bound`, `zhu_u`, `zhu_coset`, `residue`, `coset_strong` | 12, 7, 7, 0.3, 8 min | 0.2, 3.2, 2.3, 0.5, 6.1 GB |
| 269 | `norms`, `ranks`, `ranks_p0`, `coset_lower`, `coset_upper`, `c2ring` | 11, 50, 10, 8, 8, 91 min | 0.2, 8.1, 1.2, 4.1, 4.6, 4.2 GB |
| 297 | `certificate`, `bound`, `ranks`, `singular` | 8, 0.6, 2.4, 0.6 min | 0.3, 0.1, 0.4, 0.2 GB |
| 298 | `bound`, `zhu_h0`, `finite_systems` | 7, 70, 61 min | 0.1, 2.7, 1.3 GB |
| 333 | `certificate`, `bound` | 13, 1.2 min | 1.0, 0.4 GB |
| 341 | `kernels`, `dims`, `joint`, `l1`, `gprime`, `nilpotent`, `tau`, `factb`, `classes`, `fibres`, `modules` | 1.8, 50, 5.4, 18, 0.6, 0.6, 22, 0.2, 0.4, 0.3, 0.2 min | 1.9, 3.2, 3.9, 0.1, 0.3, 1.3, 0.1, 0.4, 0.1, 0.5, 0.9 GB |
| 341 | `vacuum` (weights 0-20) | 23 min | 7.5 GB |
| 359 | `commutant`, `sector_dims`, `low_weights`, `generators`, `condb`, `pairs`, `ring`, `tops`, `weight6`, `blocks` | 3.6, 103, 35, 12, 84, 3, 6, 85, 143, 65 min | 0.2, 3.4, 3.3, 3.7, 8.1, 0.2, 1.9, 14.2, 8.9, 4.6 GB |
| 399 | `bound`, `tops` | 7, 7 min | 0.2, 1.5 GB |
| 360 | `u4` | 3 min | 0.7 GB |
| 401 | `bound` | 8 min | 0.3 GB |

## 4. The long stages (server)

These were computed once for the shipped records; their work is split into units (`doc/exotic.md`, "Full verification run").
CPU is the sum of the measured times of the units, which ran on shared cores (an upper bound for the CPU time).  Peak is
exact where marked; otherwise it is the largest value sampled during the run (a lower bound), and the memory limit
(`ulimit -v`) under which the run succeeded is given as what to provision.

| No. | Stage | Units | CPU | Peak per process | Ran within |
|---|---|---|---|---|---|
| 359 | `weight7` | 83 orbits | 48 h | at least 29 GB | 32 GiB |
| 401 | `singular` | 747 blocks | 37 h | at least 17.6 GB | 40 GiB |
| 401 | `certificate` | 6 primes | 18 h | at least 1.6 GB | 8 GiB |
| 401 | `ranks` | 1 | 4.9 h | at least 1.5 GB | 16 GiB |
| 298 | `certificate` | 8 primes | 14 h | 0.7 GB (exact) | 10 GiB |
| 298 | `ranks` | 1 | 5.7 h | 4.5 GB (exact, earlier run) | 24 GiB |
| 399 | `certificate` | 6 primes + 1 | 13 h | at least 9.0 GB | 24 GiB |
| 163 | `certificate` | 5 primes + 1 | 5.6 h | at least 2.0 GB | 8 GiB |
| 269 | `certificate`, `xclose` | 5 primes | 4.9 h | at least 3.7 GB | 8 GiB |
| 269 | `weight6` | 127 blocks | about 220 h (74 h measured for the 102 outer blocks; the 25 central ones about 6 h each, estimated from the blocks finished so far) | about 17 GB on the largest block | 24 GiB |
| 341 | `channels` | 47 channels | 14 h | up to 8 GB per channel | - |

Not needed by the paper (the second argument of No. 163, not part of its proof): `coset_ring`, `coset_zhu` and `coset_dims`
of No. 163 recompute records that only that argument used.  Their spans `W_n` through weight 14 take 7.7 CPU hours and at
least 31 GB; `coset_ring` took 11.6 CPU hours through degree 17, and its last two degrees would take days; `coset_zhu`
reached 34 GB within its first 2.3 hours.  These runs were stopped.
